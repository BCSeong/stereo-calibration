"""Fast drop-in for cv2.calibrateCamera(flags=0) on planar targets.

OpenCV's solver builds a dense Jacobian over all views every LM iteration, which
costs ~1 s per iteration at ~270k points. The problem is block-sparse: each view
only couples to its own 6 extrinsics and the 9 shared intrinsics. Here the normal
equations are accumulated per view in a parallel numba kernel and solved with the
Schur complement, so an iteration is a few ms. The minimised cost and the camera
model are the same as OpenCV's (fx, fy, cx, cy, k1, k2, p1, p2, k3; no skew), so the
converged optimum is the same.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np
from numba import njit, prange



@njit(cache=True)
def _rodrigues_with_jac(rv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Rotation matrix and dR/dr_k (3x3x3) from a rotation vector.

    Uses dR/dr_k = (r_k [r]x + [r x ((I - R) e_k)]x) R / |r|^2 (Gallego & Yezzi), which is
    well conditioned near |r| = pi where these targets sit (|r| ~ 3.1).
    """
    th2 = rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2]
    th = np.sqrt(th2)
    R = np.eye(3)
    dR = np.zeros((3, 3, 3))
    if th == 0.0:
        th = 1e-300
    kx, ky, kz = rv[0] / th, rv[1] / th, rv[2] / th
    c = np.cos(th)
    s = np.sin(th)
    c1 = 1.0 - c
    R[0, 0] = c + kx * kx * c1
    R[0, 1] = kx * ky * c1 - kz * s
    R[0, 2] = kx * kz * c1 + ky * s
    R[1, 0] = ky * kx * c1 + kz * s
    R[1, 1] = c + ky * ky * c1
    R[1, 2] = ky * kz * c1 - kx * s
    R[2, 0] = kz * kx * c1 - ky * s
    R[2, 1] = kz * ky * c1 + kx * s
    R[2, 2] = c + kz * kz * c1
    if th < 1e-6:
        # The closed form divides (I - R) ~ |r| by |r|^2 and loses precision here;
        # first order dR/dr_k = [e_k]x is exact to O(|r|).
        for k in range(3):
            dR[k, 0, 1] = -1.0 if k == 2 else 0.0
            dR[k, 1, 0] = 1.0 if k == 2 else 0.0
            dR[k, 0, 2] = 1.0 if k == 1 else 0.0
            dR[k, 2, 0] = -1.0 if k == 1 else 0.0
            dR[k, 1, 2] = -1.0 if k == 0 else 0.0
            dR[k, 2, 1] = 1.0 if k == 0 else 0.0
        return R, dR
    for k in range(3):
        # w = r x ((I - R) e_k)
        a0 = -R[0, k]
        a1 = -R[1, k]
        a2 = -R[2, k]
        if k == 0:
            a0 += 1.0
        elif k == 1:
            a1 += 1.0
        else:
            a2 += 1.0
        w0 = rv[1] * a2 - rv[2] * a1
        w1 = rv[2] * a0 - rv[0] * a2
        w2 = rv[0] * a1 - rv[1] * a0
        m0 = rv[k] * rv[0] + w0
        m1 = rv[k] * rv[1] + w1
        m2 = rv[k] * rv[2] + w2
        S = np.zeros((3, 3))
        S[0, 1] = -m2
        S[0, 2] = m1
        S[1, 0] = m2
        S[1, 2] = -m0
        S[2, 0] = -m1
        S[2, 1] = m0
        dR[k] = (S @ R) / th2
    return R, dR


@njit(parallel=True, cache=True)
def _homography_normal(X: np.ndarray, Y: np.ndarray, u: np.ndarray, v: np.ndarray,
                       offs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-view A^T A of the normalised DLT homography system plus the normalisations."""
    M = offs.size - 1
    AtA = np.zeros((M, 9, 9))
    Tobj = np.zeros((M, 3))
    Timg = np.zeros((M, 3))
    for i in prange(M):
        b, e = offs[i], offs[i + 1]
        n = e - b
        mx = 0.0
        my = 0.0
        mu = 0.0
        mv = 0.0
        for p in range(b, e):
            mx += X[p]
            my += Y[p]
            mu += u[p]
            mv += v[p]
        mx /= n
        my /= n
        mu /= n
        mv /= n
        sx = 0.0
        su = 0.0
        for p in range(b, e):
            sx += np.sqrt((X[p] - mx) ** 2 + (Y[p] - my) ** 2)
            su += np.sqrt((u[p] - mu) ** 2 + (v[p] - mv) ** 2)
        sx = np.sqrt(2.0) * n / sx
        su = np.sqrt(2.0) * n / su
        Tobj[i, 0] = mx
        Tobj[i, 1] = my
        Tobj[i, 2] = sx
        Timg[i, 0] = mu
        Timg[i, 1] = mv
        Timg[i, 2] = su
        A = np.zeros((9, 9))
        r = np.zeros(9)
        for p in range(b, e):
            x = (X[p] - mx) * sx
            y = (Y[p] - my) * sx
            uu = (u[p] - mu) * su
            vv = (v[p] - mv) * su
            for row in range(2):
                r[:] = 0.0
                if row == 0:
                    r[0] = x
                    r[1] = y
                    r[2] = 1.0
                    r[6] = -uu * x
                    r[7] = -uu * y
                    r[8] = -uu
                else:
                    r[3] = x
                    r[4] = y
                    r[5] = 1.0
                    r[6] = -vv * x
                    r[7] = -vv * y
                    r[8] = -vv
                for a in range(9):
                    ra = r[a]
                    if ra != 0.0:
                        for c in range(a, 9):
                            A[a, c] += ra * r[c]
        for a in range(9):
            for c in range(a):
                A[a, c] = A[c, a]
        AtA[i] = A
    return AtA, Tobj, Timg


@njit(parallel=True, cache=True)
def _normal_eqs(X: np.ndarray, Y: np.ndarray, u: np.ndarray, v: np.ndarray, offs: np.ndarray,
                intr: np.ndarray, rvecs: np.ndarray, tvecs: np.ndarray, with_jac: bool
                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-view cost and Gauss-Newton blocks U_i (9x9), V_i (6x6), W_i (9x6), g_a, g_b.

    Residual is projected - observed, projection as in cv::projectPoints with Z = 0.
    """
    M = offs.size - 1
    U = np.zeros((M, 9, 9))
    V = np.zeros((M, 6, 6))
    W = np.zeros((M, 9, 6))
    ga = np.zeros((M, 9))
    gb = np.zeros((M, 6))
    cost = np.zeros(M)
    fx, fy, cx, cy, k1, k2, p1, p2, k3 = (intr[0], intr[1], intr[2], intr[3], intr[4],
                                          intr[5], intr[6], intr[7], intr[8])
    for i in prange(M):
        R, dR = _rodrigues_with_jac(rvecs[i])
        t0, t1, t2 = tvecs[i, 0], tvecs[i, 1], tvecs[i, 2]
        Ui = np.zeros((9, 9))
        Vi = np.zeros((6, 6))
        Wi = np.zeros((9, 6))
        gai = np.zeros(9)
        gbi = np.zeros(6)
        Ja = np.zeros((2, 9))
        Jb = np.zeros((2, 6))
        ci = 0.0
        for p in range(offs[i], offs[i + 1]):
            Xp = X[p]
            Yp = Y[p]
            Xc = R[0, 0] * Xp + R[0, 1] * Yp + t0
            Yc = R[1, 0] * Xp + R[1, 1] * Yp + t1
            Zc = R[2, 0] * Xp + R[2, 1] * Yp + t2
            iz = 1.0 / Zc
            x = Xc * iz
            y = Yc * iz
            r2 = x * x + y * y
            r4 = r2 * r2
            r6 = r4 * r2
            rad = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
            xy = x * y
            xd = x * rad + 2.0 * p1 * xy + p2 * (r2 + 2.0 * x * x)
            yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * xy
            eu = fx * xd + cx - u[p]
            ev = fy * yd + cy - v[p]
            ci += eu * eu + ev * ev
            if not with_jac:
                continue
            Ja[0, 0] = xd
            Ja[0, 2] = 1.0
            Ja[0, 4] = fx * x * r2
            Ja[0, 5] = fx * x * r4
            Ja[0, 6] = fx * 2.0 * xy
            Ja[0, 7] = fx * (r2 + 2.0 * x * x)
            Ja[0, 8] = fx * x * r6
            Ja[1, 1] = yd
            Ja[1, 3] = 1.0
            Ja[1, 4] = fy * y * r2
            Ja[1, 5] = fy * y * r4
            Ja[1, 6] = fy * (r2 + 2.0 * y * y)
            Ja[1, 7] = fy * 2.0 * xy
            Ja[1, 8] = fy * y * r6
            drad = k1 + 2.0 * k2 * r2 + 3.0 * k3 * r4
            a = rad + 2.0 * x * x * drad + 2.0 * p1 * y + 6.0 * p2 * x
            b = 2.0 * xy * drad + 2.0 * p1 * x + 2.0 * p2 * y
            d = rad + 2.0 * y * y * drad + 6.0 * p1 * y + 2.0 * p2 * x
            # d(yd)/dx equals d(xd)/dy for this model.
            c = b
            duX = fx * a * iz
            duY = fx * b * iz
            duZ = -fx * (a * x + b * y) * iz
            dvX = fy * c * iz
            dvY = fy * d * iz
            dvZ = -fy * (c * x + d * y) * iz
            for k in range(3):
                gX = dR[k, 0, 0] * Xp + dR[k, 0, 1] * Yp
                gY = dR[k, 1, 0] * Xp + dR[k, 1, 1] * Yp
                gZ = dR[k, 2, 0] * Xp + dR[k, 2, 1] * Yp
                Jb[0, k] = duX * gX + duY * gY + duZ * gZ
                Jb[1, k] = dvX * gX + dvY * gY + dvZ * gZ
            Jb[0, 3] = duX
            Jb[0, 4] = duY
            Jb[0, 5] = duZ
            Jb[1, 3] = dvX
            Jb[1, 4] = dvY
            Jb[1, 5] = dvZ
            for r in range(2):
                er = eu if r == 0 else ev
                for m in range(9):
                    am = Ja[r, m]
                    if am == 0.0:
                        continue
                    gai[m] += am * er
                    for n in range(m, 9):
                        Ui[m, n] += am * Ja[r, n]
                    for n in range(6):
                        Wi[m, n] += am * Jb[r, n]
                for m in range(6):
                    bm = Jb[r, m]
                    gbi[m] += bm * er
                    for n in range(m, 6):
                        Vi[m, n] += bm * Jb[r, n]
        cost[i] = ci
        if with_jac:
            for m in range(9):
                for n in range(m):
                    Ui[m, n] = Ui[n, m]
            for m in range(6):
                for n in range(m):
                    Vi[m, n] = Vi[n, m]
            U[i] = Ui
            V[i] = Vi
            W[i] = Wi
            ga[i] = gai
            gb[i] = gbi
    return cost, U, V, W, ga, gb


def _init_params(X: np.ndarray, Y: np.ndarray, u: np.ndarray, v: np.ndarray, offs: np.ndarray,
                 image_size: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zhang-style closed-form init, following cvInitIntrinsicParams2D (cx, cy at the image
    centre, fx, fy from vanishing points), then extrinsics from each homography."""
    AtA, To, Ti = _homography_normal(X, Y, u, v, offs)
    _, vecs = np.linalg.eigh(AtA)
    Hn = vecs[:, :, 0].reshape(-1, 3, 3)
    M = Hn.shape[0]
    Tx = np.zeros((M, 3, 3))
    Tx[:, 0, 0] = To[:, 2]
    Tx[:, 1, 1] = To[:, 2]
    Tx[:, 0, 2] = -To[:, 2] * To[:, 0]
    Tx[:, 1, 2] = -To[:, 2] * To[:, 1]
    Tx[:, 2, 2] = 1.0
    Tu_inv = np.zeros((M, 3, 3))
    Tu_inv[:, 0, 0] = 1.0 / Ti[:, 2]
    Tu_inv[:, 1, 1] = 1.0 / Ti[:, 2]
    Tu_inv[:, 0, 2] = Ti[:, 0]
    Tu_inv[:, 1, 2] = Ti[:, 1]
    Tu_inv[:, 2, 2] = 1.0
    H = Tu_inv @ Hn @ Tx
    H /= H[:, 2:3, 2:3]

    cx = (image_size[0] - 1) * 0.5
    cy = (image_size[1] - 1) * 0.5
    Hc = H.copy()
    Hc[:, 0, :] -= Hc[:, 2, :] * cx
    Hc[:, 1, :] -= Hc[:, 2, :] * cy
    h = Hc[:, :, 0]
    w = Hc[:, :, 1]
    d1 = (h + w) * 0.5
    d2 = (h - w) * 0.5
    h = h / np.linalg.norm(h, axis=1, keepdims=True)
    w = w / np.linalg.norm(w, axis=1, keepdims=True)
    d1 = d1 / np.linalg.norm(d1, axis=1, keepdims=True)
    d2 = d2 / np.linalg.norm(d2, axis=1, keepdims=True)
    A = np.concatenate([np.stack([h[:, 0] * w[:, 0], h[:, 1] * w[:, 1]], axis=1),
                        np.stack([d1[:, 0] * d2[:, 0], d1[:, 1] * d2[:, 1]], axis=1)])
    bvec = np.concatenate([-h[:, 2] * w[:, 2], -d1[:, 2] * d2[:, 2]])
    f = np.linalg.lstsq(A, bvec, rcond=None)[0]
    fx = np.sqrt(abs(1.0 / f[0]))
    fy = np.sqrt(abs(1.0 / f[1]))
    intr = np.array([fx, fy, cx, cy, 0.0, 0.0, 0.0, 0.0, 0.0])

    Kinv = np.linalg.inv(np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]))
    B = Kinv @ H
    lam = 1.0 / np.linalg.norm(B[:, :, 0], axis=1)
    B *= lam[:, None, None]
    # The homography is defined up to sign; pick the one with the target in front.
    B[B[:, 2, 2] < 0] *= -1.0
    Rm = np.empty((M, 3, 3))
    Rm[:, :, 0] = B[:, :, 0]
    Rm[:, :, 1] = B[:, :, 1]
    Rm[:, :, 2] = np.cross(B[:, :, 0], B[:, :, 1])
    Us, _, Vt = np.linalg.svd(Rm)
    Rm = Us @ Vt
    rvecs = np.array([cv2.Rodrigues(r)[0].ravel() for r in Rm])
    tvecs = np.ascontiguousarray(B[:, :, 2])
    return intr, rvecs, tvecs


def _schur_step(U: np.ndarray, V: np.ndarray, W: np.ndarray, ga: np.ndarray, gb: np.ndarray,
                lam: float) -> Tuple[np.ndarray, np.ndarray]:
    """Solve the Marquardt-damped normal equations via the Schur complement on intrinsics."""
    Ud = U + lam * np.diag(np.diag(U))
    Vd = V + lam * np.einsum('ij,mj->mij', np.eye(6), np.diagonal(V, axis1=1, axis2=2))
    Vinv = np.linalg.inv(Vd)
    WVinv = W @ Vinv
    S = Ud - np.einsum('mij,mkj->ik', WVinv, W)
    rhs = -ga + np.einsum('mij,mj->i', WVinv, gb)
    # Jacobi scaling: fx ~ 7e3 and k ~ 1e-1 make S badly scaled otherwise.
    dsc = 1.0 / np.sqrt(np.diag(S))
    da = dsc * np.linalg.solve(S * dsc[:, None] * dsc[None, :], rhs * dsc)
    db = -np.einsum('mij,mj->mi', Vinv, gb + np.einsum('mji,j->mi', W, da))
    return da, db


def fast_calibrate_camera(object_points_list: List[np.ndarray],
                          image_points_list: List[np.ndarray],
                          image_size: Tuple[int, int],
                          max_iter: int = 30
                          ) -> Optional[Tuple[float, np.ndarray, np.ndarray,
                                              Tuple[np.ndarray, ...], Tuple[np.ndarray, ...]]]:
    """Same outputs as cv2.calibrateCamera(obj, img, image_size, None, None, flags=0).

    Returns None when the input is outside what this solver handles (non-planar target,
    fewer than 3 views) or the optimisation does not converge within max_iter; callers then
    fall back to OpenCV. Well-posed sets converge in 7-9 iterations; needing more means f is
    nearly unobservable (e.g. all views share one rotation), where OpenCV also stops at its
    30-iteration budget short of the optimum and only OpenCV itself reproduces its answer.
    """
    M = len(object_points_list)
    if M < 3 or M != len(image_points_list):
        return None
    obj = [np.asarray(o, np.float64).reshape(-1, 3) for o in object_points_list]
    img = [np.asarray(p, np.float64).reshape(-1, 2) for p in image_points_list]
    counts = np.array([len(o) for o in obj])
    if np.any(counts < 4) or np.any(counts != np.array([len(p) for p in img])):
        return None
    P = np.concatenate(obj)
    if np.any(P[:, 2] != 0.0):
        return None
    Q = np.concatenate(img)
    X = np.ascontiguousarray(P[:, 0])
    Y = np.ascontiguousarray(P[:, 1])
    u = np.ascontiguousarray(Q[:, 0])
    v = np.ascontiguousarray(Q[:, 1])
    offs = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)

    intr, rvecs, tvecs = _init_params(X, Y, u, v, offs, image_size)
    cost_v, U, V, W, ga, gb = _normal_eqs(X, Y, u, v, offs, intr, rvecs, tvecs, True)
    cost = cost_v.sum()
    lam = 1e-3
    converged = False
    for _ in range(max_iter):
        da, db = _schur_step(U.sum(0), V, W, ga.sum(0), gb, lam)
        intr_n = intr + da
        rvecs_n = rvecs + db[:, :3]
        tvecs_n = tvecs + db[:, 3:]
        cost_n = _normal_eqs(X, Y, u, v, offs, intr_n, rvecs_n, tvecs_n, False)[0].sum()
        # A cost change at the round-off level of the summed cost (~1e-15 rel) means the
        # optimum is reached; OpenCV's own repeat runs agree only to ~1e-10 on K.
        at_floor = abs(cost - cost_n) <= 1e-12 * cost
        if np.isfinite(cost_n) and cost_n <= cost:
            intr, rvecs, tvecs, cost = intr_n, rvecs_n, tvecs_n, cost_n
            lam = max(lam * 0.1, 1e-12)
            if at_floor:
                converged = True
                break
            cost_v, U, V, W, ga, gb = _normal_eqs(X, Y, u, v, offs, intr, rvecs, tvecs, True)
        elif at_floor:
            converged = True
            break
        else:
            lam *= 10.0
            if lam > 1e10:
                break
    if not converged or not np.isfinite(cost):
        return None

    rms = float(np.sqrt(cost / counts.sum()))
    K = np.array([[intr[0], 0.0, intr[2]], [0.0, intr[1], intr[3]], [0.0, 0.0, 1.0]])
    dist = np.array([[intr[4], intr[5], intr[6], intr[7], intr[8]]])
    return (rms, K, dist,
            tuple(r.reshape(3, 1).copy() for r in rvecs),
            tuple(t.reshape(3, 1).copy() for t in tvecs))
