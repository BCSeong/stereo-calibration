"""Numba kernel for one dilation pass of ThreeDotDetector.dilate_with_local_refine (Step 6).

The Python version spends most of its time in ~470 cv2.estimateAffine2D(LMEDS) calls on
4 correspondences per frame. On 4 points LMEDS returns either the exact affine through
3 of them (which 3 depends on its RNG) or an LM-refined fit of all 4 (= least squares).
Here every square is decided with all five candidates (least squares + the four 3-point
affines); when they agree on every accept/reject and chosen point, that is the answer
LMEDS would have produced too. Otherwise the square is reported back as ambiguous and
the caller redoes it with OpenCV.

Grid state is shared with the caller as arrays:
- ins[u + off, v + off]: insertion position of key (u, v) in the assigned dict, -1 if unassigned
  (off = ins.shape[0] // 2). A key is in the pass snapshot iff 0 <= ins < n_snap.
- keys[n], kidx[n]: key and point index of the n-th assigned entry (dict insertion order).
- used[i]: point i is assigned. explored[u + off, v + off]: square anchored at (u, v) is done.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
from numba import njit

# decisions this close to the threshold or to a tie could flip on last-bit differences
# between this kernel's arithmetic and OpenCV/BLAS, so they go back to the OpenCV path
_EPS = 1e-6


@njit(cache=True, nogil=True)
def _fit_affine(sx: np.ndarray, sy: np.ndarray, du: np.ndarray, dv: np.ndarray, sel: np.ndarray, T: np.ndarray) -> bool:
    """Least-squares affine (x, y) -> (u, v) over the selected points (exact for 3). False if degenerate."""
    n = 0
    mx = 0.0
    my = 0.0
    mu = 0.0
    mv = 0.0
    for k in range(4):
        if sel[k]:
            n += 1
            mx += sx[k]
            my += sy[k]
            mu += du[k]
            mv += dv[k]
    mx /= n
    my /= n
    mu /= n
    mv /= n
    # centred coordinates decouple the offset, leaving a 2x2 system per output row
    sxx = 0.0
    sxy = 0.0
    syy = 0.0
    sxu = 0.0
    syu = 0.0
    sxv = 0.0
    syv = 0.0
    for k in range(4):
        if sel[k]:
            x = sx[k] - mx
            y = sy[k] - my
            sxx += x * x
            sxy += x * y
            syy += y * y
            sxu += x * (du[k] - mu)
            syu += y * (du[k] - mu)
            sxv += x * (dv[k] - mv)
            syv += y * (dv[k] - mv)
    det = sxx * syy - sxy * sxy
    if not det > 1e-12 * sxx * syy:
        return False
    T[0, 0] = (sxu * syy - syu * sxy) / det
    T[0, 1] = (syu * sxx - sxu * sxy) / det
    T[0, 2] = mu - T[0, 0] * mx - T[0, 1] * my
    T[1, 0] = (sxv * syy - syv * sxy) / det
    T[1, 1] = (syv * sxx - sxv * sxy) / det
    T[1, 2] = mv - T[1, 0] * mx - T[1, 1] * my
    return True


@njit(cache=True, nogil=True)
def dilate_pass(
    pts: np.ndarray,
    order: np.ndarray,
    start: int,
    n_snap: int,
    n_assigned: int,
    ins: np.ndarray,
    keys: np.ndarray,
    kidx: np.ndarray,
    used: np.ndarray,
    explored: np.ndarray,
    max_grid: float,
    thr: float,
) -> Tuple[int, int, bool]:
    """Process anchors order[start:] of one pass, growing the grid live.

    Returns (pos, n_assigned, grew): pos == len(order) when the pass is done, otherwise the
    ambiguous square order[pos] was left untouched for the caller.
    """
    off = ins.shape[0] // 2
    N = pts.shape[0]
    # bounding box of all points: worst case for how far two affines can disagree
    bx0 = np.inf
    by0 = np.inf
    bx1 = -np.inf
    by1 = -np.inf
    for i in range(N):
        bx0 = min(bx0, np.float64(pts[i, 0]))
        bx1 = max(bx1, np.float64(pts[i, 0]))
        by0 = min(by0, np.float64(pts[i, 1]))
        by1 = max(by1, np.float64(pts[i, 1]))

    sx = np.empty(4)
    sy = np.empty(4)
    du = np.empty(4)
    dv = np.empty(4)
    sel = np.empty(4, np.bool_)
    Ts = np.empty((5, 2, 3))
    is_cand = np.empty(16, np.bool_)
    seen = np.empty(16, np.bool_)
    cand = np.empty(16, np.int64)
    bestd = np.empty((5, 16))
    secd = np.empty((5, 16))
    bestj = np.empty((5, 16), np.int64)
    acc = np.empty(16, np.bool_)
    grew = False

    for p in range(start, order.shape[0]):
        u = np.int64(order[p, 0])
        v = np.int64(order[p, 1])
        a = u + off
        b = v + off
        if explored[a, b]:
            continue
        if not (0 <= ins[a + 1, b] < n_snap and 0 <= ins[a, b + 1] < n_snap and 0 <= ins[a + 1, b + 1] < n_snap):
            continue

        # candidate keys in the order the 8-neighbour walk of the corners visits them;
        # slot s = (ku - u + 1) * 4 + (kv - v + 1) indexes the 4x4 neighbourhood of the square
        seen[:] = False
        is_cand[:] = False
        ncand = 0
        for c in range(4):
            cu = u + (c & 1)
            cv = v + (c >> 1)
            for ddu in range(-1, 2):
                for ddv in range(-1, 2):
                    ku = cu + ddu
                    kv = cv + ddv
                    s = (ku - u + 1) * 4 + (kv - v + 1)
                    if seen[s]:
                        continue
                    seen[s] = True
                    if abs(ku) > max_grid or abs(kv) > max_grid:
                        continue
                    if ins[ku + off, kv + off] >= 0:
                        continue
                    is_cand[s] = True
                    cand[ncand] = s
                    ncand += 1
        if ncand == 0:  # saturated square: cannot grow for any T
            explored[a, b] = 1
            continue

        for c in range(4):
            cu = u + (c & 1)
            cv = v + (c >> 1)
            j = kidx[ins[cu + off, cv + off]]
            sx[c] = pts[j, 0]
            sy[c] = pts[j, 1]
            du[c] = cu
            dv[c] = cv
        sel[:] = True
        ok = _fit_affine(sx, sy, du, dv, sel, Ts[0])
        for t in range(1, 5):
            sel[:] = True
            sel[t - 1] = False
            ok = ok and _fit_affine(sx, sy, du, dv, sel, Ts[t])
        if not ok:
            return p, n_assigned, grew

        # max |T_t(x) - T_ls(x)| over the bounding box (affine -> attained at a corner): a point whose
        # least-squares image is farther than that from the 4x4 neighbourhood rounds outside it for all T_t
        dev = 0.0
        for t in range(1, 5):
            for r in range(2):
                e0 = Ts[t, r, 0] - Ts[0, r, 0]
                e1 = Ts[t, r, 1] - Ts[0, r, 1]
                e2 = Ts[t, r, 2] - Ts[0, r, 2]
                dev = max(dev, abs(e0 * bx0 + e1 * by0 + e2), abs(e0 * bx1 + e1 * by0 + e2),
                          abs(e0 * bx0 + e1 * by1 + e2), abs(e0 * bx1 + e1 * by1 + e2))
        lo_u = u - 1.5 - dev - 1e-6
        hi_u = u + 2.5 + dev + 1e-6
        lo_v = v - 1.5 - dev - 1e-6
        hi_v = v + 2.5 + dev + 1e-6

        # thr < 0.5: a point can only be accepted for the key it rounds to, so keys never compete and
        # one scan finds, per transform and key, the nearest unused rounding point (lowest index on ties)
        bestd[:, :] = np.inf
        secd[:, :] = np.inf
        bestj[:, :] = -1
        for i in range(N):
            if used[i]:
                continue
            x = np.float64(pts[i, 0])
            y = np.float64(pts[i, 1])
            q0 = x * Ts[0, 0, 0] + y * Ts[0, 0, 1] + Ts[0, 0, 2]
            if q0 < lo_u or q0 > hi_u:
                continue
            q1 = x * Ts[0, 1, 0] + y * Ts[0, 1, 1] + Ts[0, 1, 2]
            if q1 < lo_v or q1 > hi_v:
                continue
            for t in range(5):
                q0 = x * Ts[t, 0, 0] + y * Ts[t, 0, 1] + Ts[t, 0, 2]
                q1 = x * Ts[t, 1, 0] + y * Ts[t, 1, 1] + Ts[t, 1, 2]
                ku = np.rint(q0)
                kv = np.rint(q1)
                su = np.int64(ku) - u + 1
                sv = np.int64(kv) - v + 1
                if su < 0 or su > 3 or sv < 0 or sv > 3:
                    continue
                s = su * 4 + sv
                if not is_cand[s]:
                    continue
                d = np.sqrt((q0 - ku) * (q0 - ku) + (q1 - kv) * (q1 - kv))
                if d < bestd[t, s]:
                    secd[t, s] = bestd[t, s]
                    bestd[t, s] = d
                    bestj[t, s] = i
                elif d < secd[t, s]:
                    secd[t, s] = d

        for k in range(ncand):
            s = cand[k]
            acc[s] = bestj[0, s] >= 0 and bestd[0, s] <= thr
            for t in range(5):
                j = bestj[t, s]
                acc_t = False
                if j >= 0:
                    d = bestd[t, s]
                    if abs(d - thr) < _EPS:
                        return p, n_assigned, grew
                    acc_t = d <= thr
                    if acc_t and secd[t, s] - d < _EPS:
                        return p, n_assigned, grew
                if acc_t != acc[s] or (acc_t and j != bestj[0, s]):
                    return p, n_assigned, grew

        for k in range(ncand):
            s = cand[k]
            if acc[s]:
                ku = u - 1 + s // 4
                kv = v - 1 + s % 4
                j = bestj[0, s]
                ins[ku + off, kv + off] = n_assigned
                keys[n_assigned, 0] = ku
                keys[n_assigned, 1] = kv
                kidx[n_assigned] = j
                n_assigned += 1
                used[j] = True
                grew = True
        explored[a, b] = 1
    return order.shape[0], n_assigned, grew
