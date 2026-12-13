from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Dict

import cv2
import numpy as np
from itertools import chain, permutations
from scipy.spatial import cKDTree as KDTree
from ..utils.logger import get_logger
from ..utils.config import AffineCandidateConfig, ScoringConfig, BlobDetectorConfig, GridConfig
from . import grid_numba

def flatfield_normalize(gray: np.ndarray, kernel_px: int) -> np.ndarray:
    """바탕 평탄화 (--flatfield): 비네팅으로 가장자리 바탕이 어두우면 전역 Otsu 임계가 바탕에 가까워져
    점이 커지거나 이웃/어두운 영역과 붙어 검출에서 빠지고, 남은 점의 중심도 치우침.
    바탕 = closing(타원 kernel_px: 어두운 점 제거) + Gaussian(σ = kernel_px / 3), 출력 = gray / 바탕 × 200 (uint8).
    kernel_px 는 가장 큰 어두운 점(fiducial)보다 커야 함."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_px, kernel_px))
    bg = cv2.GaussianBlur(cv2.morphologyEx(gray, cv2.MORPH_CLOSE, k).astype(np.float32), (0, 0), kernel_px / 3.0)
    return np.clip(gray.astype(np.float32) / np.maximum(bg, 1) * 200.0, 0, 255).astype(np.uint8)


@dataclass
class DetectionResult:
    """ single image detection result """
    Tc: Optional[np.ndarray]
    center_index: Optional[int]
    grid_assign: Dict[Tuple[int, int], int]
    points_xy: np.ndarray
    diameters: np.ndarray
    chosen_triplet: Optional[Tuple[int, int, int]]
    all_keypoints: List[cv2.KeyPoint]
    nn24_indices: Optional[np.ndarray] = None
    binarized_image: Optional[np.ndarray] = None  # 디버그용 이진화 이미지
    target_id: Optional[str] = None  # run_on_image_multi 전용: 격자 +u 축의 이미지 방향(45° 단위) 기반 타겟 ID, 예) "T045"

@dataclass
class CentralCandidate:
    """central candidate and 24-NN indices from step 3"""
    center_idx: int
    plus_idx: int
    minus_idx: int
    nn24: np.ndarray  # indices of 24 nearest neighbors (excluding self)


class ThreeDotDetector:
    def __init__(
        self,
        BLOB_CONFIG: BlobDetectorConfig,
        GRID_CONFIG: GridConfig,
        AFFINE_CANDIDATE_CONFIG: AffineCandidateConfig,
        SCORE_CONFIG: ScoringConfig,
        debug_dir: Path,
    ):
        self.blob_config = BLOB_CONFIG
        self.grid_config = GRID_CONFIG
        self.candidate_config = AFFINE_CANDIDATE_CONFIG
        self.score_config = SCORE_CONFIG
        self.debug_dir = debug_dir
        self._last_binarized_image: Optional[np.ndarray] = None


    # ---------- Step 1: Blob detection ----------
    def detect_blobs(self, gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[cv2.KeyPoint]]:
        H, W = int(gray.shape[0]), int(gray.shape[1])
        # (옵션) 이진화 전 바탕 평탄화. kernel 기본값 = 2 × blob 지름 (홀수): fiducial 점(약 1.5배)보다 큼
        if getattr(self.blob_config, 'flatfield', False):
            kernel_px = self.blob_config.flatfield_kernel_px or (int(2 * float(self.blob_config.blob_dia_in_px)) | 1)
            gray = flatfield_normalize(gray, int(kernel_px))
        # Contour retrieval path
        if (self.blob_config.retrieval in ("external", "list")):
            # binarize: 사용자가 지정하지 않으면 Otsu(THRESH_BINARY), 지정 시 고정 임계
            if self.blob_config.bin_threshold and 0.0 < float(self.blob_config.bin_threshold) < 1.0:
                thr = int(round(255.0 * float(self.blob_config.bin_threshold)))
                _, binarized_image = cv2.threshold(gray, thr, 255, cv2.THRESH_BINARY)
            else:
                _, binarized_image = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            # contour mode: external=바깥 컨투어만, list=모든 컨투어(holes 포함)
            mode = cv2.RETR_EXTERNAL if self.blob_config.retrieval == "external" else cv2.RETR_LIST
            self._last_binarized_image = binarized_image
            contours, _ = cv2.findContours(binarized_image, mode, cv2.CHAIN_APPROX_SIMPLE)
            n_total = int(len(contours))
            # [PERF] contour 꼭짓점 수로 사전 필터링: min_area 원의 둘레 기준 최소 꼭짓점 수 추정
            # 원 둘레 = 2π√(area/π), CHAIN_APPROX_SIMPLE이므로 꼭짓점은 둘레보다 적음
            _min_cnt_len = max(4, int(np.sqrt(float(self.blob_config.min_area)) * 0.5))
            contours = [cnt for cnt in contours if len(cnt) >= _min_cnt_len]
            n_after_prefilter = len(contours)
            removed_area = 0
            removed_radius = 0
            removed_fill = 0
            removed_ecc = 0
            kps: List[cv2.KeyPoint] = []
            min_area = float(self.blob_config.min_area)
            max_area = None if self.blob_config.max_area is None else float(self.blob_config.max_area)
            min_fill = float(self.blob_config.min_fill)
            min_inertia = float(np.sqrt(max(0.0, 1.0 - float(self.blob_config.max_eccentricity) ** 2)))
            for cnt in contours:
                area = float(cv2.contourArea(cnt))
                # 필터 1) 최소 면적: 너무 작은 컨투어 제외 (min_area={self.blob_config.min_area})
                if area < min_area:
                    removed_area += 1
                    continue
                (x, y), r = cv2.minEnclosingCircle(cnt)
                # 필터 2) 반지름 0/음수: 퇴화 컨투어 제거
                if r <= 0:
                    removed_radius += 1
                    continue
                # 필터 2b) 면적 상한: 먼지/큰 아티팩트 제거 
                if max_area is not None and area > max_area:
                    removed_area += 1
                    continue
                # 필터 3) 채움률: 도넛(속이 빈) 형태 배제
                #  - 원 기준 채움률: fill_circle = area / (π r^2)
                circle_area = float(np.pi * (r ** 2))
                if circle_area <= 0:
                    removed_radius += 1
                    continue
                fill_circle = float(area / circle_area)
                if fill_circle < min_fill:
                    removed_fill += 1
                    continue
                # 필터 4) 이심률 기반(원형도는 여기서 판단): fitEllipse로 관성비(b/a) 계산하여 max_ecc 적용
                if len(cnt) >= 5:
                    # [PERF] moment-based b/a is within 0.023 of fitEllipse on all contours of the 200 sample frames;
                    # fitEllipse (slow) only decides when the estimate is inside the +-0.1 band around the threshold
                    Mo = cv2.moments(cnt)
                    mu20, mu02, mu11 = Mo['mu20'], Mo['mu02'], Mo['mu11']
                    half_tr = 0.5 * (mu20 + mu02)
                    half_gap = np.sqrt((0.5 * (mu20 - mu02)) ** 2 + mu11 ** 2)
                    if half_tr + half_gap > 0:
                        est = np.sqrt(max(half_tr - half_gap, 0.0) / (half_tr + half_gap))
                        if abs(est - min_inertia) >= 0.1:
                            if est < min_inertia:
                                removed_ecc += 1
                                continue
                            do_ellipse = False
                        else:
                            do_ellipse = True
                    else:
                        do_ellipse = True
                else:
                    do_ellipse = False
                if do_ellipse:
                    try:
                        (cx, cy), (MA, ma), ang = cv2.fitEllipse(cnt)
                        a = float(max(MA, ma)) * 0.5
                        b = float(min(MA, ma)) * 0.5
                        if a > 0:
                            inertia_ratio = b / a
                            if inertia_ratio < min_inertia:
                                removed_ecc += 1
                                continue
                    except Exception:
                        get_logger().warning('[WARN] cv2.fitEllipse failed')                        
                        pass
                
                # 서브픽셀 정밀화: 설정 시 moments 중심을 초기값으로 cornerSubPix로 보정 # 딱히 필요 없음
                if self.blob_config.enable_subpixel:
                    try:
                        M = cv2.moments(cnt)
                        if M['m00'] != 0:
                            cx0 = float(M['m10'] / M['m00'])
                            cy0 = float(M['m01'] / M['m00'])
                            # 윈도우 추출 범위 (이미지 경계 클램프)
                            win_w = int(max(3, self.blob_config.subpix_window[0]))
                            win_h = int(max(3, self.blob_config.subpix_window[1]))
                            x0 = max(0, min(W - 1, int(round(cx0))))
                            y0 = max(0, min(H - 1, int(round(cy0))))
                            x1 = max(0, min(W - 1, x0 - win_w))
                            y1 = max(0, min(H - 1, y0 - win_h))
                            x2 = max(0, min(W - 1, x0 + win_w))
                            y2 = max(0, min(H - 1, y0 + win_h))
                            roi = gray[y1:y2+1, x1:x2+1]
                            if roi.size > 0:
                                # cornerSubPix는 float32 Nx1x2 포맷 포인트 필요
                                pts_in = np.array([[[cx0 - x1, cy0 - y1]]], dtype=np.float32)
                                criteria = (int(self.blob_config.subpix_criteria[0]), int(self.blob_config.subpix_criteria[1]), float(self.blob_config.subpix_criteria[2]))
                                cv2.cornerSubPix(roi, pts_in, (win_w, win_h), (int(self.blob_config.subpix_zero_zone[0]), int(self.blob_config.subpix_zero_zone[1])), criteria)
                                cx_ref = float(pts_in[0,0,0] + x1)
                                cy_ref = float(pts_in[0,0,1] + y1)
                                x, y = cx_ref, cy_ref
                    except Exception:
                        get_logger().warning('[WARN] cv2.cornerSubPix failed')
                        pass
                        # 실패 시 원래 중심 유지
                        
                kps.append(cv2.KeyPoint(float(x), float(y), float(2 * r)))
            # FNN(이웃 밀도) 필터: 주변에 충분한 이웃이 없는 점 제거
            pts = np.array([k.pt for k in kps], dtype=np.float32) if kps else np.zeros((0, 2), np.float32)
            diam = np.array([k.size for k in kps], dtype=np.float32) if kps else np.zeros((0,), np.float32)
            removed_fnn = 0
            if len(pts) > 0 and self.blob_config.fnn_filter and self.blob_config.fnn_filter > 1:
                pts0, diam0, kps0 = pts.copy(), diam.copy(), kps[:]
                k = min(max(2, int(self.blob_config.fnn_filter)), len(pts))
                try:
                    tree = KDTree(pts)
                    d4, _ = tree.query(pts, k=min(int(max(1, self.blob_config.fnn_local_k)), len(pts)))
                    local_d = float(np.median(d4[:, 1])) if len(pts) >= 2 else 1.0
                    R = float(max(0.0, self.blob_config.fnn_radius_beta) * local_d)
                    dk, _ = tree.query(pts, k=k)    
                    required_neighbors = max(1, min(int(self.blob_config.fnn_filter) - 1, k - 1))
                    valid = (dk[:, 1:] <= R).sum(axis=1) >= required_neighbors
                    removed_fnn = int((~valid).sum())
                    pts = pts[valid]
                    diam = diam[valid]
                    kps = [kp for kp, ok in zip(kps, valid) if ok]
                    # 과도 필터링 시 롤백
                    min_kept_abs = int(max(0, self.blob_config.fnn_rollback_min_kept))
                    min_kept_rel = int(max(1, round(len(pts0) * float(self.blob_config.fnn_rollback_fraction))))
                    if len(pts) < max(min_kept_abs, min_kept_rel):
                        pts, diam, kps = pts0, diam0, kps0
                        removed_fnn = 0
                except Exception:
                    get_logger().warning('[WARN] KDTree.query failed')
                    pass            
            get_logger().info('[PERF_BLOB] contours=%d prefilter=%d kept=%d removed: area=%d radius=%d fill=%d ecc=%d fnn=%d', n_total, n_after_prefilter, len(kps), removed_area, removed_radius, removed_fill, removed_ecc, removed_fnn)            
        
        elif self.blob_config.retrieval == "SBD": # SimpleBlobDetector            
            def _create_blob_detector() -> cv2.SimpleBlobDetector:
                p = cv2.SimpleBlobDetector_Params()
                p.filterByArea = True
                p.minArea = float(self.blob_config.min_area)
                p.maxArea = float(getattr(self.blob_config, 'max_area', self.blob_config.max_area))
                p.filterByCircularity = True
                p.minCircularity = float(max(0.0, min(1.0, self.blob_config.min_fill)))
                p.filterByConvexity = True
                p.minConvexity = float(max(0.0, min(1.0, self.blob_config.min_fill)))
                e = float(max(0.0, min(0.9999, self.blob_config.max_eccentricity)))
                min_inertia = float(np.sqrt(max(1e-6, 1.0 - e * e)))
                p.filterByInertia = True
                p.minInertiaRatio = min_inertia

                p.minDistBetweenBlobs = float(self.blob_config.sbd_min_dist_between_blobs)                
                if self.blob_config.sbd_blob_color is not None:
                    p.filterByColor = True               
                    p.blobColor = int(self.blob_config.sbd_blob_color)                
                # repeatability 요구 사항을 충족하도록 threshold 밴드를 구성
                if self.blob_config.sbd_fixed_threshold is not None:
                    if self.blob_config.sbd_fixed_threshold == 'otsu':
                        ret, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
                        thr0 = float(ret)
                    else:
                        thr0 = float(self.blob_config.sbd_fixed_threshold)
                    thr0 = max(1.0, min(254.0, thr0))
                    # 밴드 폭과 스텝은 설정에서 가져옴
                    half = max(0.5, float(self.blob_config.sbd_band_halfwidth))
                    step = max(0.5, float(self.blob_config.sbd_threshold_step))
                    p.minThreshold = float(max(1.0, thr0 - half))
                    p.maxThreshold = float(min(255.0, thr0 + half))
                    p.thresholdStep = float(step)
                # 반복성 설정: 단일 임계에 가깝다면 1로 낮춰 경고 방지
                p.minRepeatability = int(max(1, int(self.blob_config.sbd_min_repeatability)))
                return cv2.SimpleBlobDetector_create(p)
            
            det = _create_blob_detector()
            kps = det.detect(gray)
            pts = np.array([k.pt for k in kps], dtype=np.float32) if kps else np.zeros((0, 2), np.float32)
            diam = np.array([k.size for k in kps], dtype=np.float32) if kps else np.zeros((0,), np.float32)
            self._last_binarized_image = None
        
            # Optional neighborhood density filter
            if len(pts) > 0 and self.blob_config.fnn_filter and self.blob_config.fnn_filter > 1:
                pts0, diam0, kps0 = pts, diam, kps
                k = min(max(2, self.blob_config.fnn_filter), len(pts))
                tree = KDTree(pts)
                d4, _ = tree.query(pts, k=min(5, len(pts)))
                local_d = float(np.median(d4[:, 1])) if len(pts) >= 2 else 1.0
                R = float(10.0 * local_d)
                dk, _ = tree.query(pts, k=k)
                required_neighbors = max(1, min(self.blob_config.fnn_filter - 1, k - 1))
                valid = (dk[:, 1:] <= R).sum(axis=1) >= required_neighbors
                pts = pts[valid]
                diam = diam[valid]
                kps = [kp for kp, ok in zip(kps, valid) if ok]
                if len(pts) < max(9, len(pts0) // 4):
                    pts, diam, kps = pts0, diam0, kps0
        else: # invalid retrieval option
            get_logger().error('[FAIL] Invalid retrieval option: %s', self.blob_config.retrieval)
            raise ValueError(f"Invalid retrieval option: {self.blob_config.retrieval}")
        return pts, diam, kps

    # ---------- Step 2: Ratio sort (4-NN) ----------
    @staticmethod
    def ratio_sort(pts: np.ndarray, diam: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """4-NN 평균 대비 지름 비율을 계산해 내림차순 정렬."""
        n = len(pts)
        if n == 0:
            return np.zeros((0,), np.int32), np.zeros((0,), np.float32)
        k = min(5, n)
        if k > 1:
            tree = KDTree(pts)
            _, idx = tree.query(pts, k=k)  # includes self in [:,0]
            m4 = diam[idx[:, 1:]].mean(axis=1)
        else:
            med = float(np.median(diam)) if diam.size else 1.0
            m4 = np.full((n,), med, dtype=np.float32)
        ratio = diam / np.maximum(m4, 1e-6)
        order = np.argsort(-ratio)
        return order.astype(np.int32), ratio.astype(np.float32)

    # ---------- Step 3: Central candidates ----------
    def find_central_candidates(self, pts: np.ndarray, order: np.ndarray, ratio: np.ndarray, diam: np.ndarray) -> List[CentralCandidate]:
        """Step3: 중앙 3점 후보 집합 B 정의 후, 각 후보의 24-NN에서 정확히 2개의 B를 갖는 경우만 수집."""
        # Robust separation using medians:
        # - r_med_all: median of all ratios (robust to dust outliers)
        # - r_med_topk: median of top-K ratios (K=5 or available count)
        # Threshold = midpoint between these medians, with a gentle uplift (>= 1.1 * r_med_all)
        n = len(order)
        if n == 0:
            return []
        r_sorted = ratio[order]
        r_med_all = float(np.median(ratio)) if len(ratio) else 0.0
        k = min(self.candidate_config.topk, len(r_sorted))
        r_med_topk = float(np.median(r_sorted[:k])) if k > 0 else r_med_all
        thr = 0.5 * (r_med_all + r_med_topk)
        thr = max(thr, r_med_all * self.candidate_config.uplift_all_med)  # ensure separation from the bulk
        # Guarantee at least 3 elements when clear separation exists
        if len(r_sorted) >= 3 and (ratio >= thr).sum() < 3:
            thr = r_sorted[2] * self.candidate_config.ensure_top3_factor
        # Additional absolute size constraint: diameter >= 1.35 * global median diameter
        med_d = float(np.median(diam)) if len(diam) else 0.0
        mask_size = diam >= (med_d * self.candidate_config.big_size_median_mult)
        mask_B = (ratio >= float(thr)) & mask_size
        try:
            get_logger().debug('\t\t[DBG_CANDS] r_med_all=%.3f r_med_topk=%.3f thr=%.3f B_count=%d n_pts=%d', r_med_all, r_med_topk, thr, int(mask_B.sum()), len(pts))
        except Exception:
            get_logger().warning('[WARN] KDTree.query failed')
            pass

        # Step3 uses fixed 24-NN per paper; independent of blob-filter FNN
        k24 = max(2, self.candidate_config.neighbors_central)
        k24 = min(k24, max(1, len(pts) - 1))
        tree = KDTree(pts)
        cands: List[CentralCandidate] = []
        for kidx in order:  # biggest ratio first
            if not mask_B[kidx]:
                continue
            _, nn = tree.query(pts[kidx], k=k24 + 1)
            nn = np.array(nn, dtype=np.int32)[1:]
            inB = [j for j in nn if mask_B[j]]
            if len(inB) == 2:
                cands.append(CentralCandidate(center_idx=kidx, plus_idx=inB[0], minus_idx=inB[1], nn24=nn))
        get_logger().debug('\t\t[DBG_CANDS] cands=%d', len(cands))
        return cands

    # ---------- Step 4: Evaluate 6 affine transforms ----------
    @staticmethod
    def _affines_for_triplet(Pc: np.ndarray, Pp: np.ndarray, Pm: np.ndarray) -> List[np.ndarray]:
        """
        (i,i+,i-)를 이상 격자 {(0,0),(0,2),(2,-1)}로 보내는 6개의 아핀 변환 생성.
        2025-12-16 이상격자 좌표 변경:
            - 기존 :  {(0,0),(0,-2),(2,1)}
            - 변경 :  {(0,0),(0,2),(2,-1)}
        """
        src = np.float32([Pc, Pp, Pm])
        # Target grid basis around central element i (paper-correct geometry):
        #   i  -> (0,  0)
        #   i+ -> (0, 2)    (두 칸 위)
        #   i- -> (2,  -1)    (오른쪽 두 칸, 아래 한 칸)
        # 주의: 실제 (Pc,Pp,Pm)의 순서는 알 수 없으므로 3! 모든 대응을 평가해 최적을 선택한다.
        target = np.float32([[0.0, 0.0], [0.0, 2.0], [2.0, -1.0]])
        affs: List[np.ndarray] = []
        for perm in permutations(range(3)):
            A = cv2.getAffineTransform(src[list(perm)], target)
            affs.append(A)
        return affs

    @staticmethod
    def _score_affine(A: np.ndarray, pts_centered: np.ndarray, thr: float) -> Tuple[Tuple[float, int], np.ndarray]:
        """아핀으로 맵핑된 점군이 8-이웃 정수 격자에 얼마나 가깝게 히트하는지 점수화."""
        # Map to grid coords
        P = np.hstack([pts_centered, np.ones((len(pts_centered), 1), np.float32)]) @ A.T
        neigh = np.array(
            [
                [1, 0],
                [-1, 0],
                [0, 1],
                [0, -1],
                [1, 1],
                [1, -1],
                [-1, 1],
                [-1, -1],
            ],
            dtype=np.int32,
        )
        used: set[int] = set()
        dsum = 0.0
        hit = 0
        for t in neigh:
            d = np.linalg.norm(P - t, axis=1)
            j = int(np.argmin(d))
            if j in used:
                continue
            if d[j] <= thr:
                used.add(j)
                dsum += float(d[j])
                hit += 1
        return ((1e9, 0) if hit < 8 else (dsum / hit, hit), P) # 8개의 이웃 격자 탐색에 실패하면 FAIL 반환.

    def choose_Tc(self, pts: np.ndarray, cands: List[CentralCandidate]) -> Tuple[        
            np.ndarray,                       # Tc: 최적 아핀 행렬 (2x3)
            int,                              # 중심점 인덱스
            Tuple[int, int, int],             # triplet (center, plus, minus)
            np.ndarray,                       # 맵핑된 점 P
            np.ndarray,                       # 24-NN 인덱스
            Tuple[float, int],                # (mean_error, hit 수)
            int                               # 평가한 후보 총 개수
        ]:
        """모든 후보에 대해 6개 아핀 평가 후 최적 Tc/center/chosen_triplet/P/nn24 선택."""
        if not cands:
            get_logger().error('[WARN] cands is None')
            return None, None, None, None, None, None, 0
        best = None
        best_P = None
        examined = 0
        all_scores = []  # 모든 후보의 점수 저장
        
        for cand in cands:
            c, p, m = cand.center_idx, cand.plus_idx, cand.minus_idx
            Pc, Pp, Pm = pts[c], pts[p], pts[m]
            for A in self._affines_for_triplet(Pc, Pp, Pm):
                score, P = self._score_affine(A, pts, thr=self.score_config.affine_score_thr)
                all_scores.append((score, c, (c, p, m), A, cand.nn24, P))
                
                if np.isfinite(score[0]):
                    if best is None or score < best[0]:
                        best = (score, c, (c, p, m), A, cand.nn24)
                        best_P = P
                examined += 1
        
        '''
        # DEBUG: print all candidate scores
        print(f"[temp] Tc candidates scores (total={len(all_scores)}):")
        for i, (score, c, triplet, A, nn24, P) in enumerate(all_scores):
            mean_error, hit = score if score is not None else (float('inf'), 0)
            print(f"  [{i+1}] mean_error={mean_error:.6f}, hit={hit}, triplet={triplet}")
            if A is not None:
                print(f"      Tc={A.flatten()}")
        '''
        # Select Tc with center_offset close to (0,0)
        if best is None:
            get_logger().error('[WARN] Tc: best is None')
            return None, None, None, None, None, None, examined
        
        # Filter to valid scores only
        valid_scores = [(score, c, triplet, A, nn24, P) for score, c, triplet, A, nn24, P in all_scores 
                       if score is not None and np.isfinite(score[0])]
        
        if not valid_scores:
            get_logger().error('[WARN] No valid scores found')
            return None, None, None, None, None, None, examined
        
        # Sort by score (lower is better)
        valid_scores.sort(key=lambda x: x[0])
        
        # Choose Tc with center_offset close to (0,0)
        selected_tc = None
        for i, (score, c, triplet, A, nn24, P) in enumerate(valid_scores):
            if P is not None and c < len(P):
                center_offset = P[c].copy()
                # print(f"[temp] Tc[{i+1}] center_offset={center_offset}")
                
                # Check if center_offset is close to (0,0) (threshold: 0.1)
                if np.linalg.norm(center_offset) < 0.1:
                    selected_tc = (score, c, triplet, A, nn24, P)
                    # print(f"[temp] Selected Tc[{i+1}] - center_offset is close to (0,0)")
                    break
                else:
                    # print(f"[temp] Tc[{i+1}] rejected - center_offset too far from (0,0)")
                    pass
        
        if selected_tc is None:
            get_logger().error('[WARN] No Tc found with center_offset close to (0,0)')
            return None, None, None, None, None, None, examined
        
        score_tuple, cidx, triplet, Tc, nn24, best_P = selected_tc
        
        # center_offset 검사로 이미 (0,0)에 가까운 Tc를 선택했으므로 추가 보정 불필요
        
        get_logger().debug('\t\t[DBG_CHOOSE_TC] score_hit=%d, mean_error=%.3f, examined=%d', score_tuple[1], score_tuple[0], examined)
        return Tc, cidx, triplet, best_P, nn24, score_tuple, examined

    # ---------- Steps 5–6: Gridding and dilation ----------
    @staticmethod
    def grid_assign(P: np.ndarray, thr: float, fnn_grid_explore_size:int)-> Dict[Tuple[int, int], int]:
        """Begin gridding (Step 5) with fixed transform.

        단위 주의: thr는 격자 공간 단위(1.0 = 도트 간격 1칸). 픽셀(px) 아님.
        - Seed at integer key nearest to (0,0) if close enough (≤ max(thr, SCORE.seed_thr)).
        - Assign 8-neighborhood integer keys iteratively with unique nearest points (distance ≤ thr).
        - This matches Step 5 behavior (no local transform updates).
        """
        n = len(P)
        if n == 0:
            return {}
        # find center seed
        d0 = np.linalg.norm(P - np.array([0.0, 0.0], dtype=np.float32), axis=1)
        cidx = int(np.argmin(d0))
        center_key = tuple(np.round(P[cidx]).astype(np.int32))
        center_dist = float(np.linalg.norm(P[cidx] - np.array(center_key, np.float32)))
        get_logger().debug('[DEBUG] Grid assign: center_idx=%d, center_key=%s, center_dist=%.3f, threshold=%.3f', cidx, str(center_key), center_dist, thr)
        
        if center_dist > thr:
            get_logger().debug('[DEBUG] Grid assign FAILED: center too far from (0,0)')
            return {}
        assigned: Dict[Tuple[int, int], Tuple[int, float]] = {}
        # [PERF] boolean mask instead of a set: masking used points per query was a Python loop over all of them
        used_idx = np.zeros(n, dtype=bool)
        assigned[center_key] = (cidx, center_dist)
        used_idx[cidx] = True
        frontier: List[Tuple[int, int]] = [center_key]

        # [PERF] thr < 0.5, so a point can only be accepted for the key it rounds to; the nearest unused
        # point overall passes thr only if it rounds to key, and then it is also the nearest among the
        # rounding points (same lowest-index tie-break). So searching only the key's bucket is exact.
        kr = np.rint(P).astype(np.int64)

        def nearest_idx_to_key(key: Tuple[int, int]) -> Tuple[int, float]:
            idx = np.flatnonzero((kr[:, 0] == key[0]) & (kr[:, 1] == key[1]) & ~used_idx)
            if len(idx) == 0:
                return -1, 1e9
            d = np.linalg.norm(P[idx] - np.array(key, dtype=np.float32), axis=1)
            i = int(np.argmin(d))
            return int(idx[i]), float(d[i])

        while frontier:
            u0, v0 = frontier.pop()
            for du in (-1, 0, 1):
                for dv in (-1, 0, 1):
                    if du == 0 and dv == 0:
                        continue
                    key = (u0 + du, v0 + dv)
                    if key in assigned:
                        continue
                    if abs(key[0]) > fnn_grid_explore_size or abs(key[1]) > fnn_grid_explore_size:
                        continue
                    j, dist = nearest_idx_to_key(key)
                    if dist <= thr:
                        assigned[key] = (j, dist)
                        used_idx[j] = True
                        frontier.append(key)
        return {k: v[0] for k, v in assigned.items()}

    @staticmethod
    def dilate_with_local_refine(
        pts: np.ndarray,
        base_transform: np.ndarray,
        initial_grid: Dict[Tuple[int, int], int],
        thr: float,
        max_grid_size: float,
        min_seed_pairs: float,
        sigma_prune: float,
        estimatation_affine_method_opencv=cv2.LMEDS
    ) -> Dict[Tuple[int, int], int]: # return: grid_assign: Dict[Tuple[int, int], int]
        """Dilate gridded area (Step 6) using local 2x2 squares to refine transform.

        단위 주의: thr는 격자 공간 단위. 픽셀(px) 아님.
        Algorithm:
        - Start with mapping P via base transform and initial assignments from grid_assign.
        - Repeatedly find 2x2 integer squares whose four corners are assigned but not explored.
        - For each such square, compute a local affine T_next that maps the 4 image points to their integer keys
          (estimateAffine2D with 4 pairs).
        - Using P_next (pts -> grid via T_next), assign 8-neighborhood around those four corners (unique, ≤ thr).
        - Continue until no growth.
        """
        # Use provided initial grid or compute from scratch
        if initial_grid is not None:
            assigned = initial_grid.copy()        
        else:
            get_logger().error('[WARN] initial_grid is None')
            return {}

        # [PERF] grid state lives in arrays shared with the numba pass kernel (layout: grid_numba docstring);
        # `assigned` is extended in insertion order after each pass, which is all the next pass reads from it
        n_assigned = len(assigned)
        keys = np.zeros((n_assigned + len(pts), 2), np.int64)
        kidx = np.zeros(len(keys), np.int64)
        keys[:n_assigned] = np.fromiter(chain.from_iterable(assigned), np.int64, 2 * n_assigned).reshape(-1, 2)
        kidx[:n_assigned] = np.fromiter(assigned.values(), np.int64, n_assigned)
        # margin 2: the kernel reads the 4x4 neighbourhood of anchors up to max_grid_size without bounds checks
        M = int(max(max_grid_size, np.abs(keys[:n_assigned]).max(initial=0))) + 2
        ins = np.full((2 * M + 1, 2 * M + 1), -1, np.int64)
        explored = np.zeros_like(ins, dtype=np.uint8)
        ins[keys[:n_assigned, 0] + M, keys[:n_assigned, 1] + M] = np.arange(n_assigned)
        pts32 = np.ascontiguousarray(pts, dtype=np.float32)
        pts_h = np.hstack([pts32, np.ones((len(pts), 1), np.float32)])
        used_idx = np.zeros(len(pts), dtype=bool)
        used_idx[kidx[:n_assigned]] = True
        # the kernel reproduces LMEDS on 4 points only; other estimators take the OpenCV path for every square
        use_kernel = estimatation_affine_method_opencv == cv2.LMEDS

        def refine_square_opencv(u: int, v: int, n_snap: int, n_assigned: int) -> Tuple[int, bool]:
            # reference semantics of one square; used for squares the kernel cannot decide
            if explored[u + M, v + M]:
                return n_assigned, False
            sq = ((u, v), (u + 1, v), (u, v + 1), (u + 1, v + 1))
            if not all(0 <= ins[ku + M, kv + M] < n_snap for (ku, kv) in sq[1:]):
                return n_assigned, False
            cand: Dict[Tuple[int, int], None] = {}
            for (u0, v0) in sq:
                for du in (-1, 0, 1):
                    for dv in (-1, 0, 1):
                        key = (u0 + du, v0 + dv)
                        if ins[key[0] + M, key[1] + M] >= 0 or key in cand:
                            continue
                        if abs(key[0]) > max_grid_size or abs(key[1]) > max_grid_size:
                            continue
                        cand[key] = None
            explored[u + M, v + M] = 1
            if not cand:  # saturated square: cannot grow for any T
                return n_assigned, False
            src = np.float32([pts32[kidx[ins[ku + M, kv + M]]] for (ku, kv) in sq])
            dst = np.float32(sq)
            T_next, _ = cv2.estimateAffine2D(src, dst, method=estimatation_affine_method_opencv)  # cv2.LMEDS or cv2.RANSAC both are acceptable
            if T_next is None:
                return n_assigned, False
            Pn = pts_h @ T_next.T
            # thr < 0.5: a point can only be accepted for the key it rounds to (np.rint), so keys never
            # compete and per-key search over the rounding bucket equals the global argmin over unused points
            ku_all = np.rint(Pn[:, 0])
            kv_all = np.rint(Pn[:, 1])
            grew = False
            for key in cand:
                idx = np.flatnonzero((ku_all == key[0]) & (kv_all == key[1]) & ~used_idx)
                if len(idx) == 0:
                    continue
                d = np.linalg.norm(Pn[idx] - np.array(key, np.float32), axis=1)
                i = int(np.argmin(d))
                if float(d[i]) <= thr:
                    j = int(idx[i])
                    ins[key[0] + M, key[1] + M] = n_assigned
                    keys[n_assigned] = key
                    kidx[n_assigned] = j
                    n_assigned += 1
                    used_idx[j] = True
                    grew = True
            return n_assigned, grew

        grew_total = True
        n_ambiguous = 0
        # anchors are visited in the iteration order of set(assigned.keys()) as before: squares of one pass can
        # compete for the same key with different local transforms, so the order matters. `assigned` only grows,
        # and adding its new keys in insertion order leaves the set's table exactly as rebuilding it would.
        snap = set(assigned.keys())
        while grew_total:
            grew_total = False
            n_snap = n_assigned
            order = np.fromiter(chain.from_iterable(snap), np.int64, 2 * len(snap)).reshape(-1, 2)
            p = 0
            while p < len(order):
                if use_kernel:
                    p, n_assigned, grew = grid_numba.dilate_pass(
                        pts32, order, p, n_snap, n_assigned, ins, keys, kidx, used_idx, explored,
                        float(max_grid_size), float(thr))
                    grew_total |= grew
                    if p == len(order):
                        break
                    n_ambiguous += 1
                n_assigned, grew = refine_square_opencv(int(order[p, 0]), int(order[p, 1]), n_snap, n_assigned)
                grew_total |= grew
                p += 1
            new_keys = list(map(tuple, keys[n_snap:n_assigned].tolist()))
            assigned.update(zip(new_keys, kidx[n_snap:n_assigned].tolist()))
            snap.update(new_keys)
        if n_ambiguous:
            get_logger().debug('[DBG_DILATE] %d squares near a decision boundary refined with OpenCV', n_ambiguous)

        # periodic refit and 3σ pruning
        # keys/kidx hold exactly the entries of `assigned`, in its order
        uv = keys[:n_assigned].astype(np.float32)
        idx = kidx[:n_assigned].astype(np.int32)
        if len(uv) >= min_seed_pairs:
            src = pts[idx]
            dst = uv
            T_refit, _ = cv2.estimateAffine2D(src, dst, method=cv2.LMEDS)
            if T_refit is not None:
                Pn = np.hstack([pts, np.ones((len(pts), 1), np.float32)]) @ T_refit.T
                resid = np.linalg.norm(Pn[idx] - dst, axis=1)
                mu, sig = float(np.mean(resid)), float(np.std(resid))
                keep = resid <= (mu + sigma_prune * sig)
                assigned = dict(zip(map(tuple, keys[:n_assigned][keep].tolist()), idx[keep].tolist()))
        return assigned


    # ---------- Steps 1–3 (run_on_image / run_on_image_multi 공통) ----------
    def _blobs_and_central_candidates(self, gray: np.ndarray) -> Tuple[
            np.ndarray, np.ndarray, List[cv2.KeyPoint], Optional[np.ndarray], List[CentralCandidate], Tuple[float, float, float]]:
        """blob 검출 → ratio sort → central candidates. 각 step 종료 시각(perf_counter)을 함께 반환."""
        import time as _time

        # step 1: blob detection
        pts, diam, kps = self.detect_blobs(gray)
        _t1 = _time.perf_counter()

        # binarized image는 return으로 전달 (외부에서 저장)
        binarized_image = self._last_binarized_image

        # step 2: ratio sort
        order, ratio = self.ratio_sort(pts, diam)
        _t2 = _time.perf_counter()

        # step 3: central candidates
        cands = self.find_central_candidates(pts, order, ratio, diam)
        _t3 = _time.perf_counter()
        return pts, diam, kps, binarized_image, cands, (_t1, _t2, _t3)

    def _is_valid_Tc(self, score_tuple: Optional[Tuple[float, int]]) -> bool:
        """choose_Tc 결과 검증: score 존재, 유한, mean_error ≤ max_affine_mean_error."""
        return not (score_tuple is None or not np.isfinite(score_tuple[0]) or float(score_tuple[0]) > float(self.score_config.max_affine_mean_error))

    # ---------- Steps 5–6 (run_on_image / run_on_image_multi 공통) ----------
    def _grow_grid(self, pts: np.ndarray, Tc: np.ndarray, triplet: Optional[Tuple[int, int, int]], best_P: Optional[np.ndarray]) -> Tuple[Dict[Tuple[int, int], int], float]:
        """선택된 Tc로 grid_assign(step 5) 후 dilate_with_local_refine(step 6). (grid, step 5 종료 시각) 반환."""
        import time as _time

        # step 5: grid assign
        grid = self.grid_assign(best_P, thr=self.score_config.grid_assign_thr, fnn_grid_explore_size=self.blob_config.fnn_grid_explore_size) if best_P is not None else {}
        _t5 = _time.perf_counter()

        # DEBUG: triplet (i) 점의 할당 결과 출력
        if triplet is not None and grid:
            c, p, m = triplet  # c = (i) 점
            # triplet (i) 점의 실제 좌표 확인
            if best_P is not None and c < len(best_P):
                triplet_i_coord = best_P[c]
                get_logger().debug('\t\t[DBG_CHOOSE_TC] Triplet (i) point %d coordinate: (%.3f, %.3f)', c, triplet_i_coord[0], triplet_i_coord[1])


            # Tc와 pts를 사용하여 (i) 점이 어디에 할당되었는지 확인
            P_test = np.hstack([pts, np.ones((len(pts), 1), np.float32)]) @ Tc.T

            # center_offset 검사로 이미 (0,0)에 가까운 Tc를 선택했으므로 추가 보정 불필요
            d0_test = np.linalg.norm(P_test - np.array([0.0, 0.0], dtype=np.float32), axis=1)
            cidx_test = int(np.argmin(d0_test))
            center_key_test = tuple(np.round(P_test[cidx_test]).astype(np.int32))
            center_dist_test = float(np.linalg.norm(P_test[cidx_test] - np.array(center_key_test, np.float32)))

            get_logger().debug('\t\t[DBG_GRID_ASSIGN] Tc+pts: center_idx=%d, center_key=%s, center_dist=%.3f', cidx_test, str(center_key_test), center_dist_test)

            # triplet (i) 점의 실제 할당 확인
            for (u, v), idx in grid.items():
                if idx == c:  # triplet의 (i) 점
                    get_logger().debug('\t\t[DBG_GRID_ASSIGN] Tc+pts: Triplet (i) point %d assigned to grid (%d,%d)', c, u, v)
                    break
            else:
                get_logger().debug('\t\t[DBG_GRID_ASSIGN] Tc+pts: Triplet (i) point %d NOT assigned to any grid!', c)

        # step 6: dilate with local refine
        grid = self.dilate_with_local_refine(
            pts,
            Tc,
            initial_grid=grid,
            thr=self.score_config.dilation_thr,
            max_grid_size=self.grid_config.max_grid_size,
            min_seed_pairs=self.score_config.min_seed_pairs,
            sigma_prune=self.score_config.sigma_prune,
            estimatation_affine_method_opencv=self.grid_config.estimatation_affine_method_opencv,
        ) if grid is not None and Tc is not None else {}
        return grid, _t5

    def run_on_image(self, image_path: Path, gray: np.ndarray) -> DetectionResult:
        """단일 이미지에 대해 전체 파이프라인 실행 후 DetectionResult 반환."""
        import time as _time
        _t0 = _time.perf_counter()

        # Debug 정보 추출
        sub = image_path.parent.name
        stem = image_path.stem

        # step 1-3: blob detection, ratio sort, central candidates
        pts, diam, kps, binarized_image, cands, (_t1, _t2, _t3) = self._blobs_and_central_candidates(gray)
        # central candidates 검출 실패 시 return 수행
        if not cands:
            # 시각화는 main에서 처리 
            # if should_save: # debug for step 3: blobs only
            #     # save blobs only
            #     out_vis_dir = self.debug_dir / 'Blob_Fails'
            #     out_vis_dir.mkdir(parents=True, exist_ok=True)
            #     out_png = out_vis_dir / f"{sub}_{stem}_blobs.png"
            #     save_detection_overlay(gray, pts, None, out_png, None, None)

            get_logger().error('[WARN] Central element search failed: %s', str(image_path))
            get_logger().info('[PERF] %s | blob=%.3fs ratio=%.3fs cands=%.3fs (EARLY EXIT: no cands) TOTAL=%.3fs',
                image_path.name, _t1-_t0, _t2-_t1, _t3-_t2, _t3-_t0)
            return DetectionResult(
                Tc=None,
                center_index=None,
                grid_assign={},
                points_xy=pts,
                diameters=diam,
                chosen_triplet=None,
                all_keypoints=kps,
                nn24_indices=None,
                binarized_image=binarized_image
            )

        
        # step 4: choose Tc
        Tc, cidx, triplet, best_P, nn24, score_tuple, examined = self.choose_Tc(pts, cands)
        _t4 = _time.perf_counter()
        
        # DEBUG: 선택된 아핀 변환의 평균 격자거리(mean_error) 검증.        
        if not self._is_valid_Tc(score_tuple):
            get_logger().warning('[WARN] mean_error of Tc is too large: %.3f > %.3f', (np.nan if score_tuple is None else float(score_tuple[0])), float(self.score_config.max_affine_mean_error))
            get_logger().info('[PERF] %s | blob=%.3fs ratio=%.3fs cands=%.3fs Tc=%.3fs (EARLY EXIT: bad Tc) TOTAL=%.3fs',
                image_path.name, _t1-_t0, _t2-_t1, _t3-_t2, _t4-_t3, _t4-_t0)
            return DetectionResult(
                Tc=None,
                center_index=None,
                grid_assign={},
                points_xy=pts,
                diameters=diam,
                chosen_triplet=None,
                all_keypoints=kps,
                nn24_indices=None,
                binarized_image=binarized_image
            )
        else:

            get_logger().debug('\t\t[DBG_CHOOSE_TC] triplet=%s (len=%d)', str(triplet), (0 if triplet is None else len(triplet)))
            get_logger().debug('\t\t[DBG_CHOOSE_TC] Tc=%s (len=%d)', str(Tc), (0 if Tc is None else len(Tc)))


        # step 5-6: grid assign, dilate with local refine
        grid, _t5 = self._grow_grid(pts, Tc, triplet, best_P)
        _t6 = _time.perf_counter()

        # [PERF] step별 소요시간 로그
        get_logger().info('[PERF] %s | blob=%.3fs ratio=%.3fs cands=%.3fs Tc=%.3fs grid=%.3fs dilate=%.3fs TOTAL=%.3fs',
            image_path.name,
            _t1-_t0, _t2-_t1, _t3-_t2, _t4-_t3, _t5-_t4, _t6-_t5, _t6-_t0)

        # 시각화는 main에서 처리
        # if should_save:            
        #     out_vis_dir = self.debug_dir / 'Blob_Success' if not flag_TC_FAILED else self.debug_dir / 'Blob_Fails'
        #     out_vis_dir.mkdir(parents=True, exist_ok=True)
        #     out_png = out_vis_dir / f"{sub}_{stem}_grid.png"
        #     save_detection_overlay(gray, pts, triplet, out_png, best_P, nn24)
        #     save_grid_report(image_path, gray, pts, grid, Tc, out_vis_dir, image_path.stem)
            

        get_logger().debug('[SUCCESS] Central element search succeeded: %s, num grid=%d, score_hit=%s', str(image_path), len(grid), (None if score_tuple is None else str(score_tuple[1])))

        return DetectionResult(Tc=Tc, center_index=cidx,
                                grid_assign=grid, points_xy=pts,
                                diameters=diam, chosen_triplet=triplet,
                                all_keypoints=kps, nn24_indices=nn24,
                                binarized_image=binarized_image
                                )

    @staticmethod
    def target_id_from_Tc(Tc: np.ndarray) -> Tuple[str, float]:
        """격자 +u 축의 이미지 상 방향(deg, 이미지 좌표계 x 오른쪽 / y 아래, 0~360)과 이를 45° 단위로 반올림한 타겟 ID("T000".."T315")."""
        # Tc는 이미지 → 격자 아핀이므로, 이미지에서 격자 +u 한 칸 방향 = inv(Tc[:, :2]) @ (1, 0)
        u_img = np.linalg.solve(np.asarray(Tc, np.float64)[:, :2], np.array([1.0, 0.0]))
        ang = float(np.degrees(np.arctan2(u_img[1], u_img[0]))) % 360.0
        return 'T%03d' % (45 * (int(round(ang / 45.0)) % 8)), ang

    def run_on_image_multi(self, image_path: Path, gray: np.ndarray) -> List[DetectionResult]:
        """한 이미지에 3-dot fiducial을 가진 타겟이 여러 개 있을 때 fiducial마다 격자를 성장시켜 타겟별 DetectionResult 리스트 반환.

        - step 1-3: run_on_image와 동일 (_blobs_and_central_candidates).
        - central candidates를 중앙 dot 사이 거리로 클러스터링 (single linkage, 연결 임계 = 4 × blob 최근접 이웃 거리의 중앙값).
          blob 최근접 이웃 거리의 중앙값 = 이미지 상 dot pitch(px). 한 fiducial의 세 큰 dot은 격자 (0,0),(0,2),(2,-1)에 있어
          서로 2, √5≈2.24, √13≈3.61 pitch 떨어져 있고, single linkage에서는 2.24 pitch 이하의 연결만으로 세 후보가 한 클러스터가 된다.
          4 pitch는 기울기/배율에 의한 국부 pitch 변화에 ~1.8배 여유가 있고, 다른 타겟의 fiducial은 타겟 크기(수십 pitch 이상)만큼 떨어져 있어 섞이지 않는다.
        - 클러스터마다 choose_Tc → run_on_image와 같은 Tc 검증(_is_valid_Tc) → grid_assign + dilate_with_local_refine (같은 파라미터, _grow_grid).
        - 배타성: 두 개 이상의 타겟에 배정된 blob index는 그 blob을 배정한 모든 타겟에서 제거.
        - target_id: 격자 +u 축의 이미지 방향을 45° 단위로 반올림 (target_id_from_Tc). 한 이미지에서 같은 ID가 나오면 "_2", "_3"을 붙여 구분하고 경고.
        - 결과는 fiducial 중앙 dot의 x 좌표 순서. 검증을 통과한 타겟이 없으면 run_on_image 실패 시와 같은 결과 1개(target_id=None)를 반환.
        """
        import time as _time
        _t0 = _time.perf_counter()

        # step 1-3: blob detection, ratio sort, central candidates
        pts, diam, kps, binarized_image, cands, (_t1, _t2, _t3) = self._blobs_and_central_candidates(gray)

        def failed() -> List[DetectionResult]:
            return [DetectionResult(Tc=None, center_index=None, grid_assign={}, points_xy=pts, diameters=diam,
                                    chosen_triplet=None, all_keypoints=kps, nn24_indices=None,
                                    binarized_image=binarized_image)]

        if not cands:
            get_logger().error('[WARN] Central element search failed: %s', str(image_path))
            get_logger().info('[PERF] %s | blob=%.3fs ratio=%.3fs cands=%.3fs (EARLY EXIT: no cands) TOTAL=%.3fs',
                image_path.name, _t1-_t0, _t2-_t1, _t3-_t2, _t3-_t0)
            return failed()

        # central candidates 클러스터링 (fiducial 단위, single linkage)
        d_nn, _ = KDTree(pts).query(pts, k=2)
        link_px = 4.0 * float(np.median(d_nn[:, 1]))
        centers = pts[[c.center_idx for c in cands]].astype(np.float64)
        D = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)
        labels = np.full(len(cands), -1, np.int32)
        n_clusters = 0
        for s in range(len(cands)):
            if labels[s] >= 0:
                continue
            labels[s] = n_clusters
            stack = [s]
            while stack:
                i = stack.pop()
                for j in np.flatnonzero((D[i] <= link_px) & (labels < 0)):
                    labels[j] = n_clusters
                    stack.append(int(j))
            n_clusters += 1

        # step 4-6: 클러스터별 Tc 선택 → 검증 → grid 성장
        fits = []  # [Tc, cidx, triplet, nn24, grid, score_tuple]
        for k in range(n_clusters):
            cl = [c for c, lab in zip(cands, labels) if lab == k]  # 후보 순서(ratio 내림차순) 유지
            Tc, cidx, triplet, best_P, nn24, score_tuple, examined = self.choose_Tc(pts, cl)
            if not self._is_valid_Tc(score_tuple):
                cx, cy = centers[int(np.flatnonzero(labels == k)[0])]
                get_logger().warning('[WARN] cluster %d/%d (%d cands near (%.0f, %.0f)): mean_error of Tc is too large: %.3f > %.3f',
                    k + 1, n_clusters, len(cl), cx, cy, (np.nan if score_tuple is None else float(score_tuple[0])), float(self.score_config.max_affine_mean_error))
                continue
            grid, _ = self._grow_grid(pts, Tc, triplet, best_P)
            fits.append([Tc, cidx, triplet, nn24, grid, score_tuple])
        _t6 = _time.perf_counter()

        if not fits:
            get_logger().info('[PERF] %s | blob=%.3fs ratio=%.3fs cands=%.3fs targets=%.3fs (EARLY EXIT: bad Tc in all %d clusters) TOTAL=%.3fs',
                image_path.name, _t1-_t0, _t2-_t1, _t3-_t2, _t6-_t3, n_clusters, _t6-_t0)
            return failed()

        # 배타성: 여러 타겟에 배정된 blob은 모든 타겟에서 제거 (타겟 경계에서 ID가 섞이는 것 방지)
        claims = np.zeros(len(pts), np.int32)
        for f in fits:
            np.add.at(claims, np.fromiter(f[4].values(), np.int64, len(f[4])), 1)
        shared = claims > 1
        n_shared = int(shared.sum())
        if n_shared:
            for f in fits:
                f[4] = {key: i for key, i in f[4].items() if not shared[i]}
            get_logger().warning('[WARN] %s: %d blobs assigned to more than one target, removed from all of them', image_path.name, n_shared)

        # target id 부여 (fiducial x 좌표 순)
        fits.sort(key=lambda f: (float(pts[f[1]][0]), float(pts[f[1]][1])))
        results: List[DetectionResult] = []
        seen: Dict[str, int] = {}
        for Tc, cidx, triplet, nn24, grid, score_tuple in fits:
            base_id, u_deg = self.target_id_from_Tc(Tc)
            seen[base_id] = seen.get(base_id, 0) + 1
            target_id = base_id if seen[base_id] == 1 else f"{base_id}_{seen[base_id]}"
            if target_id != base_id:
                get_logger().warning('[WARN] %s: target id %s appears %d times in one image, renamed to %s', image_path.name, base_id, seen[base_id], target_id)
            get_logger().info('[MULTI] %s: target=%s u_deg=%.1f fiducial=(%.1f, %.1f) num grid=%d mean_error=%.3f',
                image_path.name, target_id, u_deg, float(pts[cidx][0]), float(pts[cidx][1]), len(grid), float(score_tuple[0]))
            results.append(DetectionResult(Tc=Tc, center_index=cidx,
                                           grid_assign=grid, points_xy=pts,
                                           diameters=diam, chosen_triplet=triplet,
                                           all_keypoints=kps, nn24_indices=nn24,
                                           binarized_image=binarized_image,
                                           target_id=target_id))
        get_logger().info('[MULTI] %s: cands=%d clusters=%d (link=%.1fpx) targets=%d shared blobs removed=%d',
            image_path.name, len(cands), n_clusters, link_px, len(results), n_shared)
        get_logger().info('[PERF] %s | blob=%.3fs ratio=%.3fs cands=%.3fs targets=%.3fs TOTAL=%.3fs',
            image_path.name, _t1-_t0, _t2-_t1, _t3-_t2, _t6-_t3, _t6-_t0)
        return results



def example(debug_dir, image_path):
    """단일 이미지 디버그 실행 예제."""
    from ..utils.config import AffineCandidateConfig, ScoringConfig, BlobDetectorConfig, GridConfig
    BLOB_CONFIG = BlobDetectorConfig() # 시편 의존성 큼, 파라미터 설정 필요
    GRID_CONFIG = GridConfig() # 시편 의존성 큼, 파라미터 설정 필요
    AFFINE_CANDIDATE_CONFIG = AffineCandidateConfig() # 시편 의존성 거의 없음
    SCORE_CONFIG = ScoringConfig() # 시편 의존성 거의 없음

    det = ThreeDotDetector(BLOB_CONFIG, GRID_CONFIG, AFFINE_CANDIDATE_CONFIG, SCORE_CONFIG, Path(debug_dir))
    
    # load image
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    res = det.run_on_image(Path(image_path), gray)
    get_logger().info('%s', str(res))

if __name__ == "__main__":
    example(debug_dir='./debug_test', image_path='./debug_test/image.bmp')