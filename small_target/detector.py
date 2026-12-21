"""calib_v3 ThreeDotDetector + 여러 타겟 / 바탕 평탄화 (small_target 전용, calib_v3 는 수정하지 않음).

- MultiTargetDetector.run_on_image_multi: 한 이미지에 3-dot fiducial 을 가진 타겟이 여러 개일 때 fiducial 마다 격자를 성장시켜
  타겟별 결과를 반환 (FoV 보다 작은 타겟을 여러 개 놓고 찍은 영상).
- flatfield (SmallTargetBlobConfig.flatfield): 이진화 전 바탕 평탄화.
blob 검출 / ratio sort / central candidates / choose_Tc / grid_assign / dilate_with_local_refine 는 calib_v3 의 것을 그대로 씀.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.spatial import cKDTree as KDTree

from calib_v3.get_points.three_dots import DetectionResult, ThreeDotDetector
from calib_v3.utils.config import BlobDetectorConfig
from calib_v3.utils.logger import get_logger


def flatfield_normalize(gray: np.ndarray, kernel_px: int) -> np.ndarray:
    """바탕 평탄화 (--flatfield): 비네팅으로 가장자리 바탕이 어두우면 전역 Otsu 임계가 바탕에 가까워져
    점이 커지거나 이웃/어두운 영역과 붙어 검출에서 빠지고, 남은 점의 중심도 치우침.
    바탕 = closing(타원 kernel_px: 어두운 점 제거) + Gaussian(σ = kernel_px / 3), 출력 = gray / 바탕 × 200 (uint8).
    kernel_px 는 가장 큰 어두운 점(fiducial)보다 커야 함."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_px, kernel_px))
    bg = cv2.GaussianBlur(cv2.morphologyEx(gray, cv2.MORPH_CLOSE, k).astype(np.float32), (0, 0), kernel_px / 3.0)
    return np.clip(gray.astype(np.float32) / np.maximum(bg, 1) * 200.0, 0, 255).astype(np.uint8)


@dataclass(frozen=True)
class SmallTargetBlobConfig(BlobDetectorConfig):
    """BlobDetectorConfig + 바탕 평탄화 옵션."""
    flatfield: bool = False # 이진화 전 바탕 평탄화 (비네팅으로 어두운 가장자리에서 점이 빠지거나 중심이 치우치는 것 방지)
    flatfield_kernel_px: Optional[int] = None # 바탕 추정 closing 크기(px). None = 2 × blob_dia_in_px (홀수), 가장 큰 점(fiducial)보다 커야 함


@dataclass
class TargetDetectionResult(DetectionResult):
    """DetectionResult + 타겟 ID."""
    target_id: Optional[str] = None  # 격자 +u 축의 이미지 방향(45° 단위) 기반 타겟 ID, 예) "T045". 검출 실패 시 None


class MultiTargetDetector(ThreeDotDetector):

    # ---------- Step 1: Blob detection (+ 바탕 평탄화) ----------
    def detect_blobs(self, gray: np.ndarray):
        # (옵션) 이진화 전 바탕 평탄화. kernel 기본값 = 2 × blob 지름 (홀수): fiducial 점(약 1.5배)보다 큼
        if getattr(self.blob_config, 'flatfield', False):
            kernel_px = self.blob_config.flatfield_kernel_px or (int(2 * float(self.blob_config.blob_dia_in_px)) | 1)
            gray = flatfield_normalize(gray, int(kernel_px))
        return super().detect_blobs(gray)

    # ---------- Steps 5–6 (ThreeDotDetector.run_on_image 와 같은 파라미터) ----------
    def _grow_grid(self, pts: np.ndarray, Tc: np.ndarray, best_P: Optional[np.ndarray]) -> Dict[Tuple[int, int], int]:
        """선택된 Tc로 grid_assign(step 5) 후 dilate_with_local_refine(step 6)."""
        grid = self.grid_assign(best_P, thr=self.score_config.grid_assign_thr, fnn_grid_explore_size=self.blob_config.fnn_grid_explore_size) if best_P is not None else {}
        return self.dilate_with_local_refine(
            pts,
            Tc,
            initial_grid=grid,
            thr=self.score_config.dilation_thr,
            max_grid_size=self.grid_config.max_grid_size,
            min_seed_pairs=self.score_config.min_seed_pairs,
            sigma_prune=self.score_config.sigma_prune,
            estimatation_affine_method_opencv=self.grid_config.estimatation_affine_method_opencv,
        ) if grid is not None and Tc is not None else {}

    @staticmethod
    def target_id_from_Tc(Tc: np.ndarray) -> Tuple[str, float]:
        """격자 +u 축의 이미지 상 방향(deg, 이미지 좌표계 x 오른쪽 / y 아래, 0~360)과 이를 45° 단위로 반올림한 타겟 ID("T000".."T315")."""
        # Tc는 이미지 → 격자 아핀이므로, 이미지에서 격자 +u 한 칸 방향 = inv(Tc[:, :2]) @ (1, 0)
        u_img = np.linalg.solve(np.asarray(Tc, np.float64)[:, :2], np.array([1.0, 0.0]))
        ang = float(np.degrees(np.arctan2(u_img[1], u_img[0]))) % 360.0
        return 'T%03d' % (45 * (int(round(ang / 45.0)) % 8)), ang

    def run_on_image_multi(self, image_path: Path, gray: np.ndarray) -> List[TargetDetectionResult]:
        """한 이미지에 3-dot fiducial을 가진 타겟이 여러 개 있을 때 fiducial마다 격자를 성장시켜 타겟별 결과 리스트 반환.

        - step 1-3: run_on_image와 동일 (detect_blobs → ratio_sort → find_central_candidates).
        - central candidates를 중앙 dot 사이 거리로 클러스터링 (single linkage, 연결 임계 = 4 × blob 최근접 이웃 거리의 중앙값).
          blob 최근접 이웃 거리의 중앙값 = 이미지 상 dot pitch(px). 한 fiducial의 세 큰 dot은 격자 (0,0),(0,2),(2,-1)에 있어
          서로 2, √5≈2.24, √13≈3.61 pitch 떨어져 있고, single linkage에서는 2.24 pitch 이하의 연결만으로 세 후보가 한 클러스터가 된다.
          4 pitch는 기울기/배율에 의한 국부 pitch 변화에 ~1.8배 여유가 있고, 다른 타겟의 fiducial은 타겟 크기(수십 pitch 이상)만큼 떨어져 있어 섞이지 않는다.
        - 클러스터마다 choose_Tc → run_on_image와 같은 Tc 검증 (mean_error ≤ max_affine_mean_error) → grid_assign + dilate_with_local_refine (같은 파라미터).
        - 배타성: 두 개 이상의 타겟에 배정된 blob index는 그 blob을 배정한 모든 타겟에서 제거.
        - target_id: 격자 +u 축의 이미지 방향을 45° 단위로 반올림 (target_id_from_Tc). 한 이미지에서 같은 ID가 나오면 "_2", "_3"을 붙여 구분하고 경고.
        - 결과는 fiducial 중앙 dot의 x 좌표 순서. 검증을 통과한 타겟이 없으면 run_on_image 실패 시와 같은 결과 1개(target_id=None)를 반환.
        """
        import time as _time
        _t0 = _time.perf_counter()

        # step 1-3: blob detection, ratio sort, central candidates
        pts, diam, kps = self.detect_blobs(gray)
        _t1 = _time.perf_counter()
        binarized_image = self._last_binarized_image
        order, ratio = self.ratio_sort(pts, diam)
        _t2 = _time.perf_counter()
        cands = self.find_central_candidates(pts, order, ratio, diam)
        _t3 = _time.perf_counter()

        def failed() -> List[TargetDetectionResult]:
            return [TargetDetectionResult(Tc=None, center_index=None, grid_assign={}, points_xy=pts, diameters=diam,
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
        max_err = float(self.score_config.max_affine_mean_error)
        fits = []  # [Tc, cidx, triplet, nn24, grid, score_tuple]
        for k in range(n_clusters):
            cl = [c for c, lab in zip(cands, labels) if lab == k]  # 후보 순서(ratio 내림차순) 유지
            Tc, cidx, triplet, best_P, nn24, score_tuple, examined = self.choose_Tc(pts, cl)
            if score_tuple is None or not np.isfinite(score_tuple[0]) or float(score_tuple[0]) > max_err:
                cx, cy = centers[int(np.flatnonzero(labels == k)[0])]
                get_logger().warning('[WARN] cluster %d/%d (%d cands near (%.0f, %.0f)): mean_error of Tc is too large: %.3f > %.3f',
                    k + 1, n_clusters, len(cl), cx, cy, (np.nan if score_tuple is None else float(score_tuple[0])), max_err)
                continue
            fits.append([Tc, cidx, triplet, nn24, self._grow_grid(pts, Tc, best_P), score_tuple])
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
        results: List[TargetDetectionResult] = []
        seen: Dict[str, int] = {}
        for Tc, cidx, triplet, nn24, grid, score_tuple in fits:
            base_id, u_deg = self.target_id_from_Tc(Tc)
            seen[base_id] = seen.get(base_id, 0) + 1
            target_id = base_id if seen[base_id] == 1 else f"{base_id}_{seen[base_id]}"
            if target_id != base_id:
                get_logger().warning('[WARN] %s: target id %s appears %d times in one image, renamed to %s', image_path.name, base_id, seen[base_id], target_id)
            get_logger().info('[MULTI] %s: target=%s u_deg=%.1f fiducial=(%.1f, %.1f) num grid=%d mean_error=%.3f',
                image_path.name, target_id, u_deg, float(pts[cidx][0]), float(pts[cidx][1]), len(grid), float(score_tuple[0]))
            results.append(TargetDetectionResult(Tc=Tc, center_index=cidx,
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
