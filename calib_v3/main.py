from __future__ import annotations

import atexit
import os
import traceback
from dataclasses import asdict, replace
from pathlib import Path
from pprint import pprint
import numpy as np
import cv2
from typing import List, Optional

from .cli import build_argparser, update_dataclass_from_namespace
from .get_points.three_dots import ThreeDotDetector
from .utils.logger import init_logger, get_logger
from .calibrate_points.calibrator import calibrate_shared
from .utils.reporting import convert_and_update_runtime_state, save_calibration_results_from_runtime_state
from .utils.types import FrameData, AppConfig, RuntimeState, CalibResult, update_runtime_state_by_kept_indices
from .debug.visuals import save_detection_overlay, save_reprojection_report, save_grid_path_report, save_remap_report
from .utils.analysis import compute_grid_orientation
from .utils.config import BlobDetectorConfig, GridConfig, TransportConfig, AffineCandidateConfig, ScoringConfig



def _prompt_non_empty(prompt: str) -> str:
    """Prompt for a non-empty string (e.g. path); retry until valid."""
    while True:
        raw = input(prompt).strip()
        if raw:
            return raw
        print("Value is required.")


def _prompt_yes_no(prompt: str, default: bool = False) -> bool:
    """Prompt for yes/no; return bool. Enter defaults to *default*."""
    suffix = " [Y/n]: " if default else " [y/N]: "
    raw = input(prompt + suffix).strip().lower()
    if raw == "":
        return default
    return raw in ("y", "yes")


def _detect_file(det: ThreeDotDetector, img_path: Path, keep_debug_image: bool = False, multi_target: bool = False):
    """Load + detect one frame. Returns (image shape or None, DetectionResult or None).
    With multi_target the second item is the list of DetectionResult of the image, one per target."""
    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None, None
    if multi_target:
        # the results of one image share points/diameters/binarized image; pickle sends shared arrays once
        return gray.shape, [replace(r, all_keypoints=[], binarized_image=r.binarized_image if keep_debug_image else None)
                            for r in det.run_on_image_multi(img_path, gray)]
    res = det.run_on_image(img_path, gray)
    # cv2.KeyPoint does not pickle and main never reads it; the 16 MB binarized image is only needed for
    # --save_debug and otherwise dominated the result transfer from the workers (~3.4 GB per run)
    return gray.shape, replace(res, all_keypoints=[],
                               binarized_image=res.binarized_image if keep_debug_image else None)


_POOL = None
_POOL_WORKERS = 0


def _init_pool_worker() -> None:
    # each worker handles whole frames; OpenCV's own thread pool in 16 processes oversubscribes the cores
    # (measured: 16 workers 5.7 s -> 4.8 s for 200 frames)
    cv2.setNumThreads(1)


def warmup(workers: int = 0) -> int:
    """Start the detection process pool ahead of run() and keep it for later runs.

    Spawning Windows worker processes and importing cv2/numpy/scipy in each takes ~1.3 s, more than the
    whole detection work, so a long-lived caller (GUI, service, batch of calibrations) pays it once.
    Returns the worker count."""
    global _POOL, _POOL_WORKERS
    workers = workers if workers > 0 else min(os.cpu_count() or 1, 16)
    if workers <= 1:
        return 1
    if _POOL is None or _POOL_WORKERS != workers:
        from concurrent.futures import ProcessPoolExecutor, wait
        if _POOL is not None:
            _POOL.shutdown()
        _POOL = ProcessPoolExecutor(max_workers=workers, initializer=_init_pool_worker)
        _POOL_WORKERS = workers
        # force every worker to spawn and finish its imports now
        wait([_POOL.submit(os.getpid) for _ in range(workers * 2)])
        atexit.register(_POOL.shutdown)
    return workers


def iter_detections(det: ThreeDotDetector, images: List[Path], workers: int, keep_debug_image: bool = False,
                    multi_target: bool = False):
    """Yield (img_path, shape, result) in input order. Frames are independent, so a process pool
    gives the same results as the serial loop (the per-frame cost is Python, not pixels).
    With multi_target, result is the list of per-target results of the image (see _detect_file)."""
    workers = warmup(workers)
    if workers <= 1:
        for p in images:
            yield (p, *_detect_file(det, p, keep_debug_image, multi_target))
        return
    n = len(images)
    for p, out in zip(images, _POOL.map(_detect_file, [det] * n, images, [keep_debug_image] * n, [multi_target] * n,
                                        chunksize=2)):
        yield (p, *out)


def run(argv=None) -> RuntimeState:
    ap = build_argparser()
    args = ap.parse_args(argv)

    # Interactive prompt for required args when omitted (English)
    if args.src is None:
        args.src = _prompt_non_empty("Enter source directory: ")
    if args.dst is None:
        args.dst = _prompt_non_empty("Enter destination directory: ")
    if args.blob_dia_in_px is None:
        args.blob_dia_in_px = _prompt_non_empty("Enter blob diameter in pixels: ")
    if args.dot_pitch_um is None:
        args.dot_pitch_um = _prompt_non_empty("Enter dot pitch in um: ")

    # Interactive prompt for initial focal length guess
    if args.initial_focal_length is None:
        if _prompt_yes_no("Use initial focal length guess?", default=False):
            fl_str = _prompt_non_empty("Enter focal length in pixels: ")
            args.initial_focal_length = float(fl_str)

    # Interactive prompt for debug image saving (skip if --save_debug already on CLI)
    if args.save_debug is None:
        args.save_debug = _prompt_yes_no("Save debug images?", default=True)

    # Interactive prompt returns str; convert to float for arithmetic
    if isinstance(args.blob_dia_in_px, str):
        args.blob_dia_in_px = float(args.blob_dia_in_px)
    if isinstance(args.dot_pitch_um, str):
        args.dot_pitch_um = float(args.dot_pitch_um)

    # AppConfig 생성 및 CLI 인자로 업데이트
    config = AppConfig(
        src=Path(args.src),
        dst=Path(args.dst),
        debug_dir=Path(args.dst) / 'report'
    )
    if args.blob_dia_in_px is not None and args.min_area is None and args.max_area is None:
        config.max_area = 4.00 * 3.14* (args.blob_dia_in_px/2)**2
        config.min_area = 0.60 * 3.14* (args.blob_dia_in_px/2)**2
    
    # CLI 인자로 AppConfig 업데이트
    update_dataclass_from_namespace(config, args)

    print(f"config.blob_dia_in_px: {config.blob_dia_in_px}")
    print(f"config.dot_pitch_um: {config.dot_pitch_um}")
    
    
    # 로거 초기화 (파일: dst/calibration.log, 콘솔: INFO 이상)
    log_path = Path(config.debug_dir) / 'calibration.log'
    init_logger(log_path)
    logger = get_logger()
    logger.info('[ENTER] main.run')

    # 디렉터리 생성
    config.debug_dir.mkdir(parents=True, exist_ok=True)


    # 검출 파라미터 병합 생성 (AppConfig에서 덮어씌우기)
    from .utils.types import merge_config_from_app
    BLOB_CONFIG: BlobDetectorConfig = merge_config_from_app(config, BlobDetectorConfig())
    GRID_CONFIG: GridConfig = merge_config_from_app(config, GridConfig())
    AFFINE_CANDIDATE_CONFIG: AffineCandidateConfig = merge_config_from_app(config, AffineCandidateConfig())
    SCORE_CONFIG: ScoringConfig = merge_config_from_app(config, ScoringConfig())
    TRANSPORT_CONFIG: TransportConfig = merge_config_from_app(config, TransportConfig())

    # 이미지 재귀 수집, 모든 이미지 처리를 하지 않고 일부 이미지만 처리하여 속도를 빠르게 할 수도 있음.
    # 예) 매 100번째 이미지만 처리하려면 step=100:
    def iter_images_recursive(root, step=1):
        root_path = Path(root)
        # 이미지 파일만 먼저 필터링
        image_files = [p for p in sorted(root_path.rglob('*')) 
                    if p.is_file() and (p.suffix.lower() in ('.bmp', '.png'))]
        # 이미지 파일만 enumerate
        for i, p in enumerate(image_files):
            if i % step == 0:
                yield p

    if config.verbose:
        logger.info('[CONFIG] %s', {'src': str(config.src),
         'dst': str(config.dst),
         'blob_detector': {
            'dot_pitch_um': float(GRID_CONFIG.dot_pitch_um),   
            'max_grid_size': int(GRID_CONFIG.max_grid_size),
            'blob_dia_in_px': float(BLOB_CONFIG.blob_dia_in_px),            
            'retrieval': str(BLOB_CONFIG.retrieval),
            'bin_threshold': BLOB_CONFIG.bin_threshold, # None or float
            'min_area': float(BLOB_CONFIG.min_area),
            'max_area': float(BLOB_CONFIG.max_area),
            'min_fill': float(BLOB_CONFIG.min_fill),
            'max_eccentricity': float(BLOB_CONFIG.max_eccentricity)}})

    det = ThreeDotDetector(BLOB_CONFIG, GRID_CONFIG, AFFINE_CANDIDATE_CONFIG, SCORE_CONFIG, config.debug_dir)

    # 디버그 관련 디렉터리들 (save_debug 활성화 시에만 생성)
    out_bin = config.debug_dir / 'bin'               # Binarized 이미지용
    out_success = config.debug_dir / 'Blob_Success'  # 성공한 blob 검출 결과
    out_fails = config.debug_dir / 'Blob_Fails'      # 실패한 blob 검출 결과
    out_reproj = config.debug_dir / 'reprojection_reports'  # 재투영 리포트
    
    # 디버그 디렉터리 생성 (save_debug 활성화 시에만)
    if config.save_debug:
        out_bin.mkdir(parents=True, exist_ok=True)
        out_success.mkdir(parents=True, exist_ok=True)
        out_fails.mkdir(parents=True, exist_ok=True)
        out_reproj.mkdir(parents=True, exist_ok=True)

    
    processed = 0
    failed = 0
    # RuntimeState 초기화
    STATE = RuntimeState()
    frame_stats: List[dict] = []

    # 캘리브레이션용 points 수집 (types.py 구조 사용)
    STATE.FRAME_DATA_LIST: List[FrameData] = []
    # import gc  # [PERF] gc.collect() 제거로 불필요
    
    # ------------------------------------------------------------------------------------------
    # Blob scan
    # ------------------------------------------------------------------------------------------
    # [PERF] rglob 1회만 실행, 기존 코드는 iter_images_recursive를 3회 호출하여 디렉터리를 반복 스캔함
    # total_frames = len(list(iter_images_recursive(config.src)))
    # target_frames = len(list(iter_images_recursive(config.src, step = config.skip)))
    # for img_path in iter_images_recursive(config.src, step = config.skip):
    all_images = list(iter_images_recursive(config.src))
    total_frames = len(all_images)
    target_images = all_images[::config.skip]
    target_frames = len(target_images)
    logger.info('[INFO] total frames=%d (skip=%d)', total_frames, config.skip)
    logger.info('[INFO] target frames=%d', target_frames)
    workers = warmup(config.workers)
    logger.info('[INFO] detection workers=%d', workers)
    detections = iter_detections(det, target_images, workers, bool(config.save_debug), bool(config.multi_target))
    if config.multi_target:
        # --multi_target: (이미지, 타겟) 하나가 하나의 view. 이미지별 결과 리스트를 view 단위로 펼침 (읽기 실패 이미지는 res=None 그대로)
        logger.info('[INFO] multi_target: one view per (image, target)')
        detections = ((p, s, r) for p, s, rs in detections for r in (rs if rs is not None else [None]))
    for img_path, img_shape, res in detections:
        gray = None
        pts = None
        diam = None
        success_flag = 0.0
        try:
            if res is None:
                failed += 1
                continue
            # 디버그 시각화에만 원본 이미지가 필요하므로 그때만 다시 로드
            if config.save_debug:
                gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            pts = res.points_xy
            diam = res.diameters

            # 프레임 통계 누적 (dot/diameter, 인접 거리)
            dot_count = int(len(pts)) if pts is not None else 0
            if diam is not None and len(diam) > 0:
                dot_dia_mean = float(np.mean(diam))
                dot_dia_std = float(np.std(diam))
                dot_dia_max = float(np.max(diam))
                dot_dia_min = float(np.min(diam))
            else:
                dot_dia_mean = dot_dia_std = dot_dia_max = dot_dia_min = 0.0

            # grid 인접 거리/방향 통계 초기화
            dist_stats = {"mean": 0.0, "std": 0.0, "max": 0.0, "min": 0.0, "count": 0}
            orient_stats = {"u_deg": 0.0, "v_deg": 0.0}

            try:
                rel_path = img_path.relative_to(config.src)
                img_label = str(rel_path)
            except ValueError:
                img_label = str(img_path.name)

            # --multi_target: 같은 이미지의 타겟별 view가 서로 덮어쓰지 않도록 이름에 target id를 붙임 (단일 모드는 target_id=None → 변화 없음)
            tag = '' if res.target_id is None else f"_{res.target_id}"
            if res.target_id is not None:
                img_label = f"{img_label}#{res.target_id}"

            # DEBUG 시각화 처리 
            if config.save_debug:
                # 이미지의 상대 경로 구조 생성 (src 기준)
                try:
                    # src 경로를 기준으로 상대 경로 계산
                    rel_path = img_path.relative_to(config.src)
                    # parent 경로 구조 유지
                    debug_subdir = rel_path.parent
                    debug_filename = rel_path.stem
                except ValueError:
                    # src 밖에 있는 경우 절대 경로 사용
                    debug_subdir = img_path.parent.name
                    debug_filename = img_path.stem
                
                # 디버그 서브디렉터리 생성
                debug_bin_dir = out_bin / debug_subdir
                debug_success_dir = out_success / debug_subdir  
                debug_fails_dir = out_fails / debug_subdir
                
                # 디렉터리 생성
                debug_bin_dir.mkdir(parents=True, exist_ok=True)
                debug_success_dir.mkdir(parents=True, exist_ok=True)
                debug_fails_dir.mkdir(parents=True, exist_ok=True)
                
                # binarized image 저장 (contour 모드에서만 의미 있음)
                if res.binarized_image is not None:
                    cv2.imwrite(str(debug_bin_dir / f"{debug_filename}_bin.png"), res.binarized_image)
                
                if res.grid_assign and len(res.grid_assign) > 0:
                    # 성공한 경우
                    out_png = debug_success_dir / f"{debug_filename}{tag}_blobs.png"
                    save_detection_overlay(gray, pts, res.chosen_triplet, out_png, None, res.nn24_indices)
                    
                    '''
                    # Grid report 저장 (triplet 포함)                    
                    grid_report_path = debug_success_dir / f"{debug_filename}_grid.png"
                    save_grid_report(img_path, gray, pts, res.grid_assign, res.Tc, grid_report_path, res.chosen_triplet)
                    '''

                    # (2025-12-15) 추가 : Grid path 저장
                    grid_path_path = debug_success_dir / f"{debug_filename}{tag}_grid_path.png"
                    dist_stats = save_grid_path_report(img_path, gray, pts, res.grid_assign, res.Tc, grid_path_path, res.chosen_triplet)
                    orient_stats = compute_grid_orientation(res.grid_assign, pts)
                else:
                    # 실패한 경우
                    out_png = debug_fails_dir / f"{debug_filename}{tag}_blobs.png"
                    save_detection_overlay(gray, pts, None, out_png, None, None)
                    dist_stats = {"mean": 0.0, "std": 0.0, "max": 0.0, "min": 0.0, "count": 0}
                    orient_stats = {"u_deg": 0.0, "v_deg": 0.0}
            else:
                if res.grid_assign and len(res.grid_assign) > 0:
                    dist_stats = {"mean": 0.0, "std": 0.0, "max": 0.0, "min": 0.0, "count": 0}
                    orient_stats = compute_grid_orientation(res.grid_assign, pts)
                else:
                    dist_stats = {"mean": 0.0, "std": 0.0, "max": 0.0, "min": 0.0, "count": 0}
                    orient_stats = {"u_deg": 0.0, "v_deg": 0.0}
            
            # RuntimeState 업데이트, 성공한 프레임의 points 수집 (grid_assign이 비어있지 않으면 성공)
            if res.grid_assign and len(res.grid_assign) > 0:
                # object points 생성 (실제 dot_pitch_um 사용, 회전/shift 적용 없음)
                grid_keys = list(res.grid_assign.keys())
                if grid_keys:
                    uv = np.array(grid_keys, dtype=np.int32)
                    object_pts = np.zeros((len(uv), 3), dtype=np.float32)
                    object_pts[:, 0] = uv[:, 0] * float(GRID_CONFIG.dot_pitch_um)  # X: um
                    object_pts[:, 1] = uv[:, 1] * float(GRID_CONFIG.dot_pitch_um)  # Y: um
                    object_pts[:, 2] = 0.0  # Z: um (평면)

                    # FrameData 구조로 저장
                    frame_data = FrameData(
                        image_path=img_path,
                        image_points=pts[list(res.grid_assign.values())],
                        object_points=object_pts,
                        target_id=res.target_id
                    )
                    STATE.FRAME_DATA_LIST.append(frame_data) # RuntimeState 업데이트
                    
                    # RuntimeState 업데이트, 이미지 크기 저장 (첫 번째 성공 프레임에서)
                    if STATE.image_size is None:
                        STATE.image_size = (img_shape[0], img_shape[1])  # (height, width)

            
            # blob & grid 통계 누적
            # 성공 여부는 grid_assign 유무로 판단
            success_flag = 1.0 if (res.grid_assign and len(res.grid_assign) > 0) else 0.0
            frame_stats.append({
                "image": img_label,
                "success": bool(success_flag),
                "dot_count": dot_count,
                "dot_dia_mean": dot_dia_mean,
                "dot_dia_std": dot_dia_std,
                "dot_dia_max": dot_dia_max,
                "dot_dia_min": dot_dia_min,
                "grid_dist_mean": dist_stats["mean"],
                "grid_dist_std": dist_stats["std"],
                "grid_dist_max": dist_stats["max"],
                "grid_dist_min": dist_stats["min"],
                "grid_dist_count": dist_stats["count"],
                "img_u_deg": orient_stats["u_deg"],
                "img_v_deg": orient_stats["v_deg"]
            })            
            
            processed += 1

        except Exception as e:
            logger.exception('[EXCEPTION] run_on_image failed: %s', e)
            failed += 1

        finally:
            # 메모리 해제
            del gray, pts, diam
            # [PERF] gc.collect()를 매 프레임마다 호출하면 누적 오버헤드가 큼, Python 자동 GC로 충분
            # gc.collect()
            logger.info('[INFO] Blob and Grid assignment done: processed=%d/%d, exception=%d, grid_success=%s, img_path=%s', processed, target_frames, bool(failed), bool(success_flag), str(img_path))
            
    # ------------------------------------------------------------------------------------------
    # Blob & Grid Summary report (HTML) 저장
    # ------------------------------------------------------------------------------------------
    def dict_to_table(title: str, data: dict) -> str:
        rows = "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in data.items())
        return f"<h3>{title}</h3><table border='1' cellspacing='0' cellpadding='4'>{rows}</table>"

    def list_of_dicts_to_table(title: str, rows: List[dict]) -> str:
        if not rows:
            return f"<h3>{title}</h3><p>no data</p>"
        headers = list(rows[0].keys())
        header_html = "".join(f"<th>{h}</th>" for h in headers)
        body_html = ""
        for row in rows:
            cells = []
            for h in headers:
                v = row.get(h, "")
                if isinstance(v, float):
                    cells.append(f"{v:.3f}")
                else:
                    cells.append(str(v))
            body_html += "<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"
        return f"<h3>{title}</h3><table border='1' cellspacing='0' cellpadding='4'><thead><tr>{header_html}</tr></thead><tbody>{body_html}</tbody></table>"

    config_tables = [
        dict_to_table("BlobDetectorConfig", asdict(BLOB_CONFIG)),
        dict_to_table("GridConfig", asdict(GRID_CONFIG)),
        dict_to_table("AffineCandidateConfig", asdict(AFFINE_CANDIDATE_CONFIG)),
        dict_to_table("ScoringConfig", asdict(SCORE_CONFIG)),
        dict_to_table("TransportConfig", asdict(TRANSPORT_CONFIG)),
        dict_to_table("AppConfig", asdict(config))
    ]

    frame_table = list_of_dicts_to_table("Frame stats", frame_stats)

    summary_html = "<html><body>" + "".join(config_tables) + frame_table + "</body></html>"
    summary_path = config.debug_dir / "Blob_Grid_Assignment_Summary.html"
    with summary_path.open("w", encoding="utf-8") as f:
        f.write(summary_html)
    
    # ------------------------------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------------------------------
    # 캘리브레이션 수행
    STATE.num_frames = len(STATE.FRAME_DATA_LIST)
    logger.info('[ENTER] Calibration start with %d frames', STATE.num_frames)

    if STATE.FRAME_DATA_LIST and STATE.image_size:
        try:
            if args.verbose:
                logger.info('[INFO] Starting calibration with %d frames', len(STATE.FRAME_DATA_LIST))

            # K_guess 빌드: focal length는 사용자 입력, cx/cy는 이미지 중심
            K_guess = None
            use_guess = False
            if args.initial_focal_length is not None:
                h, w = STATE.image_size
                f = float(args.initial_focal_length)
                K_guess = np.array([
                    [f,   0.0, w / 2.0],
                    [0.0, f,   h / 2.0],
                    [0.0, 0.0, 1.0]
                ], dtype=np.float64)
                use_guess = True
                logger.info('[INFO] K_guess built from focal_length=%.2f, cx=%.1f, cy=%.1f', f, w / 2.0, h / 2.0)

            # CalibResult를 RuntimeState에 저장
            logger.info('[BRANCH] calibrate_shared called (remove_outliers=%s, use_guess=%s)', str(config.remove_outliers), str(use_guess))
            STATE.CALIB_RESULT = calibrate_shared(
                RuntimeState=STATE,
                K_guess=K_guess,
                use_guess=use_guess,
                remove_outliers=config.remove_outliers,
                outlier_threshold=config.outlier_threshold
            )
                                    
            # Reprojection error 체크
            calibration_success = (float(STATE.CALIB_RESULT.reprojected) <= 0.5)
            logger.info('[INFO] Reprojection error: %s', str(STATE.CALIB_RESULT.reprojected))

            # Reprojection error 체크 실패 시 remove_outliers=True 재실행, 재실행해도 큰 개선 없을 확률 높음.
            if not calibration_success and not config.remove_outliers:
                if config.save_debug:
                    logger.info('[GUIDE] Check debug results:')
                    logger.info(' 1) Blob params: min_area, min_fill, max_eccentricity, bin_threshold')
                    logger.info(' 2) Grid params: grid_assign_thr, dilation_thr, affine_score_thr, max_affine_mean_error')
                    logger.info(' 3) Use --remove_outliers with --outlier_threshold 2.0')
                else:
                    print("\n[FAIL] Calibration quality is poor. Would you like to save debug results? (y/n): ", end="")
                    response = input().strip().lower()
                    if response == 'y' or response == 'yes':
                        logger.info('[BRANCH] Re-running with debug enabled...')

                        # remove_outliers 옵션 활성화하여 재실행
                        logger.info('[BRANCH] calibrate_shared called (remove_outliers=True, use_guess=%s)', str(use_guess))
                        STATE.CALIB_RESULT = calibrate_shared(
                            RuntimeState=STATE,
                            K_guess=K_guess,
                            use_guess=use_guess,
                            remove_outliers=True,
                            outlier_threshold=config.outlier_threshold
                        )
                        
                        # kept_indices를 기반으로 FRAME_DATA_LIST를 정렬/필터링
                        # kept_indices 는 outlier 제거 후 남은 프레임 인덱스 리스트임.
                        STATE = update_runtime_state_by_kept_indices(
                            RuntimeState=STATE,
                            kept_indices=STATE.CALIB_RESULT.kept_indices
                        )
                        
                        calibration_success = (STATE.reprojected <= 0.5)
                        logger.info('[INFO] Reprojection error with outlier removal: %s', str(STATE.CALIB_RESULT.reprojected))
                        if calibration_success:
                            print("[SUCCESS] Re-calibration completed successfully with remove_outliers enabled\n")
                            
                        else:
                            print("[FAIL] Re-calibration still failed. Please check debug results and adjust parameters.")                            
                    else:
                        logger.info('[LEAVE] Exiting without re-calibration(remove_outliers=True).')
            
            # outlier 제거 후 남은 프레임 인덱스 리스트를 기반으로 FRAME_DATA_LIST를 정렬/필터링
            STATE = update_runtime_state_by_kept_indices(
                RuntimeState=STATE,
                kept_indices=STATE.CALIB_RESULT.kept_indices
            )

            # CamCalibration Result 에서 제공된 resolution 이 있으면 이를 RuntimeState 에 업데이트 함.
            if config.resolution_from_CamCalResult_um_per_px is not None:
                STATE.resolution_from_CamCalResult_um_per_px = config.resolution_from_CamCalResult_um_per_px

            # 결과 변환 
            STATE = convert_and_update_runtime_state(
                RuntimeState=STATE,
                TRANSPORT_CONFIG=TRANSPORT_CONFIG,                
                verbose=config.verbose                
            )
            # 결과 저장 (실패하더라도 저장 및 디버깅)
            save_calibration_results_from_runtime_state(
                RuntimeState=STATE,
                output_dir=config.dst,
                debug_dir=config.debug_dir,
                save_error_plots_flag=config.save_error and not config.fast,
                save_error_dots=not config.fast,
                # --fast: .tiff only (read by apply_stereo_camera_remap and smtvision iciutils); .bin has the same data
                map_formats=('tiff',) if config.fast else ('tiff', 'bin'),
                verbose=config.verbose
            )
                
            # DEBUG remap 결과 예시 생성 (save_debug 활성화 시에만)
            if config.save_debug and config.save_remap_preview:
                if config.verbose:
                    logger.info('[INFO] Generating remap reports for %d kept frames', len(STATE.CALIB_RESULT.kept_indices))
                # remap 이후 이미지가 x+ 방향으로 이동하는지 확인하기 위해 성공한 프레임 중 처음 3개만 생성
                if STATE.map_x is not None and STATE.map_y is not None:
                    for new_i, old_i in enumerate(STATE.CALIB_RESULT.kept_indices[:3]):
                        frame = STATE.FRAME_DATA_LIST[old_i]
                        # 이미지 다시 로드
                        gray = cv2.imread(str(frame.image_path), cv2.IMREAD_GRAYSCALE)
                        if gray is None:
                            if config.verbose:
                                logger.warning('[WARN] Failed to load image: %s', frame.image_path)
                            continue
                        tag = '' if frame.target_id is None else f"_{frame.target_id}"  # --multi_target
                        remap_path = config.debug_dir / f"{frame.image_path.stem}{tag}_remap_preview_{new_i}.png"
                        save_remap_report(
                            image_path=frame.image_path,
                            gray=gray,
                            image_points=STATE.image_points_list[new_i],
                            object_points=STATE.object_points_list[new_i],
                            K=STATE.CALIB_RESULT.camera_matrix,
                            dist=STATE.CALIB_RESULT.distortion,
                            rvec=STATE.CALIB_RESULT.rvecs[new_i],
                            tvec=STATE.CALIB_RESULT.tvecs[new_i],
                            out_path=remap_path,
                            map_x=STATE.map_x,
                            map_y=STATE.map_y
                        )
                else:
                    if config.verbose:
                        logger.warning('[WARN] map_x or map_y is None, skipping remap report generation')
            
            # DEBUG reprojection_report 재투영 리포트 생성 (save_debug 활성화 시에만)
            if config.save_debug and config.save_reproj_png:
                if config.verbose:
                    logger.info('[INFO] Generating reprojection reports for %d kept frames', len(STATE.CALIB_RESULT.kept_indices))
                
                for new_i, old_i in enumerate(STATE.CALIB_RESULT.kept_indices):
                    frame = STATE.FRAME_DATA_LIST[old_i]
                    # 이미지의 상대 경로 구조 생성 (src 기준)
                    try:
                        rel_path = frame.image_path.relative_to(config.src)
                        debug_subdir = rel_path.parent
                        debug_filename = rel_path.stem
                    except ValueError:
                        debug_subdir = frame.image_path.parent.name
                        debug_filename = frame.image_path.stem
                    if frame.target_id is not None:  # --multi_target: (이미지, 타겟) 별 리포트
                        debug_filename = f"{debug_filename}_{frame.target_id}"
                    
                    # 재투영 리포트 서브디렉터리 생성
                    reproj_subdir = out_reproj / debug_subdir
                    reproj_subdir.mkdir(parents=True, exist_ok=True)
                    
                    # 이미지 로드 (재투영 리포트용)
                    if config.save_reproj_png:
                        gray = cv2.imread(str(frame.image_path), cv2.IMREAD_GRAYSCALE)
                        if gray is not None:
                            reproj_path = reproj_subdir / f"{debug_filename}_reproj.png"
                            save_reprojection_report(
                                frame.image_path, gray, STATE.image_points_list[new_i], STATE.object_points_list[new_i],
                                STATE.CALIB_RESULT.camera_matrix, STATE.CALIB_RESULT.distortion,
                                STATE.CALIB_RESULT.rvecs[new_i], STATE.CALIB_RESULT.tvecs[new_i],
                                reproj_path, save_txt=True
                            )
                
                if config.verbose:
                    logger.info('[INFO] Reprojection reports saved to %s', str(out_reproj))
                                


        except Exception as e:
            logger.exception('[EXCEPTION] Calibration failed: %s', e)
        finally:
            logger.info('[LEAVE] Calibration done: %s', str(config.dst))
    
    else:
        logger.error('[FAIL] No successful frames found for calibration')
    
    return STATE


if __name__ == '__main__':
    STATE1 = run()
    # GUI나 외부에서 사용할 수 있도록 RuntimeState 반환
    # CLI 실행 시에는 성공 여부에 따라 exit code 반환
    reproj = getattr(STATE1, 'reprojected', None)
    # reprojected가 없거나 숫자가 아니면 실패로 간주
    if reproj is None or not isinstance(reproj, (int, float, np.floating)):
        exit_code = 1
    else:
        exit_code = 0 if reproj <= 0.5 else 1   

