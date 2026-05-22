#!/usr/bin/env python3
"""
Stereo video processing pipeline for point-light pose estimation.

The script reuses the still-image processing utilities (rectification, low-light
enhancement, disparity estimation, and light triangulation) to analyse
time-synchronised stereo videos frame by frame. It is intended for scenarios
where a blinking or flickering point light moves through the scene and its
3D pose must be estimated for every frame.

Example usage:
    python stereo_video_pose.py \
        --left-video vedio1/left/1-10.mp4 \
        --right-video vedio1/right/1-10.mp4 \
        --output vedio1/results_1_10 \
        --save-disparity \
        --save-overlay

Outputs:
    - CSV log of per-frame pose estimates (compatible with stereo_pose.py).
    - Optional disparity visualisations and centroid overlays per frame.

Requirements:
    - OpenCV (cv2)
    - NumPy
    - The calibration constants defined in preprocess.py match the video source.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from preprocess import RectificationMaps, build_rectification_maps, enhance_low_light
from stereo_pose import (
    LightPoseResult,
    compute_disparity,
    create_sgbm,
    detect_light_centroid,
    disparity_to_color,
    estimate_light_pose,
    imwrite_unicode,
    render_light_overlay,
    save_pose_results,
)


@dataclass
class FrameDiagnostics:
    frame_index: int
    timestamp_s: float
    left_intensity: float
    right_intensity: float
    distance_m: float
    disparity_px: float
    valid_pose: bool


def compute_light_intensity(image: np.ndarray, mask: np.ndarray) -> float:
    if mask is None or mask.size == 0 or np.count_nonzero(mask) == 0:
        return float("nan")
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    return float(np.mean(gray[mask > 0]))


def write_brightness_trace(entries: List[FrameDiagnostics], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(
            [
                "frame_index",
                "timestamp_s",
                "left_intensity",
                "right_intensity",
                "distance_m",
                "disparity_px",
                "valid_pose",
            ]
        )
        for entry in entries:
            writer.writerow(
                [
                    entry.frame_index,
                    f"{entry.timestamp_s:.6f}" if np.isfinite(entry.timestamp_s) else "nan",
                    f"{entry.left_intensity:.6f}" if np.isfinite(entry.left_intensity) else "nan",
                    f"{entry.right_intensity:.6f}" if np.isfinite(entry.right_intensity) else "nan",
                    f"{entry.distance_m:.6f}" if np.isfinite(entry.distance_m) else "nan",
                    f"{entry.disparity_px:.6f}" if np.isfinite(entry.disparity_px) else "nan",
                    int(entry.valid_pose),
                ]
            )


def estimate_flicker_frequency(entries: List[FrameDiagnostics], fps_hint: float) -> float:
    if len(entries) < 8:
        return float("nan")
    timestamps = np.array([e.timestamp_s for e in entries], dtype=np.float64)
    intensities = np.array([e.left_intensity for e in entries], dtype=np.float64)
    mask = np.isfinite(timestamps) & np.isfinite(intensities)
    if np.count_nonzero(mask) < 8:
        return float("nan")
    timestamps = timestamps[mask]
    intensities = intensities[mask]
    if np.ptp(timestamps) <= 0.0:
        if fps_hint > 0.0:
            dt = 1.0 / fps_hint
        else:
            return float("nan")
    else:
        diffs = np.diff(timestamps)
        diffs = diffs[np.isfinite(diffs) & (diffs > 0.0)]
        if diffs.size == 0:
            if fps_hint > 0.0:
                dt = 1.0 / fps_hint
            else:
                return float("nan")
        else:
            dt = float(np.mean(diffs))
    if not np.isfinite(dt) or dt <= 0.0:
        return float("nan")
    demeaned = intensities - np.mean(intensities)
    if np.allclose(demeaned, 0.0, atol=1e-6):
        return float("nan")
    window = np.hanning(demeaned.size)
    spectrum = np.fft.rfft(demeaned * window)
    freqs = np.fft.rfftfreq(demeaned.size, d=dt)
    if spectrum.size <= 1:
        return float("nan")
    magnitudes = np.abs(spectrum)
    peak_index = int(np.argmax(magnitudes[1:]) + 1)
    peak_freq = float(freqs[peak_index])
    return peak_freq if peak_freq > 0.0 else float("nan")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estimate point-light pose trajectories from rectified stereo video."
    )
    parser.add_argument(
        "--left-video",
        type=Path,
        required=True,
        help="Path to the left-camera video file.",
    )
    parser.add_argument(
        "--right-video",
        type=Path,
        required=True,
        help="Path to the right-camera video file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("video_results"),
        help="Directory to store CSV logs and optional visualisations.",
    )
    parser.add_argument(
        "--frame-step",
        type=int,
        default=1,
        help="Process every N-th frame to reduce workload (default: 1 = every frame).",
    )
    parser.add_argument(
        "--start-frame",
        type=int,
        default=0,
        help="Index of the first frame to process (0-based).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=-1,
        help="Maximum number of frames to process (-1 = until video ends).",
    )
    parser.add_argument(
        "--disable-enhancement",
        action="store_true",
        help="Skip low-light enhancement if videos are already well exposed.",
    )
    parser.add_argument(
        "--save-disparity",
        action="store_true",
        help="Export colour-mapped disparity images per processed frame.",
    )
    parser.add_argument(
        "--save-overlay",
        action="store_true",
        help="Export overlays showing the detected light centroid per frame.",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="frame",
        help="Prefix for naming frames inside the CSV and exported images.",
    )
    parser.add_argument(
        "--fill-misses",
        action="store_true",
        help="If detection fails on a frame, copy the last valid pose to maintain continuity.",
    )
    parser.add_argument(
        "--export-brightness",
        action="store_true",
        help="Write per-frame light intensity diagnostics to brightness_trace.csv.",
    )
    parser.add_argument(
        "--estimate-frequency",
        action="store_true",
        help="Estimate dominant flicker frequency from recorded intensities.",
    )
    parser.add_argument(
        "--min-intensity",
        type=float,
        default=0.0,
        help="Skip frames whose detected light average intensity is below this threshold (0=disabled).",
    )
    parser.add_argument(
        "--min-mask-area",
        type=int,
        default=0,
        help="Skip frames when the detected blob area (pixels) is below this value in either view (0=disabled).",
    )
    return parser.parse_args()


def open_video(path: Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video: {path}")
    return cap


def initialise_rectification(cap_left: cv2.VideoCapture) -> RectificationMaps:
    ok, frame = cap_left.read()
    if not ok or frame is None:
        raise RuntimeError("Failed to read the first frame from the left video for calibration.")

    height, width = frame.shape[:2]
    maps = build_rectification_maps((width, height))
    cap_left.set(cv2.CAP_PROP_POS_FRAMES, 0)
    return maps


def remap_frame(frame: np.ndarray, map1: np.ndarray, map2: np.ndarray) -> np.ndarray:
    return cv2.remap(frame, map1, map2, interpolation=cv2.INTER_LINEAR)


def ensure_frame_alignment(idx: int, left_ok: bool, right_ok: bool) -> None:
    if left_ok != right_ok:
        raise RuntimeError(
            f"Frame {idx}: left/right videos have mismatched lengths or dropped frames."
        )


def process_frame_pair(
    frame_idx: int,
    left_frame: np.ndarray,
    right_frame: np.ndarray,
    maps: RectificationMaps,
    sgbm: cv2.StereoSGBM,
    args: argparse.Namespace,
) -> Tuple[
    LightPoseResult,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Tuple[float, float],
    Tuple[float, float],
    np.ndarray,
    np.ndarray,
    float,
    float,
]:
    left_rect = remap_frame(left_frame, maps.left_map_1, maps.left_map_2)
    right_rect = remap_frame(right_frame, maps.right_map_1, maps.right_map_2)

    if args.disable_enhancement:
        left_proc = left_rect
        right_proc = right_rect
    else:
        left_proc = enhance_low_light(left_rect)
        right_proc = enhance_low_light(right_rect)

    left_centroid, left_mask = detect_light_centroid(left_proc)
    right_centroid, right_mask = detect_light_centroid(right_proc)
    disparity = compute_disparity(left_proc, right_proc, sgbm)
    pose = estimate_light_pose(left_proc, right_proc, disparity, maps.P1, maps.P2)
    pose.pair_name = f"{args.prefix}_{frame_idx:06d}"
    left_intensity = compute_light_intensity(left_proc, left_mask)
    right_intensity = compute_light_intensity(right_proc, right_mask)
    return (
        pose,
        disparity,
        left_proc,
        right_proc,
        left_centroid,
        right_centroid,
        left_mask,
        right_mask,
        left_intensity,
        right_intensity,
    )


def export_visualisations(
    pose: LightPoseResult,
    disparity: np.ndarray,
    left_image: np.ndarray,
    right_image: np.ndarray,
    left_centroid: Tuple[float, float],
    right_centroid: Tuple[float, float],
    left_mask: np.ndarray,
    right_mask: np.ndarray,
    out_dir: Path,
    args: argparse.Namespace,
) -> None:
    if args.save_disparity:
        disparity_dir = out_dir / "disparity"
        disparity_dir.mkdir(parents=True, exist_ok=True)
        disp_vis = disparity_to_color(disparity)
        imwrite_unicode(disparity_dir / f"{pose.pair_name}_disp.png", disp_vis)

    if args.save_overlay:
        overlay_left_dir = out_dir / "light_overlay_left"
        overlay_right_dir = out_dir / "light_overlay_right"
        overlay_left_dir.mkdir(parents=True, exist_ok=True)
        overlay_right_dir.mkdir(parents=True, exist_ok=True)

        left_overlay = render_light_overlay(left_image, left_centroid, left_mask)
        right_overlay = render_light_overlay(right_image, right_centroid, right_mask)

        imwrite_unicode(overlay_left_dir / f"{pose.pair_name}_left.png", left_overlay)
        imwrite_unicode(overlay_right_dir / f"{pose.pair_name}_right.png", right_overlay)


def main() -> None:
    args = parse_args()

    cap_left = open_video(args.left_video)
    cap_right = open_video(args.right_video)

    fps_meta = float(cap_left.get(cv2.CAP_PROP_FPS) or 0.0)
    if not np.isfinite(fps_meta) or fps_meta <= 0.0:
        fps_meta = float("nan")

    maps = initialise_rectification(cap_left)
    sgbm = create_sgbm()

    if args.start_frame > 0:
        cap_left.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)
        cap_right.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)

    output_dir = args.output if args.output.is_absolute() else Path.cwd() / args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    pose_results: List[LightPoseResult] = []
    last_valid_pose: Optional[LightPoseResult] = None
    diagnostics: List[FrameDiagnostics] = []
    collect_diagnostics = args.export_brightness or args.estimate_frequency
    skipped_dim_frames = 0
    processed_frames = 0
    frame_index = args.start_frame

    while True:
        if args.max_frames > 0 and processed_frames >= args.max_frames:
            break

        left_ok, left_raw = cap_left.read()
        right_ok, right_raw = cap_right.read()

        if not left_ok and not right_ok:
            break

        ensure_frame_alignment(frame_index, left_ok, right_ok)
        if not left_ok or left_raw is None or right_raw is None:
            break

        if (frame_index - args.start_frame) % max(args.frame_step, 1) != 0:
            frame_index += 1
            continue

        (
            pose,
            disparity,
            left_proc,
            right_proc,
            left_centroid,
            right_centroid,
            left_mask,
            right_mask,
            left_intensity,
            right_intensity,
        ) = process_frame_pair(frame_index, left_raw, right_raw, maps, sgbm, args)

        timestamp_ms = cap_left.get(cv2.CAP_PROP_POS_MSEC)
        if timestamp_ms and np.isfinite(timestamp_ms) and timestamp_ms > 0.0:
            timestamp_s = float(timestamp_ms) / 1000.0
        elif np.isfinite(fps_meta) and fps_meta > 0.0:
            timestamp_s = float(frame_index - args.start_frame) / fps_meta
        else:
            timestamp_s = float("nan")

        mask_area_left = int(np.count_nonzero(left_mask)) if left_mask is not None else 0
        mask_area_right = int(np.count_nonzero(right_mask)) if right_mask is not None else 0

        skip_dim = False
        skip_reasons: List[str] = []
        if args.min_intensity > 0.0:
            left_ok = np.isfinite(left_intensity) and left_intensity >= args.min_intensity
            right_ok = np.isfinite(right_intensity) and right_intensity >= args.min_intensity
            if not (left_ok and right_ok):
                skip_dim = True
                skip_reasons.append("intensity")
        if args.min_mask_area > 0:
            if mask_area_left < args.min_mask_area or mask_area_right < args.min_mask_area:
                skip_dim = True
                skip_reasons.append("mask")

        if skip_dim:
            if collect_diagnostics:
                diagnostics.append(
                    FrameDiagnostics(
                        frame_index=frame_index,
                        timestamp_s=timestamp_s,
                        left_intensity=left_intensity,
                        right_intensity=right_intensity,
                        distance_m=pose.distance_m,
                        disparity_px=pose.disparity_px,
                        valid_pose=False,
                    )
                )
            skipped_dim_frames += 1
            def _fmt_intensity(value: float) -> str:
                return f"{value:.2f}" if np.isfinite(value) else "nan"

            print(
                f"{pose.pair_name}: skipped ({', '.join(skip_reasons)}) "
                f"[left_intensity={_fmt_intensity(left_intensity)}, right_intensity={_fmt_intensity(right_intensity)}, "
                f"left_area={mask_area_left}, right_area={mask_area_right}, "
                f"min_intensity={args.min_intensity:.2f}, min_mask_area={args.min_mask_area}]"
            )
            processed_frames += 1
            frame_index += 1
            continue

        if not np.isfinite(pose.distance_m) or pose.distance_m <= 0.0:
            if args.fill_misses and last_valid_pose is not None:
                filled_pose = LightPoseResult(**asdict(last_valid_pose))
                filled_pose.pair_name = pose.pair_name
                if hasattr(last_valid_pose, "rotation_matrix"):
                    filled_pose.rotation_matrix = last_valid_pose.rotation_matrix
                if hasattr(last_valid_pose, "translation"):
                    filled_pose.translation = last_valid_pose.translation
                pose = filled_pose
            else:
                print(f"{pose.pair_name}: detection failed (NaN pose).")

        pose_results.append(pose)
        if np.isfinite(pose.distance_m) and pose.distance_m > 0.0:
            last_valid_pose = pose

        if collect_diagnostics:
            diagnostics.append(
                FrameDiagnostics(
                    frame_index=frame_index,
                    timestamp_s=timestamp_s,
                    left_intensity=left_intensity,
                    right_intensity=right_intensity,
                    distance_m=pose.distance_m,
                    disparity_px=pose.disparity_px,
                    valid_pose=np.isfinite(pose.distance_m) and pose.distance_m > 0.0,
                )
            )

        export_visualisations(
            pose,
            disparity,
            left_proc,
            right_proc,
            left_centroid,
            right_centroid,
            left_mask,
            right_mask,
            output_dir,
            args,
        )

        print(
            f"{pose.pair_name}: distance={pose.distance_m:.3f} m, "
            f"direction=({pose.dir_x:.3f}, {pose.dir_y:.3f}, {pose.dir_z:.3f}), "
            f"yaw/pitch/roll=({pose.yaw_deg:.2f}, {pose.pitch_deg:.2f}, {pose.roll_deg:.2f}) deg"
        )

        processed_frames += 1
        frame_index += 1

    cap_left.release()
    cap_right.release()

    if pose_results:
        save_pose_results(pose_results, output_dir / "light_pose_estimates.csv")
        print(f"Saved pose estimates for {len(pose_results)} frames to {output_dir}.")
    else:
        print("No frames processed; check video paths and parameters.")

    if args.export_brightness and diagnostics:
        write_brightness_trace(diagnostics, output_dir / "brightness_trace.csv")
        print(f"Wrote brightness trace for {len(diagnostics)} frames.")

    if args.estimate_frequency and diagnostics:
        freq = estimate_flicker_frequency(diagnostics, fps_meta if np.isfinite(fps_meta) else float("nan"))
        if np.isfinite(freq) and freq > 0.0:
            print(f"Estimated dominant flicker frequency ~= {freq:.3f} Hz.")
        else:
            print("Could not estimate flicker frequency (insufficient or low-variance data).")

    if args.min_intensity > 0.0 or args.min_mask_area > 0:
        print(
            "Frames skipped by brightness/mask thresholds: "
            f"{skipped_dim_frames} (min_intensity={args.min_intensity:.2f}, "
            f"min_mask_area={args.min_mask_area})."
        )


if __name__ == "__main__":
    main()
