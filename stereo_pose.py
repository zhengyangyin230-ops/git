#!/usr/bin/env python3
"""
Stereo feature matching, disparity generation, and point-light pose estimation.

Pipeline:
1. Load rectified stereo pairs (default: output of preprocess.py).
2. Run ORB feature matching and optionally export visualizations.
3. Compute a disparity map with StereoSGBM for dense depth cues.
4. Detect the brightest blob (assumed point light) in each image and triangulate
   its 3D position using the rectified projection matrices.
5. Save disparity visualizations, match overlays, and per-pair pose estimates.

Example:
    python stereo_pose.py --dataset 60120/preprocessed --output 60120/results

The script expects `rectification_parameters.npz` in the dataset directory,
created previously by preprocess.py.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


def imread_unicode(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """Read an image from a unicode path using OpenCV."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except (FileNotFoundError, OSError):
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def imwrite_unicode(path: Path, image: np.ndarray) -> None:
    """Write an image to a unicode path using OpenCV."""
    ext = path.suffix or ".png"
    success, encoded = cv2.imencode(ext, image)
    if not success:
        raise RuntimeError(f"Failed to encode image for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded.tofile(str(path))


@dataclass
class LightPoseResult:
    pair_name: str
    left_u: float
    left_v: float
    right_u: float
    right_v: float
    disparity_px: float
    x_m: float
    y_m: float
    z_m: float
    distance_m: float
    dir_x: float
    dir_y: float
    dir_z: float
    roll_deg: float
    pitch_deg: float
    yaw_deg: float
    qw: float
    qx: float
    qy: float
    qz: float


def load_rectification_data(calib_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = np.load(calib_path, allow_pickle=False)
    return data["P1"], data["P2"], data["Q"]


def create_sgbm(min_disp: int = 0, num_disp: int = 128, block_size: int = 5) -> cv2.StereoSGBM:
    num_disp = ((num_disp // 16) + 1) * 16  # enforce multiple of 16
    block_size = max(3, block_size | 1)  # odd and >=3
    return cv2.StereoSGBM_create(
        minDisparity=min_disp,
        numDisparities=num_disp,
        blockSize=block_size,
        P1=8 * 3 * block_size ** 2,
        P2=32 * 3 * block_size ** 2,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=50,
        speckleRange=2,
        preFilterCap=63,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )


def compute_disparity(
    left_img: np.ndarray, right_img: np.ndarray, sgbm: cv2.StereoSGBM
) -> np.ndarray:
    gray_left = cv2.cvtColor(left_img, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(right_img, cv2.COLOR_BGR2GRAY)
    disparity = sgbm.compute(gray_left, gray_right).astype(np.float32) / 16.0
    disparity[disparity < 0.5] = np.nan  # filter out invalid disparities
    return disparity


def disparity_to_color(disparity: np.ndarray) -> np.ndarray:
    valid = np.isfinite(disparity)
    if not valid.any():
        return np.zeros((*disparity.shape, 3), dtype=np.uint8)
    disp_valid = np.copy(disparity)
    min_disp = np.nanmin(disp_valid)
    max_disp = np.nanmax(disp_valid)
    if max_disp - min_disp < 1e-3:
        normalized = np.zeros_like(disparity, dtype=np.uint8)
    else:
        normalized = cv2.normalize(
            disp_valid,
            None,
            alpha=0,
            beta=255,
            norm_type=cv2.NORM_MINMAX,
            dtype=cv2.CV_8U,
        )
    return cv2.applyColorMap(normalized, cv2.COLORMAP_JET)


def detect_light_centroid(
    image: np.ndarray,
    percentile: float = 98.5,
    min_blob_area: int = 120,
    blur_kernel: int = 7,
    min_circularity: float = 0.8,
    max_axis_ratio: float = 1.2,
    max_blob_area_ratio: float = 0.04,
) -> Tuple[Tuple[float, float], np.ndarray]:
    """
    Detect the primary light source using brightness and shape heuristics applied to the whole image,
    using intensity-weighted centroids for the surviving blobs.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if blur_kernel > 1:
        k = blur_kernel | 1
        gray_proc = cv2.GaussianBlur(gray, (k, k), 0)
    else:
        gray_proc = gray

    height, width = gray_proc.shape
    roi_gray = gray_proc
    roi_area = float(height * width)
    max_area = max(float(min_blob_area), max_blob_area_ratio * roi_area)

    _, max_val, _, max_loc = cv2.minMaxLoc(roi_gray)

    threshold_value = float(np.percentile(roi_gray, percentile))
    if threshold_value >= max_val:
        threshold_value = max(0.0, max_val - 1.0)
    _, mask = cv2.threshold(gray_proc, threshold_value, 255, cv2.THRESH_BINARY)

    combined_mask = mask.copy()

    if np.count_nonzero(combined_mask) == 0:
        fallback = np.zeros_like(combined_mask, dtype=np.uint8)
        fallback[max_loc[1], max_loc[0]] = 255
        return (float(max_loc[0]), float(max_loc[1])), fallback

    kernel = np.ones((3, 3), np.uint8)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(combined_mask)

    best_centroid: Optional[Tuple[float, float]] = None
    best_mask: Optional[np.ndarray] = None
    best_rank = (-1.0, -1.0)

    for label in range(1, num_labels):
        area = float(stats[label, cv2.CC_STAT_AREA])
        if area < float(min_blob_area) or area > max_area:
            continue

        component_mask = np.zeros_like(combined_mask)
        component_mask[labels == label] = 255

        contours, _ = cv2.findContours(component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0.0:
            continue
        circularity = float(4.0 * np.pi * area / (perimeter * perimeter + 1e-6))
        if circularity < min_circularity:
            continue
        if len(contour) < 5:
            continue
        (_, axes, _) = cv2.fitEllipse(contour)
        major_axis, minor_axis = max(axes), min(axes)
        if minor_axis <= 0.0 or major_axis / minor_axis > max_axis_ratio:
            continue

        mean_intensity = float(gray_proc[component_mask > 0].mean())
        weighted_centroid = _intensity_weighted_centroid(gray_proc, component_mask)
        if weighted_centroid is None:
            centroid = centroids[label]
        else:
            centroid = weighted_centroid
        rank = (area, mean_intensity)
        if rank > best_rank:
            best_rank = rank
            best_centroid = (float(centroid[0]), float(centroid[1]))
            best_mask = component_mask

    if best_centroid is None or best_mask is None:
        fallback = np.zeros_like(combined_mask, dtype=np.uint8)
        fallback[max_loc[1], max_loc[0]] = 255
        return (float(max_loc[0]), float(max_loc[1])), fallback

    return best_centroid, best_mask


def _intensity_weighted_centroid(
    gray: np.ndarray, mask: np.ndarray
) -> Optional[Tuple[float, float]]:
    """Return intensity-weighted (x, y) centroid for the provided mask."""
    if mask is None or not mask.size:
        return None
    positives = mask > 0
    if not np.any(positives):
        return None
    rows, cols = np.nonzero(positives)
    weights = gray[rows, cols].astype(np.float64)
    total = float(weights.sum())
    if total <= 1e-9:
        return None
    rows = rows.astype(np.float64)
    cols = cols.astype(np.float64)
    y = float(np.dot(rows, weights) / total)
    x = float(np.dot(cols, weights) / total)
    return (x, y)
def render_light_overlay(
    image: np.ndarray, centroid: Tuple[float, float], mask: Optional[np.ndarray]
) -> np.ndarray:
    """
    Visualize the detected light centroid and optional mask on top of the image.
    """
    overlay = image.copy()
    center = (int(round(centroid[0])), int(round(centroid[1])))
    cv2.drawMarker(
        overlay,
        center,
        color=(0, 0, 255),
        markerType=cv2.MARKER_CROSS,
        markerSize=18,
        thickness=2,
    )
    cv2.circle(overlay, center, 10, (0, 255, 255), 2)
    if mask is not None and mask.size and np.count_nonzero(mask):
        highlight = np.zeros_like(image)
        highlight[mask > 0] = (0, 0, 255)
        overlay = cv2.addWeighted(overlay, 0.75, highlight, 0.25, 0.0)
    cv2.putText(
        overlay,
        f"({center[0]}, {center[1]})",
        (max(center[0] - 60, 5), max(center[1] - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 0),
        1,
        cv2.LINE_AA,
    )
    return overlay


def sample_disparity(disparity: np.ndarray, point: Tuple[float, float], window: int = 5) -> float:
    h, w = disparity.shape
    x = int(round(point[0]))
    y = int(round(point[1]))
    half = window // 2
    x0 = max(0, x - half)
    x1 = min(w, x + half + 1)
    y0 = max(0, y - half)
    y1 = min(h, y + half + 1)
    window_vals = disparity[y0:y1, x0:x1]
    valid = window_vals[np.isfinite(window_vals)]
    if valid.size == 0:
        return float("nan")
    return float(np.median(valid))


def triangulate_point(
    left_pt: Tuple[float, float],
    right_pt: Tuple[float, float],
    P1: np.ndarray,
    P2: np.ndarray,
) -> np.ndarray:
    pts_left = np.array([[left_pt[0]], [left_pt[1]]], dtype=np.float64)
    pts_right = np.array([[right_pt[0]], [right_pt[1]]], dtype=np.float64)
    point_4d = cv2.triangulatePoints(P1, P2, pts_left, pts_right)
    point_4d /= point_4d[3]
    return point_4d[:3, 0]


def safe_normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm < 1e-9:
        raise ValueError("Cannot normalize near-zero vector.")
    return vector / norm


def direction_to_rotation(direction: np.ndarray, up_hint: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Build a right-handed rotation whose +Z axis follows `direction`.
    The +X axis stays as close as possible to the provided up hint.
    """
    if up_hint is None:
        up_hint = np.array([0.0, -1.0, 0.0], dtype=np.float64)

    z_axis = safe_normalize(direction.astype(np.float64))
    up = up_hint.astype(np.float64)
    if np.linalg.norm(np.cross(up, z_axis)) < 1e-6:
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    x_axis = safe_normalize(np.cross(up, z_axis))
    y_axis = safe_normalize(np.cross(z_axis, x_axis))
    rotation = np.column_stack((x_axis, y_axis, z_axis))
    if np.linalg.det(rotation) < 0:
        x_axis = -x_axis
        rotation = np.column_stack((x_axis, y_axis, z_axis))
    return rotation


def rotation_to_euler_zyx(rotation: np.ndarray) -> Tuple[float, float, float]:
    """
    Convert rotation matrix to ZYX Euler angles (roll X, pitch Y, yaw Z), radians.
    """
    r20 = rotation[2, 0]
    pitch = np.arctan2(-r20, np.sqrt(rotation[2, 1] ** 2 + rotation[2, 2] ** 2))
    roll = np.arctan2(rotation[2, 1], rotation[2, 2])
    yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    return roll, pitch, yaw


def rotation_to_quaternion(rotation: np.ndarray) -> Tuple[float, float, float, float]:
    """
    Convert rotation matrix to (qw, qx, qy, qz) unit quaternion.
    """
    trace = float(np.trace(rotation))
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (rotation[2, 1] - rotation[1, 2]) / s
        qy = (rotation[0, 2] - rotation[2, 0]) / s
        qz = (rotation[1, 0] - rotation[0, 1]) / s
    else:
        diag = np.diag(rotation)
        idx = int(np.argmax(diag))
        if idx == 0:
            s = np.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
            qx = 0.25 * s
            qy = (rotation[0, 1] + rotation[1, 0]) / s
            qz = (rotation[0, 2] + rotation[2, 0]) / s
            qw = (rotation[2, 1] - rotation[1, 2]) / s
        elif idx == 1:
            s = np.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
            qx = (rotation[0, 1] + rotation[1, 0]) / s
            qy = 0.25 * s
            qz = (rotation[1, 2] + rotation[2, 1]) / s
            qw = (rotation[0, 2] - rotation[2, 0]) / s
        else:
            s = np.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
            qx = (rotation[0, 2] + rotation[2, 0]) / s
            qy = (rotation[1, 2] + rotation[2, 1]) / s
            qz = 0.25 * s
            qw = (rotation[1, 0] - rotation[0, 1]) / s
    quat = np.array([qw, qx, qy, qz], dtype=np.float64)
    quat /= np.linalg.norm(quat)
    return tuple(quat.tolist())


def estimate_light_pose(
    left_img: np.ndarray,
    right_img: np.ndarray,
    disparity: np.ndarray,
    P1: np.ndarray,
    P2: np.ndarray,
) -> LightPoseResult:
    left_pt, _ = detect_light_centroid(left_img)
    right_pt, _ = detect_light_centroid(right_img)
    disparity_direct = left_pt[0] - right_pt[0]

    if disparity_direct <= 0:
        disparity_direct = sample_disparity(disparity, left_pt)

    point_3d = triangulate_point(left_pt, right_pt, P1, P2)
    distance = float(np.linalg.norm(point_3d))
    if distance <= 1e-9 or not np.all(np.isfinite(point_3d)):
        direction = np.array([np.nan, np.nan, np.nan], dtype=np.float64)
        rotation = np.eye(3)
        roll = pitch = yaw = 0.0
        qw, qx, qy, qz = (1.0, 0.0, 0.0, 0.0)
    else:
        direction = point_3d / distance
        rotation = direction_to_rotation(direction)
        roll, pitch, yaw = rotation_to_euler_zyx(rotation)
        qw, qx, qy, qz = rotation_to_quaternion(rotation)

    result = LightPoseResult(
        pair_name="",
        left_u=float(left_pt[0]),
        left_v=float(left_pt[1]),
        right_u=float(right_pt[0]),
        right_v=float(right_pt[1]),
        disparity_px=float(disparity_direct),
        x_m=float(point_3d[0]),
        y_m=float(point_3d[1]),
        z_m=float(point_3d[2]),
        distance_m=distance,
        dir_x=float(direction[0]),
        dir_y=float(direction[1]),
        dir_z=float(direction[2]),
        roll_deg=float(np.degrees(roll)),
        pitch_deg=float(np.degrees(pitch)),
        yaw_deg=float(np.degrees(yaw)),
        qw=float(qw),
        qx=float(qx),
        qy=float(qy),
        qz=float(qz),
    )
    result.rotation_matrix = rotation
    result.translation = point_3d
    return result


def match_features(
    left_img: np.ndarray, right_img: np.ndarray, max_matches: int = 100
) -> Tuple[List[cv2.KeyPoint], List[cv2.KeyPoint], List[cv2.DMatch]]:
    orb = cv2.ORB_create(
        nfeatures=2000,
        scaleFactor=1.2,
        nlevels=8,
        edgeThreshold=15,
        patchSize=31,
    )
    kp_left, des_left = orb.detectAndCompute(left_img, None)
    kp_right, des_right = orb.detectAndCompute(right_img, None)

    if des_left is None or des_right is None:
        return kp_left, kp_right, []

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = matcher.match(des_left, des_right)
    matches = sorted(matches, key=lambda m: m.distance)[:max_matches]
    return kp_left, kp_right, matches


def draw_matches(
    left_img: np.ndarray,
    right_img: np.ndarray,
    kp_left: Sequence[cv2.KeyPoint],
    kp_right: Sequence[cv2.KeyPoint],
    matches: Sequence[cv2.DMatch],
) -> np.ndarray:
    return cv2.drawMatches(
        left_img,
        list(kp_left),
        right_img,
        list(kp_right),
        list(matches),
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )


def save_pose_results(results: Sequence[LightPoseResult], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(asdict(results[0]).keys()) if results else []
    with output_csv.open("w", newline="") as csvfile:
        if not fieldnames:
            return
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for item in results:
            writer.writerow(asdict(item))


def triangulate_matches(
    kp_left: Sequence[cv2.KeyPoint],
    kp_right: Sequence[cv2.KeyPoint],
    matches: Sequence[cv2.DMatch],
    P1: np.ndarray,
    P2: np.ndarray,
) -> np.ndarray:
    points = []
    for match in matches:
        pt_left = kp_left[match.queryIdx].pt
        pt_right = kp_right[match.trainIdx].pt
        if pt_left[0] <= pt_right[0]:
            continue
        point_3d = triangulate_point(pt_left, pt_right, P1, P2)
        if np.all(np.isfinite(point_3d)):
            points.append(point_3d)
    return np.array(points, dtype=np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stereo matching and point-light pose estimation."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("60120") / "preprocessed",
        help="Directory containing rectified 'left' and 'right' images.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("60120") / "results",
        help="Directory to store disparities, matches, and pose logs.",
    )
    parser.add_argument(
        "--save-matches",
        action="store_true",
        help="Export feature match visualizations per stereo pair.",
    )
    parser.add_argument(
        "--max-matches",
        type=int,
        default=100,
        help="Number of top feature matches to draw if saving match images.",
    )
    parser.add_argument(
        "--save-light-overlay",
        action="store_true",
        help="Export images showing the detected light centroid overlay.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_dir = args.dataset if args.dataset.is_absolute() else (Path.cwd() / args.dataset)
    output_dir = args.output if args.output.is_absolute() else (Path.cwd() / args.output)
    left_dir = dataset_dir / "left"
    right_dir = dataset_dir / "right"
    calib_path = dataset_dir / "rectification_parameters.npz"

    if not left_dir.exists() or not right_dir.exists():
        raise FileNotFoundError("Dataset directory must contain 'left' and 'right' folders.")
    if not calib_path.exists():
        raise FileNotFoundError(
            f"Rectification parameters not found at {calib_path}. Run preprocess.py first."
        )

    P1, P2, _ = load_rectification_data(calib_path)
    sgbm = create_sgbm()

    left_images = sorted(p for p in left_dir.glob("*.png") if p.is_file())
    right_images = sorted(p for p in right_dir.glob("*.png") if p.is_file())
    if len(left_images) != len(right_images):
        raise RuntimeError("Unequal number of left/right images.")

    disparity_dir = output_dir / "disparity"
    matches_dir = output_dir / "matches"
    pointcloud_dir = output_dir / "pointcloud"
    poses_dir = output_dir / "poses"
    overlay_left_dir: Optional[Path] = None
    overlay_right_dir: Optional[Path] = None
    disparity_dir.mkdir(parents=True, exist_ok=True)
    if args.save_matches:
        matches_dir.mkdir(parents=True, exist_ok=True)
    pointcloud_dir.mkdir(parents=True, exist_ok=True)
    poses_dir.mkdir(parents=True, exist_ok=True)
    if args.save_light_overlay:
        overlay_left_dir = output_dir / "light_overlay_left"
        overlay_right_dir = output_dir / "light_overlay_right"
        overlay_left_dir.mkdir(parents=True, exist_ok=True)
        overlay_right_dir.mkdir(parents=True, exist_ok=True)

    pose_results: List[LightPoseResult] = []

    for left_path, right_path in zip(left_images, right_images):
        pair_name = left_path.stem.replace("_left", "")
        left_img = imread_unicode(left_path, cv2.IMREAD_COLOR)
        right_img = imread_unicode(right_path, cv2.IMREAD_COLOR)
        if left_img is None or right_img is None:
            print(f"Skipping pair due to load failure: {pair_name}")
            continue

        disparity = compute_disparity(left_img, right_img, sgbm)
        disparity_color = disparity_to_color(disparity)
        imwrite_unicode(disparity_dir / f"{pair_name}_disp.png", disparity_color)

        kp_left, kp_right, matches = match_features(left_img, right_img, args.max_matches)
        if args.save_matches and matches:
            match_vis = draw_matches(left_img, right_img, kp_left, kp_right, matches)
            imwrite_unicode(matches_dir / f"{pair_name}_matches.png", match_vis)

        points_3d = triangulate_matches(kp_left, kp_right, matches, P1, P2)
        if points_3d.size:
            np.save(pointcloud_dir / f"{pair_name}_points.npy", points_3d)

        pose = estimate_light_pose(left_img, right_img, disparity, P1, P2)
        pose.pair_name = pair_name
        pose_results.append(pose)
        if args.save_light_overlay and overlay_left_dir and overlay_right_dir:
            left_centroid, left_mask = detect_light_centroid(left_img)
            right_centroid, right_mask = detect_light_centroid(right_img)
            left_overlay = render_light_overlay(left_img, left_centroid, left_mask)
            right_overlay = render_light_overlay(right_img, right_centroid, right_mask)
            imwrite_unicode(overlay_left_dir / f"{pair_name}_left.png", left_overlay)
            imwrite_unicode(overlay_right_dir / f"{pair_name}_right.png", right_overlay)
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = pose.rotation_matrix
        transform[:3, 3] = pose.translation
        np.savetxt(
            poses_dir / f"{pair_name}_T_cam_to_light.txt",
            transform,
            fmt="%.8f",
        )
        print(
            f"{pair_name}: distance={pose.distance_m:.3f} m, "
            f"direction=({pose.dir_x:.3f}, {pose.dir_y:.3f}, {pose.dir_z:.3f}), "
            f"yaw/pitch/roll=({pose.yaw_deg:.2f}, {pose.pitch_deg:.2f}, {pose.roll_deg:.2f}) deg"
        )

    if pose_results:
        save_pose_results(pose_results, output_dir / "light_pose_estimates.csv")
    else:
        print("No pose results generated.")


if __name__ == "__main__":
    main()
