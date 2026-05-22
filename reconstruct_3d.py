#!/usr/bin/env python3
"""
Dense 3D reconstruction from rectified stereo pairs.

This script consumes the rectified imagery produced by preprocess.py, rebuilds a
disparity map for each stereo pair, and lifts the pixels into 3D using the
rectification matrix `Q`. The resulting colored point clouds are written as PLY
files that can be inspected with tools such as MeshLab or CloudCompare.

Example:
    python reconstruct_3d.py --dataset 60120/preprocessed --output 60120/pointclouds
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Tuple

import cv2
import numpy as np


def load_rectification(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = np.load(path, allow_pickle=False)
    return data["P1"], data["P2"], data["Q"]


def create_sgbm(min_disp: int, num_disp: int, block_size: int) -> cv2.StereoSGBM:
    num_disp = max(16, ((num_disp // 16) + 1) * 16)
    block_size = max(3, block_size | 1)
    return cv2.StereoSGBM_create(
        minDisparity=min_disp,
        numDisparities=num_disp,
        blockSize=block_size,
        P1=8 * 3 * block_size ** 2,
        P2=32 * 3 * block_size ** 2,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=80,
        speckleRange=2,
        preFilterCap=63,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )


def compute_disparity(
    left_img: np.ndarray,
    right_img: np.ndarray,
    stereo: cv2.StereoMatcher,
) -> np.ndarray:
    left_gray = cv2.cvtColor(left_img, cv2.COLOR_BGR2GRAY)
    right_gray = cv2.cvtColor(right_img, cv2.COLOR_BGR2GRAY)
    disparity = stereo.compute(left_gray, right_gray).astype(np.float32) / 16.0
    disparity[disparity < 0.5] = np.nan
    return disparity


def reproject_to_3d(
    disparity: np.ndarray,
    image: np.ndarray,
    Q: np.ndarray,
    min_disparity: float,
    max_distance: float,
    stride: int,
) -> Tuple[np.ndarray, np.ndarray]:
    points_3d = cv2.reprojectImageTo3D(disparity, Q, handleMissingValues=True)
    mask = np.isfinite(disparity)
    mask &= disparity > min_disparity

    if max_distance > 0.0:
        distance = np.linalg.norm(points_3d, axis=2)
        mask &= distance < max_distance

    if stride > 1:
        stride_mask = np.zeros_like(mask, dtype=bool)
        stride_mask[::stride, ::stride] = True
        mask &= stride_mask

    points = points_3d[mask]
    colors_bgr = image[mask]
    colors_rgb = colors_bgr[:, ::-1]
    return points, colors_rgb


def write_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    points = points.reshape(-1, 3)
    colors = colors.reshape(-1, 3).astype(np.uint8)

    header = "\n".join(
        [
            "ply",
            "format ascii 1.0",
            f"element vertex {len(points)}",
            "property float x",
            "property float y",
            "property float z",
            "property uchar red",
            "property uchar green",
            "property uchar blue",
            "end_header",
        ]
    )
    with path.open("w") as ply_file:
        ply_file.write(header + "\n")
        for (x, y, z), (r, g, b) in zip(points, colors):
            ply_file.write(f"{x:.6f} {y:.6f} {z:.6f} {r:d} {g:d} {b:d}\n")


def iter_pairs(left_dir: Path, right_dir: Path) -> Iterable[Tuple[Path, Path]]:
    left_images = sorted(p for p in left_dir.glob("*.png") if p.is_file())
    right_images = sorted(p for p in right_dir.glob("*.png") if p.is_file())
    if len(left_images) != len(right_images):
        raise RuntimeError("Mismatched number of left/right images for reconstruction.")
    return zip(left_images, right_images)


def parse_args() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Dense 3D reconstruction from stereo pairs.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("60120") / "preprocessed",
        help="Path containing rectified 'left' and 'right' imagery and rectification_parameters.npz.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("60120") / "pointclouds",
        help="Directory to store reconstructed PLY point clouds.",
    )
    parser.add_argument(
        "--min-disparity",
        type=float,
        default=1.0,
        help="Discard pixels with disparity below this threshold.",
    )
    parser.add_argument(
        "--max-distance",
        type=float,
        default=10.0,
        help="Discard 3D points farther than this distance in meters (<=0 disables filtering).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Spatial subsampling to reduce output size (1 keeps every pixel, 2 keeps every other pixel, etc.).",
    )
    parser.add_argument(
        "--num-disparities",
        type=int,
        default=160,
        help="Search range for SGBM (multiple of 16 internally). Increase for larger depths.",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=5,
        help="Matching block size for SGBM (odd integer).",
    )
    return parser


def main() -> None:
    parser = parse_args()
    args = parser.parse_args()

    dataset_dir = args.dataset if args.dataset.is_absolute() else (Path.cwd() / args.dataset)
    output_dir = args.output if args.output.is_absolute() else (Path.cwd() / args.output)

    left_dir = dataset_dir / "left"
    right_dir = dataset_dir / "right"
    calib_path = dataset_dir / "rectification_parameters.npz"

    if not left_dir.exists() or not right_dir.exists():
        raise FileNotFoundError(f"Rectified images not found in {dataset_dir}.")
    if not calib_path.exists():
        raise FileNotFoundError(
            f"rectification_parameters.npz missing at {calib_path}. Run preprocess.py first."
        )

    _P1, _P2, Q = load_rectification(calib_path)
    stereo = create_sgbm(
        min_disp=int(args.min_disparity),
        num_disp=args.num_disparities,
        block_size=args.block_size,
    )

    summary = []
    for left_path, right_path in iter_pairs(left_dir, right_dir):
        pair_name = left_path.stem.replace("_rectified_left", "")
        left_img = cv2.imread(str(left_path), cv2.IMREAD_COLOR)
        right_img = cv2.imread(str(right_path), cv2.IMREAD_COLOR)
        if left_img is None or right_img is None:
            print(f"Skipping pair {pair_name}: failed to load images.")
            continue

        disparity = compute_disparity(left_img, right_img, stereo)
        points, colors = reproject_to_3d(
            disparity,
            left_img,
            Q,
            min_disparity=args.min_disparity,
            max_distance=args.max_distance,
            stride=args.stride,
        )
        if points.size == 0:
            print(f"{pair_name}: no valid 3D points after filtering.")
            continue

        ply_path = output_dir / f"{pair_name}.ply"
        write_ply(ply_path, points, colors)
        summary.append((pair_name, len(points)))
        print(f"{pair_name}: exported {len(points)} points to {ply_path}")

    if not summary:
        print("No point clouds exported. Revisit disparity parameters.")


if __name__ == "__main__":
    main()

