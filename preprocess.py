#!/usr/bin/env python3
"""
Stereo image preprocessing pipeline for low-light (underwater-like) scenes.

The script performs the following steps:
1. Load stereo image pairs from the given dataset root.
2. Undistort and rectify both views using provided calibration parameters.
3. Apply white balance and CLAHE-based contrast enhancement tuned for dim lighting.
4. Save the processed images and export the rectification metadata for downstream use.

Usage example:
    python preprocess.py --dataset 60120 --output 60120/preprocessed

Dependencies:
    - OpenCV (cv2)
    - NumPy
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple

import cv2
import numpy as np


# Hard-coded calibration parameters taken from the provided MATLAB calibration output.
CAMERA_MATRIX_LEFT = np.array(
    [
        [704.6015, 0.0, 639.2008],
        [0.0, 705.0835, 346.8755],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

DIST_COEFFS_LEFT = np.array(
    [-0.1728, 0.0265, 0.0004, 0.0002, 0.0],
    dtype=np.float64,
)

CAMERA_MATRIX_RIGHT = np.array(
    [
        [704.0656, 0.0, 689.6998],
        [0.0, 704.2111, 376.2891],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

DIST_COEFFS_RIGHT = np.array(
    [-0.1775, 0.0294, -0.0003, 0.0002, 0.0],
    dtype=np.float64,
)

ROTATION = np.array(
    [
        [0.9999, 0.0, -0.0128],
        [0.0, 1.0, -0.0024],
        [0.0128, 0.0024, 0.9999],
    ],
    dtype=np.float64,
)

TRANSLATION = np.array([-0.1196, 0.0001, -0.0003], dtype=np.float64)

def imread_unicode(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """Load image from a unicode path using OpenCV."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except (FileNotFoundError, OSError):
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def imwrite_unicode(path: Path, image: np.ndarray) -> None:
    """Write an image to disk with unicode path support."""
    ext = path.suffix or ".png"
    success, encoded = cv2.imencode(ext, image)
    if not success:
        raise RuntimeError(f"Failed to encode image for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded.tofile(str(path))


@dataclass(frozen=True)
class RectificationMaps:
    """Container for rectification maps and projection matrices."""

    left_map_1: np.ndarray
    left_map_2: np.ndarray
    right_map_1: np.ndarray
    right_map_2: np.ndarray
    R1: np.ndarray
    R2: np.ndarray
    P1: np.ndarray
    P2: np.ndarray
    Q: np.ndarray


def build_rectification_maps(image_size: Tuple[int, int]) -> RectificationMaps:
    """
    Pre-compute undistort/rectify maps for the stereo rig.

    Args:
        image_size: (width, height) of the input images.

    Returns:
        RectificationMaps with OpenCV remapping matrices.
    """
    width, height = image_size
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        CAMERA_MATRIX_LEFT,
        DIST_COEFFS_LEFT,
        CAMERA_MATRIX_RIGHT,
        DIST_COEFFS_RIGHT,
        (width, height),
        ROTATION,
        TRANSLATION,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=0,
    )

    left_map_1, left_map_2 = cv2.initUndistortRectifyMap(
        CAMERA_MATRIX_LEFT, DIST_COEFFS_LEFT, R1, P1, (width, height), cv2.CV_32FC1
    )
    right_map_1, right_map_2 = cv2.initUndistortRectifyMap(
        CAMERA_MATRIX_RIGHT, DIST_COEFFS_RIGHT, R2, P2, (width, height), cv2.CV_32FC1
    )

    return RectificationMaps(
        left_map_1=left_map_1,
        left_map_2=left_map_2,
        right_map_1=right_map_1,
        right_map_2=right_map_2,
        R1=R1,
        R2=R2,
        P1=P1,
        P2=P2,
        Q=Q,
    )


def enhance_low_light(image: np.ndarray, clahe_clip: float = 2.0, gamma: float = 0.9) -> np.ndarray:
    """
    Improve visibility for low-light (underwater-like) imagery.

    - Apply CLAHE on the luminance channel to boost local contrast.
    - Perform simple gray-world white balance to reduce color cast.
    - Apply gamma correction to brighten the image slightly.
    """
    # White balance via gray-world assumption.
    balanced = gray_world_white_balance(image)

    # CLAHE on luminance channel.
    lab = cv2.cvtColor(balanced, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
    l_channel = clahe.apply(l_channel)
    lab = cv2.merge((l_channel, a_channel, b_channel))
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # Gamma correction (<1 brightens the image).
    gamma = np.clip(gamma, 0.3, 3.0)
    inv_gamma = 1.0 / gamma
    table = np.array([(i / 255.0) ** inv_gamma * 255.0 for i in range(256)]).astype(
        np.uint8
    )
    return cv2.LUT(enhanced, table)


def gray_world_white_balance(image: np.ndarray) -> np.ndarray:
    """
    Perform a simple gray-world white balance.

    The method rescales each color channel so that all three averages converge,
    mitigating the dominant tint typical of underwater scenes.
    """
    balanced = image.astype(np.float32)
    avg_bgr = balanced.mean(axis=(0, 1))
    gray_value = avg_bgr.mean()
    scale = gray_value / (avg_bgr + 1e-6)
    balanced *= scale
    return np.clip(balanced, 0, 255).astype(np.uint8)


def load_image_pairs(left_dir: Path, right_dir: Path) -> List[Tuple[Path, Path]]:
    """
    Pair up left/right images by sorting their filenames.

    Raises:
        ValueError: if the number of left and right images differs.
    """
    left_images = sorted(p for p in left_dir.glob("*.png") if p.is_file())
    right_images = sorted(p for p in right_dir.glob("*.png") if p.is_file())

    if len(left_images) != len(right_images):
        raise ValueError(
            f"Mismatched number of images: {len(left_images)} left vs {len(right_images)} right."
        )

    return list(zip(left_images, right_images))


def preprocess_pair(
    left_image: np.ndarray,
    right_image: np.ndarray,
    maps: RectificationMaps,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply rectification and low-light enhancement to a stereo pair.
    """
    left_rectified = cv2.remap(
        left_image, maps.left_map_1, maps.left_map_2, interpolation=cv2.INTER_LINEAR
    )
    right_rectified = cv2.remap(
        right_image, maps.right_map_1, maps.right_map_2, interpolation=cv2.INTER_LINEAR
    )

    left_enhanced = enhance_low_light(left_rectified)
    right_enhanced = enhance_low_light(right_rectified)
    return left_enhanced, right_enhanced


def save_rectification_metadata(output_dir: Path, maps: RectificationMaps) -> None:
    """
    Persist rectification matrices for later use (e.g., depth computation).
    """
    metadata_path = output_dir / "rectification_parameters.npz"
    np.savez(
        metadata_path,
        R1=maps.R1,
        R2=maps.R2,
        P1=maps.P1,
        P2=maps.P2,
        Q=maps.Q,
        camera_matrix_left=CAMERA_MATRIX_LEFT,
        dist_coeffs_left=DIST_COEFFS_LEFT,
        camera_matrix_right=CAMERA_MATRIX_RIGHT,
        dist_coeffs_right=DIST_COEFFS_RIGHT,
        rotation=ROTATION,
        translation=TRANSLATION,
    )


def iter_image_pairs(paths: Iterable[Tuple[Path, Path]]) -> Iterable[Tuple[Path, Path, np.ndarray, np.ndarray]]:
    """
    Generator yielding path/image tuples for all stereo pairs.
    """
    for left_path, right_path in paths:
        left_img = imread_unicode(left_path, cv2.IMREAD_COLOR)
        right_img = imread_unicode(right_path, cv2.IMREAD_COLOR)
        if left_img is None or right_img is None:
            raise RuntimeError(f"Failed to load stereo pair: {left_path} / {right_path}")
        yield left_path, right_path, left_img, right_img


def run_preprocessing(dataset_dir: Path, output_dir: Path, overwrite: bool) -> None:
    left_dir = dataset_dir / "left"
    right_dir = dataset_dir / "right"

    if not left_dir.exists() or not right_dir.exists():
        raise FileNotFoundError(
            f"Expected 'left' and 'right' directories inside dataset root: {dataset_dir}"
        )

    output_left = output_dir / "left"
    output_right = output_dir / "right"
    output_left.mkdir(parents=True, exist_ok=True)
    output_right.mkdir(parents=True, exist_ok=True)

    # Inspect the first image to obtain the size for rectification.
    pair_paths = load_image_pairs(left_dir, right_dir)
    if not pair_paths:
        raise RuntimeError("No stereo image pairs found.")

    sample_left = imread_unicode(pair_paths[0][0], cv2.IMREAD_COLOR)
    if sample_left is None:
        raise RuntimeError(f"Failed to load sample image: {pair_paths[0][0]}")

    image_size = (sample_left.shape[1], sample_left.shape[0])
    rect_maps = build_rectification_maps(image_size)

    for left_path, right_path, left_img, right_img in iter_image_pairs(pair_paths):
        left_processed, right_processed = preprocess_pair(left_img, right_img, rect_maps)


        left_output_path = output_left / left_path.name.replace("_left", "_rectified_left")
        right_output_path = output_right / right_path.name.replace("_right", "_rectified_right")

        if not overwrite and left_output_path.exists():
            print(f"Skipping existing file: {left_output_path}")
        else:
            imwrite_unicode(left_output_path, left_processed)

        if not overwrite and right_output_path.exists():
            print(f"Skipping existing file: {right_output_path}")
        else:
            imwrite_unicode(right_output_path, right_processed)

    save_rectification_metadata(output_dir, rect_maps)
    print(f"Preprocessing complete. Results saved to: {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stereo preprocessing for dim underwater-like imagery.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("60120"),
        help="Path to the dataset root containing 'left' and 'right' folders.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("60120") / "preprocessed",
        help="Directory to store rectified and enhanced images.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_dir = args.dataset if args.dataset.is_absolute() else (Path.cwd() / args.dataset)
    output_dir = args.output if args.output.is_absolute() else (Path.cwd() / args.output)
    run_preprocessing(dataset_dir, output_dir, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
