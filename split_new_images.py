#!/usr/bin/env python3
"""
Split side-by-side stereo images into separate left/right halves.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def imread_unicode(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        raise RuntimeError(f"Empty image file: {path}")
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Failed to decode image: {path}")
    return image


def imwrite_unicode(path: Path, image: np.ndarray) -> None:
    ext = path.suffix or ".png"
    success, encoded = cv2.imencode(ext, image)
    if not success:
        raise RuntimeError(f"Failed to encode image: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded.tofile(str(path))


def split_image(path: Path, left_dir: Path, right_dir: Path) -> None:
    image = imread_unicode(path)
    height, width = image.shape[:2]
    if width < 2:
        raise RuntimeError(f"Image too narrow to split: {path}")
    mid = width // 2
    left = image[:, :mid]
    right = image[:, mid:]
    if left.size == 0 or right.size == 0:
        raise RuntimeError(f"Split produced empty halves for {path}")
    left_name = f"{path.stem}_left{path.suffix}"
    right_name = f"{path.stem}_right{path.suffix}"
    if width % 2 != 0:
        print(f"[warn] {path.name}: odd width {width}; right half gets extra column.")
    imwrite_unicode(left_dir / left_name, left)
    imwrite_unicode(right_dir / right_name, right)
    print(f"[ok] {path.name}: left {left.shape[1]} px, right {right.shape[1]} px")


def split_directory(input_dir: Path, left_dir: Path, right_dir: Path) -> None:
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    images = sorted(p for p in input_dir.iterdir() if p.suffix.lower() in exts)
    if not images:
        raise RuntimeError(f"No images found in {input_dir}")
    left_dir.mkdir(parents=True, exist_ok=True)
    right_dir.mkdir(parents=True, exist_ok=True)
    for image_path in images:
        split_image(image_path, left_dir, right_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split stereo images into left/right halves.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("picture1") / "new",
        help="Directory containing side-by-side stereo images.",
    )
    parser.add_argument(
        "--left-output",
        type=Path,
        default=None,
        help="Directory to store left halves (default: <input>/left).",
    )
    parser.add_argument(
        "--right-output",
        type=Path,
        default=None,
        help="Directory to store right halves (default: <input>/right).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = args.input.resolve()
    left_dir = args.left_output.resolve() if args.left_output else (input_dir / "left")
    right_dir = args.right_output.resolve() if args.right_output else (input_dir / "right")
    split_directory(input_dir, left_dir, right_dir)


if __name__ == "__main__":
    main()
