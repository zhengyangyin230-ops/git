import csv
import math
import sys
from pathlib import Path

DISPARITY_THRESHOLD = 20.0
INTENSITY_THRESHOLD = 230.0
TARGETS = [
    ("disparity", "_disp.png"),
    ("light_overlay_left", "_left.png"),
    ("light_overlay_right", "_right.png"),
]

def _to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _frame_name_from_index(value):
    try:
        idx = int(float(value))
    except (TypeError, ValueError):
        return None
    return f"frame_{idx:06d}"


def filter_directory(root: Path) -> tuple[int, int]:
    pose_path = root / "light_pose_estimates.csv"
    if not pose_path.exists():
        print(f"[skip] {root}: missing light_pose_estimates.csv")
        return 0, 0

    with pose_path.open(newline="") as pose_file:
        reader = csv.DictReader(pose_file)
        rows = list(reader)
        fieldnames = reader.fieldnames

    if not fieldnames:
        print(f"[skip] {root}: pose CSV has no header")
        return 0, 0

    bright_path = root / "brightness_trace.csv"
    bright_rows: list[dict[str, str]] = []
    bright_fields: list[str] | None = None
    intensity_drop_names: set[str] = set()

    if bright_path.exists():
        with bright_path.open(newline="") as bright_file:
            reader = csv.DictReader(bright_file)
            bright_rows = list(reader)
            bright_fields = reader.fieldnames
        if bright_fields and INTENSITY_THRESHOLD is not None:
            for row in bright_rows:
                frame_name = _frame_name_from_index(row.get("frame_index"))
                if not frame_name:
                    continue
                left = _to_float(row.get("left_intensity"))
                right = _to_float(row.get("right_intensity"))
                valid_pose = row.get("valid_pose")
                below_intensity = (
                    (not math.isfinite(left) or left < INTENSITY_THRESHOLD)
                    or (not math.isfinite(right) or right < INTENSITY_THRESHOLD)
                )
                invalid_pose = valid_pose not in {"1", "1.0", "true", "True"}
                if below_intensity or invalid_pose:
                    intensity_drop_names.add(frame_name)

    keep_rows: list[dict[str, str]] = []
    drop_rows: list[dict[str, str]] = []
    drop_names: set[str] = set()

    for row in rows:
        pair_name = row.get("pair_name")
        disparity = _to_float(row.get("disparity_px"))
        keep_flag = True

        if math.isfinite(disparity) and disparity <= DISPARITY_THRESHOLD:
            keep_flag = False
        if pair_name and pair_name in intensity_drop_names:
            keep_flag = False

        if keep_flag:
            keep_rows.append(row)
        else:
            drop_rows.append(row)
            if pair_name:
                drop_names.add(pair_name)

    if drop_rows:
        with pose_path.open("w", newline="") as pose_file:
            writer = csv.DictWriter(pose_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(keep_rows)

    if bright_rows and bright_fields:
        filtered_brightness = []
        for row in bright_rows:
            frame_name = _frame_name_from_index(row.get("frame_index"))
            if frame_name and frame_name in drop_names:
                continue
            filtered_brightness.append(row)
        with bright_path.open("w", newline="") as bright_file:
            writer = csv.DictWriter(bright_file, fieldnames=bright_fields)
            writer.writeheader()
            writer.writerows(filtered_brightness)

    for name in drop_names:
        for directory, suffix in TARGETS:
            path = root / directory / f"{name}{suffix}"
            if path.exists():
                path.unlink()

    print(f"{root}: kept {len(keep_rows)} frames, removed {len(drop_rows)} frames")
    return len(keep_rows), len(drop_rows)


def main(argv: list[str]) -> int:
    if not argv:
        print("usage: python filter_results.py <result_dir> [...]", file=sys.stderr)
        return 1
    for arg in argv:
        filter_directory(Path(arg))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
