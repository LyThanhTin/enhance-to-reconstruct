"""Prepare a reproducible RGB multi-view subset from a 3RScan sequence.zip.

Adapted from `semantic-3d-reconstruction` and extended with contiguous-segment
selection so 20-80 view subsets retain dense multi-view overlap for COLMAP SfM.

Sampling modes:
- contiguous: selects a contiguous trajectory window (recommended when sampling
  40-80 views from a ~130-frame 3RScan sequence to preserve high view overlap).
- uniform_distance: divides cumulative camera-trajectory distance into equal bins,
  preferring sharper frames (Laplacian variance) with SHA-256 deduplication and
  minimum source-order gap.

3RScan camera poses are used strictly for sampling, visualization, and post-hoc
ground-truth evaluation alignment — NEVER supplied to COLMAP.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import re
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

POSE_RE = re.compile(r"frame-(\d+)\.pose\.txt$")
RGB_RE = re.compile(r"frame-(\d+)\.color\.jpg$")


def compute_sharpness(image: Image.Image) -> float:
    """Fast Laplacian-variance focus score on a downscaled grayscale image."""
    a = np.asarray(image.convert("L").resize((240, 135)), dtype=np.float32)
    lap = (
        -4.0 * a
        + np.roll(a, 1, 0)
        + np.roll(a, -1, 0)
        + np.roll(a, 1, 1)
        + np.roll(a, -1, 1)
    )
    return float(lap.var())


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_3rscan_sequence(
    zip_path: Path,
) -> Tuple[List[int], np.ndarray, List[bytes], List[str], np.ndarray, Dict[int, str]]:
    """Load sorted pose/RGB pairs from a 3RScan sequence.zip."""
    with zipfile.ZipFile(zip_path) as zf:
        pose_by_id: Dict[int, str] = {}
        rgb_by_id: Dict[int, str] = {}
        for name in zf.namelist():
            pm = POSE_RE.search(name)
            rm = RGB_RE.search(name)
            if pm:
                pose_by_id[int(pm.group(1))] = name
            if rm:
                rgb_by_id[int(rm.group(1))] = name

        frame_ids = sorted(set(pose_by_id) & set(rgb_by_id))
        if not frame_ids:
            raise ValueError(
                "No matching frame-XXXXXX.pose.txt and frame-XXXXXX.color.jpg pairs in ZIP."
            )

        centers: List[np.ndarray] = []
        rgb_bytes: List[bytes] = []
        hashes: List[str] = []
        sharp_scores: List[float] = []

        for fid in frame_ids:
            with zf.open(pose_by_id[fid]) as f:
                matrix = np.loadtxt(f).reshape(4, 4)
            centers.append(matrix[:3, 3])

            data = zf.read(rgb_by_id[fid])
            rgb_bytes.append(data)
            hashes.append(sha256_bytes(data))
            with Image.open(BytesIO(data)) as im:
                sharp_scores.append(compute_sharpness(im.convert("RGB")))

    return (
        frame_ids,
        np.asarray(centers, dtype=float),
        rgb_bytes,
        hashes,
        np.asarray(sharp_scores, dtype=float),
        rgb_by_id,
    )


def _choose_uniform_distance(
    frame_ids: List[int],
    cumulative_distance: np.ndarray,
    hashes: List[str],
    sharp_scores: np.ndarray,
    requested: int,
    min_frame_gap: int,
) -> Tuple[List[int], List[int]]:
    n = len(frame_ids)
    target = min(requested, n)
    selected: List[int] = []
    selected_set = set()
    selected_hashes = set()
    fallback_bins: List[int] = []

    def eligible(i: int) -> bool:
        if i in selected_set or hashes[i] in selected_hashes:
            return False
        if any(abs(i - j) < min_frame_gap for j in selected):
            return False
        return True

    def add_frame(i: int) -> None:
        selected.append(i)
        selected_set.add(i)
        selected_hashes.add(hashes[i])

    total_distance = float(cumulative_distance[-1])
    edges = np.linspace(0.0, total_distance, target + 1)

    for bin_idx in range(target):
        lo, hi = edges[bin_idx], edges[bin_idx + 1]
        if bin_idx == target - 1:
            in_bin = [i for i, d in enumerate(cumulative_distance) if lo <= d <= hi]
        else:
            in_bin = [i for i, d in enumerate(cumulative_distance) if lo <= d < hi]
        in_bin.sort(key=lambda i: (-sharp_scores[i], i))
        cand = next((i for i in in_bin if eligible(i)), None)
        if cand is None:
            midpoint = 0.5 * (lo + hi)
            valid = [i for i in range(n) if eligible(i)]
            if valid:
                cand = min(
                    valid,
                    key=lambda i: (abs(cumulative_distance[i] - midpoint), -sharp_scores[i], i),
                )
                fallback_bins.append(bin_idx)
        if cand is not None:
            add_frame(cand)

    while len(selected) < target:
        valid = [i for i in range(n) if eligible(i)]
        if not valid:
            break
        if selected:
            cand = max(
                valid,
                key=lambda i: (
                    min(abs(cumulative_distance[i] - cumulative_distance[j]) for j in selected),
                    sharp_scores[i],
                    -i,
                ),
            )
        else:
            cand = max(valid, key=lambda i: (sharp_scores[i], -i))
        add_frame(cand)

    selected.sort(key=lambda i: (cumulative_distance[i], i))
    return selected, fallback_bins


def _choose_contiguous(
    frame_ids: List[int],
    hashes: List[str],
    requested: int,
    start_index: Optional[int] = None,
) -> List[int]:
    """Select a contiguous window of unique-content frames to preserve SfM view overlap."""
    n = len(frame_ids)
    target = min(requested, n)
    if start_index is None:
        start = max(0, n - target)
    else:
        start = max(0, min(start_index, n - target))

    selected: List[int] = []
    seen_hashes = set()
    for i in range(start, n):
        if hashes[i] in seen_hashes:
            continue
        selected.append(i)
        seen_hashes.add(hashes[i])
        if len(selected) >= target:
            break
    return selected


def prepare_3rscan_dataset(
    zip_file: Path | str,
    rgb_output_dir: Path | str,
    report_dir: Path | str,
    num_frames: int = 70,
    mode: str = "contiguous",
    start_index: Optional[int] = 60,
    min_frame_gap: int = 1,
) -> pd.DataFrame:
    """Extract a documented, deduplicated RGB subset from 3RScan sequence.zip."""
    zip_path = Path(zip_file)
    rgb_dir = Path(rgb_output_dir)
    rep_dir = Path(report_dir)
    if not zip_path.is_file():
        raise FileNotFoundError(f"3RScan sequence.zip not found: {zip_path}")

    rgb_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    frame_ids, centers, rgb_bytes, hashes, sharp_scores, rgb_by_id = load_3rscan_sequence(
        zip_path
    )
    step = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    cumulative = np.r_[0.0, np.cumsum(step)]
    total_distance = float(cumulative[-1])

    fallback_bins: List[int] = []
    if mode == "contiguous":
        selected = _choose_contiguous(frame_ids, hashes, num_frames, start_index=start_index)
    elif mode == "uniform_distance":
        selected, fallback_bins = _choose_uniform_distance(
            frame_ids, cumulative, hashes, sharp_scores, num_frames, min_frame_gap
        )
    else:
        raise ValueError(f"Unsupported sampling mode: {mode}")

    # Clean previous JPG/PNG files in rgb_output_dir so conditions stay pure
    for old in list(rgb_dir.glob("*.jpg")) + list(rgb_dir.glob("*.png")):
        old.unlink()

    records = []
    for rank, idx in enumerate(selected, start=1):
        fid = frame_ids[idx]
        filename = f"{rank:03d}_frame-{fid:06d}.jpg"
        out_file = rgb_dir / filename
        out_file.write_bytes(rgb_bytes[idx])
        records.append(
            {
                "selection_rank": rank,
                "frame_id": int(fid),
                "source_order": int(idx),
                "trajectory_distance_m": float(cumulative[idx]),
                "x_m": float(centers[idx, 0]),
                "y_m": float(centers[idx, 1]),
                "z_m": float(centers[idx, 2]),
                "sharpness": float(sharp_scores[idx]),
                "source_file": rgb_by_id[fid],
                "source_sha256": hashes[idx],
                "filename": filename,
            }
        )

    df = pd.DataFrame(records)
    df.to_csv(rep_dir / "selected_frames.csv", index=False)

    # Contact sheet (rotated 270 deg for upright visual inspection; saved RGBs untouched)
    cell_w, cell_h, cols = 190, 270, 8
    rows = max(1, math.ceil(len(selected) / cols))
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (235, 235, 235))
    for j, idx in enumerate(selected):
        with Image.open(BytesIO(rgb_bytes[idx])) as src_im:
            im = src_im.convert("RGB").rotate(270, expand=True)
        im.thumbnail((180, 240))
        cell = Image.new("RGB", (cell_w, cell_h), "white")
        cell.paste(im, ((cell_w - im.width) // 2, 5))
        ImageDraw.Draw(cell).text((8, 248), f"frame {frame_ids[idx]:06d}", fill="black")
        sheet.paste(cell, ((j % cols) * cell_w, (j // cols) * cell_h))
    sheet.save(rep_dir / "selected_contact_sheet.jpg", quality=90)

    # 2D trajectory plot
    plt.figure(figsize=(8.5, 5.5))
    plt.plot(centers[:, 0], centers[:, 1], linewidth=1.0, label="All 3RScan frames")
    chosen = np.asarray(selected, dtype=int)
    plt.scatter(
        centers[chosen, 0],
        centers[chosen, 1],
        s=20,
        color="crimson",
        label=f"Selected ({len(selected)}, {mode})",
    )
    plt.xlabel("Camera center X (m)")
    plt.ylabel("Camera center Y (m)")
    plt.title("3RScan Camera Trajectory & Selected RGB Views")
    plt.axis("equal")
    plt.legend()
    plt.tight_layout()
    plt.savefig(rep_dir / "selected_trajectory_2d.png", dpi=160)
    plt.close()

    # 3D trajectory plot
    fig = plt.figure(figsize=(9.5, 7.0))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(centers[:, 0], centers[:, 1], centers[:, 2], linewidth=1.0, label="All 3RScan frames")
    ax.scatter(
        centers[chosen, 0],
        centers[chosen, 1],
        centers[chosen, 2],
        s=22,
        color="crimson",
        label=f"Selected ({len(selected)})",
    )
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title("3RScan 3D Camera Trajectory")
    ax.legend()
    plt.tight_layout()
    plt.savefig(rep_dir / "selected_trajectory_3d.png", dpi=160)
    plt.close()

    summary_text = (
        f"3RScan sequence ZIP: {zip_path}\n"
        f"Total matched pose/RGB frames: {len(frame_ids)}\n"
        f"Unique RGB contents in source: {len(set(hashes))}\n"
        f"Sampling mode: {mode} (start_index={start_index}, min_frame_gap={min_frame_gap})\n"
        f"Selected frames: {len(selected)} (frame IDs {frame_ids[selected[0]]}..{frame_ids[selected[-1]]})\n"
        f"Total trajectory length: {total_distance:.3f} m\n"
        f"Fallback bins: {len(fallback_bins)}\n"
        f"Output RGB directory: {rgb_dir}\n"
        "\nNote: 3RScan poses are used strictly for sampling, visualization, and\n"
        "post-hoc ground-truth evaluation alignment; they are never supplied to COLMAP.\n"
    )
    (rep_dir / "README_sampling.txt").write_text(summary_text, encoding="utf-8")
    print(summary_text)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare a reproducible 3RScan multi-view RGB subset for enhance2reconstruct."
    )
    parser.add_argument(
        "--zip-file",
        type=str,
        default="data/3rscan/fcf66d7b-622d-291c-86b8-7db96aebcee3/sequence.zip",
    )
    parser.add_argument("--rgb-out", type=str, default="data/original")
    parser.add_argument("--report-dir", type=str, default="data/3rscan_sampling")
    parser.add_argument("--frames", type=int, default=70)
    parser.add_argument(
        "--mode",
        choices=("contiguous", "uniform_distance"),
        default="contiguous",
    )
    parser.add_argument("--start-index", type=int, default=60)
    parser.add_argument("--min-frame-gap", type=int, default=1)
    args = parser.parse_args()

    prepare_3rscan_dataset(
        zip_file=args.zip_file,
        rgb_output_dir=args.rgb_out,
        report_dir=args.report_dir,
        num_frames=args.frames,
        mode=args.mode,
        start_index=args.start_index,
        min_frame_gap=args.min_frame_gap,
    )


if __name__ == "__main__":
    main()
