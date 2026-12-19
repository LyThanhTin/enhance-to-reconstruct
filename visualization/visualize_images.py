"""Side-by-side image, histogram, and SIFT keypoint comparison plots."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Optional

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def plot_image_comparison(
    images: Mapping[str, np.ndarray],
    output_path: Path | str,
    title: str = "Image Preprocessing Comparison",
    show_histograms: bool = True,
) -> Path:
    """Create a side-by-side figure comparing original, degraded, and preprocessed views."""
    names = list(images.keys())
    n = len(names)
    if n == 0:
        raise ValueError("images mapping must not be empty")

    nrows = 2 if show_histograms else 1
    fig, axes = plt.subplots(
        nrows, n, figsize=(4.2 * n, 3.6 * nrows), squeeze=False
    )

    for col, name in enumerate(names):
        img = images[name]
        rgb = _bgr_to_rgb(img)
        axes[0, col].imshow(rgb)
        axes[0, col].set_title(name, fontsize=10, fontweight="bold")
        axes[0, col].axis("off")

        if show_histograms:
            gray = (
                img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            )
            axes[1, col].hist(
                gray.ravel(), bins=64, range=(0, 255), color="steelblue", alpha=0.85
            )
            axes[1, col].set_xlim(0, 255)
            axes[1, col].set_xlabel("Intensity")
            if col == 0:
                axes[1, col].set_ylabel("Pixel Count")
            axes[1, col].grid(axis="y", linestyle="--", alpha=0.3)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_sift_keypoints_comparison(
    images: Mapping[str, np.ndarray],
    output_path: Path | str,
    max_keypoints_drawn: int = 400,
    title: str = "SIFT Keypoint Availability Comparison",
) -> Path:
    """Overlay detected SIFT keypoints on each image condition for visual inspection."""
    names = list(images.keys())
    n = len(names)
    if n == 0:
        raise ValueError("images mapping must not be empty")

    sift = cv2.SIFT_create()
    fig, axes = plt.subplots(1, n, figsize=(4.4 * n, 4.0), squeeze=False)

    for col, name in enumerate(names):
        img = images[name]
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        kps = sift.detect(gray, None)
        kps_sorted = sorted(kps, key=lambda k: k.response, reverse=True)
        drawn = cv2.drawKeypoints(
            img,
            kps_sorted[:max_keypoints_drawn],
            None,
            color=(0, 255, 0),
            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
        )
        axes[0, col].imshow(_bgr_to_rgb(drawn))
        axes[0, col].set_title(f"{name}\n({len(kps)} SIFT kps)", fontsize=10, fontweight="bold")
        axes[0, col].axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
