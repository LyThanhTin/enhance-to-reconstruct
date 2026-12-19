"""Unified preprocessing pipeline dispatcher.

Applies a configurable sequence of preprocessing steps (e.g., none, HE, CLAHE,
Gamma Correction, Denoising, or CLAHE -> Denoising) to single images or full
multi-view image directories while preserving exact dimensions and filenames.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import cv2
import numpy as np

from .clahe import apply_clahe
from .denoising import apply_denoising
from .gamma_correction import apply_gamma_correction
from .histogram_equalization import apply_histogram_equalization
from .image_quality import DEFAULT_EXTENSIONS, list_images


def apply_single_step(image: np.ndarray, step: Dict[str, Any]) -> np.ndarray:
    """Apply one preprocessing step defined by a dictionary."""
    method = str(step.get("method", "none")).lower()

    if method == "none":
        return image.copy()

    if method == "histogram_equalization":
        return apply_histogram_equalization(
            image,
            color_space=str(step.get("color_space", "lab")),
        )

    if method == "clahe":
        grid = step.get("tile_grid_size", [8, 8])
        return apply_clahe(
            image,
            clip_limit=float(step.get("clip_limit", 2.0)),
            tile_grid_size=(int(grid[0]), int(grid[1])),
            color_space=str(step.get("color_space", "lab")),
        )

    if method == "gamma_correction":
        return apply_gamma_correction(
            image,
            gamma=float(step.get("gamma", 0.65)),
            color_space=str(step.get("color_space", "lab")),
        )

    if method == "denoising":
        return apply_denoising(
            image,
            filter_type=str(step.get("filter_type", "nlm")),
            kernel_size=int(step.get("kernel_size", 5)),
            sigma=float(step.get("sigma", 1.2)),
            h=float(step.get("h", 10.0)),
            h_color=float(step.get("h_color", 10.0)),
            template_window_size=int(step.get("template_window_size", 7)),
            search_window_size=int(step.get("search_window_size", 21)),
            bilateral_d=int(step.get("bilateral_d", 9)),
            sigma_color=float(step.get("sigma_color", 75.0)),
            sigma_space=float(step.get("sigma_space", 75.0)),
        )

    raise ValueError(f"Unknown preprocessing method: {method}")


def apply_preprocessing_steps(
    image: np.ndarray,
    steps: Sequence[Dict[str, Any]],
) -> np.ndarray:
    """Apply an ordered sequence of preprocessing steps to an image."""
    out = image.copy()
    for step in steps:
        out = apply_single_step(out, step)
    return out


def preprocess_directory(
    input_dir: Path | str,
    output_dir: Path | str,
    steps: Sequence[Dict[str, Any]],
    extensions: Sequence[str] = DEFAULT_EXTENSIONS,
) -> List[Path]:
    """Preprocess all images in `input_dir` and save to `output_dir`."""
    in_path = Path(input_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    image_paths = list_images(in_path, extensions=extensions)
    written: List[Path] = []

    for img_path in image_paths:
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f"Failed to read image: {img_path}")
        processed = apply_preprocessing_steps(img, steps)
        if processed.shape[:2] != img.shape[:2]:
            raise RuntimeError(
                f"Preprocessing altered image dimensions for {img_path.name}: "
                f"{img.shape[:2]} -> {processed.shape[:2]}"
            )
        dst = out_path / img_path.name
        if not cv2.imwrite(str(dst), processed):
            raise IOError(f"Failed to write preprocessed image: {dst}")
        written.append(dst)

    return written
