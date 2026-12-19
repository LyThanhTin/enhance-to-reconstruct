"""Image quality assessment utilities for characterizing multi-view inputs.

Measures:
- Brightness (mean and median grayscale intensity)
- Contrast (standard deviation and RMS contrast)
- Sharpness (variance of Laplacian)
- Noise level (Immerkaer fast noise variance estimator)
- Resolution (width, height, channels)
- Local feature availability (optional SIFT keypoint count and mean response)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import cv2
import numpy as np
import pandas as pd

DEFAULT_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR/RGB image to single-channel uint8 grayscale."""
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"Unsupported image shape: {image.shape}")


def estimate_noise_immerkaer(gray: np.ndarray) -> float:
    """Estimate additive Gaussian noise std dev using Immerkaer's (1996) method.

    Uses the 3x3 Laplacian-like kernel that is insensitive to linear structures:
        [[ 1, -2,  1],
         [-2,  4, -2],
         [ 1, -2,  1]]
    """
    h, w = gray.shape[:2]
    if h < 3 or w < 3:
        return 0.0
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    conv = cv2.filter2D(gray.astype(np.float64), cv2.CV_64F, kernel)
    sigma = np.sum(np.abs(conv)) * math.sqrt(0.5 * math.pi) / (6.0 * (w - 2) * (h - 2))
    return float(sigma)


def measure_sift_features(gray: np.ndarray) -> Dict[str, float]:
    """Extract SIFT keypoints to characterize local feature availability."""
    sift = cv2.SIFT_create()
    keypoints = sift.detect(gray, None)
    if not keypoints:
        return {"sift_keypoints": 0.0, "sift_mean_response": 0.0}
    responses = [kp.response for kp in keypoints]
    return {
        "sift_keypoints": float(len(keypoints)),
        "sift_mean_response": float(np.mean(responses)),
    }


def assess_image(
    image: np.ndarray,
    compute_sift: bool = True,
) -> Dict[str, float]:
    """Compute descriptive image-quality statistics for a single image."""
    gray = to_grayscale(image)
    gray_f = gray.astype(np.float64)

    mean_intensity = float(np.mean(gray_f))
    median_intensity = float(np.median(gray_f))
    std_contrast = float(np.std(gray_f))
    # RMS contrast on normalized [0, 1] scale
    rms_contrast = float(np.std(gray_f / 255.0))
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    noise_sigma = estimate_noise_immerkaer(gray)

    h, w = gray.shape[:2]
    channels = 1 if image.ndim == 2 else int(image.shape[2])

    metrics: Dict[str, float] = {
        "width": float(w),
        "height": float(h),
        "channels": float(channels),
        "brightness_mean": mean_intensity,
        "brightness_median": median_intensity,
        "contrast_std": std_contrast,
        "contrast_rms": rms_contrast,
        "sharpness_laplacian_var": laplacian_var,
        "noise_sigma_est": noise_sigma,
    }

    if compute_sift:
        metrics.update(measure_sift_features(gray))

    return metrics


def list_images(
    directory: Path | str,
    extensions: Sequence[str] = DEFAULT_EXTENSIONS,
) -> List[Path]:
    """Return sorted list of image files in a directory."""
    dir_path = Path(directory)
    if not dir_path.exists():
        raise FileNotFoundError(f"Image directory not found: {dir_path}")
    ext_set = {e.lower() for e in extensions}
    files = [
        p for p in sorted(dir_path.iterdir())
        if p.is_file() and p.suffix.lower() in ext_set
    ]
    return files


def assess_directory(
    directory: Path | str,
    compute_sift: bool = True,
    extensions: Sequence[str] = DEFAULT_EXTENSIONS,
) -> pd.DataFrame:
    """Assess all images in a directory and return a DataFrame of per-image metrics."""
    image_paths = list_images(directory, extensions=extensions)
    rows: List[Dict[str, object]] = []
    for img_path in image_paths:
        img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise IOError(f"Failed to read image: {img_path}")
        metrics = assess_image(img, compute_sift=compute_sift)
        row: Dict[str, object] = {"filename": img_path.name}
        row.update(metrics)
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_quality(df: pd.DataFrame) -> Dict[str, float]:
    """Summarize per-image quality DataFrame into dataset-level mean statistics."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    summary: Dict[str, float] = {"num_images": float(len(df))}
    for col in numeric_cols:
        summary[f"{col}_mean"] = float(df[col].mean())
        summary[f"{col}_std"] = float(df[col].std(ddof=0))
    return summary
