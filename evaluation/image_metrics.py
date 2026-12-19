"""Image-level evaluation metrics (quality stats, PSNR, SSIM, SIFT features).

Note: Image-level metrics characterize visual and statistical changes in the input
images. They do not, by themselves, guarantee improved 3D reconstruction.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

from preprocessing.image_quality import (
    DEFAULT_EXTENSIONS,
    assess_image,
    list_images,
    summarize_quality,
    to_grayscale,
)


def compute_psnr(reference: np.ndarray, test: np.ndarray) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB) between two uint8 images."""
    if reference.shape != test.shape:
        raise ValueError(
            f"Image shape mismatch for PSNR: {reference.shape} vs {test.shape}"
        )
    diff = reference.astype(np.float64) - test.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse == 0.0:
        return float("inf")
    return 10.0 * math.log10((255.0 ** 2) / mse)


def compute_ssim(reference: np.ndarray, test: np.ndarray) -> float:
    """Compute Structural Similarity Index (SSIM) on grayscale luminance.

    Uses scikit-image if available; otherwise uses the standard Wang et al. (2004)
    11x11 Gaussian window implementation via OpenCV.
    """
    ref_g = to_grayscale(reference)
    test_g = to_grayscale(test)
    if ref_g.shape != test_g.shape:
        raise ValueError(
            f"Image shape mismatch for SSIM: {ref_g.shape} vs {test_g.shape}"
        )

    try:
        from skimage.metrics import structural_similarity  # type: ignore

        return float(structural_similarity(ref_g, test_g, data_range=255))
    except ImportError:
        pass

    img1 = ref_g.astype(np.float64)
    img2 = test_g.astype(np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu1 = cv2.GaussianBlur(img1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(img2, (11, 11), 1.5)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(img1 * img1, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(img2 * img2, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(img1 * img2, (11, 11), 1.5) - mu1_mu2

    numerator = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = numerator / np.maximum(denominator, 1e-12)
    return float(np.mean(ssim_map))


def evaluate_image_set(
    test_dir: Path | str,
    reference_dir: Optional[Path | str] = None,
    compute_sift: bool = True,
    extensions: Sequence[str] = DEFAULT_EXTENSIONS,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Evaluate all images in `test_dir`, optionally computing PSNR/SSIM vs `reference_dir`.

    Returns:
        (per_image_df, summary_dict)
    """
    test_paths = list_images(test_dir, extensions=extensions)
    ref_root = Path(reference_dir) if reference_dir is not None else None

    rows: List[Dict[str, object]] = []
    for img_path in test_paths:
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f"Failed to read image: {img_path}")

        metrics = assess_image(img, compute_sift=compute_sift)
        if ref_root is not None:
            ref_path = ref_root / img_path.name
            if ref_path.exists():
                ref_img = cv2.imread(str(ref_path), cv2.IMREAD_COLOR)
                if ref_img is not None and ref_img.shape == img.shape:
                    psnr_val = compute_psnr(ref_img, img)
                    metrics["psnr_db"] = 100.0 if math.isinf(psnr_val) else psnr_val
                    metrics["ssim"] = compute_ssim(ref_img, img)

        row: Dict[str, object] = {"filename": img_path.name}
        row.update(metrics)
        rows.append(row)

    df = pd.DataFrame(rows)
    summary = summarize_quality(df)
    return df, summary
