"""Method D: Denoising methods (Gaussian, Median, Bilateral, Non-Local Means).

Denoising should be evaluated carefully in SfM pipelines because excessive
smoothing can attenuate fine corners, edges, and textures needed for SIFT matching.
"""

from __future__ import annotations

import cv2
import numpy as np


def apply_denoising(
    image: np.ndarray,
    filter_type: str = "nlm",
    kernel_size: int = 5,
    sigma: float = 1.2,
    h: float = 10.0,
    h_color: float = 10.0,
    template_window_size: int = 7,
    search_window_size: int = 21,
    bilateral_d: int = 9,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
) -> np.ndarray:
    """Apply a selected denoising filter to a BGR or grayscale image."""
    ft = filter_type.lower()

    if ft == "gaussian":
        if kernel_size % 2 == 0 or kernel_size < 1:
            raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}")
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigmaX=float(sigma))

    if ft == "median":
        if kernel_size % 2 == 0 or kernel_size < 1:
            raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}")
        return cv2.medianBlur(image, kernel_size)

    if ft == "bilateral":
        return cv2.bilateralFilter(
            image,
            d=int(bilateral_d),
            sigmaColor=float(sigma_color),
            sigmaSpace=float(sigma_space),
        )

    if ft == "nlm":
        if image.ndim == 2:
            return cv2.fastNlMeansDenoising(
                image,
                None,
                h=float(h),
                templateWindowSize=int(template_window_size),
                searchWindowSize=int(search_window_size),
            )
        return cv2.fastNlMeansDenoisingColored(
            image,
            None,
            h=float(h),
            hColor=float(h_color),
            templateWindowSize=int(template_window_size),
            searchWindowSize=int(search_window_size),
        )

    raise ValueError(f"Unsupported denoising filter_type: {filter_type}")
