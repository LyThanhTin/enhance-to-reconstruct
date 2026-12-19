"""Method C: Gamma Correction baseline for global non-linear intensity adjustment.

Convention:
    I_out = 255 * (I_in / 255) ** gamma
- gamma < 1.0 brightens dark regions
- gamma > 1.0 darkens bright regions
"""

from __future__ import annotations

import cv2
import numpy as np


def _build_gamma_lut(gamma: float) -> np.ndarray:
    if gamma <= 0:
        raise ValueError(f"gamma must be > 0, got {gamma}")
    x = np.arange(256, dtype=np.float32) / 255.0
    lut = np.clip(np.power(x, float(gamma)) * 255.0, 0, 255).astype(np.uint8)
    return lut


def apply_gamma_correction(
    image: np.ndarray,
    gamma: float = 0.65,
    color_space: str = "lab",
) -> np.ndarray:
    """Apply gamma correction via a fast 256-entry lookup table.

    Args:
        image: Input BGR or grayscale uint8 image.
        gamma: Positive exponent (< 1 brightens, > 1 darkens).
        color_space: 'lab' (adjust luminance only), 'rgb' (all channels), or 'grayscale'.
    """
    lut = _build_gamma_lut(gamma)

    if image.ndim == 2:
        return cv2.LUT(image, lut)

    cs = color_space.lower()
    if cs == "lab":
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_corr = cv2.LUT(l_ch, lut)
        return cv2.cvtColor(cv2.merge([l_corr, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    if cs == "rgb":
        return cv2.LUT(image, lut)

    if cs == "grayscale":
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        corr = cv2.LUT(gray, lut)
        return cv2.cvtColor(corr, cv2.COLOR_GRAY2BGR)

    raise ValueError(f"Unsupported color_space for gamma correction: {color_space}")
