"""Method A: Global Histogram Equalization baseline.

Supports luminance-preserving color-space processing (LAB L-channel or YCrCb Y-channel)
as well as grayscale processing, avoiding color shifts caused by independent RGB equalization.
"""

from __future__ import annotations

import cv2
import numpy as np


def apply_histogram_equalization(
    image: np.ndarray,
    color_space: str = "lab",
) -> np.ndarray:
    """Apply global Histogram Equalization to an image.

    Args:
        image: Input BGR or grayscale uint8 image.
        color_space: One of 'lab', 'ycrcb', 'grayscale', or 'rgb'.
            'lab' (default) equalizes only the luminance L channel to preserve hue/chroma.
    """
    if image.ndim == 2:
        return cv2.equalizeHist(image)

    cs = color_space.lower()
    if cs == "lab":
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_eq = cv2.equalizeHist(l_ch)
        merged = cv2.merge([l_eq, a_ch, b_ch])
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    if cs == "ycrcb":
        ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
        y_ch, cr_ch, cb_ch = cv2.split(ycrcb)
        y_eq = cv2.equalizeHist(y_ch)
        merged = cv2.merge([y_eq, cr_ch, cb_ch])
        return cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)

    if cs == "grayscale":
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        eq = cv2.equalizeHist(gray)
        return cv2.cvtColor(eq, cv2.COLOR_GRAY2BGR)

    if cs == "rgb":
        b, g, r = cv2.split(image)
        return cv2.merge([cv2.equalizeHist(b), cv2.equalizeHist(g), cv2.equalizeHist(r)])

    raise ValueError(f"Unsupported color_space for histogram equalization: {color_space}")
