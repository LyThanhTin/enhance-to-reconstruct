"""Method B (Primary Approach): Contrast Limited Adaptive Histogram Equalization (CLAHE).

Divides the image into local tiles and performs adaptive histogram equalization
with contrast limiting to enhance local structures while suppressing excessive
noise amplification.

By default, CLAHE is applied to the L channel in CIE LAB color space to avoid
unnatural color shifts in multi-view RGB images.
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
    color_space: str = "lab",
) -> np.ndarray:
    """Apply CLAHE to a BGR or grayscale image.

    Args:
        image: Input BGR or grayscale uint8 image.
        clip_limit: Threshold for contrast limiting (higher = stronger local contrast).
        tile_grid_size: Grid size (rows, cols) for local histogram equalization.
        color_space: 'lab' (default), 'ycrcb', or 'grayscale'.
    """
    if clip_limit <= 0:
        raise ValueError(f"clip_limit must be > 0, got {clip_limit}")
    grid = (int(tile_grid_size[0]), int(tile_grid_size[1]))
    if grid[0] < 1 or grid[1] < 1:
        raise ValueError(f"tile_grid_size dimensions must be >= 1, got {grid}")

    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=grid)

    if image.ndim == 2:
        return clahe.apply(image)

    cs = color_space.lower()
    if cs == "lab":
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_enh = clahe.apply(l_ch)
        merged = cv2.merge([l_enh, a_ch, b_ch])
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    if cs == "ycrcb":
        ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
        y_ch, cr_ch, cb_ch = cv2.split(ycrcb)
        y_enh = clahe.apply(y_ch)
        merged = cv2.merge([y_enh, cr_ch, cb_ch])
        return cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)

    if cs == "grayscale":
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        enh = clahe.apply(gray)
        return cv2.cvtColor(enh, cv2.COLOR_GRAY2BGR)

    raise ValueError(f"Unsupported color_space for CLAHE: {color_space}")
