"""Controlled image degradation module for multi-view experiments.

Supports:
- low_contrast: linear compression of intensity range around a midpoint
- uneven_illumination: smooth spatial illumination field (horizontal, vertical, diagonal, radial)
- gaussian_noise: controlled additive zero-mean Gaussian noise
- blur: optional Gaussian blur
- composite: sequential application of multiple degradations

All degradations preserve exact image dimensions and uint8 dtype.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np

from .image_quality import DEFAULT_EXTENSIONS, list_images


def degrade_low_contrast(
    image: np.ndarray,
    alpha: float = 0.35,
    beta: float = 80.0,
) -> np.ndarray:
    """Compress image intensity range: I_out = alpha * I_in + beta.

    Args:
        image: Input uint8 image.
        alpha: Contrast scaling factor in (0, 1). Smaller values = lower contrast.
        beta: Additive brightness offset so intensities stay in a realistic mid/dark band.
    """
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")
    out = image.astype(np.float32) * float(alpha) + float(beta)
    return np.clip(out, 0, 255).astype(np.uint8)


def degrade_uneven_illumination(
    image: np.ndarray,
    direction: str = "horizontal",
    min_gain: float = 0.35,
    max_gain: float = 1.35,
) -> np.ndarray:
    """Apply a smooth multiplicative illumination field across the image."""
    h, w = image.shape[:2]
    y_grid, x_grid = np.mgrid[0:h, 0:w].astype(np.float32)
    x_norm = x_grid / max(w - 1, 1)
    y_norm = y_grid / max(h - 1, 1)

    direction = direction.lower()
    if direction == "horizontal":
        field = x_norm
    elif direction == "vertical":
        field = y_norm
    elif direction == "diagonal":
        field = 0.5 * (x_norm + y_norm)
    elif direction == "radial":
        dist = np.sqrt((x_norm - 0.5) ** 2 + (y_norm - 0.5) ** 2)
        field = 1.0 - np.clip(dist / 0.7071, 0.0, 1.0)
    else:
        raise ValueError(f"Unsupported illumination direction: {direction}")

    gain = min_gain + (max_gain - min_gain) * field
    if image.ndim == 3:
        gain = gain[:, :, np.newaxis]

    out = image.astype(np.float32) * gain
    return np.clip(out, 0, 255).astype(np.uint8)


def degrade_gaussian_noise(
    image: np.ndarray,
    sigma: float = 25.0,
    seed: Optional[int] = 42,
) -> np.ndarray:
    """Add zero-mean Gaussian noise with standard deviation `sigma` (in [0, 255])."""
    if sigma < 0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=float(sigma), size=image.shape)
    out = image.astype(np.float32) + noise.astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def degrade_blur(
    image: np.ndarray,
    kernel_size: int = 5,
    sigma: float = 1.5,
) -> np.ndarray:
    """Apply Gaussian blur (optional condition, not primary target of CLAHE)."""
    if kernel_size % 2 == 0 or kernel_size < 1:
        raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}")
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigmaX=float(sigma))


def apply_degradation(
    image: np.ndarray,
    config: Dict[str, Any],
    image_index: int = 0,
) -> np.ndarray:
    """Apply a single or composite degradation specified by a config dictionary."""
    deg_type = str(config.get("type", "none")).lower()

    if deg_type == "none":
        return image.copy()
    if deg_type == "low_contrast":
        return degrade_low_contrast(
            image,
            alpha=float(config.get("alpha", 0.35)),
            beta=float(config.get("beta", 80.0)),
        )
    if deg_type == "uneven_illumination":
        return degrade_uneven_illumination(
            image,
            direction=str(config.get("direction", "horizontal")),
            min_gain=float(config.get("min_gain", 0.35)),
            max_gain=float(config.get("max_gain", 1.35)),
        )
    if deg_type == "gaussian_noise":
        base_seed = config.get("seed", 42)
        per_image_seed = None if base_seed is None else int(base_seed) + image_index
        return degrade_gaussian_noise(
            image,
            sigma=float(config.get("sigma", 25.0)),
            seed=per_image_seed,
        )
    if deg_type == "blur":
        return degrade_blur(
            image,
            kernel_size=int(config.get("kernel_size", 5)),
            sigma=float(config.get("sigma", 1.5)),
        )
    if deg_type == "composite":
        out = image.copy()
        for step in config.get("steps", []):
            out = apply_degradation(out, step, image_index=image_index)
        return out

    raise ValueError(f"Unknown degradation type: {deg_type}")


def degrade_directory(
    input_dir: Path | str,
    output_dir: Path | str,
    config: Dict[str, Any],
    extensions: Sequence[str] = DEFAULT_EXTENSIONS,
    max_image_size: Optional[int] = None,
) -> List[Path]:
    """Apply a controlled degradation consistently across all images in a directory.

    Preserves exact filenames and image dimensions across conditions.
    """
    in_path = Path(input_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    image_paths = list_images(in_path, extensions=extensions)
    written: List[Path] = []

    for idx, img_path in enumerate(image_paths):
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f"Failed to read image: {img_path}")

        if max_image_size is not None:
            h, w = img.shape[:2]
            scale = min(1.0, float(max_image_size) / max(h, w))
            if scale < 1.0:
                img = cv2.resize(
                    img,
                    (int(round(w * scale)), int(round(h * scale))),
                    interpolation=cv2.INTER_AREA,
                )

        degraded = apply_degradation(img, config, image_index=idx)
        dst = out_path / img_path.name
        if not cv2.imwrite(str(dst), degraded):
            raise IOError(f"Failed to write degraded image: {dst}")
        written.append(dst)

    return written
