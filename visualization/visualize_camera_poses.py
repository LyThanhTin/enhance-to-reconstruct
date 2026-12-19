"""3D visualization of registered COLMAP camera poses and sparse coverage."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reconstruction.colmap_io import camera_center, qvec2rotmat, read_model


def plot_camera_poses(
    sparse_model_dir: Path | str,
    output_path: Path | str,
    title: str = "COLMAP Registered Camera Poses",
    max_points: int = 6000,
) -> Optional[Path]:
    """Render 3D camera centers, viewing directions, and sparse points to an image."""
    model_path = Path(sparse_model_dir)
    if not model_path.exists():
        return None

    _, images, points3D = read_model(model_path)
    if not images:
        return None

    centers = np.array([camera_center(img) for img in images.values()], dtype=np.float64)
    # Camera forward direction in world coordinates is R^T * [0, 0, 1]
    forwards = np.array(
        [qvec2rotmat(img.qvec).T @ np.array([0.0, 0.0, 1.0]) for img in images.values()],
        dtype=np.float64,
    )

    fig = plt.figure(figsize=(8.0, 6.5))
    ax = fig.add_subplot(111, projection="3d")

    if points3D:
        pts_xyz = np.array([p.xyz for p in points3D.values()], dtype=np.float64)
        pts_rgb = np.array([p.rgb for p in points3D.values()], dtype=np.float64) / 255.0
        # Filter extreme outliers for clean plot bounds
        med = np.median(pts_xyz, axis=0)
        dist = np.linalg.norm(pts_xyz - med, axis=1)
        keep = dist <= np.percentile(dist, 98)
        pts_xyz = pts_xyz[keep]
        pts_rgb = pts_rgb[keep]
        if len(pts_xyz) > max_points:
            idx = np.linspace(0, len(pts_xyz) - 1, max_points, dtype=int)
            pts_xyz = pts_xyz[idx]
            pts_rgb = pts_rgb[idx]
        ax.scatter(
            pts_xyz[:, 0], pts_xyz[:, 1], pts_xyz[:, 2],
            c=pts_rgb, s=1.5, alpha=0.55, label="Sparse 3D Points"
        )

    ax.scatter(
        centers[:, 0], centers[:, 1], centers[:, 2],
        c="crimson", s=35, marker="^", label=f"Cameras ({len(centers)})"
    )

    scene_scale = float(np.linalg.norm(np.ptp(centers, axis=0))) if len(centers) > 1 else 1.0
    arrow_len = max(scene_scale * 0.08, 0.05)
    ax.quiver(
        centers[:, 0], centers[:, 1], centers[:, 2],
        forwards[:, 0], forwards[:, 1], forwards[:, 2],
        length=arrow_len, color="crimson", alpha=0.7, normalize=True
    )

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(loc="upper right")
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
