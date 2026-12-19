"""Point cloud multi-angle rendering (Matplotlib) and optional Open3D viewer."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_ply_xyz_rgb(ply_path: Path | str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    path = Path(ply_path)
    try:
        import open3d as o3d  # type: ignore

        pcd = o3d.io.read_point_cloud(str(path))
        pts = np.asarray(pcd.points, dtype=np.float64)
        cols = np.asarray(pcd.colors, dtype=np.float64) if pcd.has_colors() else None
        if pts.size > 0:
            return pts, cols
    except ImportError:
        pass

    coords = []
    colors = []
    n_vertices: Optional[int] = None
    props = []
    in_vertex = False
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if s.startswith("element vertex "):
                n_vertices = int(s.split()[2])
                in_vertex = True
            elif s.startswith("element "):
                in_vertex = False
            elif in_vertex and s.startswith("property "):
                props.append(s.split()[-1])
            elif s == "end_header":
                break

        ix = props.index("x") if "x" in props else 0
        iy = props.index("y") if "y" in props else 1
        iz = props.index("z") if "z" in props else 2
        ir = props.index("red") if "red" in props else None
        ig = props.index("green") if "green" in props else None
        ib = props.index("blue") if "blue" in props else None

        for line in f:
            if n_vertices is not None and len(coords) >= n_vertices:
                break
            parts = line.split()
            if len(parts) > max(ix, iy, iz):
                coords.append([float(parts[ix]), float(parts[iy]), float(parts[iz])])
                if ir is not None and ig is not None and ib is not None and len(parts) > max(ir, ig, ib):
                    colors.append(
                        [float(parts[ir]) / 255.0, float(parts[ig]) / 255.0, float(parts[ib]) / 255.0]
                    )
    xyz = np.asarray(coords, dtype=np.float64)
    rgb = np.asarray(colors, dtype=np.float64) if len(colors) == len(coords) and colors else None
    return xyz, rgb


def plot_pointcloud_views(
    ply_path: Path | str,
    output_path: Path | str,
    title: str = "Reconstructed 3D Point Cloud",
    max_points: int = 12000,
) -> Optional[Path]:
    """Render a 3-panel static visualization (3D perspective, Top XY, Front XZ)."""
    path = Path(ply_path)
    if not path.exists():
        return None

    xyz, rgb = _load_ply_xyz_rgb(path)
    if len(xyz) == 0:
        return None

    # Robust outlier trimming (98th percentile distance from median)
    med = np.median(xyz, axis=0)
    dist = np.linalg.norm(xyz - med, axis=1)
    keep = dist <= np.percentile(dist, 98)
    xyz = xyz[keep]
    if rgb is not None:
        rgb = rgb[keep]

    if len(xyz) > max_points:
        idx = np.linspace(0, len(xyz) - 1, max_points, dtype=int)
        xyz = xyz[idx]
        if rgb is not None:
            rgb = rgb[idx]

    c_arg = rgb if rgb is not None else "steelblue"

    fig = plt.figure(figsize=(13.5, 4.5))

    ax1 = fig.add_subplot(131, projection="3d")
    ax1.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=c_arg, s=1.2, alpha=0.75)
    ax1.set_title("3D Perspective")
    ax1.set_xlabel("X")
    ax1.set_ylabel("Y")
    ax1.set_zlabel("Z")

    ax2 = fig.add_subplot(132)
    ax2.scatter(xyz[:, 0], xyz[:, 1], c=c_arg, s=1.2, alpha=0.75)
    ax2.set_title("Top View (X-Y)")
    ax2.set_xlabel("X")
    ax2.set_ylabel("Y")
    ax2.set_aspect("equal", adjustable="datalim")

    ax3 = fig.add_subplot(133)
    ax3.scatter(xyz[:, 0], xyz[:, 2], c=c_arg, s=1.2, alpha=0.75)
    ax3.set_title("Front View (X-Z)")
    ax3.set_xlabel("X")
    ax3.set_ylabel("Z")
    ax3.set_aspect("equal", adjustable="datalim")

    fig.suptitle(f"{title} ({len(xyz)} pts shown)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def view_pointcloud_open3d(ply_path: Path | str, window_name: str = "Point Cloud") -> None:
    """Open an interactive Open3D window to inspect a PLY point cloud."""
    import open3d as o3d  # type: ignore

    pcd = o3d.io.read_point_cloud(str(ply_path))
    o3d.visualization.draw_geometries([pcd], window_name=window_name)
