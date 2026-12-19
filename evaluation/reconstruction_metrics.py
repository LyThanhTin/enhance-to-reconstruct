"""Reconstruction-level diagnostics and ground-truth geometric evaluation.

Separates:
- COLMAP reconstruction diagnostics (registered views, sparse 3D points,
  reprojection error, track length, observations, keypoint/match counts).
- Geometric evaluation against reference geometry (point-to-point distance,
  Chamfer distance, precision, recall, F-score/completeness at threshold).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
from scipy.spatial import cKDTree

from reconstruction.colmap_io import read_database_stats, read_model


def evaluate_colmap_reconstruction(
    sparse_model_dir: Optional[Path | str],
    total_input_images: int,
    db_path: Optional[Path | str] = None,
) -> Dict[str, float]:
    """Compute standard COLMAP SfM diagnostics for one experimental run."""
    metrics: Dict[str, float] = {
        "num_input_images": float(total_input_images),
        "reconstruction_success": 0.0,
        "num_registered_images": 0.0,
        "registration_rate_pct": 0.0,
        "num_sparse_points": 0.0,
        "mean_reprojection_error": float("nan"),
        "median_reprojection_error": float("nan"),
        "total_observations": 0.0,
        "mean_track_length": float("nan"),
        "mean_observations_per_image": 0.0,
    }

    if db_path is not None and Path(db_path).exists():
        metrics.update(read_database_stats(db_path))

    if sparse_model_dir is None or not Path(sparse_model_dir).exists():
        return metrics

    try:
        _, images, points3D = read_model(sparse_model_dir)
    except Exception:
        return metrics

    num_reg = len(images)
    num_pts = len(points3D)
    reg_rate = (100.0 * num_reg / total_input_images) if total_input_images > 0 else 0.0

    errors = [pt.error for pt in points3D.values()]
    track_lengths = [len(pt.image_ids) for pt in points3D.values()]
    total_obs = int(sum(track_lengths))

    metrics.update(
        {
            "reconstruction_success": 1.0 if num_reg > 0 else 0.0,
            "num_registered_images": float(num_reg),
            "registration_rate_pct": float(reg_rate),
            "num_sparse_points": float(num_pts),
            "mean_reprojection_error": float(np.mean(errors)) if errors else float("nan"),
            "median_reprojection_error": float(np.median(errors)) if errors else float("nan"),
            "total_observations": float(total_obs),
            "mean_track_length": float(np.mean(track_lengths)) if track_lengths else float("nan"),
            "mean_observations_per_image": float(total_obs / num_reg) if num_reg > 0 else 0.0,
        }
    )
    return metrics


def _load_point_cloud_xyz(ply_path: Path | str) -> np.ndarray:
    """Load Nx3 XYZ vertex coordinates from a PLY file.

    Honors `element vertex N` in ASCII PLY headers so annotated mesh PLY files
    (such as 3RScan's `labels.instances.annotated.v2.ply` containing both
    vertices and faces) parse only vertex coordinates accurately even when
    Open3D is not installed.
    """
    path = Path(ply_path)
    if not path.exists():
        raise FileNotFoundError(f"Point cloud not found: {path}")

    # Fast ASCII PLY reader that respects `element vertex N` and property indices
    with open(path, "rb") as fb:
        first_chunk = fb.read(512)
    if b"format ascii" in first_chunk:
        coords = []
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
            max_idx = max(ix, iy, iz)

            for line in f:
                if n_vertices is not None and len(coords) >= n_vertices:
                    break
                parts = line.split()
                if len(parts) > max_idx:
                    coords.append([float(parts[ix]), float(parts[iy]), float(parts[iz])])
        return np.asarray(coords, dtype=np.float64)

    # Native binary little-endian PLY reader (handles COLMAP fused.ply without requiring Open3D)
    if b"format binary_little_endian" in first_chunk:
        with open(path, "rb") as fb:
            n_vertices_b: Optional[int] = None
            props_b = []
            in_vertex_b = False
            while True:
                raw_line = fb.readline()
                if not raw_line:
                    break
                s = raw_line.decode("ascii", errors="ignore").strip()
                if s.startswith("element vertex "):
                    n_vertices_b = int(s.split()[2])
                    in_vertex_b = True
                elif s.startswith("element "):
                    in_vertex_b = False
                elif in_vertex_b and s.startswith("property "):
                    parts = s.split()
                    if len(parts) >= 3 and parts[1] != "list":
                        props_b.append((parts[1], parts[2]))
                elif s == "end_header":
                    break

            np_type_map = {
                "float": "<f4",
                "float32": "<f4",
                "double": "<f8",
                "float64": "<f8",
                "uchar": "u1",
                "uint8": "u1",
                "char": "i1",
                "int8": "i1",
                "ushort": "<u2",
                "uint16": "<u2",
                "short": "<i2",
                "int16": "<i2",
                "int": "<i4",
                "int32": "<i4",
                "uint": "<u4",
                "uint32": "<u4",
            }
            if n_vertices_b and props_b and all(t in np_type_map for t, _ in props_b):
                dt = np.dtype([(name, np_type_map[t]) for t, name in props_b])
                raw = fb.read(n_vertices_b * dt.itemsize)
                arr = np.frombuffer(raw, dtype=dt, count=n_vertices_b)
                return np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float64)

    try:
        import open3d as o3d  # type: ignore

        pcd = o3d.io.read_point_cloud(str(path))
        pts = np.asarray(pcd.points, dtype=np.float64)
        if pts.size > 0:
            return pts
    except ImportError:
        pass

    raise RuntimeError(
        f"Binary PLY '{path}' could not be parsed; install open3d or export ASCII PLY."
    )


def _align_icp_if_available(
    source_xyz: np.ndarray,
    target_xyz: np.ndarray,
    max_correspondence_distance: float = 0.2,
) -> np.ndarray:
    """Align reconstructed point cloud to reference via centroid+scale normalization and ICP."""
    # Coarse similarity alignment (centroid & RMS radius) to handle SfM scale ambiguity
    src_center = np.mean(source_xyz, axis=0)
    tgt_center = np.mean(target_xyz, axis=0)
    src_centered = source_xyz - src_center
    tgt_centered = target_xyz - tgt_center

    src_scale = float(np.sqrt(np.mean(np.sum(src_centered**2, axis=1)))) + 1e-12
    tgt_scale = float(np.sqrt(np.mean(np.sum(tgt_centered**2, axis=1)))) + 1e-12
    aligned = src_centered * (tgt_scale / src_scale) + tgt_center

    try:
        import open3d as o3d  # type: ignore

        src_pcd = o3d.geometry.PointCloud()
        src_pcd.points = o3d.utility.Vector3dVector(aligned)
        tgt_pcd = o3d.geometry.PointCloud()
        tgt_pcd.points = o3d.utility.Vector3dVector(target_xyz)

        reg = o3d.pipelines.registration.registration_icp(
            src_pcd,
            tgt_pcd,
            max_correspondence_distance,
            np.eye(4),
            o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=True),
        )
        if np.isfinite(reg.transformation).all():
            src_pcd.transform(reg.transformation)
            transformed = np.asarray(src_pcd.points, dtype=np.float64)
            if np.isfinite(transformed).all():
                return transformed
        return aligned
    except ImportError:
        return aligned


def evaluate_geometric_accuracy(
    reconstructed_ply: Path | str,
    ground_truth_ply: Path | str,
    threshold: float = 0.05,
    icp_max_distance: float = 0.2,
    align: bool = True,
    sim3_transform: Optional[Dict[str, object]] = None,
) -> Dict[str, float]:
    """Compare a reconstructed point cloud against reference ground-truth geometry.

    If `sim3_transform` (dict containing `scale`, `rotation`, `translation`, e.g.
    from `align_colmap_to_3rscan`) is provided, it is applied directly so the
    reconstruction is evaluated in the exact metric ground-truth coordinate frame.

    Metrics:
    - geom_accuracy_mean_dist: mean nearest-neighbor distance (reconstruction -> GT)
    - geom_completeness_mean_dist: mean nearest-neighbor distance (GT -> reconstruction)
    - geom_chamfer_distance: accuracy_mean_dist + completeness_mean_dist (L1 Chamfer)
    - geom_chamfer_distance_sq: mean(d_sr^2) + mean(d_rs^2) (squared Chamfer)
    - geom_precision: fraction of reconstructed points within `threshold` of GT
    - geom_recall_completeness: fraction of GT points within `threshold` of reconstruction
    - geom_fscore: harmonic mean of precision and recall
    """
    rec_xyz = _load_point_cloud_xyz(reconstructed_ply)
    gt_xyz = _load_point_cloud_xyz(ground_truth_ply)

    rec_xyz = rec_xyz[np.isfinite(rec_xyz).all(axis=1)]
    gt_xyz = gt_xyz[np.isfinite(gt_xyz).all(axis=1)]

    if len(rec_xyz) == 0 or len(gt_xyz) == 0:
        return {
            "geom_accuracy_mean_dist": float("nan"),
            "geom_completeness_mean_dist": float("nan"),
            "geom_chamfer_distance": float("nan"),
            "geom_chamfer_distance_sq": float("nan"),
            "geom_precision": 0.0,
            "geom_recall_completeness": 0.0,
            "geom_fscore": 0.0,
        }

    if sim3_transform is not None and sim3_transform.get("success", False):
        scale = float(sim3_transform["scale"])
        R = np.asarray(sim3_transform["rotation"], dtype=np.float64)
        t = np.asarray(sim3_transform["translation"], dtype=np.float64)
        rec_xyz = (scale * (R @ rec_xyz.T)).T + t
    elif align:
        rec_xyz = _align_icp_if_available(rec_xyz, gt_xyz, icp_max_distance)

    rec_xyz = rec_xyz[np.isfinite(rec_xyz).all(axis=1)]
    if len(rec_xyz) == 0:
        return {
            "geom_accuracy_mean_dist": float("nan"),
            "geom_completeness_mean_dist": float("nan"),
            "geom_chamfer_distance": float("nan"),
            "geom_chamfer_distance_sq": float("nan"),
            "geom_precision": 0.0,
            "geom_recall_completeness": 0.0,
            "geom_fscore": 0.0,
        }

    gt_tree = cKDTree(gt_xyz)
    rec_tree = cKDTree(rec_xyz)

    d_rec_to_gt, _ = gt_tree.query(rec_xyz, k=1)
    d_gt_to_rec, _ = rec_tree.query(gt_xyz, k=1)

    acc = float(np.mean(d_rec_to_gt))
    comp = float(np.mean(d_gt_to_rec))
    chamfer = acc + comp
    chamfer_sq = float(np.mean(d_rec_to_gt**2) + np.mean(d_gt_to_rec**2))

    precision = float(np.mean(d_rec_to_gt <= threshold))
    recall = float(np.mean(d_gt_to_rec <= threshold))
    fscore = (
        (2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "geom_accuracy_mean_dist": acc,
        "geom_completeness_mean_dist": comp,
        "geom_chamfer_distance": chamfer,
        "geom_chamfer_distance_sq": chamfer_sq,
        "geom_precision": precision,
        "geom_recall_completeness": recall,
        "geom_fscore": fscore,
    }
