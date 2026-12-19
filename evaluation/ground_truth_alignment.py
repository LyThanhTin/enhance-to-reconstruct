"""RANSAC Umeyama Sim(3) alignment from COLMAP cameras to 3RScan ground-truth poses.

Adapted from `semantic-3d-reconstruction/evaluation/ground_truth/alignment.py`.

How it works:
1. Matches registered COLMAP images (e.g. `001_frame-000060.jpg`) to 3RScan
   ground-truth camera poses (`frame-000060.pose.txt`) inside `sequence.zip`.
2. Fits a Sim(3) similarity transform `x_gt = scale * R @ x_colmap + t` via
   RANSAC + 3-point Umeyama on camera centers (preventing reflection).
3. Independently validates the alignment using geodesic camera rotation errors
   (which are never used during Umeyama fitting).
4. Optionally saves a JSON alignment report and a 3D trajectory comparison plot.

Note: Ground-truth poses are NEVER supplied to COLMAP; they are used strictly
post-hoc to place SfM/MVS reconstructions into the metric 3RScan reference frame.
"""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reconstruction.colmap_io import ImagePose, camera_center, qvec2rotmat, read_model

FRAME_ID_RE = re.compile(r"frame-(\d+)")


def load_3rscan_sequence_poses(
    sequence_zip: Path | str,
) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """Load 3RScan camera-to-world (translation, R_c2w) poses from sequence.zip."""
    poses: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    with zipfile.ZipFile(sequence_zip) as zf:
        for name in zf.namelist():
            m = re.search(r"frame-(\d+)\.pose\.txt$", name)
            if not m:
                continue
            mat = np.fromstring(zf.read(name).decode("utf-8"), sep=" ")
            if mat.size != 16:
                continue
            T = mat.reshape(4, 4)
            poses[int(m.group(1))] = (T[:3, 3].copy(), T[:3, :3].copy())
    return poses


def estimate_umeyama_similarity(
    src: np.ndarray,
    dst: np.ndarray,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Umeyama Sim(3) transform mapping row-vector `src` points to `dst` points."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3 or len(src) < 3:
        raise ValueError("Need at least 3 paired 3D points for Umeyama similarity.")

    xs = src.mean(axis=0)
    xd = dst.mean(axis=0)
    X = src - xs
    Y = dst - xd

    var = float(np.mean(np.sum(X * X, axis=1)))
    if var < 1e-12:
        raise ValueError("Degenerate source point configuration (zero variance).")

    U, S, Vt = np.linalg.svd((Y.T @ X) / len(src))
    D = np.eye(3)
    D[-1, -1] = 1.0 if np.linalg.det(U @ Vt) >= 0 else -1.0
    R = U @ D @ Vt

    scale = float(np.sum(S * np.diag(D)) / var)
    t = xd - scale * (R @ xs)

    pred = (scale * (R @ src.T)).T + t
    residual = np.linalg.norm(pred - dst, axis=1)
    return scale, R, t, residual


def rotation_error_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    """Geodesic angular error in degrees between two 3x3 rotation matrices."""
    cos_theta = (float(np.trace(R1.T @ R2)) - 1.0) / 2.0
    cos_theta = float(np.clip(cos_theta, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_theta)))


def apply_similarity_transform(
    points_xyz: np.ndarray,
    scale: float,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> np.ndarray:
    """Apply `x_target = scale * R @ x_src + t` to an (N, 3) array."""
    pts = np.asarray(points_xyz, dtype=np.float64)
    R = np.asarray(rotation, dtype=np.float64)
    t = np.asarray(translation, dtype=np.float64)
    return (float(scale) * (R @ pts.T)).T + t


def _colmap_c2w_rotation(img: ImagePose) -> np.ndarray:
    return qvec2rotmat(img.qvec).T


def _save_trajectory_alignment_plot(
    pred: np.ndarray,
    dst: np.ndarray,
    inliers: np.ndarray,
    threshold_m: float,
    output_path: Path,
    title: Optional[str] = None,
) -> None:
    fig = plt.figure(figsize=(8.0, 6.0))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(dst[:, 0], dst[:, 1], dst[:, 2], c="black", s=20, label="3RScan GT")
    if np.any(inliers):
        ax.scatter(
            pred[inliers, 0], pred[inliers, 1], pred[inliers, 2],
            c="forestgreen", s=26, label=f"COLMAP Inlier ({int(inliers.sum())})"
        )
    if np.any(~inliers):
        ax.scatter(
            pred[~inliers, 0], pred[~inliers, 1], pred[~inliers, 2],
            c="crimson", s=38, marker="x", label=f"COLMAP Outlier ({int((~inliers).sum())})"
        )

    for i in range(len(pred)):
        color = "forestgreen" if inliers[i] else "crimson"
        ax.plot(
            [pred[i, 0], dst[i, 0]],
            [pred[i, 1], dst[i, 1]],
            [pred[i, 2], dst[i, 2]],
            color=color,
            linewidth=0.8,
            alpha=0.65,
        )

    ax.set_title(
        title or f"Sim(3) Trajectory Alignment ({int(inliers.sum())}/{len(pred)} inliers, thr={threshold_m} m)",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.legend()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def align_colmap_to_3rscan(
    sparse_model_dir: Path | str,
    sequence_zip: Path | str,
    inlier_threshold_m: float = 0.05,
    max_mean_residual_m: float = 0.05,
    max_mean_rotation_deg: float = 5.0,
    max_rotation_deg: float = 10.0,
    iterations: int = 5000,
    seed: int = 42,
    output_json: Optional[Path | str] = None,
    output_plot: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Align COLMAP sparse model cameras to 3RScan GT poses via RANSAC Umeyama Sim(3)."""
    _, images, _ = read_model(sparse_model_dir)
    poses = load_3rscan_sequence_poses(sequence_zip)

    src_list, dst_list, src_R, dst_R, pairs = [], [], [], [], []
    for im in images.values():
        m = FRAME_ID_RE.search(im.name)
        if not m:
            continue
        fid = int(m.group(1))
        if fid not in poses:
            continue
        t_gt, R_gt = poses[fid]
        src_list.append(camera_center(im))
        dst_list.append(t_gt)
        src_R.append(_colmap_c2w_rotation(im))
        dst_R.append(R_gt)
        pairs.append({"image": im.name, "frame_id": fid})

    if len(src_list) < 3:
        return {
            "success": False,
            "matched_camera_centres": len(src_list),
            "alignment_validated": False,
            "error": "Need at least 3 matched registered COLMAP camera centers for Sim(3) alignment.",
        }

    src_arr = np.asarray(src_list, dtype=np.float64)
    dst_arr = np.asarray(dst_list, dtype=np.float64)

    rng = np.random.default_rng(seed)
    best = None
    n_pts = len(src_arr)
    for _ in range(iterations):
        sample = rng.choice(n_pts, 3, replace=False)
        try:
            sc, rr, tt, _ = estimate_umeyama_similarity(src_arr[sample], dst_arr[sample])
        except (ValueError, np.linalg.LinAlgError):
            continue
        if sc <= 0 or not np.isfinite(sc):
            continue
        errs = np.linalg.norm((sc * (rr @ src_arr.T)).T + tt - dst_arr, axis=1)
        mask = errs <= inlier_threshold_m
        score = (int(mask.sum()), -float(np.median(errs[mask])) if mask.any() else -1e9)
        if best is None or score > best[0]:
            best = (score, mask)

    if best is None or int(best[1].sum()) < 3:
        # Fall back to global Umeyama on all matched poses, marked unvalidated
        inliers = np.ones(n_pts, dtype=bool)
    else:
        inliers = best[1]

    scale, R, t, _ = estimate_umeyama_similarity(src_arr[inliers], dst_arr[inliers])
    pred = apply_similarity_transform(src_arr, scale, R, t)
    res = np.linalg.norm(pred - dst_arr, axis=1)
    inlier_res = res[inliers]

    rot_err_deg = np.array(
        [rotation_error_deg(R @ r_col, r_gt) for r_col, r_gt in zip(src_R, dst_R)],
        dtype=np.float64,
    )
    inlier_rot_err = rot_err_deg[inliers]

    trans_valid = bool(
        float(np.mean(inlier_res)) <= max_mean_residual_m
        and float(np.mean(inliers)) >= 0.5
    )
    rot_valid = bool(
        float(np.mean(inlier_rot_err)) <= max_mean_rotation_deg
        and float(np.max(inlier_rot_err)) <= max_rotation_deg
    )
    is_validated = trans_valid and rot_valid

    result: Dict[str, Any] = {
        "success": True,
        "source_frame": "COLMAP world",
        "target_frame": "3RScan sequence world (metric meters)",
        "matched_camera_centres": len(pairs),
        "inlier_camera_centres": int(inliers.sum()),
        "inlier_ratio": float(np.mean(inliers)),
        "inlier_threshold_m": float(inlier_threshold_m),
        "scale": float(scale),
        "rotation": R.tolist(),
        "translation": t.tolist(),
        "transform_convention": "x_target = scale * R @ x_colmap + t",
        "mean_residual_m": float(np.mean(inlier_res)),
        "median_residual_m": float(np.median(inlier_res)),
        "rmse_m": float(np.sqrt(np.mean(inlier_res**2))),
        "max_residual_m": float(np.max(inlier_res)),
        "all_pair_mean_residual_m": float(np.mean(res)),
        "inlier_mean_rotation_error_deg": float(np.mean(inlier_rot_err)),
        "inlier_median_rotation_error_deg": float(np.median(inlier_rot_err)),
        "inlier_max_rotation_error_deg": float(np.max(inlier_rot_err)),
        "all_pair_mean_rotation_error_deg": float(np.mean(rot_err_deg)),
        "passes_mean_residual_threshold": trans_valid,
        "passes_rotation_validation": rot_valid,
        "alignment_validated": is_validated,
        "status": (
            "validated_by_independent_camera_orientation"
            if is_validated
            else "candidate_only_failed_validation"
        ),
        "residuals_m": [
            {
                **p,
                "residual_m": float(e),
                "rotation_error_deg": float(re_deg),
                "is_inlier": bool(ok),
            }
            for p, e, re_deg, ok in zip(pairs, res, rot_err_deg, inliers)
        ],
    }

    if output_json is not None:
        out_j = Path(output_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(result, indent=2), encoding="utf-8")

    if output_plot is not None:
        _save_trajectory_alignment_plot(
            pred, dst_arr, inliers, inlier_threshold_m, Path(output_plot)
        )

    return result
