"""Readers for COLMAP sparse models (binary & text) and SQLite database.

Implements standard COLMAP binary/text formats so reconstruction diagnostics,
camera poses, and 3D point clouds can be inspected without external bindings.
"""

from __future__ import annotations

import sqlite3
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

CAMERA_MODEL_IDS: Dict[int, Tuple[str, int]] = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}


@dataclass
class Camera:
    id: int
    model: str
    width: int
    height: int
    params: np.ndarray


@dataclass
class ImagePose:
    id: int
    qvec: np.ndarray          # (4,) Hamilton quaternion (qw, qx, qy, qz)
    tvec: np.ndarray          # (3,) translation
    camera_id: int
    name: str
    xys: np.ndarray           # (N, 2) 2D keypoints
    point3D_ids: np.ndarray   # (N,) associated 3D point IDs (-1 if unmatched)


@dataclass
class Point3D:
    id: int
    xyz: np.ndarray           # (3,) 3D coordinates
    rgb: np.ndarray           # (3,) uint8 color
    error: float              # Mean reprojection error (pixels)
    image_ids: np.ndarray     # (M,) observing image IDs
    point2D_idxs: np.ndarray  # (M,) 2D keypoint indices


def qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    """Convert COLMAP quaternion (qw, qx, qy, qz) to a 3x3 rotation matrix."""
    qw, qx, qy, qz = qvec
    return np.array(
        [
            [
                1 - 2 * qy**2 - 2 * qz**2,
                2 * qx * qy - 2 * qz * qw,
                2 * qx * qz + 2 * qy * qw,
            ],
            [
                2 * qx * qy + 2 * qz * qw,
                1 - 2 * qx**2 - 2 * qz**2,
                2 * qy * qz - 2 * qx * qw,
            ],
            [
                2 * qx * qz - 2 * qy * qw,
                2 * qy * qz + 2 * qx * qw,
                1 - 2 * qx**2 - 2 * qy**2,
            ],
        ],
        dtype=np.float64,
    )


def camera_center(image: ImagePose) -> np.ndarray:
    """Return 3D camera center C = -R^T * t in world coordinates."""
    R = qvec2rotmat(image.qvec)
    return -R.T @ image.tvec


def _read_next_bytes(fid, num_bytes: int, fmt: str, endian: str = "<"):
    data = fid.read(num_bytes)
    return struct.unpack(endian + fmt, data)


# -----------------------------------------------------------------------------
# Binary readers
# -----------------------------------------------------------------------------

def read_cameras_binary(path: Path | str) -> Dict[int, Camera]:
    cameras: Dict[int, Camera] = {}
    with open(path, "rb") as fid:
        num_cameras = _read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_cameras):
            props = _read_next_bytes(fid, 24, "iiQQ")
            camera_id, model_id, width, height = props
            model_name, num_params = CAMERA_MODEL_IDS[model_id]
            params = _read_next_bytes(fid, 8 * num_params, "d" * num_params)
            cameras[camera_id] = Camera(
                id=camera_id,
                model=model_name,
                width=width,
                height=height,
                params=np.array(params, dtype=np.float64),
            )
    return cameras


def read_images_binary(path: Path | str) -> Dict[int, ImagePose]:
    images: Dict[int, ImagePose] = {}
    with open(path, "rb") as fid:
        num_reg_images = _read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_reg_images):
            props = _read_next_bytes(fid, 64, "idddddddi")
            image_id = props[0]
            qvec = np.array(props[1:5], dtype=np.float64)
            tvec = np.array(props[5:8], dtype=np.float64)
            camera_id = props[8]

            name_bytes = bytearray()
            while True:
                ch = fid.read(1)
                if ch == b"\x00" or not ch:
                    break
                name_bytes.extend(ch)
            image_name = name_bytes.decode("utf-8")

            num_points2D = _read_next_bytes(fid, 8, "Q")[0]
            if num_points2D > 0:
                x_y_id_s = _read_next_bytes(
                    fid, 24 * num_points2D, "ddq" * num_points2D
                )
                xys = np.column_stack(
                    [
                        np.array(x_y_id_s[0::3], dtype=np.float64),
                        np.array(x_y_id_s[1::3], dtype=np.float64),
                    ]
                )
                point3D_ids = np.array(x_y_id_s[2::3], dtype=np.int64)
            else:
                xys = np.empty((0, 2), dtype=np.float64)
                point3D_ids = np.empty((0,), dtype=np.int64)

            images[image_id] = ImagePose(
                id=image_id,
                qvec=qvec,
                tvec=tvec,
                camera_id=camera_id,
                name=image_name,
                xys=xys,
                point3D_ids=point3D_ids,
            )
    return images


def read_points3d_binary(path: Path | str) -> Dict[int, Point3D]:
    points3D: Dict[int, Point3D] = {}
    with open(path, "rb") as fid:
        num_points = _read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_points):
            props = _read_next_bytes(fid, 43, "QdddBBBd")
            point3D_id = props[0]
            xyz = np.array(props[1:4], dtype=np.float64)
            rgb = np.array(props[4:7], dtype=np.uint8)
            error = float(props[7])
            track_length = _read_next_bytes(fid, 8, "Q")[0]
            if track_length > 0:
                track_elems = _read_next_bytes(
                    fid, 8 * track_length, "ii" * track_length
                )
                image_ids = np.array(track_elems[0::2], dtype=np.int32)
                point2D_idxs = np.array(track_elems[1::2], dtype=np.int32)
            else:
                image_ids = np.empty((0,), dtype=np.int32)
                point2D_idxs = np.empty((0,), dtype=np.int32)
            points3D[point3D_id] = Point3D(
                id=point3D_id,
                xyz=xyz,
                rgb=rgb,
                error=error,
                image_ids=image_ids,
                point2D_idxs=point2D_idxs,
            )
    return points3D


# -----------------------------------------------------------------------------
# Text readers
# -----------------------------------------------------------------------------

def read_cameras_text(path: Path | str) -> Dict[int, Camera]:
    cameras: Dict[int, Camera] = {}
    with open(path, "r", encoding="utf-8") as fid:
        for line in fid:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            elems = line.split()
            camera_id = int(elems[0])
            model = elems[1]
            width = int(elems[2])
            height = int(elems[3])
            params = np.array([float(p) for p in elems[4:]], dtype=np.float64)
            cameras[camera_id] = Camera(
                id=camera_id, model=model, width=width, height=height, params=params
            )
    return cameras


def read_images_text(path: Path | str) -> Dict[int, ImagePose]:
    images: Dict[int, ImagePose] = {}
    with open(path, "r", encoding="utf-8") as fid:
        lines = [ln.strip() for ln in fid if ln.strip() and not ln.strip().startswith("#")]
    for i in range(0, len(lines), 2):
        elems = lines[i].split()
        image_id = int(elems[0])
        qvec = np.array([float(v) for v in elems[1:5]], dtype=np.float64)
        tvec = np.array([float(v) for v in elems[5:8]], dtype=np.float64)
        camera_id = int(elems[8])
        image_name = " ".join(elems[9:])

        pts_elems = lines[i + 1].split() if i + 1 < len(lines) else []
        if pts_elems:
            xys = np.column_stack(
                [
                    np.array([float(v) for v in pts_elems[0::3]], dtype=np.float64),
                    np.array([float(v) for v in pts_elems[1::3]], dtype=np.float64),
                ]
            )
            point3D_ids = np.array([int(v) for v in pts_elems[2::3]], dtype=np.int64)
        else:
            xys = np.empty((0, 2), dtype=np.float64)
            point3D_ids = np.empty((0,), dtype=np.int64)

        images[image_id] = ImagePose(
            id=image_id,
            qvec=qvec,
            tvec=tvec,
            camera_id=camera_id,
            name=image_name,
            xys=xys,
            point3D_ids=point3D_ids,
        )
    return images


def read_points3d_text(path: Path | str) -> Dict[int, Point3D]:
    points3D: Dict[int, Point3D] = {}
    with open(path, "r", encoding="utf-8") as fid:
        for line in fid:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            elems = line.split()
            point3D_id = int(elems[0])
            xyz = np.array([float(v) for v in elems[1:4]], dtype=np.float64)
            rgb = np.array([int(v) for v in elems[4:7]], dtype=np.uint8)
            error = float(elems[7])
            track = elems[8:]
            image_ids = np.array([int(v) for v in track[0::2]], dtype=np.int32)
            point2D_idxs = np.array([int(v) for v in track[1::2]], dtype=np.int32)
            points3D[point3D_id] = Point3D(
                id=point3D_id,
                xyz=xyz,
                rgb=rgb,
                error=error,
                image_ids=image_ids,
                point2D_idxs=point2D_idxs,
            )
    return points3D


# -----------------------------------------------------------------------------
# High-level helpers
# -----------------------------------------------------------------------------

def read_model(
    model_dir: Path | str,
) -> Tuple[Dict[int, Camera], Dict[int, ImagePose], Dict[int, Point3D]]:
    """Read a COLMAP sparse model directory (auto-detecting .bin or .txt format)."""
    path = Path(model_dir)
    if (path / "cameras.bin").exists():
        return (
            read_cameras_binary(path / "cameras.bin"),
            read_images_binary(path / "images.bin"),
            read_points3d_binary(path / "points3D.bin"),
        )
    if (path / "cameras.txt").exists():
        return (
            read_cameras_text(path / "cameras.txt"),
            read_images_text(path / "images.txt"),
            read_points3d_text(path / "points3D.txt"),
        )
    raise FileNotFoundError(
        f"No COLMAP model files (cameras.bin or cameras.txt) found in {path}"
    )


def find_best_sparse_model(sparse_root: Path | str) -> Optional[Path]:
    """Find the sparse sub-model directory (e.g. sparse/0) with the most registered images."""
    root = Path(sparse_root)
    if not root.exists():
        return None

    candidates: List[Path] = []
    if (root / "cameras.bin").exists() or (root / "cameras.txt").exists():
        candidates.append(root)
    for child in sorted(root.iterdir()):
        if child.is_dir() and (
            (child / "cameras.bin").exists() or (child / "cameras.txt").exists()
        ):
            candidates.append(child)

    if not candidates:
        return None

    best_dir: Optional[Path] = None
    best_score: Tuple[int, int] = (-1, -1)
    for cand in candidates:
        try:
            _, imgs, pts = read_model(cand)
            score = (len(imgs), len(pts))
            if score > best_score:
                best_score = score
                best_dir = cand
        except Exception:
            continue
    return best_dir


def read_database_stats(db_path: Path | str) -> Dict[str, float]:
    """Read keypoint, match, and geometric-verification statistics from COLMAP database.db."""
    path = Path(db_path)
    if not path.exists():
        return {}

    conn = sqlite3.connect(str(path))
    cur = conn.cursor()
    stats: Dict[str, float] = {}
    try:
        cur.execute("SELECT COUNT(*) FROM images")
        stats["db_num_images"] = float(cur.fetchone()[0])

        cur.execute("SELECT COALESCE(SUM(rows), 0), COALESCE(AVG(rows), 0) FROM keypoints")
        total_kp, mean_kp = cur.fetchone()
        stats["db_total_keypoints"] = float(total_kp or 0)
        stats["db_mean_keypoints_per_image"] = float(mean_kp or 0)

        cur.execute("SELECT COUNT(*), COALESCE(SUM(rows), 0) FROM matches WHERE rows > 0")
        matched_pairs, total_matches = cur.fetchone()
        stats["db_matched_image_pairs"] = float(matched_pairs or 0)
        stats["db_total_raw_matches"] = float(total_matches or 0)

        cur.execute(
            "SELECT COUNT(*), COALESCE(SUM(rows), 0) FROM two_view_geometries WHERE rows > 0"
        )
        verified_pairs, total_inliers = cur.fetchone()
        stats["db_verified_image_pairs"] = float(verified_pairs or 0)
        stats["db_total_inlier_matches"] = float(total_inliers or 0)
    finally:
        conn.close()

    return stats


def export_points3d_ply(points3D: Dict[int, Point3D], ply_path: Path | str) -> Path:
    """Export COLMAP sparse 3D points to an ASCII PLY file."""
    out = Path(ply_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points3D)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        for pt in points3D.values():
            f.write(
                f"{pt.xyz[0]:.6f} {pt.xyz[1]:.6f} {pt.xyz[2]:.6f} "
                f"{int(pt.rgb[0])} {int(pt.rgb[1])} {int(pt.rgb[2])}\n"
            )
    return out
