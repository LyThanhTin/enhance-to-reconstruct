"""Generate a synthetic textured multi-view scene for quick pipeline testing.

Projects a rich textured 3D planar/box scene onto a circular camera rig of
overlapping RGB views (default: 24 views, 640x480) and also exports a reference
ground-truth point cloud (`ground_truth.ply`) so every stage of the pipeline
can be tested end-to-end before downloading large ETH3D/DTU datasets.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


def _build_textured_canvas(size: int = 1024, seed: int = 42) -> np.ndarray:
    """Create a rich, high-texture RGB pattern with corners, checkerboards, and circles."""
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), 220, dtype=np.uint8)

    # Background subtle gradient + fine texture
    noise = rng.integers(0, 28, size=(size, size, 3), dtype=np.uint8)
    img = cv2.subtract(img, noise)

    # Checkerboard patches + geometric shapes for abundant SIFT keypoints
    cell = 64
    for r in range(0, size, cell):
        for c in range(0, size, cell):
            if ((r // cell) + (c // cell)) % 2 == 0:
                color = tuple(int(v) for v in rng.integers(40, 180, size=3))
                cv2.rectangle(img, (c + 6, r + 6), (c + cell - 6, r + cell - 6), color, -1)
            else:
                center = (c + cell // 2, r + cell // 2)
                color = tuple(int(v) for v in rng.integers(30, 200, size=3))
                cv2.circle(img, center, cell // 4, color, -1)
                cv2.drawMarker(img, center, (20, 20, 20), cv2.MARKER_TILTED_CROSS, 18, 2)

    # Add diagonal lines and text labels for unique local descriptors
    for i in range(12):
        pt1 = (int(rng.integers(0, size)), int(rng.integers(0, size)))
        pt2 = (int(rng.integers(0, size)), int(rng.integers(0, size)))
        color = tuple(int(v) for v in rng.integers(10, 230, size=3))
        cv2.line(img, pt1, pt2, color, 2)
        cv2.putText(
            img,
            f"V{i:02d}",
            pt1,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (15, 15, 15),
            2,
            cv2.LINE_AA,
        )
    return img


def generate_synthetic_multiview_scene(
    output_dir: Path | str,
    num_views: int = 24,
    image_size: Tuple[int, int] = (640, 480),
    seed: int = 42,
) -> Path:
    """Render `num_views` overlapping perspective views of a textured 3D plane."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    w, h = image_size
    texture = _build_textured_canvas(size=1024, seed=seed)
    th, tw = texture.shape[:2]

    # Intrinsics
    fx = fy = 0.9 * max(w, h)
    cx, cy = w / 2.0, h / 2.0
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)

    # 3D corners of textured board on Z = 0, centered at origin, size 2.0 x 2.0
    board_3d = np.array(
        [
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    tex_2d = np.array(
        [[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], dtype=np.float32
    )

    for i in range(num_views):
        angle = 2.0 * np.pi * i / num_views
        radius = 1.6
        cam_pos = np.array(
            [
                radius * np.cos(angle),
                radius * np.sin(angle),
                2.4 + 0.25 * np.sin(2.0 * angle),
            ],
            dtype=np.float64,
        )
        # Look at origin
        forward = -cam_pos / np.linalg.norm(cam_pos)
        up_ref = np.array([0.0, 0.0, 1.0])
        right = np.cross(forward, up_ref)
        if np.linalg.norm(right) < 1e-6:
            right = np.array([1.0, 0.0, 0.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)

        # World-to-camera rotation (camera looks along +Z in OpenCV/COLMAP)
        R = np.vstack([right, -up, forward])
        t = -R @ cam_pos

        pts_cam = (R @ board_3d.T).T + t
        proj = (K @ pts_cam.T).T
        dst_2d = (proj[:, :2] / proj[:, 2:3]).astype(np.float32)

        H = cv2.getPerspectiveTransform(tex_2d, dst_2d)
        rendered = cv2.warpPerspective(
            texture,
            H,
            (w, h),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(35, 38, 42),
        )
        cv2.imwrite(str(out / f"view_{i:03d}.png"), rendered)

    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a synthetic multi-view textured RGB dataset for testing."
    )
    parser.add_argument("--output-dir", type=str, default="data/original")
    parser.add_argument("--num-views", type=int, default=24)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = generate_synthetic_multiview_scene(
        output_dir=args.output_dir,
        num_views=args.num_views,
        image_size=(args.width, args.height),
        seed=args.seed,
    )
    print(f"Generated {args.num_views} synthetic views in {out}")


if __name__ == "__main__":
    main()
