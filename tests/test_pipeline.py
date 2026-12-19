"""Unit and integration tests for the enhance2reconstruct pipeline."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml

from evaluation.experiment_analysis import (
    plot_clahe_heatmap,
    plot_experiment_bars,
    save_summary_tables,
)
from evaluation.ground_truth_alignment import (
    align_colmap_to_3rscan,
    apply_similarity_transform,
    estimate_umeyama_similarity,
)
from evaluation.image_metrics import compute_psnr, compute_ssim, evaluate_image_set
from evaluation.reconstruction_metrics import (
    evaluate_colmap_reconstruction,
    evaluate_geometric_accuracy,
)
from experiments.run_experiments import run_all_experiments
from preprocessing.clahe import apply_clahe
from preprocessing.denoising import apply_denoising
from preprocessing.gamma_correction import apply_gamma_correction
from preprocessing.histogram_equalization import apply_histogram_equalization
from preprocessing.image_degradation import (
    apply_degradation,
    degrade_gaussian_noise,
    degrade_low_contrast,
    degrade_uneven_illumination,
)
from preprocessing.image_quality import assess_image
from preprocessing.pipeline import apply_preprocessing_steps
from reconstruction.colmap_io import (
    Point3D,
    export_points3d_ply,
    read_database_stats,
    read_model,
)
from scripts.generate_synthetic_scene import generate_synthetic_multiview_scene
from visualization.visualize_camera_poses import plot_camera_poses
from visualization.visualize_images import (
    plot_image_comparison,
    plot_sift_keypoints_comparison,
)
from visualization.visualize_pointcloud import plot_pointcloud_views


def _make_textured_image(h: int = 160, w: int = 200) -> np.ndarray:
    rng = np.random.default_rng(123)
    img = rng.integers(30, 225, size=(h, w, 3), dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (90, 90), (240, 240, 240), -1)
    cv2.circle(img, (140, 100), 30, (20, 40, 200), -1)
    cv2.line(img, (10, 140), (190, 10), (10, 220, 20), 3)
    return img


class TestPreprocessingAndQuality(unittest.TestCase):
    def setUp(self) -> None:
        self.img = _make_textured_image()

    def test_image_quality_metrics(self) -> None:
        metrics = assess_image(self.img, compute_sift=True)
        self.assertEqual(metrics["width"], 200.0)
        self.assertEqual(metrics["height"], 160.0)
        self.assertGreater(metrics["contrast_std"], 0.0)
        self.assertGreater(metrics["sharpness_laplacian_var"], 0.0)
        self.assertIn("sift_keypoints", metrics)

    def test_degradations_preserve_shape_and_effect(self) -> None:
        low_c = degrade_low_contrast(self.img, alpha=0.3, beta=85.0)
        self.assertEqual(low_c.shape, self.img.shape)
        self.assertLess(
            assess_image(low_c, compute_sift=False)["contrast_std"],
            assess_image(self.img, compute_sift=False)["contrast_std"],
        )

        uneven = degrade_uneven_illumination(self.img, direction="horizontal")
        self.assertEqual(uneven.shape, self.img.shape)

        noisy = degrade_gaussian_noise(self.img, sigma=25.0, seed=42)
        self.assertEqual(noisy.shape, self.img.shape)
        self.assertGreater(
            assess_image(noisy, compute_sift=False)["noise_sigma_est"],
            assess_image(self.img, compute_sift=False)["noise_sigma_est"],
        )

        composite = apply_degradation(
            self.img,
            {
                "type": "composite",
                "steps": [
                    {"type": "low_contrast", "alpha": 0.4, "beta": 75.0},
                    {"type": "gaussian_noise", "sigma": 15.0, "seed": 7},
                ],
            },
        )
        self.assertEqual(composite.shape, self.img.shape)

    def test_preprocessing_methods(self) -> None:
        low_c = degrade_low_contrast(self.img, alpha=0.35, beta=80.0)
        base_contrast = assess_image(low_c, compute_sift=False)["contrast_std"]

        he = apply_histogram_equalization(low_c, color_space="lab")
        clahe = apply_clahe(low_c, clip_limit=2.0, tile_grid_size=(8, 8), color_space="lab")
        gamma = apply_gamma_correction(low_c, gamma=0.65, color_space="lab")

        for out in (he, clahe, gamma):
            self.assertEqual(out.shape, low_c.shape)
            self.assertEqual(out.dtype, np.uint8)

        self.assertGreater(assess_image(clahe, compute_sift=False)["contrast_std"], base_contrast)
        self.assertGreater(assess_image(he, compute_sift=False)["contrast_std"], base_contrast)

        noisy = degrade_gaussian_noise(self.img, sigma=25.0, seed=42)
        for ft in ("gaussian", "median", "bilateral", "nlm"):
            den = apply_denoising(noisy, filter_type=ft)
            self.assertEqual(den.shape, noisy.shape)

        chained = apply_preprocessing_steps(
            noisy,
            [
                {"method": "clahe", "clip_limit": 2.0, "tile_grid_size": [8, 8]},
                {"method": "denoising", "filter_type": "gaussian", "kernel_size": 3, "sigma": 0.8},
            ],
        )
        self.assertEqual(chained.shape, noisy.shape)

    def test_psnr_and_ssim(self) -> None:
        self.assertTrue(np.isinf(compute_psnr(self.img, self.img)))
        self.assertAlmostEqual(compute_ssim(self.img, self.img), 1.0, places=4)

        noisy = degrade_gaussian_noise(self.img, sigma=20.0, seed=1)
        psnr = compute_psnr(self.img, noisy)
        ssim = compute_ssim(self.img, noisy)
        self.assertGreater(psnr, 10.0)
        self.assertLess(psnr, 40.0)
        self.assertGreater(ssim, 0.0)
        self.assertLess(ssim, 1.0)


class TestColmapIOAndReconstructionMetrics(unittest.TestCase):
    def test_text_model_parsing_and_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "sparse" / "0"
            model_dir.mkdir(parents=True)

            (model_dir / "cameras.txt").write_text(
                "# Camera list\n1 SIMPLE_RADIAL 640 480 500.0 320.0 240.0 0.0\n",
                encoding="utf-8",
            )
            (model_dir / "images.txt").write_text(
                "# Image list\n"
                "1 1 0 0 0 0 0 2 1 view_000.png\n"
                "100.0 120.0 1 200.0 220.0 2\n"
                "2 1 0 0 0 1 0 2 1 view_001.png\n"
                "110.0 120.0 1 210.0 220.0 2\n",
                encoding="utf-8",
            )
            (model_dir / "points3D.txt").write_text(
                "# 3D points\n"
                "1 0.1 0.2 0.3 255 0 0 0.45 1 0 2 0\n"
                "2 0.5 0.6 0.7 0 255 0 0.55 1 1 2 1\n",
                encoding="utf-8",
            )

            # Minimal SQLite database.db
            db_path = Path(tmp) / "database.db"
            conn = sqlite3.connect(str(db_path))
            conn.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY)")
            conn.execute("CREATE TABLE keypoints (image_id INTEGER, rows INTEGER)")
            conn.execute("CREATE TABLE matches (pair_id INTEGER, rows INTEGER)")
            conn.execute("CREATE TABLE two_view_geometries (pair_id INTEGER, rows INTEGER)")
            conn.execute("INSERT INTO images VALUES (1), (2)")
            conn.execute("INSERT INTO keypoints VALUES (1, 500), (2, 600)")
            conn.execute("INSERT INTO matches VALUES (1, 200)")
            conn.execute("INSERT INTO two_view_geometries VALUES (1, 150)")
            conn.commit()
            conn.close()

            cams, imgs, pts = read_model(model_dir)
            self.assertEqual(len(cams), 1)
            self.assertEqual(len(imgs), 2)
            self.assertEqual(len(pts), 2)

            db_stats = read_database_stats(db_path)
            self.assertEqual(db_stats["db_total_inlier_matches"], 150.0)

            diag = evaluate_colmap_reconstruction(model_dir, total_input_images=4, db_path=db_path)
            self.assertEqual(diag["num_registered_images"], 2.0)
            self.assertAlmostEqual(diag["registration_rate_pct"], 50.0)
            self.assertAlmostEqual(diag["mean_reprojection_error"], 0.50, places=4)
            self.assertAlmostEqual(diag["mean_track_length"], 2.0)

            # Export PLY and test geometric evaluation + plotting
            rec_ply = export_points3d_ply(pts, Path(tmp) / "rec.ply")
            gt_ply = export_points3d_ply(pts, Path(tmp) / "gt.ply")
            geom = evaluate_geometric_accuracy(rec_ply, gt_ply, threshold=0.05, align=False)
            self.assertAlmostEqual(geom["geom_chamfer_distance"], 0.0, places=5)
            self.assertAlmostEqual(geom["geom_fscore"], 1.0, places=5)

            cam_plot = plot_camera_poses(model_dir, Path(tmp) / "cameras.png")
            pc_plot = plot_pointcloud_views(rec_ply, Path(tmp) / "pc.png")
            self.assertTrue(cam_plot is not None and cam_plot.exists())
            self.assertTrue(pc_plot is not None and pc_plot.exists())

    def test_umeyama_sim3_and_annotated_mesh_ply_reader(self) -> None:
        # Verify Umeyama Sim(3) recovers exact scale, rotation, translation
        rng = np.random.default_rng(99)
        src = rng.normal(size=(10, 3))
        angle = np.radians(35.0)
        R_true = np.array(
            [
                [np.cos(angle), -np.sin(angle), 0.0],
                [np.sin(angle), np.cos(angle), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        s_true = 0.25
        t_true = np.array([1.2, -0.5, 0.8])
        dst = apply_similarity_transform(src, s_true, R_true, t_true)
        s_est, R_est, t_est, res = estimate_umeyama_similarity(src, dst)
        self.assertAlmostEqual(s_est, s_true, places=5)
        self.assertTrue(np.allclose(R_est, R_true, atol=1e-5))
        self.assertTrue(np.allclose(t_est, t_true, atol=1e-5))
        self.assertLess(float(np.max(res)), 1e-6)

        # Verify ASCII mesh PLY with extra vertex properties & faces stops at element vertex
        with tempfile.TemporaryDirectory() as tmp:
            mesh_ply = Path(tmp) / "mesh.ply"
            mesh_ply.write_text(
                "ply\n"
                "format ascii 1.0\n"
                "element vertex 3\n"
                "property float x\n"
                "property float y\n"
                "property float z\n"
                "property uchar red\n"
                "property uchar green\n"
                "property uchar blue\n"
                "property ushort objectId\n"
                "element face 1\n"
                "property list uchar int vertex_indices\n"
                "end_header\n"
                "0.0 0.0 0.0 255 0 0 1\n"
                "1.0 0.0 0.0 0 255 0 1\n"
                "0.0 1.0 0.0 0 0 255 1\n"
                "3 0 1 2\n",
                encoding="utf-8",
            )
            geom = evaluate_geometric_accuracy(mesh_ply, mesh_ply, threshold=0.05, align=False)
            self.assertAlmostEqual(geom["geom_chamfer_distance"], 0.0, places=6)
            self.assertAlmostEqual(geom["geom_chamfer_distance_sq"], 0.0, places=6)
            self.assertAlmostEqual(geom["geom_fscore"], 1.0, places=6)


class TestEndToEndOrchestration(unittest.TestCase):
    def test_synthetic_scene_and_experiment_runner_skip_colmap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            orig_dir = root / "data" / "original"
            generate_synthetic_multiview_scene(orig_dir, num_views=4, image_size=(240, 180))

            cfg = {
                "project": {"name": "test_proj", "seed": 42, "output_dir": "outputs"},
                "dataset": {
                    "original_dir": "data/original",
                    "degraded_dir": "data/degraded",
                    "preprocessed_dir": "data/preprocessed",
                    "ground_truth_ply": None,
                    "extensions": [".png"],
                    "max_image_size": None,
                },
                "degradations": {
                    "original": {"type": "none"},
                    "low_contrast": {"type": "low_contrast", "alpha": 0.35, "beta": 80.0},
                },
                "colmap": {"executable": "colmap"},
                "evaluation": {"extract_sift_stats": True},
                "experiments": {
                    "exp_a_contrast_comparison": {
                        "enabled": True,
                        "description": "Test Exp A",
                        "input_condition": "low_contrast",
                        "include_clean_reference": True,
                        "methods": {
                            "none": {"steps": []},
                            "histogram_equalization": {
                                "steps": [{"method": "histogram_equalization", "color_space": "lab"}]
                            },
                            "clahe_default": {
                                "steps": [
                                    {
                                        "method": "clahe",
                                        "clip_limit": 2.0,
                                        "tile_grid_size": [8, 8],
                                        "color_space": "lab",
                                    }
                                ]
                            },
                            "gamma_correction": {
                                "steps": [{"method": "gamma_correction", "gamma": 0.65}]
                            },
                        },
                    },
                    "exp_b_clahe_params": {
                        "enabled": True,
                        "description": "Test Exp B",
                        "input_condition": "low_contrast",
                        "include_clean_reference": False,
                        "methods": {
                            "clahe_c1_t4": {
                                "steps": [{"method": "clahe", "clip_limit": 1.0, "tile_grid_size": [4, 4]}]
                            },
                            "clahe_c2_t8": {
                                "steps": [{"method": "clahe", "clip_limit": 2.0, "tile_grid_size": [8, 8]}]
                            },
                        },
                    },
                },
            }

            cfg_dir = root / "experiments"
            cfg_dir.mkdir(parents=True)
            cfg_path = cfg_dir / "experiment_config.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

            combined = run_all_experiments(cfg_path, skip_colmap=True)
            self.assertEqual(len(combined), 7)  # 5 from exp_a + 2 from exp_b
            self.assertTrue((root / "outputs" / "all_experiments_summary.csv").exists())
            self.assertTrue((root / "outputs" / "all_experiments_summary.md").exists())
            self.assertTrue(
                (root / "outputs" / "exp_a_contrast_comparison" / "plots" / "image_comparison.png").exists()
            )
            self.assertTrue(
                (root / "outputs" / "exp_b_clahe_params" / "plots" / "clahe_heatmap_sift_keypoints.png").exists()
            )


if __name__ == "__main__":
    unittest.main()
