"""End-to-end experiment runner for Image Preprocessing & Multi-View 3D Reconstruction.

Workflow per experiment:
1. Validate original multi-view RGB images & generate controlled degraded subsets.
2. Apply each configured preprocessing method (preserving dimensions & filenames).
3. Compute image-level quality metrics (brightness, contrast, sharpness, noise,
   SIFT keypoints, PSNR/SSIM vs original clean images).
4. Run COLMAP SfM (and optional MVS) under identical fixed settings (unless --skip-colmap).
5. Extract COLMAP diagnostics + optional geometric accuracy against ground-truth PLY.
6. Export per-experiment CSV/Markdown tables, comparison bar plots, CLAHE heatmaps,
   side-by-side image/SIFT visuals, camera-pose plots, and point-cloud renderings.

Usage:
    python -m experiments.run_experiments --config experiments/experiment_config.yaml
    python -m experiments.run_experiments --config experiments/experiment_config.yaml --skip-colmap
    python -m experiments.run_experiments --experiments exp_a_contrast_comparison exp_b_clahe_params
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import pandas as pd
import yaml

from evaluation.experiment_analysis import (
    plot_clahe_heatmap,
    plot_experiment_bars,
    save_summary_tables,
)
from evaluation.ground_truth_alignment import align_colmap_to_3rscan
from evaluation.image_metrics import evaluate_image_set
from evaluation.reconstruction_metrics import (
    evaluate_colmap_reconstruction,
    evaluate_geometric_accuracy,
)
from preprocessing.image_degradation import degrade_directory
from preprocessing.image_quality import DEFAULT_EXTENSIONS, list_images
from preprocessing.pipeline import preprocess_directory
from reconstruction.run_colmap import ColmapConfig, run_colmap_pipeline
from visualization.visualize_camera_poses import plot_camera_poses
from visualization.visualize_images import (
    plot_image_comparison,
    plot_sift_keypoints_comparison,
)
from visualization.visualize_pointcloud import plot_pointcloud_views


def load_config(config_path: Path | str) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _prepare_degraded_condition(
    condition_name: str,
    cfg: Dict[str, Any],
    base_dir: Path,
) -> Path:
    ds = cfg["dataset"]
    original_dir = base_dir / ds["original_dir"]
    degraded_root = base_dir / ds["degraded_dir"]
    extensions = ds.get("extensions", list(DEFAULT_EXTENSIONS))
    max_size = ds.get("max_image_size", None)

    deg_cfg = cfg["degradations"].get(condition_name)
    if deg_cfg is None:
        raise KeyError(f"Degradation condition '{condition_name}' not found in config.")

    if deg_cfg.get("type", "none") == "none" and max_size is None:
        return original_dir

    out_dir = degraded_root / condition_name
    degrade_directory(
        original_dir,
        out_dir,
        deg_cfg,
        extensions=extensions,
        max_image_size=max_size,
    )
    return out_dir


def run_single_experiment(
    exp_name: str,
    exp_cfg: Dict[str, Any],
    cfg: Dict[str, Any],
    base_dir: Path,
    skip_colmap: bool = False,
) -> pd.DataFrame:
    print(f"\n{'=' * 72}")
    print(f"Running experiment: {exp_name}")
    print(f"Description: {exp_cfg.get('description', '')}")
    print(f"{'=' * 72}")

    ds = cfg["dataset"]
    extensions = ds.get("extensions", list(DEFAULT_EXTENSIONS))
    original_dir = base_dir / ds["original_dir"]
    preprocessed_root = base_dir / ds["preprocessed_dir"]
    output_root = base_dir / cfg["project"]["output_dir"] / exp_name
    output_root.mkdir(parents=True, exist_ok=True)

    original_images = list_images(original_dir, extensions=extensions)
    if not original_images:
        raise RuntimeError(
            f"No input images found in {original_dir}. "
            "Place your multi-view RGB images in data/original/ or run "
            "scripts/generate_synthetic_scene.py to create a demo scene."
        )

    # Prepare reference (clean) and degraded input condition
    clean_ref_dir = _prepare_degraded_condition("original", cfg, base_dir)
    input_condition = exp_cfg["input_condition"]
    input_dir = _prepare_degraded_condition(input_condition, cfg, base_dir)

    eval_cfg = cfg.get("evaluation", {})
    compute_sift = bool(eval_cfg.get("extract_sift_stats", True))
    gt_ply = ds.get("ground_truth_ply")
    gt_ply_path = (base_dir / gt_ply) if gt_ply else None
    seq_zip = ds.get("sequence_zip")
    seq_zip_path = (base_dir / seq_zip) if seq_zip else None
    colmap_cfg = ColmapConfig.from_dict(cfg.get("colmap", {}))

    # Build ordered list of (method_name, source_dir, steps)
    runs: List[tuple[str, Path, List[Dict[str, Any]]]] = []
    if exp_cfg.get("include_clean_reference", False):
        runs.append(("clean_original", clean_ref_dir, []))
    for method_name, method_spec in exp_cfg["methods"].items():
        steps = list(method_spec.get("steps", []))
        runs.append((method_name, input_dir, steps))

    summary_rows: List[Dict[str, Any]] = []
    sample_images: Dict[str, Any] = {}
    sample_filename = original_images[0].name

    for method_name, src_dir, steps in runs:
        print(f"  -> Method: {method_name}")
        method_img_dir = preprocessed_root / exp_name / method_name
        preprocess_directory(src_dir, method_img_dir, steps, extensions=extensions)

        # Keep first view for side-by-side visualization
        sample_path = method_img_dir / sample_filename
        if sample_path.exists():
            sample_images[method_name] = cv2.imread(str(sample_path), cv2.IMREAD_COLOR)

        # Image-level evaluation
        per_img_df, img_summary = evaluate_image_set(
            method_img_dir,
            reference_dir=clean_ref_dir,
            compute_sift=compute_sift,
            extensions=extensions,
        )
        per_img_df.to_csv(output_root / f"image_metrics_{method_name}.csv", index=False)

        row: Dict[str, Any] = {
            "experiment": exp_name,
            "input_condition": "original" if method_name == "clean_original" else input_condition,
            "method": method_name,
            "brightness_mean": img_summary.get("brightness_mean_mean"),
            "contrast_std": img_summary.get("contrast_std_mean"),
            "contrast_rms": img_summary.get("contrast_rms_mean"),
            "sharpness_laplacian": img_summary.get("sharpness_laplacian_var_mean"),
            "noise_sigma_est": img_summary.get("noise_sigma_est_mean"),
            "sift_keypoints": img_summary.get("sift_keypoints_mean"),
            "psnr_db": img_summary.get("psnr_db_mean"),
            "ssim": img_summary.get("ssim_mean"),
        }

        # Reconstruction stage (COLMAP)
        if not skip_colmap:
            colmap_ws = output_root / "colmap" / method_name
            run_res = run_colmap_pipeline(method_img_dir, colmap_ws, colmap_cfg)
            rec_metrics = evaluate_colmap_reconstruction(
                sparse_model_dir=run_res.sparse_model_dir,
                total_input_images=len(original_images),
                db_path=run_res.database_path,
            )
            row.update(rec_metrics)
            row["colmap_backend"] = run_res.backend
            row["colmap_elapsed_s"] = run_res.elapsed_seconds
            row["colmap_error"] = run_res.error_message or ""
            if run_res.dense_num_vertices is not None:
                row["dense_num_vertices"] = float(run_res.dense_num_vertices)
            if run_res.dense_depth_maps is not None:
                row["dense_depth_maps"] = float(run_res.dense_depth_maps)

            sim3_alignment: Optional[Dict[str, Any]] = None
            if run_res.success and run_res.sparse_model_dir:
                plot_camera_poses(
                    run_res.sparse_model_dir,
                    output_root / "plots" / f"cameras_{method_name}.png",
                    title=f"{exp_name} — {method_name} Cameras",
                )
                if seq_zip_path is not None and seq_zip_path.exists():
                    sim3_alignment = align_colmap_to_3rscan(
                        sparse_model_dir=run_res.sparse_model_dir,
                        sequence_zip=seq_zip_path,
                        inlier_threshold_m=float(
                            eval_cfg.get("alignment_inlier_threshold_m", 0.05)
                        ),
                        max_mean_residual_m=float(
                            eval_cfg.get("alignment_max_mean_residual_m", 0.05)
                        ),
                        max_mean_rotation_deg=float(
                            eval_cfg.get("alignment_max_mean_rotation_deg", 5.0)
                        ),
                        max_rotation_deg=float(
                            eval_cfg.get("alignment_max_rotation_deg", 10.0)
                        ),
                        seed=int(cfg["project"].get("seed", 42)),
                        output_json=output_root / f"alignment_{method_name}.json",
                        output_plot=output_root / "plots" / f"alignment_{method_name}.png",
                    )
                    if sim3_alignment.get("success", False):
                        row["align_inlier_ratio"] = sim3_alignment["inlier_ratio"]
                        row["align_mean_residual_m"] = sim3_alignment["mean_residual_m"]
                        row["align_mean_rot_err_deg"] = sim3_alignment[
                            "inlier_mean_rotation_error_deg"
                        ]
                        row["align_validated"] = float(
                            bool(sim3_alignment.get("alignment_validated", False))
                        )
            if run_res.sparse_ply_path:
                plot_pointcloud_views(
                    run_res.sparse_ply_path,
                    output_root / "plots" / f"pointcloud_{method_name}.png",
                    title=f"{exp_name} — {method_name} Sparse Cloud",
                )
            if run_res.dense_ply_path:
                plot_pointcloud_views(
                    run_res.dense_ply_path,
                    output_root / "plots" / f"dense_pointcloud_{method_name}.png",
                    title=f"{exp_name} — {method_name} Dense MVS Cloud",
                )
            eval_ply = run_res.dense_ply_path or run_res.sparse_ply_path
            if eval_ply and gt_ply_path is not None and gt_ply_path.exists():
                geom = evaluate_geometric_accuracy(
                    eval_ply,
                    gt_ply_path,
                    threshold=float(eval_cfg.get("distance_threshold", 0.05)),
                    icp_max_distance=float(
                        eval_cfg.get("icp_max_correspondence_distance", 0.2)
                    ),
                    sim3_transform=sim3_alignment,
                )
                row.update(geom)

        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    save_summary_tables(summary_df, output_root, prefix=f"{exp_name}_summary")

    # Visual comparisons
    plots_dir = output_root / "plots"
    if sample_images:
        plot_image_comparison(
            sample_images,
            plots_dir / "image_comparison.png",
            title=f"{exp_name}: Visual & Histogram Comparison ({sample_filename})",
        )
        if compute_sift:
            plot_sift_keypoints_comparison(
                sample_images,
                plots_dir / "sift_keypoints_comparison.png",
                title=f"{exp_name}: SIFT Keypoints ({sample_filename})",
            )

    image_plot_metrics = [
        "contrast_std",
        "sharpness_laplacian",
        "noise_sigma_est",
        "sift_keypoints",
        "psnr_db",
        "ssim",
    ]
    plot_experiment_bars(
        summary_df,
        image_plot_metrics,
        plots_dir / "image_metrics_bars.png",
        title=f"{exp_name}: Image-Level Metrics",
    )

    if not skip_colmap:
        rec_plot_metrics = [
            "registration_rate_pct",
            "num_sparse_points",
            "mean_reprojection_error",
            "mean_track_length",
            "db_total_inlier_matches",
            "geom_fscore",
        ]
        plot_experiment_bars(
            summary_df,
            rec_plot_metrics,
            plots_dir / "reconstruction_metrics_bars.png",
            title=f"{exp_name}: COLMAP Reconstruction & Geometry Metrics",
        )

    # Generate CLAHE parameter heatmap for Experiment B (or any CLAHE grid experiment)
    if "clahe" in exp_name.lower():
        heatmap_metric = (
            "num_sparse_points"
            if (not skip_colmap and "num_sparse_points" in summary_df.columns)
            else "sift_keypoints"
        )
        plot_clahe_heatmap(
            summary_df,
            metric=heatmap_metric,
            output_path=plots_dir / f"clahe_heatmap_{heatmap_metric}.png",
            title=f"{exp_name}: CLAHE Parameter Grid ({heatmap_metric})",
        )

    print(f"Saved outputs for '{exp_name}' to {output_root}")
    return summary_df


def run_all_experiments(
    config_path: Path | str,
    selected_experiments: Optional[Sequence[str]] = None,
    skip_colmap: bool = False,
    use_gpu: Optional[bool] = None,
    run_dense_mvs: Optional[bool] = None,
) -> pd.DataFrame:
    cfg_path = Path(config_path).resolve()
    cfg = load_config(cfg_path)
    if use_gpu is not None:
        cfg.setdefault("colmap", {})["use_gpu"] = bool(use_gpu)
    if run_dense_mvs is not None:
        cfg.setdefault("colmap", {})["run_dense_mvs"] = bool(run_dense_mvs)

    # Resolve relative paths against project root (parent of experiments/ if config is there)
    base_dir = cfg_path.parent.parent if cfg_path.parent.name == "experiments" else cfg_path.parent
    output_root = base_dir / cfg["project"]["output_dir"]
    output_root.mkdir(parents=True, exist_ok=True)

    # Save reproducibility environment snapshot
    env_info = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "opencv_version": cv2.__version__,
        "config_path": str(cfg_path),
        "skip_colmap": skip_colmap,
        "colmap_use_gpu": bool(cfg.get("colmap", {}).get("use_gpu", False)),
        "colmap_run_dense_mvs": bool(cfg.get("colmap", {}).get("run_dense_mvs", False)),
    }
    with open(output_root / "run_environment.json", "w", encoding="utf-8") as f:
        json.dump(env_info, f, indent=2)

    all_dfs: List[pd.DataFrame] = []
    for exp_name, exp_cfg in cfg.get("experiments", {}).items():
        if selected_experiments and exp_name not in selected_experiments:
            continue
        if not selected_experiments and not exp_cfg.get("enabled", True):
            continue
        df = run_single_experiment(
            exp_name=exp_name,
            exp_cfg=exp_cfg,
            cfg=cfg,
            base_dir=base_dir,
            skip_colmap=skip_colmap,
        )
        all_dfs.append(df)

    combined = pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()
    if not combined.empty:
        save_summary_tables(combined, output_root, prefix="all_experiments_summary")
    return combined


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run controlled image-preprocessing experiments for COLMAP 3D reconstruction."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="experiments/experiment_config.yaml",
        help="Path to YAML experiment configuration.",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=None,
        help="Optional subset of experiment names to run.",
    )
    parser.add_argument(
        "--skip-colmap",
        action="store_true",
        help="Run image quality, degradation, preprocessing, and image-level evaluation without COLMAP.",
    )
    parser.add_argument(
        "--gpu",
        action="store_true",
        default=None,
        help="Enable GPU acceleration for COLMAP feature extraction/matching (overrides YAML).",
    )
    parser.add_argument(
        "--dense",
        action="store_true",
        default=None,
        help="Enable COLMAP Dense MVS (undistort + patch_match_stereo + stereo_fusion; requires NVIDIA CUDA GPU).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    run_all_experiments(
        config_path=args.config,
        selected_experiments=args.experiments,
        skip_colmap=args.skip_colmap,
        use_gpu=args.gpu,
        run_dense_mvs=args.dense,
    )


if __name__ == "__main__":
    main()
