# Image Preprocessing for Improved Multi-View 3D Reconstruction

A reproducible image-preprocessing and evaluation pipeline investigating how contrast enhancement (**CLAHE** as the primary method, plus **Histogram Equalization** and **Gamma Correction** baselines) and **Denoising** (Gaussian, Median, Bilateral, Non-Local Means) affect **COLMAP** multi-view 3D reconstruction under controlled visual degradations.

## Project Structure

```text
enhance2reconstruct/
├── data/
│   ├── 3rscan/                      # Raw 3RScan scene (sequence.zip + GT annotated PLY mesh)
│   ├── 3rscan_sampling/             # Sampling report, contact sheet & 2D/3D trajectory plots
│   ├── original/                    # 70 overlapping RGB views extracted from 3RScan
│   ├── degraded/                    # Auto-generated controlled degraded subsets
│   └── preprocessed/                # Auto-generated preprocessed subsets
├── preprocessing/
│   ├── image_quality.py             # Brightness, contrast, sharpness, noise, SIFT stats
│   ├── image_degradation.py         # Low contrast, uneven illumination, Gaussian noise, blur
│   ├── histogram_equalization.py    # Method A: Global Histogram Equalization (LAB/YCrCb/Gray)
│   ├── clahe.py                     # Method B (Primary): Configurable CLAHE
│   ├── gamma_correction.py          # Method C: Gamma Correction
│   ├── denoising.py                 # Method D: Gaussian, Median, Bilateral, Non-Local Means
│   └── pipeline.py                  # Unified single/chained preprocessing dispatcher
├── reconstruction/
│   ├── run_colmap.py                # Reproducible COLMAP CLI (.bat/binary) & pycolmap SfM/MVS runner
│   └── colmap_io.py                 # COLMAP binary/text model & database.db parser + PLY export
├── evaluation/
│   ├── image_metrics.py             # Image-level quality stats, PSNR, SSIM, SIFT features
│   ├── ground_truth_alignment.py    # RANSAC Umeyama Sim(3) camera-pose alignment + rotation check
│   ├── reconstruction_metrics.py    # COLMAP diagnostics + metric GT evaluation (Chamfer/F1)
│   └── experiment_analysis.py       # CSV/Markdown summary tables, bar charts, CLAHE heatmaps
├── visualization/
│   ├── visualize_images.py          # Side-by-side image, histogram & SIFT keypoint comparisons
│   ├── visualize_camera_poses.py    # 3D camera pose & sparse point-cloud plots
│   └── visualize_pointcloud.py      # Multi-view point cloud plots + Open3D interactive viewer
├── experiments/
│   ├── experiment_config.yaml       # Controlled configuration for Experiments A, B, C, D
│   └── run_experiments.py           # End-to-end experiment orchestrator
├── scripts/
│   ├── prepare_3rscan_dataset.py    # Reproducible 3RScan RGB sampling + contact sheet + trajectory
│   └── generate_synthetic_scene.py  # Quick synthetic textured multi-view dataset generator
├── colab_runner.ipynb               # Google Colab T4 GPU runner for Dense MVS
└── tests/
    └── test_pipeline.py             # Automated unit & integration tests
```

## Setup

1. Create a Python 3.10–3.12 virtual environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Install **COLMAP** (recommended: [COLMAP Releases](https://github.com/colmap/colmap/releases)) and ensure `colmap` is in your `PATH`, or set `colmap.executable` in `experiments/experiment_config.yaml`. Alternatively, install `pycolmap` as a Python fallback (`pip install pycolmap`).

## Quick Start

### 1. Prepare a Multi-View Dataset

- **3RScan (used in this study):** Due to the 3RScan Terms of Use, raw 3RScan files are not redistributed in this repository. Request access from the official [3RScan dataset page](https://waldjohannau.github.io/RIO/), download scene `fcf66d7b-622d-291c-86b8-7db96aebcee3` (`sequence.zip` and `labels.instances.annotated.v2.ply`), place them in `data/3rscan/fcf66d7b-622d-291c-86b8-7db96aebcee3/`, and run:

```powershell
python scripts/prepare_3rscan_dataset.py --frames 70 --mode contiguous --start-index 60
```

- **Custom RGB images:** Place 20–80 overlapping RGB images of a static scene (e.g., from **ETH3D**, **DTU**, **ScanNet**, or a self-captured sequence) directly into `data/original/`.

- **Quick synthetic test scene** (works immediately without downloading any external dataset):

```powershell
python scripts/generate_synthetic_scene.py --output-dir data/original --num-views 24
```

### 2. Run Controlled Experiments

#### Option A — Local CPU (Sparse SfM, works out-of-the-box with `pycolmap`)
Run all configured experiments (**Experiment A** contrast comparison, **Experiment B** CLAHE parameter grid, **Experiment C** denoising under noise, **Experiment D** combined CLAHE + denoising):

```powershell
python -m experiments.run_experiments --config experiments/experiment_config.yaml
```

To run image-level analysis and visualizations without COLMAP (fast parameter check):

```powershell
python -m experiments.run_experiments --config experiments/experiment_config.yaml --skip-colmap
```

#### Option B — Local NVIDIA GPU (Sparse SfM + Dense MVS)
Requires COLMAP with CUDA support (`colmap` in `PATH` or `colmap.executable` set in YAML):

```powershell
python -m experiments.run_experiments --config experiments/experiment_config.yaml --gpu --dense
```

To run a specific subset of experiments (e.g. Experiment A only):

```powershell
python -m experiments.run_experiments --gpu --dense --experiments exp_a_contrast_comparison
```

#### Option C — Cloud GPU (Google Colab T4, no local GPU required)
Open `colab_runner.ipynb` in Google Colab (select **Runtime → T4 GPU**). The notebook supports cloning directly from GitHub (`SOURCE_MODE = "github"`) or mounting Google Drive (`SOURCE_MODE = "drive"`), and executes the same CLI (`--gpu --dense`).

### 3. Inspect Outputs

Results are written to `outputs/<experiment_name>/`:
- `<experiment>_summary.csv` and `<experiment>_summary.md` — quantitative image-level & COLMAP diagnostic tables
- `plots/image_comparison.png` — side-by-side visual & intensity histogram comparison
- `plots/sift_keypoints_comparison.png` — SIFT keypoint availability overlay
- `plots/image_metrics_bars.png` & `plots/reconstruction_metrics_bars.png` — metric comparisons
- `plots/clahe_heatmap_*.png` — CLAHE `clip_limit × tile_grid_size` grid heatmap
- `plots/cameras_<method>.png` & `plots/pointcloud_<method>.png` — camera poses and sparse point clouds
- `colmap/<method>/colmap_run_metadata.json` — full reproducible run log (including any failed reconstructions)

## Running Tests

```powershell
pytest tests/test_pipeline.py -v
```
