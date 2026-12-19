"""Reproducible COLMAP SfM / MVS execution wrapper.

Supports:
1. Official COLMAP CLI executable (recommended for full SfM + MVS support)
2. Optional `pycolmap` Python bindings fallback for SfM when the CLI is absent

Every run writes a `colmap_run_metadata.json` file recording exact software
version, commands, parameters, timings, and failure diagnostics so failed
reconstructions are documented transparently rather than silently dropped.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .colmap_io import export_points3d_ply, find_best_sparse_model, read_model


@dataclass
class ColmapConfig:
    executable: str = "colmap"
    use_pycolmap_fallback: bool = True
    camera_model: str = "SIMPLE_RADIAL"
    single_camera: bool = True
    use_gpu: bool = False
    matcher: str = "exhaustive"  # exhaustive | sequential
    random_seed: int = 42
    run_dense_mvs: bool = False
    feature_extractor_args: Dict[str, Any] = field(default_factory=dict)
    mapper_args: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ColmapConfig":
        return cls(
            executable=str(data.get("executable", "colmap")),
            use_pycolmap_fallback=bool(data.get("use_pycolmap_fallback", True)),
            camera_model=str(data.get("camera_model", "SIMPLE_RADIAL")),
            single_camera=bool(data.get("single_camera", True)),
            use_gpu=bool(data.get("use_gpu", False)),
            matcher=str(data.get("matcher", "exhaustive")),
            random_seed=int(data.get("random_seed", 42)),
            run_dense_mvs=bool(data.get("run_dense_mvs", False)),
            feature_extractor_args=dict(data.get("feature_extractor_args", {})),
            mapper_args=dict(data.get("mapper_args", {})),
        )


@dataclass
class ColmapRunResult:
    success: bool
    backend: str
    workspace_dir: str
    image_dir: str
    database_path: str
    sparse_model_dir: Optional[str] = None
    sparse_ply_path: Optional[str] = None
    dense_ply_path: Optional[str] = None
    dense_num_vertices: Optional[int] = None
    dense_depth_maps: Optional[int] = None
    colmap_version: Optional[str] = None
    elapsed_seconds: float = 0.0
    commands: List[List[str]] = field(default_factory=list)
    error_message: Optional[str] = None


def _resolve_colmap_command(executable: str) -> Optional[List[str]]:
    """Resolve COLMAP CLI path; wraps .bat/.cmd via cmd.exe on Windows."""
    path = Path(executable).expanduser()
    resolved: Optional[str] = None
    if path.exists():
        resolved = str(path.resolve())
    else:
        resolved = shutil.which(executable)
    if resolved is None:
        return None
    if os.name == "nt" and Path(resolved).suffix.lower() in {".bat", ".cmd"}:
        return [os.environ.get("COMSPEC", "cmd.exe"), "/d", "/s", "/c", resolved]
    return [resolved]


def _ply_header_summary(path: Path) -> Dict[str, Any]:
    """Validate a PLY file header (ASCII or binary) and return vertex count."""
    if not path.is_file() or path.stat().st_size == 0:
        return {"exists": False, "header_valid": False, "vertices": None}
    header: List[str] = []
    with path.open("rb") as stream:
        while len(header) < 120:
            line = stream.readline()
            if not line:
                break
            decoded = line.decode("ascii", errors="replace").strip()
            header.append(decoded)
            if decoded == "end_header":
                break
    vertex_line = next((x for x in header if x.startswith("element vertex ")), None)
    vertices = int(vertex_line.split()[-1]) if vertex_line else None
    return {
        "exists": True,
        "size_bytes": path.stat().st_size,
        "format": next((x.split()[-1] for x in header if x.startswith("format ")), None),
        "vertices": vertices,
        "header_valid": ("end_header" in header and vertices is not None and vertices > 0),
    }


def _get_colmap_cli_version(colmap_cmd: List[str]) -> str:
    try:
        proc = subprocess.run(
            colmap_cmd + ["-h"], capture_output=True, text=True, timeout=15
        )
        first_line = (proc.stdout or proc.stderr or "").splitlines()
        return first_line[0].strip() if first_line else "unknown"
    except Exception:
        return "unknown"


def _run_cmd(cmd: List[str], log_file: Path) -> None:
    env = os.environ.copy()
    # Prevent Qt/OpenGL SIGABRT (exit -6) in headless Linux environments like Google Colab
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    with open(log_file, "a", encoding="utf-8") as lf:
        lf.write(f"\n=== CMD: {' '.join(cmd)} ===\n")
        proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True, env=env)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (exit {proc.returncode}): {' '.join(cmd)}. "
            f"See log: {log_file}"
        )


def _get_subcommand_help(colmap_cmd: List[str], subcmd: str) -> str:
    """Return combined stdout/stderr of `colmap <subcmd> -h`."""
    try:
        proc = subprocess.run(
            colmap_cmd + [subcmd, "-h"], capture_output=True, text=True, timeout=15
        )
        return (proc.stdout or "") + "\n" + (proc.stderr or "")
    except Exception:
        return ""


def _resolve_cli_option(opt_name: str, help_text: str) -> Optional[str]:
    """Resolve an option across COLMAP 3.x and 4.x naming conventions."""
    if not help_text:
        return opt_name
    if f"--{opt_name}" in help_text:
        return opt_name
    # Map legacy Sift* <-> Feature* prefixes automatically (COLMAP 3.10+/4.x)
    replacements = [
        ("SiftExtraction.", "FeatureExtraction."),
        ("FeatureExtraction.", "SiftExtraction."),
        ("SiftMatching.", "FeatureMatching."),
        ("FeatureMatching.", "SiftMatching."),
    ]
    for old, new in replacements:
        if opt_name.startswith(old):
            cand = new + opt_name[len(old):]
            if f"--{cand}" in help_text:
                return cand
    return None


def _run_with_cli(
    colmap_cmd: List[str],
    image_dir: Path,
    workspace_dir: Path,
    config: ColmapConfig,
    log_file: Path,
) -> ColmapRunResult:
    t0 = time.perf_counter()
    db_path = workspace_dir / "database.db"
    sparse_dir = workspace_dir / "sparse"
    dense_dir = workspace_dir / "dense"
    sparse_dir.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    commands: List[List[str]] = []
    version = _get_colmap_cli_version(colmap_cmd)
    fe_help = _get_subcommand_help(colmap_cmd, "feature_extractor")
    matcher_cmd_name = (
        "sequential_matcher" if config.matcher == "sequential" else "exhaustive_matcher"
    )
    match_help = _get_subcommand_help(colmap_cmd, matcher_cmd_name)
    mapper_help = _get_subcommand_help(colmap_cmd, "mapper")

    # 1. Feature extraction
    fe_gpu_opt = _resolve_cli_option("FeatureExtraction.use_gpu", fe_help) or "SiftExtraction.use_gpu"
    fe_cmd = colmap_cmd + [
        "feature_extractor",
        "--database_path", str(db_path),
        "--image_path", str(image_dir),
        "--ImageReader.camera_model", config.camera_model,
        "--ImageReader.single_camera", "1" if config.single_camera else "0",
        f"--{fe_gpu_opt}", "1" if config.use_gpu else "0",
    ]
    for k, v in config.feature_extractor_args.items():
        resolved_k = _resolve_cli_option(k, fe_help)
        if resolved_k is not None:
            fe_cmd.extend([f"--{resolved_k}", str(v)])
    commands.append(fe_cmd)

    # 2. Feature matching & geometric verification
    match_gpu_opt = _resolve_cli_option("FeatureMatching.use_gpu", match_help) or "SiftMatching.use_gpu"
    match_cmd = colmap_cmd + [
        matcher_cmd_name,
        "--database_path", str(db_path),
        f"--{match_gpu_opt}", "1" if config.use_gpu else "0",
    ]
    commands.append(match_cmd)

    # 3. Incremental Structure-from-Motion (mapper)
    mapper_cmd = colmap_cmd + [
        "mapper",
        "--database_path", str(db_path),
        "--image_path", str(image_dir),
        "--output_path", str(sparse_dir),
    ]
    for k, v in config.mapper_args.items():
        resolved_k = _resolve_cli_option(k, mapper_help)
        if resolved_k is not None:
            mapper_cmd.extend([f"--{resolved_k}", str(v)])
    commands.append(mapper_cmd)

    try:
        for cmd in commands:
            _run_cmd(cmd, log_file)

        best_model = find_best_sparse_model(sparse_dir)
        if best_model is None:
            return ColmapRunResult(
                success=False,
                backend="colmap_cli",
                workspace_dir=str(workspace_dir),
                image_dir=str(image_dir),
                database_path=str(db_path),
                colmap_version=version,
                elapsed_seconds=time.perf_counter() - t0,
                commands=commands,
                error_message="COLMAP mapper completed but produced no sparse model.",
            )

        # Export sparse PLY for downstream geometric evaluation / visualization
        _, _, pts3d = read_model(best_model)
        sparse_ply = export_points3d_ply(pts3d, workspace_dir / "sparse_points.ply")

        dense_ply_str: Optional[str] = None
        dense_vertices: Optional[int] = None
        dense_depth_maps: Optional[int] = None
        if config.run_dense_mvs:
            dense_dir.mkdir(parents=True, exist_ok=True)
            fused_path = dense_dir / "fused.ply"
            mvs_cmds = [
                colmap_cmd + [
                    "image_undistorter",
                    "--image_path", str(image_dir),
                    "--input_path", str(best_model),
                    "--output_path", str(dense_dir),
                    "--output_type", "COLMAP",
                ],
                colmap_cmd + [
                    "patch_match_stereo",
                    "--workspace_path", str(dense_dir),
                    "--workspace_format", "COLMAP",
                    "--PatchMatchStereo.gpu_index", "0",
                    "--PatchMatchStereo.geom_consistency", "true",
                ],
                colmap_cmd + [
                    "stereo_fusion",
                    "--workspace_path", str(dense_dir),
                    "--workspace_format", "COLMAP",
                    "--input_type", "geometric",
                    "--output_path", str(fused_path),
                ],
            ]
            for cmd in mvs_cmds:
                commands.append(cmd)
                _run_cmd(cmd, log_file)

            depth_dir = dense_dir / "stereo" / "depth_maps"
            if depth_dir.is_dir():
                dense_depth_maps = sum(
                    1
                    for p in depth_dir.rglob("*")
                    if p.is_file() and p.name.endswith((".geometric.bin", ".photometric.bin"))
                )
            ply_info = _ply_header_summary(fused_path)
            if ply_info.get("header_valid"):
                dense_ply_str = str(fused_path)
                dense_vertices = ply_info.get("vertices")
            (dense_dir / "dense_report.json").write_text(
                json.dumps(
                    {
                        "depth_map_count": dense_depth_maps,
                        "fused_point_cloud": ply_info,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

        return ColmapRunResult(
            success=True,
            backend="colmap_cli",
            workspace_dir=str(workspace_dir),
            image_dir=str(image_dir),
            database_path=str(db_path),
            sparse_model_dir=str(best_model),
            sparse_ply_path=str(sparse_ply),
            dense_ply_path=dense_ply_str,
            dense_num_vertices=dense_vertices,
            dense_depth_maps=dense_depth_maps,
            colmap_version=version,
            elapsed_seconds=time.perf_counter() - t0,
            commands=commands,
        )
    except Exception as exc:
        return ColmapRunResult(
            success=False,
            backend="colmap_cli",
            workspace_dir=str(workspace_dir),
            image_dir=str(image_dir),
            database_path=str(db_path),
            colmap_version=version,
            elapsed_seconds=time.perf_counter() - t0,
            commands=commands,
            error_message=str(exc),
        )


def _run_with_pycolmap(
    image_dir: Path,
    workspace_dir: Path,
    config: ColmapConfig,
) -> ColmapRunResult:
    t0 = time.perf_counter()
    db_path = workspace_dir / "database.db"
    sparse_dir = workspace_dir / "sparse"
    sparse_dir.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    try:
        import pycolmap  # type: ignore

        version = getattr(pycolmap, "__version__", "unknown")
        camera_mode = (
            pycolmap.CameraMode.SINGLE
            if config.single_camera
            else pycolmap.CameraMode.AUTO
        )

        # Support both pycolmap >= 3.10/4.x (reader_options + device) and older releases
        extract_kwargs: Dict[str, Any] = {"camera_mode": camera_mode}
        match_kwargs: Dict[str, Any] = {}

        if hasattr(pycolmap, "ImageReaderOptions"):
            reader_opts = pycolmap.ImageReaderOptions()
            if hasattr(reader_opts, "camera_model"):
                reader_opts.camera_model = config.camera_model
            extract_kwargs["reader_options"] = reader_opts
        else:
            extract_kwargs["camera_model"] = config.camera_model

        if hasattr(pycolmap, "Device"):
            dev = pycolmap.Device.cuda if config.use_gpu else pycolmap.Device.cpu
            extract_kwargs["device"] = dev
            match_kwargs["device"] = dev

        pycolmap.extract_features(str(db_path), str(image_dir), **extract_kwargs)
        if config.matcher == "sequential":
            pycolmap.match_sequential(str(db_path), **match_kwargs)
        else:
            pycolmap.match_exhaustive(str(db_path), **match_kwargs)

        maps = pycolmap.incremental_mapping(
            str(db_path), str(image_dir), str(sparse_dir)
        )
        if not maps:
            return ColmapRunResult(
                success=False,
                backend="pycolmap",
                workspace_dir=str(workspace_dir),
                image_dir=str(image_dir),
                database_path=str(db_path),
                colmap_version=str(version),
                elapsed_seconds=time.perf_counter() - t0,
                error_message="pycolmap incremental_mapping produced no sparse model.",
            )

        best_model = find_best_sparse_model(sparse_dir)
        sparse_ply_str: Optional[str] = None
        if best_model is not None:
            _, _, pts3d = read_model(best_model)
            sparse_ply_str = str(
                export_points3d_ply(pts3d, workspace_dir / "sparse_points.ply")
            )

        return ColmapRunResult(
            success=best_model is not None,
            backend="pycolmap",
            workspace_dir=str(workspace_dir),
            image_dir=str(image_dir),
            database_path=str(db_path),
            sparse_model_dir=str(best_model) if best_model else None,
            sparse_ply_path=sparse_ply_str,
            colmap_version=str(version),
            elapsed_seconds=time.perf_counter() - t0,
        )
    except Exception as exc:
        return ColmapRunResult(
            success=False,
            backend="pycolmap",
            workspace_dir=str(workspace_dir),
            image_dir=str(image_dir),
            database_path=str(db_path),
            elapsed_seconds=time.perf_counter() - t0,
            error_message=str(exc),
        )


def run_colmap_pipeline(
    image_dir: Path | str,
    workspace_dir: Path | str,
    config: Optional[ColmapConfig] = None,
) -> ColmapRunResult:
    """Execute COLMAP SfM (and optional MVS) on an image folder and record metadata."""
    cfg = config or ColmapConfig()
    img_path = Path(image_dir).resolve()
    ws_path = Path(workspace_dir).resolve()
    ws_path.mkdir(parents=True, exist_ok=True)
    log_file = ws_path / "colmap.log"

    colmap_cmd = _resolve_colmap_command(cfg.executable)
    if colmap_cmd is not None:
        result = _run_with_cli(colmap_cmd, img_path, ws_path, cfg, log_file)
    elif cfg.use_pycolmap_fallback:
        try:
            import pycolmap  # noqa: F401
            result = _run_with_pycolmap(img_path, ws_path, cfg)
        except ImportError:
            result = ColmapRunResult(
                success=False,
                backend="unavailable",
                workspace_dir=str(ws_path),
                image_dir=str(img_path),
                database_path=str(ws_path / "database.db"),
                error_message=(
                    f"COLMAP executable '{cfg.executable}' not found in PATH and "
                    "pycolmap is not installed. Install COLMAP or set colmap.executable "
                    "in experiment_config.yaml."
                ),
            )
    else:
        result = ColmapRunResult(
            success=False,
            backend="unavailable",
            workspace_dir=str(ws_path),
            image_dir=str(img_path),
            database_path=str(ws_path / "database.db"),
            error_message=f"COLMAP executable '{cfg.executable}' not found in PATH.",
        )

    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": asdict(cfg),
        "result": asdict(result),
    }
    with open(ws_path / "colmap_run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return result
