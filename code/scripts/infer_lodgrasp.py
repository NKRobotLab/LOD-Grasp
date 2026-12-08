#!/usr/bin/env python3
"""Offline LOD-Grasp inference from retained object/scene point clouds.

The script preserves the formal ordering: generate 150 candidates, evaluate
them with the same language mode, threshold confidence, apply the retained
grasp-frame correction, collision-filter against the scene cloud, and select
the highest-scoring remaining grasp. It does not launch Isaac Sim.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/inference_final.yaml"
    )
    parser.add_argument(
        "--point-cloud", type=Path, help="Object cloud as .npy or .npz (N x >=3)."
    )
    parser.add_argument(
        "--scene-point-cloud",
        type=Path,
        help="Scene cloud with the target object removed, used for collision filtering.",
    )
    parser.add_argument("--instruction", help="Natural-language task instruction.")
    parser.add_argument(
        "--strict-condition",
        default=None,
        help="Optional structured condition, e.g. 'handle up'.",
    )
    parser.add_argument(
        "--language-mode",
        choices=("qwen_anchor", "clip_natural", "clip_strict"),
        default=None,
    )
    parser.add_argument("--qwen-model", type=Path, default=None)
    parser.add_argument("--generator-checkpoint", type=Path, default=None)
    parser.add_argument("--evaluator-checkpoint", type=Path, default=None)
    parser.add_argument("--num-candidates", type=int, default=None)
    parser.add_argument("--confidence-threshold", type=float, default=None)
    parser.add_argument("--collision-threshold", type=float, default=None)
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--output", type=Path, default=Path("lodgrasp_prediction.npz"))
    parser.add_argument(
        "--allow-no-collision-filter",
        action="store_true",
        help="Permit proposal/evaluator output without a scene collision cloud.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Parse and validate the config without importing model dependencies.",
    )
    return parser.parse_args()


def load_yaml(path: Path) -> dict:
    import yaml

    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    return data


def load_points(path: Path):
    import numpy as np

    if path.suffix.lower() == ".npy":
        points = np.load(path, allow_pickle=False)
    elif path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            for key in ("points", "object_pc", "object_pc_sampled", "scene_pc"):
                if key in archive:
                    points = archive[key]
                    break
            else:
                raise KeyError(
                    f"No recognized point-cloud key in {path}: {archive.files}"
                )
    else:
        raise ValueError(f"Unsupported point-cloud extension: {path.suffix}")
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] < 3 or not np.isfinite(points[:, :3]).all():
        raise ValueError(f"Expected finite N x >=3 point cloud, got {points.shape}")
    if len(points) == 0:
        raise ValueError(f"Point cloud is empty: {path}")
    return points[:, :3]


def require_path(path: Path | None, label: str, *, directory: bool = False) -> Path:
    if path is None:
        raise ValueError(f"Missing {label} path.")
    path = path.expanduser().resolve()
    valid = path.is_dir() if directory else path.is_file()
    if not valid:
        raise FileNotFoundError(f"{label} does not exist: {path}")
    return path


def main() -> None:
    args = parse_args()
    config_path = require_path(args.config, "config")
    raw_cfg = load_yaml(config_path)

    required_sections = {"data", "diffusion", "discriminator", "eval", "selection"}
    missing = sorted(required_sections - raw_cfg.keys())
    if missing:
        raise ValueError(f"Config is missing sections: {missing}")
    if args.validate_only:
        print(
            json.dumps(
                {"config": str(config_path), "sections": sorted(raw_cfg)}, indent=2
            )
        )
        return

    if args.point_cloud is None or not args.instruction:
        raise ValueError(
            "--point-cloud and --instruction are required unless --validate-only is used."
        )

    language_mode = args.language_mode or str(
        raw_cfg.get("language_mode", "qwen_anchor")
    )
    qwen_value = args.qwen_model or Path(str(raw_cfg.get("qwen_model", "")))
    if language_mode == "qwen_anchor":
        qwen_path = require_path(qwen_value, "Qwen model directory", directory=True)
        os.environ["LODGRASP_QWEN_MODEL"] = str(qwen_path)
    os.environ["LODGRASP_LANGUAGE_MODE"] = language_mode
    os.environ["LOD_LANGUAGE_MODE"] = language_mode
    os.environ["LODGRASP_STRICT_CHECKPOINT_AUDIT"] = "1"

    generator_path = args.generator_checkpoint or Path(
        str(raw_cfg["eval"]["checkpoint"])
    )
    evaluator_path = args.evaluator_checkpoint or Path(
        str(raw_cfg["discriminator"]["checkpoint"])
    )
    generator_path = require_path(generator_path, "generator checkpoint")
    evaluator_path = require_path(evaluator_path, "evaluator checkpoint")
    raw_cfg["eval"]["checkpoint"] = str(generator_path)
    raw_cfg["discriminator"]["checkpoint"] = str(evaluator_path)

    selection = raw_cfg["selection"]
    num_candidates = args.num_candidates or int(selection["candidates"])
    confidence_threshold = (
        args.confidence_threshold
        if args.confidence_threshold is not None
        else float(selection["confidence_threshold"])
    )
    collision_threshold = (
        args.collision_threshold
        if args.collision_threshold is not None
        else float(selection["collision_threshold_m"])
    )
    if num_candidates <= 0:
        raise ValueError("--num-candidates must be positive.")

    object_points = load_points(require_path(args.point_cloud, "object point cloud"))
    scene_points = None
    if args.scene_point_cloud is not None:
        scene_points = load_points(
            require_path(args.scene_point_cloud, "scene point cloud")
        )
    elif not args.allow_no_collision_filter:
        raise ValueError(
            "Formal selection requires --scene-point-cloud. Use "
            "--allow-no-collision-filter only for proposal inspection."
        )

    random.seed(args.seed)
    import numpy as np
    import torch

    np.random.seed(args.seed % (2**32 - 1))
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    runtime_root = ROOT / "lodgrasp"
    sys.path.insert(0, str(runtime_root))
    sys.path.insert(0, str(runtime_root / "pointnet2_ops"))
    from omegaconf import OmegaConf
    from lod_grasp.inference import LODGraspSampler

    cfg = OmegaConf.create(raw_cfg)
    sampler = LODGraspSampler(cfg)
    grasps, scores, raw_grasps, raw_scores = LODGraspSampler.run_inference(
        object_points,
        sampler,
        natural_text=[args.instruction],
        strict_text=[args.strict_condition] if args.strict_condition else None,
        grasp_threshold=confidence_threshold,
        num_grasps=num_candidates,
        topk_num_grasps=-1,
        min_grasps=1,
        max_tries=1,
        remove_outliers=False,
        return_raw=True,
    )
    grasps = grasps.detach().cpu().numpy()
    scores = scores.detach().cpu().numpy()
    raw_grasps = raw_grasps.detach().cpu().numpy()
    raw_scores = raw_scores.detach().cpu().numpy()

    correction_deg = float(selection["local_grasp_frame_correction_z_deg"])
    angle = np.deg2rad(correction_deg)
    correction = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0, 0.0],
            [np.sin(angle), np.cos(angle), 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    grasps = np.asarray([pose @ correction for pose in grasps])
    raw_grasps = np.asarray([pose @ correction for pose in raw_grasps])

    collision_mask = np.ones(len(grasps), dtype=bool)
    if scene_points is not None:
        from lod_grasp.robot import get_gripper_info
        from lod_grasp.utils.point_cloud_utils import filter_colliding_grasps

        collision_mesh = get_gripper_info(
            str(raw_cfg["data"]["gripper_name"])
        ).collision_mesh
        collision_mask = filter_colliding_grasps(
            scene_pc=scene_points,
            grasp_poses=grasps,
            gripper_collision_mesh=collision_mesh,
            collision_threshold=collision_threshold,
        )

    collision_free_grasps = grasps[collision_mask]
    collision_free_scores = scores[collision_mask]
    if len(collision_free_grasps) == 0:
        raise RuntimeError("No collision-free candidate remains after filtering.")
    best_index = int(np.argmax(collision_free_scores))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        selected_grasp=collision_free_grasps[best_index],
        selected_score=collision_free_scores[best_index],
        raw_generated_grasps=raw_grasps,
        raw_evaluator_scores=raw_scores,
        confidence_filtered_grasps=grasps,
        confidence_filtered_scores=scores,
        collision_free_mask=collision_mask,
        collision_free_grasps=collision_free_grasps,
        collision_free_scores=collision_free_scores,
        instruction=np.asarray(args.instruction),
        strict_condition=np.asarray(args.strict_condition or ""),
        language_mode=np.asarray(language_mode),
        seed=np.asarray(args.seed),
    )
    print(f"Saved {args.output.resolve()}")
    print(
        f"raw={len(raw_grasps)} confidence_kept={len(grasps)} "
        f"collision_free={len(collision_free_grasps)} selected_score="
        f"{float(collision_free_scores[best_index]):.6f}"
    )


if __name__ == "__main__":
    main()
