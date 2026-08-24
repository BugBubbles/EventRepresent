#!/usr/bin/env python3
"""MVSEC Experiment 3: ViT-S/14 DPT A/B study.

The default run is a controlled two-job comparison using the aggressive
Experiment-2 LR profile:

- pretrained_10k: TESPEC-M 10k backbone+neck -> ViT-S/14 KITTI DPT
- random:         random TESPEC-M backbone+neck -> the same ViT-S/14 KITTI DPT

Both jobs are launched concurrently on two distinct GPUs.  Optional ``--seeds``
turns one pair into multiple independent controlled A/B pairs; e.g.
``--seeds 3407,3417 --gpus 0,1,2,3`` launches four jobs at once.

The runner validates the ViT-S checkpoint before training and validates every
produced best checkpoint before evaluation.  This prevents accidentally using a
ViT-L decoder or a stale legacy adapter in Experiment 3.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import shutil
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluate_mvsec_depth import safe_load
from models.event_depth import load_kitti_dpt_head
from models.kitti_dpt import KittiDPTHead
from scripts.run_mvsec_experiment2_discriminative_lr import validate_best_checkpoint as validate_shared_adapter_checkpoint
from scripts.run_mvsec_10k_vs_random import (
    ProtocolPlan,
    TrainingJob,
    assert_pair_is_controlled,
    asset_path,
    checkpoint_step,
    evaluate_protocol,
    make_training_jobs,
    parse_gpu_ids,
    patch_config,
    read_yaml,
    resolve_run_dir,
    run_training_jobs_parallel,
    train_command,
    verify_inputs,
    write_yaml,
)

CONFIGS = (
    REPO_ROOT / "configs/ablation/experiment3/mvsec_exp3_vits14_10k.yaml",
    REPO_ROOT / "configs/ablation/experiment3/mvsec_exp3_vits14_random.yaml",
)
PROTOCOL = "vits14_aggressive"
EXPECTED_DPT_VARIANT = "vits14"
EXPECTED_DPT_FEATURE_DIM = 384
EXPECTED_REASSEMBLY_CHANNELS = (48, 96, 192, 384)


def parse_seeds(value: str | None) -> list[int | None]:
    """Parse optional repeated-study seeds.

    ``None`` preserves the exact seeds/run names from the checked-in configs.
    Explicit seeds create suffixed run names and deterministically derive the
    encoder/adapter/DPT initialization seeds as seed/seed+1/seed+2.
    """
    if value is None:
        return [None]
    seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not seeds:
        raise ValueError("--seeds must contain at least one integer")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"--seeds must be unique, got: {value}")
    return seeds


def apply_seed(configuration: dict[str, Any], seed: int | None) -> dict[str, Any]:
    if seed is None:
        return copy.deepcopy(configuration)
    cfg = copy.deepcopy(configuration)
    cfg["training"]["seed"] = int(seed)
    depth = cfg["depth"]
    depth["encoder_initialization_seed"] = int(seed)
    depth["adapter_initialization_seed"] = int(seed) + 1
    depth["dpt_initialization_seed"] = int(seed) + 2
    cfg["run"]["name"] = f"{cfg['run']['name']}_seed{seed}"
    cfg.setdefault("comparison", {})["seed"] = int(seed)
    return cfg


def assert_vits14_config(configuration: dict[str, Any]) -> None:
    depth = configuration.get("depth", {})
    variant = depth.get("dpt_variant")
    if variant != EXPECTED_DPT_VARIANT:
        raise RuntimeError(
            f"Experiment 3 requires depth.dpt_variant={EXPECTED_DPT_VARIANT!r}, got {variant!r}"
        )
    if int(depth.get("adapter_readout_bottleneck_channels", -1)) != 128:
        raise RuntimeError(
            "Experiment 3 expects the shared 384 -> 128 -> 384 readout bottleneck"
        )
    comparison = configuration.get("comparison", {})
    if comparison.get("experiment") != 3:
        raise RuntimeError("Experiment 3 config must declare comparison.experiment: 3")


def verify_vits14_dpt_checkpoint(path: str | Path) -> dict[str, Any]:
    """Strict-load the configured DPT file into a ViT-S/14 decoder before jobs launch."""
    resolved = asset_path(path)
    head = KittiDPTHead(EXPECTED_DPT_VARIANT)
    report = load_kitti_dpt_head(head, resolved)
    if report["feature_dim"] != EXPECTED_DPT_FEATURE_DIM:
        raise RuntimeError(f"unexpected ViT-S feature width: {report['feature_dim']}")
    if tuple(report["reassemble_channels"]) != EXPECTED_REASSEMBLY_CHANNELS:
        raise RuntimeError(
            f"unexpected ViT-S reassembly channels: {report['reassemble_channels']}"
        )
    return report


def validate_vits14_best_checkpoint(
    checkpoint_path: Path,
    *,
    expected_run_name: str,
) -> dict[str, Any]:
    """Validate shared adapter plus the saved ViT-S/14 model/configuration shapes."""
    report = validate_shared_adapter_checkpoint(
        checkpoint_path,
        expected_run_name=expected_run_name,
        allow_legacy=False,
    )
    checkpoint = safe_load(checkpoint_path)
    configuration = checkpoint.get("configuration")
    if not isinstance(configuration, dict):
        raise RuntimeError(f"checkpoint has no configuration: {checkpoint_path}")
    depth = configuration.get("depth", {})
    if depth.get("dpt_variant") != EXPECTED_DPT_VARIANT:
        raise RuntimeError(
            "Experiment-3 checkpoint DPT variant mismatch: "
            f"expected={EXPECTED_DPT_VARIANT!r}, saved={depth.get('dpt_variant')!r}"
        )

    state = checkpoint.get("model")
    if not isinstance(state, dict):
        raise RuntimeError(f"checkpoint has no model state: {checkpoint_path}")
    adapter_key = "spatial_adapter.layers.0.3.weight"
    readout_key = "dpt_head.reassemble_blocks.readout_projects.0.0.weight"
    project_key = "dpt_head.reassemble_blocks.projects.0.conv.weight"
    for key in (adapter_key, readout_key, project_key):
        if key not in state:
            raise RuntimeError(f"Experiment-3 checkpoint missing required tensor: {key}")

    adapter_out = int(state[adapter_key].shape[0])
    readout_shape = tuple(map(int, state[readout_key].shape))
    project_shape = tuple(map(int, state[project_key].shape))
    if adapter_out != EXPECTED_DPT_FEATURE_DIM:
        raise RuntimeError(
            f"Experiment-3 adapter output is {adapter_out}, expected {EXPECTED_DPT_FEATURE_DIM}"
        )
    if readout_shape != (384, 768):
        raise RuntimeError(
            f"Experiment-3 ViT-S readout shape is {readout_shape}, expected (384, 768)"
        )
    if project_shape[:2] != (48, 384):
        raise RuntimeError(
            f"Experiment-3 P2 reassembly shape is {project_shape}, expected [48,384,1,1]"
        )
    report.update(
        {
            "dpt_variant": EXPECTED_DPT_VARIANT,
            "dpt_feature_dim": EXPECTED_DPT_FEATURE_DIM,
            "dpt_reassemble_channels": list(EXPECTED_REASSEMBLY_CHANNELS),
            "adapter_output_channels": adapter_out,
        }
    )
    return report


def prepare_pair(
    args: argparse.Namespace,
    report_root: Path,
    *,
    seed: int | None,
) -> ProtocolPlan:
    pretrained_path, random_path = CONFIGS
    pretrained_cfg = patch_config(
        apply_seed(read_yaml(pretrained_path), seed),
        mvsec_root=args.mvsec_root,
        pretrained_checkpoint=args.pretrained_checkpoint,
        dpt_checkpoint=args.dpt_checkpoint,
        smoke=args.smoke,
    )
    random_cfg = patch_config(
        apply_seed(read_yaml(random_path), seed),
        mvsec_root=args.mvsec_root,
        pretrained_checkpoint=args.pretrained_checkpoint,
        dpt_checkpoint=args.dpt_checkpoint,
        smoke=args.smoke,
    )
    assert_vits14_config(pretrained_cfg)
    assert_vits14_config(random_cfg)
    assert_pair_is_controlled(pretrained_cfg, random_cfg)
    verify_inputs(pretrained_cfg, require_dataset=not args.dry_run)
    verify_inputs(random_cfg, require_dataset=not args.dry_run)

    step = checkpoint_step(pretrained_cfg["pretrained_backbone"])
    label = PROTOCOL if seed is None else f"{PROTOCOL}_seed{seed}"
    if step != 10_000:
        print(f"WARNING [{label}]: pretrained checkpoint global_step={step}; expected 10000", flush=True)
    else:
        print(f"verified [{label}] TESPEC checkpoint global_step=10000", flush=True)

    dpt_report = verify_vits14_dpt_checkpoint(pretrained_cfg["depth"]["dpt_pretrained"])
    print(
        f"verified [{label}] ViT-S/14 DPT: feature_dim={dpt_report['feature_dim']} "
        f"reassemble={dpt_report['reassemble_channels']} tensors={dpt_report['tensors']}",
        flush=True,
    )

    generated_dir = report_root / "generated_configs"
    generated_pretrained = generated_dir / f"{label}_pretrained.yaml"
    generated_random = generated_dir / f"{label}_random.yaml"
    write_yaml(generated_pretrained, pretrained_cfg)
    write_yaml(generated_random, random_cfg)

    run_dirs = {
        "pretrained_10k": resolve_run_dir(pretrained_cfg),
        "random": resolve_run_dir(random_cfg),
    }
    if args.overwrite:
        for path in run_dirs.values():
            print(f"REMOVE [{label}] {path}", flush=True)
            shutil.rmtree(path, ignore_errors=True)
    elif not args.skip_training:
        occupied = [str(path) for path in run_dirs.values() if path.exists() and any(path.iterdir())]
        if occupied:
            raise FileExistsError(
                "Refusing to mix Experiment-3 outputs with existing runs. "
                "Use --overwrite to retrain or --skip-training to evaluate existing checkpoints. "
                "Existing: " + ", ".join(occupied)
            )

    return ProtocolPlan(
        protocol=label,
        run_dirs=run_dirs,
        commands={
            "pretrained_10k": train_command(generated_pretrained, args),
            "random": train_command(generated_random, args),
        },
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gpus",
        default=None,
        help=(
            "comma-separated physical GPU IDs/UUIDs. One A/B pair needs two GPUs; "
            "N explicit --seeds need 2*N GPUs. Defaults to CUDA_VISIBLE_DEVICES, "
            "or 0,1,2,3 when unset"
        ),
    )
    parser.add_argument(
        "--seeds",
        default=None,
        help=(
            "optional comma-separated independent study seeds. Example: "
            "--seeds 3407,3417 launches two A/B pairs (four concurrent jobs). "
            "Omit to preserve the checked-in Experiment-3 names/seeds."
        ),
    )
    parser.add_argument("--mvsec-root", default=None, help="override dataset.root")
    parser.add_argument(
        "--pretrained-checkpoint",
        default=None,
        help="override TESPEC 10k checkpoint used by pretrained branches",
    )
    parser.add_argument(
        "--dpt-checkpoint",
        default=None,
        help="override ViT-S/14 KITTI DPT-head checkpoint",
    )
    parser.add_argument(
        "--report-dir",
        default="runs/depth_ablation/experiment3_vits14_dpt",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="delete the exact target run directories before training",
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="evaluate already existing best.ckpt files",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate assets/configs/DPT shape and print GPU-mapped commands without opening MVSEC",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="1-epoch/small-batch pipeline smoke; generated run names receive _smoke",
    )
    parser.add_argument("--smoke-epochs", type=int, default=1)
    parser.add_argument("--smoke-train-batches", type=int, default=4)
    parser.add_argument("--smoke-val-batches", type=int, default=4)
    args = parser.parse_args(argv)
    if args.overwrite and args.skip_training:
        parser.error("--overwrite and --skip-training cannot be used together")
    try:
        args.parsed_seeds = parse_seeds(args.seeds)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main() -> None:
    args = parse_args()
    report_root = Path(args.report_dir)
    if not report_root.is_absolute():
        report_root = REPO_ROOT / report_root
    report_root.mkdir(parents=True, exist_ok=True)

    plans = [prepare_pair(args, report_root, seed=seed) for seed in args.parsed_seeds]
    gpu_ids = parse_gpu_ids(args.gpus)

    jobs: list[TrainingJob] = []
    if not args.skip_training:
        jobs = make_training_jobs(plans, gpu_ids)
        if args.dry_run:
            for job in jobs:
                print(f"DRY RUN [{job.label}] GPU={job.gpu}: {' '.join(job.command)}")
        else:
            run_training_jobs_parallel(jobs)

    if args.dry_run:
        results: dict[str, Any] = {
            plan.protocol: {
                "protocol": plan.protocol,
                "dry_run": True,
                "commands": plan.commands,
                "run_dirs": {name: str(path) for name, path in plan.run_dirs.items()},
                "gpu_mapping": {
                    job.variant: job.gpu for job in jobs if job.protocol == plan.protocol
                },
            }
            for plan in plans
        }
    else:
        checkpoint_validation: dict[str, Any] = {}
        for plan in plans:
            checkpoint_validation[plan.protocol] = {}
            for variant, run_dir in plan.run_dirs.items():
                checkpoint_path = run_dir / "checkpoints" / "best.ckpt"
                checkpoint_validation[plan.protocol][variant] = validate_vits14_best_checkpoint(
                    checkpoint_path,
                    expected_run_name=run_dir.name,
                )
                print(
                    f"CHECK [{plan.protocol}/{variant}] "
                    f"adapter={checkpoint_validation[plan.protocol][variant]['adapter_kind']} "
                    f"dpt={checkpoint_validation[plan.protocol][variant]['dpt_variant']} "
                    f"checkpoint={checkpoint_path}",
                    flush=True,
                )

        evaluation_gpu = gpu_ids[0] if gpu_ids else None
        results = {
            plan.protocol: evaluate_protocol(
                plan,
                args,
                report_root,
                evaluation_gpu=evaluation_gpu,
            )
            for plan in plans
        }
        for protocol, validation in checkpoint_validation.items():
            results[protocol]["checkpoint_validation"] = validation

    (report_root / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nreports: {report_root}")
    if args.smoke:
        print("NOTE: --smoke is an execution test only; do not use its metric ranking scientifically.")


if __name__ == "__main__":
    main()
