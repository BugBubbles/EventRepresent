#!/usr/bin/env python3
"""MVSEC Experiment 2: discriminative learning-rate A/B study.

Two LR profiles are provided by default:

- conservative: backbone 0.10x, neck 0.25x, adapter 1.00x, DPT 0.25x
- aggressive:   backbone 0.50x, neck 0.75x, adapter 1.00x, DPT 1.00x

Within each profile the pretrained/random pair is controlled: all training,
dataset, initialization and LR fields are identical except whether backbone+neck
are loaded from the TESPEC checkpoint.  With ``--profile both`` the four jobs are
launched concurrently on four distinct GPUs.

The runner deliberately validates every produced ``best.ckpt`` before evaluation.
New Experiment-2 checkpoints must contain the shared bottleneck adapter keys
(``spatial_adapter.readout_bottleneck.*``).  This prevents stale historical
``spatial_adapter.readout.{0..3}.*`` checkpoints from silently contaminating the
experiment even though the standalone evaluator remains backward compatible.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluate_mvsec_depth import safe_load
from scripts.run_mvsec_10k_vs_random import (
    ProtocolPlan,
    TrainingJob,
    assert_pair_is_controlled,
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

CONFIGS = {
    "conservative": (
        REPO_ROOT / "configs/ablation/experiment2/mvsec_exp2_conservative_10k.yaml",
        REPO_ROOT / "configs/ablation/experiment2/mvsec_exp2_conservative_random.yaml",
    ),
    "aggressive": (
        REPO_ROOT / "configs/ablation/experiment2/mvsec_exp2_aggressive_10k.yaml",
        REPO_ROOT / "configs/ablation/experiment2/mvsec_exp2_aggressive_random.yaml",
    ),
}


def _adapter_kind(checkpoint_path: Path) -> str:
    checkpoint = safe_load(checkpoint_path)
    state = checkpoint.get("model")
    if not isinstance(state, dict):
        raise RuntimeError(f"checkpoint has no model state: {checkpoint_path}")
    legacy = any(name.startswith("spatial_adapter.readout.") for name in state)
    shared = any(name.startswith("spatial_adapter.readout_bottleneck.") for name in state)
    if legacy and shared:
        return "mixed"
    if legacy:
        return "legacy_independent_readout"
    if shared:
        return "shared_readout_bottleneck"
    return "unknown"


def validate_best_checkpoint(
    checkpoint_path: Path,
    *,
    expected_run_name: str,
    allow_legacy: bool,
) -> dict[str, Any]:
    """Reject stale/mismatched Experiment-2 outputs before evaluation."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"missing trained best checkpoint: {checkpoint_path}")
    checkpoint = safe_load(checkpoint_path)
    configuration = checkpoint.get("configuration")
    if not isinstance(configuration, dict):
        raise RuntimeError(f"checkpoint has no configuration: {checkpoint_path}")
    actual_name = configuration.get("run", {}).get("name")
    if actual_name != expected_run_name:
        raise RuntimeError(
            "checkpoint run-name mismatch; refusing to evaluate a possibly stale file: "
            f"path={checkpoint_path}, expected={expected_run_name!r}, saved={actual_name!r}"
        )
    depth = configuration.get("depth", {})
    configured_bottleneck = depth.get("adapter_readout_bottleneck_channels")
    if configured_bottleneck is None:
        raise RuntimeError(
            f"checkpoint does not declare depth.adapter_readout_bottleneck_channels: {checkpoint_path}"
        )
    kind = _adapter_kind(checkpoint_path)
    if kind == "mixed" or kind == "unknown":
        raise RuntimeError(
            f"invalid/unknown adapter state in {checkpoint_path}: detected {kind}"
        )
    if kind != "shared_readout_bottleneck" and not allow_legacy:
        raise RuntimeError(
            "Experiment 2 requires a newly trained shared-bottleneck checkpoint, but "
            f"{checkpoint_path} is {kind}. Delete/retrain it (recommended: --overwrite). "
            "Use --allow-legacy-checkpoints only for historical evaluation, not for a new Experiment-2 result."
        )
    metadata_kind = checkpoint.get("adapter_architecture")
    if metadata_kind is not None and metadata_kind != kind:
        raise RuntimeError(
            f"checkpoint adapter metadata/state mismatch: metadata={metadata_kind!r}, detected={kind!r}"
        )
    return {
        "path": str(checkpoint_path),
        "run_name": actual_name,
        "adapter_kind": kind,
        "adapter_readout_bottleneck_channels": int(configured_bottleneck),
        "epoch": checkpoint.get("epoch"),
    }


def prepare_profile(profile: str, args: argparse.Namespace, report_root: Path) -> ProtocolPlan:
    pretrained_path, random_path = CONFIGS[profile]
    pretrained_cfg = patch_config(
        read_yaml(pretrained_path),
        mvsec_root=args.mvsec_root,
        pretrained_checkpoint=args.pretrained_checkpoint,
        dpt_checkpoint=args.dpt_checkpoint,
        smoke=args.smoke,
    )
    random_cfg = patch_config(
        read_yaml(random_path),
        mvsec_root=args.mvsec_root,
        pretrained_checkpoint=args.pretrained_checkpoint,
        dpt_checkpoint=args.dpt_checkpoint,
        smoke=args.smoke,
    )
    assert_pair_is_controlled(pretrained_cfg, random_cfg)
    verify_inputs(pretrained_cfg, require_dataset=not args.dry_run)
    verify_inputs(random_cfg, require_dataset=not args.dry_run)

    step = checkpoint_step(pretrained_cfg["pretrained_backbone"])
    if step != 10_000:
        print(
            f"WARNING [{profile}]: pretrained checkpoint global_step={step}; expected 10000",
            flush=True,
        )
    else:
        print(f"verified [{profile}] TESPEC checkpoint global_step=10000", flush=True)

    generated_dir = report_root / "generated_configs"
    generated_pretrained = generated_dir / f"{profile}_pretrained.yaml"
    generated_random = generated_dir / f"{profile}_random.yaml"
    write_yaml(generated_pretrained, pretrained_cfg)
    write_yaml(generated_random, random_cfg)

    run_dirs = {
        "pretrained_10k": resolve_run_dir(pretrained_cfg),
        "random": resolve_run_dir(random_cfg),
    }
    if args.overwrite:
        for path in run_dirs.values():
            print(f"REMOVE [{profile}] {path}", flush=True)
            shutil.rmtree(path, ignore_errors=True)
    elif not args.skip_training:
        occupied = [str(path) for path in run_dirs.values() if path.exists() and any(path.iterdir())]
        if occupied:
            raise FileExistsError(
                "Refusing to mix Experiment-2 outputs with existing runs. "
                "Use --overwrite to retrain or --skip-training to evaluate existing checkpoints. "
                "Existing: " + ", ".join(occupied)
            )

    return ProtocolPlan(
        protocol=profile,
        run_dirs=run_dirs,
        commands={
            "pretrained_10k": train_command(generated_pretrained, args),
            "random": train_command(generated_random, args),
        },
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--profile",
        choices=("conservative", "aggressive", "both"),
        default="both",
        help="both (default) runs conservative+aggressive, i.e. four A/B jobs",
    )
    parser.add_argument(
        "--gpus",
        default=None,
        help="comma-separated physical GPU IDs/UUIDs; both profiles require four distinct GPUs",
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
        help="override KITTI DPT-head checkpoint",
    )
    parser.add_argument(
        "--report-dir",
        default="runs/depth_ablation/experiment2_discriminative_lr",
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
        "--allow-legacy-checkpoints",
        action="store_true",
        help="allow historical independent-readout checkpoints only when intentionally evaluating old runs",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate assets/configs and print GPU-mapped commands without opening MVSEC",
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
    if args.allow_legacy_checkpoints and not args.skip_training:
        parser.error("--allow-legacy-checkpoints is only meaningful with --skip-training")
    return args


def main() -> None:
    args = parse_args()
    report_root = Path(args.report_dir)
    if not report_root.is_absolute():
        report_root = REPO_ROOT / report_root
    report_root.mkdir(parents=True, exist_ok=True)

    profiles = ("conservative", "aggressive") if args.profile == "both" else (args.profile,)
    plans = [prepare_profile(profile, args, report_root) for profile in profiles]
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
                checkpoint_validation[plan.protocol][variant] = validate_best_checkpoint(
                    checkpoint_path,
                    expected_run_name=run_dir.name,
                    allow_legacy=args.allow_legacy_checkpoints,
                )
                print(
                    f"CHECK [{plan.protocol}/{variant}] "
                    f"adapter={checkpoint_validation[plan.protocol][variant]['adapter_kind']} "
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
        for profile, validation in checkpoint_validation.items():
            results[profile]["checkpoint_validation"] = validation

    (report_root / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nreports: {report_root}")
    if args.smoke:
        print("NOTE: --smoke is an execution test only; do not use its metric ranking scientifically.")


if __name__ == "__main__":
    main()
