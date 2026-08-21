#!/usr/bin/env python3
"""One-command MVSEC A/B comparison: TESPEC 10k encoder vs random encoder.

The scientific control is deliberately strict: within a protocol, all fields are
identical except the encoder source (pretrained backbone+neck vs random) and the
run/metadata names.  When both protocols are requested, the four training jobs
(finetune/probe x pretrained/random) are launched concurrently on four distinct
GPUs, then the best checkpoints are evaluated on the complete validation split
and JSON/CSV reports are written.
"""
from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
LOWER_IS_BETTER = {"abs_rel", "rmse", "silog"}
HIGHER_IS_BETTER = {"delta1", "delta2", "delta3"}
CONFIGS = {
    "finetune": (
        REPO_ROOT / "configs/ablation/mvsec_10k_finetune.yaml",
        REPO_ROOT / "configs/ablation/mvsec_random_finetune.yaml",
    ),
    "probe": (
        REPO_ROOT / "configs/ablation/mvsec_10k_probe.yaml",
        REPO_ROOT / "configs/ablation/mvsec_random_probe.yaml",
    ),
}
VARIANT_ORDER = ("pretrained_10k", "random")


@dataclass
class ProtocolPlan:
    protocol: str
    run_dirs: dict[str, Path]
    commands: dict[str, list[str]]


@dataclass
class TrainingJob:
    protocol: str
    variant: str
    gpu: str
    command: list[str]

    @property
    def label(self) -> str:
        return f"{self.protocol}/{self.variant}"


def read_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text())


def write_yaml(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(value, sort_keys=False, allow_unicode=True))


def _remove_nested(value: dict[str, Any], path: tuple[str, ...]) -> None:
    node: Any = value
    for key in path[:-1]:
        if not isinstance(node, dict) or key not in node:
            return
        node = node[key]
    if isinstance(node, dict):
        node.pop(path[-1], None)


def controlled_view(configuration: dict[str, Any]) -> dict[str, Any]:
    """Return fields that must be exactly equal across an A/B pair."""
    result = copy.deepcopy(configuration)
    for path in (
        ("pretrained_backbone",),
        ("run", "name"),
        ("depth", "pretrained_components"),
        ("comparison", "variant"),
    ):
        _remove_nested(result, path)
    return result


def assert_pair_is_controlled(pretrained: dict[str, Any], random_cfg: dict[str, Any]) -> None:
    if controlled_view(pretrained) != controlled_view(random_cfg):
        left = yaml.safe_dump(controlled_view(pretrained), sort_keys=True)
        right = yaml.safe_dump(controlled_view(random_cfg), sort_keys=True)
        raise RuntimeError(
            "A/B configs differ outside the allowed initialization fields.\n"
            f"--- pretrained controlled fields ---\n{left}"
            f"--- random controlled fields ---\n{right}"
        )
    if not pretrained.get("pretrained_backbone"):
        raise RuntimeError("pretrained variant must provide pretrained_backbone")
    if set(pretrained["depth"].get("pretrained_components", ())) != {"backbone", "neck"}:
        raise RuntimeError("pretrained variant must load exactly backbone+neck")
    if random_cfg.get("pretrained_backbone") is not None:
        raise RuntimeError("random variant must set pretrained_backbone: null")
    if random_cfg["depth"].get("pretrained_components") not in ([], (), None):
        raise RuntimeError("random variant must not load pretrained components")


def patch_config(
    configuration: dict[str, Any],
    *,
    mvsec_root: str | None,
    pretrained_checkpoint: str | None,
    dpt_checkpoint: str | None,
    smoke: bool,
) -> dict[str, Any]:
    cfg = copy.deepcopy(configuration)
    if mvsec_root:
        cfg["dataset"]["root"] = str(Path(mvsec_root).expanduser())
    if pretrained_checkpoint and cfg.get("pretrained_backbone"):
        cfg["pretrained_backbone"] = str(Path(pretrained_checkpoint).expanduser())
    if dpt_checkpoint:
        cfg["depth"]["dpt_pretrained"] = str(Path(dpt_checkpoint).expanduser())
    if smoke:
        cfg["run"]["name"] += "_smoke"
        cfg.setdefault("comparison", {})["smoke_only"] = True
    return cfg


def resolve_run_dir(configuration: dict[str, Any]) -> Path:
    run = configuration["run"]
    root = Path(run.get("root", "runs"))
    if not root.is_absolute():
        root = REPO_ROOT / root
    return root / run.get("task", "depth") / run["name"]


def asset_path(path: str | Path) -> Path:
    value = Path(path).expanduser()
    return value if value.is_absolute() else REPO_ROOT / value


def verify_inputs(configuration: dict[str, Any], *, require_dataset: bool = True) -> None:
    if require_dataset:
        dataset_root = asset_path(configuration["dataset"]["root"])
        if not dataset_root.exists():
            raise FileNotFoundError(f"MVSEC root does not exist: {dataset_root}")
    dpt = configuration["depth"].get("dpt_pretrained")
    if dpt and not asset_path(dpt).is_file():
        raise FileNotFoundError(
            f"DPT checkpoint does not exist: {asset_path(dpt)}. "
            "Pass --dpt-checkpoint PATH if it is stored elsewhere."
        )
    ssl = configuration.get("pretrained_backbone")
    if ssl and not asset_path(ssl).is_file():
        raise FileNotFoundError(
            f"10k SSL checkpoint does not exist: {asset_path(ssl)}. "
            "Pass --pretrained-checkpoint PATH if it is stored elsewhere."
        )


def checkpoint_step(path: str | Path) -> int | None:
    safe = [
        np.core.multiarray.scalar,
        np.core.multiarray._reconstruct,
        np.ndarray,
        np.dtype,
    ]
    if hasattr(np, "dtypes"):
        safe.extend(
            getattr(np.dtypes, name)
            for name in dir(np.dtypes)
            if name.endswith("DType")
        )
    with torch.serialization.safe_globals(safe):
        checkpoint = torch.load(asset_path(path), map_location="cpu", weights_only=True)
    step = checkpoint.get("global_step")
    return None if step is None else int(step)


def run_command(command: list[str], *, gpu: str | None = None) -> None:
    env = None
    gpu_note = ""
    if gpu is not None:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu
        gpu_note = f" [GPU {gpu}]"
    print(f"\n${gpu_note}", " ".join(map(str, command)), flush=True)
    subprocess.run(command, cwd=REPO_ROOT, check=True, env=env)


def train_command(config_path: Path, args: argparse.Namespace) -> list[str]:
    command = [sys.executable, "train_mvsec_depth.py", "--config", str(config_path)]
    if args.smoke:
        command += [
            "--epochs", str(args.smoke_epochs),
            "--max-train-batches", str(args.smoke_train_batches),
            "--max-val-batches", str(args.smoke_val_batches),
        ]
    return command


def parse_gpu_ids(value: str | None) -> list[str]:
    """Resolve physical GPU IDs/UUIDs used to isolate child training processes."""
    raw = value if value is not None else os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None or not raw.strip():
        gpu_ids = ["0", "1", "2", "3"]
    else:
        gpu_ids = [item.strip() for item in raw.split(",") if item.strip()]
    if not gpu_ids:
        raise ValueError("no GPU IDs were provided")
    if len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError(f"GPU IDs must be distinct, got: {','.join(gpu_ids)}")
    return gpu_ids


def make_training_jobs(plans: list[ProtocolPlan], gpu_ids: list[str]) -> list[TrainingJob]:
    job_specs = [
        (plan.protocol, variant, plan.commands[variant])
        for plan in plans
        for variant in VARIANT_ORDER
    ]
    if len(gpu_ids) < len(job_specs):
        raise ValueError(
            f"{len(job_specs)} concurrent training jobs require {len(job_specs)} distinct GPUs, "
            f"but only {len(gpu_ids)} were provided: {','.join(gpu_ids)}. "
            "Use --gpus or CUDA_VISIBLE_DEVICES to expose enough GPUs."
        )
    return [
        TrainingJob(protocol=protocol, variant=variant, gpu=gpu_ids[index], command=command)
        for index, (protocol, variant, command) in enumerate(job_specs)
    ]


def _stop_processes(processes: list[tuple[TrainingJob, subprocess.Popen[Any]]]) -> None:
    for _job, process in processes:
        if process.poll() is None:
            process.terminate()
    for _job, process in processes:
        if process.poll() is None:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def run_training_jobs_parallel(jobs: list[TrainingJob]) -> None:
    """Launch all training jobs before waiting, with one visible GPU per child."""
    processes: list[tuple[TrainingJob, subprocess.Popen[Any]]] = []
    try:
        for job in jobs:
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = job.gpu
            print(f"LAUNCH [{job.label}] GPU={job.gpu}: {' '.join(job.command)}", flush=True)
            process = subprocess.Popen(job.command, cwd=REPO_ROOT, env=env)
            processes.append((job, process))

        active = list(processes)
        while active:
            for job, process in list(active):
                return_code = process.poll()
                if return_code is None:
                    continue
                active.remove((job, process))
                if return_code != 0:
                    _stop_processes(active)
                    raise subprocess.CalledProcessError(return_code, job.command)
                print(f"DONE   [{job.label}] GPU={job.gpu}", flush=True)
            if active:
                time.sleep(0.2)
    except BaseException:
        _stop_processes(processes)
        raise


def compare_metrics(pretrained: dict[str, float], random_values: dict[str, float]) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    metric_names = sorted((LOWER_IS_BETTER | HIGHER_IS_BETTER) & pretrained.keys() & random_values.keys())
    for name in metric_names:
        p = float(pretrained[name])
        r = float(random_values[name])
        if name in LOWER_IS_BETTER:
            gain = r - p
            relative = 100.0 * gain / abs(r) if r else float("nan")
            winner = "pretrained_10k" if p < r else "random" if p > r else "tie"
        else:
            gain = p - r
            relative = 100.0 * gain / abs(r) if r else float("nan")
            winner = "pretrained_10k" if p > r else "random" if p < r else "tie"
        rows.append({
            "metric": name,
            "pretrained_10k": p,
            "random": r,
            "absolute_improvement": gain,
            "relative_improvement_percent": relative,
            "winner": winner,
        })
    return rows


def print_comparison(protocol: str, rows: list[dict[str, Any]]) -> None:
    print(f"\n=== {protocol}: 10k pretrained vs random ===")
    print(f"{'metric':<10} {'pretrained':>12} {'random':>12} {'rel_gain%':>12} {'winner':>14}")
    for row in rows:
        print(
            f"{row['metric']:<10} {row['pretrained_10k']:>12.6f} "
            f"{row['random']:>12.6f} {row['relative_improvement_percent']:>12.3f} "
            f"{row['winner']:>14}"
        )


def prepare_protocol(protocol: str, args: argparse.Namespace, report_root: Path) -> ProtocolPlan:
    pretrained_path, random_path = CONFIGS[protocol]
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
        print(f"WARNING: pretrained checkpoint reports global_step={step}, expected 10000", flush=True)
    else:
        print("verified TESPEC checkpoint global_step=10000", flush=True)

    generated_dir = report_root / "generated_configs"
    generated_pretrained = generated_dir / f"{protocol}_pretrained.yaml"
    generated_random = generated_dir / f"{protocol}_random.yaml"
    write_yaml(generated_pretrained, pretrained_cfg)
    write_yaml(generated_random, random_cfg)

    run_dirs = {
        "pretrained_10k": resolve_run_dir(pretrained_cfg),
        "random": resolve_run_dir(random_cfg),
    }
    if args.overwrite:
        for path in run_dirs.values():
            shutil.rmtree(path, ignore_errors=True)
    elif not args.skip_training:
        occupied = [str(path) for path in run_dirs.values() if path.exists() and any(path.iterdir())]
        if occupied:
            raise FileExistsError(
                "Refusing to mix a new A/B run with existing outputs. "
                "Use --overwrite or --skip-training. Existing: " + ", ".join(occupied)
            )

    commands = {
        "pretrained_10k": train_command(generated_pretrained, args),
        "random": train_command(generated_random, args),
    }
    return ProtocolPlan(protocol=protocol, run_dirs=run_dirs, commands=commands)


def evaluate_protocol(
    plan: ProtocolPlan,
    args: argparse.Namespace,
    report_root: Path,
    *,
    evaluation_gpu: str | None,
) -> dict[str, Any]:
    checkpoints = {name: path / "checkpoints" / "best.ckpt" for name, path in plan.run_dirs.items()}
    for path in checkpoints.values():
        if not path.is_file():
            raise FileNotFoundError(f"missing trained best checkpoint: {path}")

    evaluation_path = report_root / f"{plan.protocol}_evaluation.json"
    run_command([
        sys.executable,
        "evaluate_mvsec_depth.py",
        str(checkpoints["pretrained_10k"]),
        str(checkpoints["random"]),
        "--output",
        str(evaluation_path),
    ], gpu=evaluation_gpu)
    evaluation = json.loads(evaluation_path.read_text())
    pretrained_metrics = evaluation[str(checkpoints["pretrained_10k"])]["global_validation"]
    random_metrics = evaluation[str(checkpoints["random"])]["global_validation"]
    rows = compare_metrics(pretrained_metrics, random_metrics)
    print_comparison(plan.protocol, rows)

    if not rows:
        raise RuntimeError(f"evaluation for {plan.protocol} did not return any comparison metrics")
    csv_path = report_root / f"{plan.protocol}_comparison.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "protocol": plan.protocol,
        "smoke_only": bool(args.smoke),
        "checkpoints": {name: str(path) for name, path in checkpoints.items()},
        "metrics": {"pretrained_10k": pretrained_metrics, "random": random_metrics},
        "comparison": rows,
    }
    (report_root / f"{plan.protocol}_comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--protocol",
        choices=("finetune", "probe", "both"),
        default="both",
        help="both (default) launches all four A/B jobs concurrently; select one protocol for a two-job run",
    )
    parser.add_argument(
        "--gpus",
        default=None,
        help=(
            "comma-separated physical GPU IDs/UUIDs. Defaults to the current "
            "CUDA_VISIBLE_DEVICES list, or 0,1,2,3 when it is unset"
        ),
    )
    parser.add_argument("--mvsec-root", default=None, help="override dataset.root in all configs")
    parser.add_argument("--pretrained-checkpoint", default=None, help="override the included 10k checkpoint")
    parser.add_argument("--dpt-checkpoint", default=None, help="override KITTI DPT-head checkpoint")
    parser.add_argument("--report-dir", default="runs/depth_ablation/comparison_10k_vs_random")
    parser.add_argument("--overwrite", action="store_true", help="delete target A/B run directories first")
    parser.add_argument("--skip-training", action="store_true", help="only evaluate existing best.ckpt files")
    parser.add_argument("--dry-run", action="store_true", help="validate configs/checkpoints and print GPU-mapped commands")
    parser.add_argument("--smoke", action="store_true", help="pipeline smoke only; results are not scientific")
    parser.add_argument("--smoke-epochs", type=int, default=1)
    parser.add_argument("--smoke-train-batches", type=int, default=4)
    parser.add_argument("--smoke-val-batches", type=int, default=4)
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    report_root = Path(args.report_dir)
    if not report_root.is_absolute():
        report_root = REPO_ROOT / report_root
    report_root.mkdir(parents=True, exist_ok=True)

    protocols = ("finetune", "probe") if args.protocol == "both" else (args.protocol,)
    plans = [prepare_protocol(protocol, args, report_root) for protocol in protocols]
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
        results = {
            plan.protocol: {
                "protocol": plan.protocol,
                "dry_run": True,
                "commands": plan.commands,
                "gpu_mapping": {
                    job.variant: job.gpu
                    for job in jobs
                    if job.protocol == plan.protocol
                },
            }
            for plan in plans
        }
    else:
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

    (report_root / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nreports: {report_root}")
    if args.smoke:
        print("NOTE: --smoke limits data/epochs; do not use its metric ranking as a scientific conclusion.")


if __name__ == "__main__":
    main()
