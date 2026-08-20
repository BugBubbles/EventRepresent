#!/usr/bin/env python3
"""One-command MVSEC A/B comparison: TESPEC 10k encoder vs random encoder.

The scientific control is deliberately strict: within a protocol, all fields are
identical except the encoder source (pretrained backbone+neck vs random) and the
run/metadata names.  The script trains both variants sequentially, evaluates the
best checkpoints on the complete validation split, and writes JSON/CSV reports.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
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


def run_command(command: list[str]) -> None:
    print("\n$", " ".join(map(str, command)), flush=True)
    subprocess.run(command, cwd=REPO_ROOT, check=True)


def train_command(config_path: Path, args: argparse.Namespace) -> list[str]:
    command = [sys.executable, "train_mvsec_depth.py", "--config", str(config_path)]
    if args.smoke:
        command += [
            "--epochs", str(args.smoke_epochs),
            "--max-train-batches", str(args.smoke_train_batches),
            "--max-val-batches", str(args.smoke_val_batches),
        ]
    return command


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


def run_protocol(protocol: str, args: argparse.Namespace, report_root: Path) -> dict[str, Any]:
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
    if args.dry_run:
        for command in commands.values():
            print("DRY RUN:", " ".join(command))
        return {"protocol": protocol, "dry_run": True, "commands": commands}

    if not args.skip_training:
        run_command(commands["pretrained_10k"])
        run_command(commands["random"])

    checkpoints = {name: path / "checkpoints" / "best.ckpt" for name, path in run_dirs.items()}
    for path in checkpoints.values():
        if not path.is_file():
            raise FileNotFoundError(f"missing trained best checkpoint: {path}")

    evaluation_path = report_root / f"{protocol}_evaluation.json"
    run_command([
        sys.executable,
        "evaluate_mvsec_depth.py",
        str(checkpoints["pretrained_10k"]),
        str(checkpoints["random"]),
        "--output",
        str(evaluation_path),
    ])
    evaluation = json.loads(evaluation_path.read_text())
    pretrained_metrics = evaluation[str(checkpoints["pretrained_10k"])]["global_validation"]
    random_metrics = evaluation[str(checkpoints["random"])]["global_validation"]
    rows = compare_metrics(pretrained_metrics, random_metrics)
    print_comparison(protocol, rows)

    csv_path = report_root / f"{protocol}_comparison.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "protocol": protocol,
        "smoke_only": bool(args.smoke),
        "checkpoints": {name: str(path) for name, path in checkpoints.items()},
        "metrics": {"pretrained_10k": pretrained_metrics, "random": random_metrics},
        "comparison": rows,
    }
    (report_root / f"{protocol}_comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--protocol",
        choices=("finetune", "probe", "both"),
        default="finetune",
        help="finetune=full downstream A/B; probe=freeze encoder+DPT and train adapter only",
    )
    parser.add_argument("--mvsec-root", default=None, help="override dataset.root in both configs")
    parser.add_argument("--pretrained-checkpoint", default=None, help="override the included 10k checkpoint")
    parser.add_argument("--dpt-checkpoint", default=None, help="override KITTI DPT-head checkpoint")
    parser.add_argument("--report-dir", default="runs/depth_ablation/comparison_10k_vs_random")
    parser.add_argument("--overwrite", action="store_true", help="delete target A/B run directories first")
    parser.add_argument("--skip-training", action="store_true", help="only evaluate existing best.ckpt files")
    parser.add_argument("--dry-run", action="store_true", help="validate configs/checkpoints and print commands")
    parser.add_argument("--smoke", action="store_true", help="pipeline smoke only; results are not scientific")
    parser.add_argument("--smoke-epochs", type=int, default=1)
    parser.add_argument("--smoke-train-batches", type=int, default=4)
    parser.add_argument("--smoke-val-batches", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report_root = Path(args.report_dir)
    if not report_root.is_absolute():
        report_root = REPO_ROOT / report_root
    report_root.mkdir(parents=True, exist_ok=True)

    protocols = ("finetune", "probe") if args.protocol == "both" else (args.protocol,)
    results = {}
    for protocol in protocols:
        results[protocol] = run_protocol(protocol, args, report_root)
    (report_root / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nreports: {report_root}")
    if args.smoke:
        print("NOTE: --smoke limits data/epochs; do not use its metric ranking as a scientific conclusion.")


if __name__ == "__main__":
    main()
