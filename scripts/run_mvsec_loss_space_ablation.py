#!/usr/bin/env python3
"""Short controlled MVSEC loss-space study (linear vs log vs inverse depth).

The network/output interface is identical in all three jobs: EventDepthModel
keeps the native KITTI DPT metric-depth output ``min_depth + ReLU(raw)``.  Only
``depth.loss_space`` changes, so the experiment isolates the regression-error
parameterization requested by O05 without invalidating the pretrained DPT head.

By default the three 3-epoch jobs run concurrently on three GPUs.  ``--smoke``
limits batches and is only an execution check, not a scientific comparison.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


LOSS_SPACES = ("linear", "log", "inverse")


def asset_path(path: str | Path) -> Path:
    value = Path(path).expanduser()
    return value if value.is_absolute() else REPO_ROOT / value


def read_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text())


def write_yaml(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(value, sort_keys=False, allow_unicode=True))


def parse_gpus(value: str | None) -> list[str]:
    raw = value if value is not None else os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None or not raw.strip():
        values = ["0", "1", "2"]
    else:
        values = [item.strip() for item in raw.split(",") if item.strip()]
    if len(values) < len(LOSS_SPACES):
        raise ValueError(
            f"loss-space ablation launches {len(LOSS_SPACES)} concurrent jobs and "
            f"requires at least {len(LOSS_SPACES)} distinct GPUs; got {values}"
        )
    if len(set(values[: len(LOSS_SPACES)])) != len(LOSS_SPACES):
        raise ValueError("the first three GPU IDs must be distinct")
    return values[: len(LOSS_SPACES)]


def patch_config(base: dict[str, Any], args, loss_space: str) -> dict[str, Any]:
    cfg = copy.deepcopy(base)
    cfg.setdefault("depth", {})["loss_space"] = loss_space
    cfg["depth"]["gradient_weight"] = float(args.gradient_weight)
    cfg.setdefault("training", {})["epochs"] = int(args.epochs)
    cfg.setdefault("run", {})["root"] = cfg.get("run", {}).get("root", "runs")
    cfg["run"]["task"] = "depth_ablation"
    cfg["run"]["name"] = f"mvsec_loss_space_{loss_space}"
    cfg["comparison"] = {
        "experiment": "loss_space",
        "loss_space": loss_space,
        "controlled_fields": [
            "depth.loss_space",
        ],
    }
    if args.mvsec_root:
        cfg["dataset"]["root"] = str(Path(args.mvsec_root).expanduser())
    if args.pretrained_checkpoint:
        cfg["pretrained_backbone"] = str(Path(args.pretrained_checkpoint).expanduser())
    if args.dpt_checkpoint:
        cfg["depth"]["dpt_pretrained"] = str(Path(args.dpt_checkpoint).expanduser())
    if args.smoke:
        cfg["run"]["name"] += "_smoke"
        cfg["comparison"]["smoke_only"] = True
    return cfg


def verify_assets(cfg: dict[str, Any]) -> None:
    root = asset_path(cfg["dataset"]["root"])
    if not root.exists():
        raise FileNotFoundError(f"MVSEC root does not exist: {root}")
    ssl = cfg.get("pretrained_backbone")
    if ssl and not asset_path(ssl).is_file():
        raise FileNotFoundError(f"pretrained backbone does not exist: {asset_path(ssl)}")
    dpt = cfg["depth"].get("dpt_pretrained")
    if dpt and not asset_path(dpt).is_file():
        raise FileNotFoundError(f"DPT checkpoint does not exist: {asset_path(dpt)}")


def resolve_run_dir(cfg: dict[str, Any]) -> Path:
    root = Path(cfg["run"].get("root", "runs"))
    if not root.is_absolute():
        root = REPO_ROOT / root
    return root / cfg["run"].get("task", "depth") / cfg["run"]["name"]


def training_command(config_path: Path, args) -> list[str]:
    command = [sys.executable, "train_mvsec_depth.py", "--config", str(config_path)]
    if args.smoke:
        command += [
            "--epochs", "1",
            "--max-train-batches", str(args.smoke_train_batches),
            "--max-val-batches", str(args.smoke_val_batches),
        ]
    elif args.max_train_batches is not None:
        command += ["--max-train-batches", str(args.max_train_batches)]
        if args.max_val_batches is not None:
            command += ["--max-val-batches", str(args.max_val_batches)]
    return command


def run_parallel(jobs: list[tuple[str, str, list[str]]]) -> None:
    processes: list[tuple[str, subprocess.Popen[Any]]] = []
    try:
        for label, gpu, command in jobs:
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu
            print(f"LAUNCH [{label}] GPU={gpu}: {' '.join(command)}", flush=True)
            processes.append((label, subprocess.Popen(command, cwd=REPO_ROOT, env=env)))
        active = list(processes)
        while active:
            for label, process in list(active):
                code = process.poll()
                if code is None:
                    continue
                active.remove((label, process))
                if code != 0:
                    for _, other in active:
                        if other.poll() is None:
                            other.terminate()
                    raise subprocess.CalledProcessError(code, process.args)
                print(f"DONE   [{label}]", flush=True)
            if active:
                time.sleep(0.2)
    except BaseException:
        for _, process in processes:
            if process.poll() is None:
                process.terminate()
        raise


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-config", default="configs/mvsec_depth_m.yaml")
    parser.add_argument("--gpus", default=None, help="three comma-separated physical GPU IDs")
    parser.add_argument("--epochs", type=int, default=3, help="short-study epochs (default: 3)")
    parser.add_argument("--gradient-weight", type=float, default=0.1)
    parser.add_argument("--mvsec-root", default=None)
    parser.add_argument("--pretrained-checkpoint", default=None)
    parser.add_argument("--dpt-checkpoint", default=None)
    parser.add_argument("--report-dir", default="runs/depth_ablation/loss_space")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-train-batches", type=int, default=4)
    parser.add_argument("--smoke-val-batches", type=int, default=4)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    args = parser.parse_args(argv)
    if not 1 <= args.epochs <= 20:
        parser.error("--epochs must be in [1, 20]")
    if args.gradient_weight < 0:
        parser.error("--gradient-weight must be non-negative")
    if args.overwrite and args.skip_training:
        parser.error("--overwrite and --skip-training cannot be combined")
    return args


def main(argv=None):
    args = parse_args(argv)
    base_path = Path(args.base_config)
    if not base_path.is_absolute():
        base_path = REPO_ROOT / base_path
    base = read_yaml(base_path)
    report_root = Path(args.report_dir)
    if not report_root.is_absolute():
        report_root = REPO_ROOT / report_root
    report_root.mkdir(parents=True, exist_ok=True)

    gpus = parse_gpus(args.gpus)
    configs: dict[str, dict[str, Any]] = {}
    run_dirs: dict[str, Path] = {}
    jobs = []
    for loss_space, gpu in zip(LOSS_SPACES, gpus):
        cfg = patch_config(base, args, loss_space)
        if not args.dry_run:
            verify_assets(cfg)
        generated = report_root / "generated_configs" / f"{loss_space}.yaml"
        write_yaml(generated, cfg)
        run_dir = resolve_run_dir(cfg)
        configs[loss_space] = cfg
        run_dirs[loss_space] = run_dir
        if args.overwrite:
            shutil.rmtree(run_dir, ignore_errors=True)
        elif not args.skip_training and run_dir.exists() and any(run_dir.iterdir()):
            raise FileExistsError(
                f"run directory already contains outputs: {run_dir}; use --overwrite or --skip-training"
            )
        jobs.append((loss_space, gpu, training_command(generated, args)))

    if args.dry_run:
        for label, gpu, command in jobs:
            print(f"DRY RUN [{label}] GPU={gpu}: {' '.join(command)}")
        (report_root / "summary.json").write_text(
            json.dumps(
                {
                    "dry_run": True,
                    "gradient_weight": args.gradient_weight,
                    "jobs": [
                        {"loss_space": label, "gpu": gpu, "command": command}
                        for label, gpu, command in jobs
                    ],
                },
                indent=2,
            )
            + "\n"
        )
        return

    if not args.skip_training:
        run_parallel(jobs)

    checkpoints = {
        loss_space: run_dirs[loss_space] / "checkpoints" / "best.ckpt"
        for loss_space in LOSS_SPACES
    }
    for path in checkpoints.values():
        if not path.is_file():
            raise FileNotFoundError(f"missing best checkpoint: {path}")

    evaluation_path = report_root / "evaluation.json"
    command = [
        sys.executable,
        "evaluate_mvsec_depth.py",
        *[str(checkpoints[name]) for name in LOSS_SPACES],
        "--output",
        str(evaluation_path),
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpus[0]
    print("EVALUATE:", " ".join(command), flush=True)
    subprocess.run(command, cwd=REPO_ROOT, env=env, check=True)
    evaluation = json.loads(evaluation_path.read_text())

    rows = []
    for loss_space in LOSS_SPACES:
        metrics = evaluation[str(checkpoints[loss_space])]["global_validation"]
        rows.append({"loss_space": loss_space, **metrics})
    columns = ["loss_space", "rmse", "abs_rel", "silog", "delta1", "delta2", "delta3"]
    with (report_root / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name) for name in columns})
    best = min(rows, key=lambda row: float(row["rmse"]))
    summary = {
        "smoke_only": bool(args.smoke),
        "epochs": 1 if args.smoke else args.epochs,
        "gradient_weight": args.gradient_weight,
        "rows": rows,
        "best_by_rmse": best,
    }
    (report_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
