"""Fine-tune a DPT depth decoder on MVSEC with a frozen SSL event backbone."""

from __future__ import annotations
import argparse, contextlib, random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as functional
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm
from utils.tensorboard import make_summary_writer
from utils import resolve_run_layout
from data import MVSECDepthDataset, mvsec_depth_collate
from losses import (
    depth_metric_sums,
    finalize_depth_metrics,
    merge_depth_metric_sums,
    multiscale_depth_loss,
)
from models import (
    EventDepthModel,
    build_backbone,
    load_kitti_dpt_head,
)


def read_yaml(path):
    with open(path, "r") as handle:
        return yaml.safe_load(handle)


def autocast(device, precision):
    return (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda" and precision == "bf16"
        else contextlib.nullcontext()
    )


def make_loader(dataset, training, shuffle):
    workers = int(training["num_workers"])
    return DataLoader(
        dataset,
        batch_size=int(training["batch_size"]),
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        prefetch_factor=int(training["prefetch_factor"]) if workers else None,
        collate_fn=mvsec_depth_collate,
    )


def colorize_depth(depth, valid, min_depth, max_depth):
    from matplotlib import colormaps

    normalized = (
        (
            (depth.float().clamp(min_depth, max_depth) - min_depth)
            / (max_depth - min_depth)
        )
        .squeeze(0)
        .squeeze(0)
        .cpu()
        .numpy()
    )
    color = (
        torch.from_numpy(colormaps["turbo"](normalized)[..., :3])
        .permute(2, 0, 1)
        .float()
    )
    return color * valid.squeeze(0).cpu().float()


def validate(model, loader, device, configuration, writer, epoch, max_batches=None):
    model.eval()
    loss_sum = 0.0
    count = 0
    metric_sums = {}
    visualized = False
    depth_cfg = configuration["depth"]
    with torch.no_grad():
        for batch_index, batch in enumerate(tqdm(loader, desc=f"val {epoch}", leave=False)):
            if max_batches is not None and batch_index >= int(max_batches):
                break
            batch = batch.to(device)
            with autocast(device, configuration["training"]["precision"]):
                prediction = model(
                    batch.events,
                    batch.event_ptr,
                    batch.window_t0,
                    batch.window_t1,
                    batch.sensor_hw,
                )
                loss, _ = multiscale_depth_loss(
                    prediction,
                    batch.depth,
                    batch.valid,
                    gradient_weight=depth_cfg["gradient_weight"],
                )
            pixels = int(batch.valid.sum().item())
            batch_metric_sums = depth_metric_sums(
                prediction,
                batch.depth,
                batch.valid,
                depth_cfg["min_depth"],
                depth_cfg["max_depth"],
            )
            loss_sum += loss.float().item() * pixels
            count += pixels
            merge_depth_metric_sums(metric_sums, batch_metric_sums)
            if writer and not visualized:
                common = dict(
                    min_depth=depth_cfg["min_depth"], max_depth=depth_cfg["max_depth"]
                )
                writer.add_image("val/gray", batch.image[0].float().cpu(), epoch)
                writer.add_image(
                    "val/depth_gt",
                    colorize_depth(batch.depth[:1], batch.valid[:1], **common),
                    epoch,
                )
                writer.add_image(
                    "val/depth_prediction",
                    colorize_depth(prediction[:1], batch.valid[:1], **common),
                    epoch,
                )
                visualized = True
    if not count:
        raise RuntimeError("validation has no valid depth pixels")
    values = {
        "loss": loss_sum / count,
        **finalize_depth_metrics(metric_sums),
    }
    if writer:
        for name, value in values.items():
            writer.add_scalar(f"val/{name}", value, epoch)
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/mvsec_depth_m.yaml")
    parser.add_argument(
        "--dpt-pretrained",
        default=None,
        help="override the configured KITTI DPT-head checkpoint",
    )
    parser.add_argument("--epochs", type=int, default=None, help="override training.epochs")
    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=None,
        help="limit train batches per epoch (smoke/debug only)",
    )
    parser.add_argument(
        "--max-val-batches",
        type=int,
        default=None,
        help="limit validation batches (smoke/debug only)",
    )
    parser.add_argument("--run-name", default=None, help="override run.name")
    args = parser.parse_args()
    cfg = read_yaml(args.config)
    if args.epochs is not None:
        cfg["training"]["epochs"] = int(args.epochs)
    if args.run_name is not None:
        cfg.setdefault("run", {})["name"] = str(args.run_name)
    training, depth_cfg = cfg["training"], cfg["depth"]
    if not 1 <= int(training["epochs"]) <= 20:
        raise ValueError("training.epochs must be in [1, 20]")
    random.seed(training["seed"])
    np.random.seed(training["seed"])
    torch.manual_seed(training["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone_cfg = read_yaml(cfg["backbone_config"])
    if int(depth_cfg["max_events"]) != int(depth_cfg["pretrained_max_events"]):
        raise ValueError("depth.max_events must equal depth.pretrained_max_events")
    backbone, neck = build_backbone(
        backbone_cfg,
        cfg.get("pretrained_backbone"),
        depth_cfg["frozen_backbone"],
        pretrained_components=depth_cfg.get(
            "pretrained_components", ("backbone", "neck")
        ),
        initialization_seed=depth_cfg.get("encoder_initialization_seed"),
    )
    architecture = depth_cfg.get("architecture", "dpt")
    if architecture == "dpt":
        model = EventDepthModel(
            backbone,
            neck,
            patch_size=depth_cfg.get("patch_size", 16),
            freeze_dpt=depth_cfg.get("freeze_dpt", False),
            dpt_trainable_tail=depth_cfg.get("dpt_trainable_tail", 0),
            adapter_hidden_channels=depth_cfg.get("adapter_hidden_channels", 256),
            adapter_initialization_seed=depth_cfg.get(
                "adapter_initialization_seed"
            ),
            dpt_initialization_seed=depth_cfg.get("dpt_initialization_seed"),
            min_depth=depth_cfg["min_depth"],
            max_depth=depth_cfg["max_depth"],
        ).to(device)
        dpt_checkpoint = (
            args.dpt_pretrained
            if args.dpt_pretrained is not None
            else depth_cfg.get("dpt_pretrained")
        )
        report = (
            load_kitti_dpt_head(model.dpt_head, dpt_checkpoint)
            if dpt_checkpoint
            else {
                "loaded": False,
                "initialization_seed": depth_cfg.get("dpt_initialization_seed"),
            }
        )
    else:
        raise ValueError(f"unknown depth.architecture: {architecture}")
    print("depth head initialization:", report)
    train_set = MVSECDepthDataset(
        cfg["dataset"]["root"],
        cfg["dataset"]["train_sequences"],
        event_window_ms=depth_cfg["event_window_ms"],
        max_events=depth_cfg["max_events"],
        min_events=depth_cfg["min_events"],
        frame_stride=cfg["dataset"]["train_frame_stride"],
        min_depth=depth_cfg["min_depth"],
        max_depth=depth_cfg["max_depth"],
        sensor_hw=cfg["dataset"].get("sensor_hw", (260, 346)),
    )
    val_set = MVSECDepthDataset(
        cfg["dataset"]["root"],
        cfg["dataset"]["val_sequences"],
        event_window_ms=depth_cfg["event_window_ms"],
        max_events=depth_cfg["max_events"],
        min_events=depth_cfg["min_events"],
        frame_stride=cfg["dataset"]["val_frame_stride"],
        min_depth=depth_cfg["min_depth"],
        max_depth=depth_cfg["max_depth"],
        sensor_hw=cfg["dataset"].get("sensor_hw", (260, 346)),
    )
    train_loader, val_loader = make_loader(train_set, training, True), make_loader(
        val_set, training, False
    )
    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=training["lr"],
        weight_decay=training["weight_decay"],
        betas=tuple(training["betas"]),
    )
    scheduler = CosineAnnealingLR(
        optimizer, T_max=training["epochs"], eta_min=training["min_lr"]
    )
    run = resolve_run_layout(
        cfg,
        task="depth",
        default_name=Path(args.config).stem,
    )
    run.write_config(cfg)
    writer = make_summary_writer(run.tensorboard)
    print(
        f"device={device}; train={len(train_set)} val={len(val_set)}; frozen={sum(p.numel() for p in model.parameters() if p.requires_grad==False)} trainable={sum(p.numel() for p in model.parameters() if p.requires_grad)}"
    )
    best_rmse = float("inf")
    for epoch in range(1, int(training["epochs"]) + 1):
        model.train()
        for batches, batch in enumerate(tqdm(train_loader, desc=f"train {epoch}")):
            if args.max_train_batches is not None and batches >= int(args.max_train_batches):
                break
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            with autocast(device, training["precision"]):
                prediction = model(
                    batch.events,
                    batch.event_ptr,
                    batch.window_t0,
                    batch.window_t1,
                    batch.sensor_hw,
                )
                loss, terms = multiscale_depth_loss(
                    prediction,
                    batch.depth,
                    batch.valid,
                    gradient_weight=depth_cfg["gradient_weight"],
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                training["grad_clip"],
            )
            optimizer.step()
            if batches % int(training["log_interval"]) == 0:
                writer.add_scalar(
                    "train_step/loss",
                    loss.detach().float().item(),
                    epoch * len(train_loader) + batches,
                )
                writer.add_scalar(
                    "train_step/l1",
                    terms["depth_l1"].item(),
                    epoch * len(train_loader) + batches,
                )
                writer.add_scalar(
                    "train_step/gradient_1",
                    terms["depth_gradient_l1"].item(),
                    epoch * len(train_loader) + batches,
                )
        metrics = validate(
            model,
            val_loader,
            device,
            cfg,
            writer,
            epoch,
            max_batches=args.max_val_batches,
        )
        scheduler.step()
        checkpoint = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "configuration": cfg,
            "validation": metrics,
        }
        torch.save(checkpoint, run.checkpoints / "last.ckpt")
        if metrics["rmse"] < best_rmse:
            best_rmse = metrics["rmse"]
            torch.save(checkpoint, run.checkpoints / "best.ckpt")
        print(
            "epoch", epoch, {name: round(value, 5) for name, value in metrics.items()}
        )
    writer.close()


if __name__ == "__main__":
    main()
