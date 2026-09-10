"""Fine-tune a DPT depth decoder on MVSEC with a frozen SSL event backbone."""

from __future__ import annotations
import argparse, contextlib, math, random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as functional
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR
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


def build_depth_optimizer(model, training):
    """Build AdamW and its epoch scheduler, optionally with discriminative LRs.

    ``training.lr_multipliers`` is an optional mapping over ``backbone``,
    ``neck``, ``adapter`` and ``dpt``.  The configured ``training.lr`` remains
    the reference LR.  When multipliers are present, all groups share the same
    cosine *ratio* so their LR ratios stay constant through training.

    Existing configs without ``lr_multipliers`` keep the historical optimizer
    and scheduler exactly unchanged.
    """
    base_lr = float(training["lr"])
    min_lr = float(training["min_lr"])
    if base_lr <= 0.0:
        raise ValueError("training.lr must be positive")
    if not 0.0 <= min_lr <= base_lr:
        raise ValueError("training.min_lr must be in [0, training.lr]")

    multipliers = training.get("lr_multipliers")
    if not multipliers:
        optimizer = AdamW(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=base_lr,
            weight_decay=training["weight_decay"],
            betas=tuple(training["betas"]),
        )
        scheduler = CosineAnnealingLR(
            optimizer, T_max=int(training["epochs"]), eta_min=min_lr
        )
        return optimizer, scheduler

    allowed = {"backbone", "neck", "adapter", "dpt"}
    unknown = set(multipliers) - allowed
    if unknown:
        raise ValueError(f"unknown training.lr_multipliers keys: {sorted(unknown)}")
    resolved = {name: float(multipliers.get(name, 1.0)) for name in allowed}
    if any(value <= 0.0 for value in resolved.values()):
        raise ValueError("all training.lr_multipliers values must be positive")

    modules = (
        ("backbone", model.backbone),
        ("neck", model.neck),
        ("adapter", model.spatial_adapter),
        ("dpt", model.dpt_head),
    )
    parameter_groups = []
    assigned = set()
    for name, module in modules:
        parameters = [parameter for parameter in module.parameters() if parameter.requires_grad]
        if not parameters:
            continue
        duplicate = assigned.intersection(map(id, parameters))
        if duplicate:
            raise RuntimeError(f"parameters were assigned to more than one LR group: {name}")
        assigned.update(map(id, parameters))
        parameter_groups.append(
            {
                "name": name,
                "params": parameters,
                "lr": base_lr * resolved[name],
            }
        )

    trainable = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    if assigned != trainable:
        raise RuntimeError(
            "discriminative LR grouping did not cover all trainable parameters; "
            f"missing={len(trainable - assigned)}, extra={len(assigned - trainable)}"
        )
    if not parameter_groups:
        raise RuntimeError("model has no trainable parameters")

    optimizer = AdamW(
        parameter_groups,
        lr=base_lr,
        weight_decay=training["weight_decay"],
        betas=tuple(training["betas"]),
    )
    min_ratio = min_lr / base_lr
    epochs = int(training["epochs"])

    def cosine_ratio(epoch):
        progress = min(max(float(epoch) / max(epochs, 1), 0.0), 1.0)
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = LambdaLR(optimizer, lr_lambda=[cosine_ratio] * len(parameter_groups))
    return optimizer, scheduler


def optimizer_group_report(optimizer):
    return {
        str(group.get("name", f"group_{index}")): {
            "lr": float(group["lr"]),
            "parameters": int(sum(parameter.numel() for parameter in group["params"])),
        }
        for index, group in enumerate(optimizer.param_groups)
    }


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
                    loss_space=depth_cfg.get("loss_space", "linear"),
                    min_depth=depth_cfg["min_depth"],
                    max_depth=depth_cfg["max_depth"],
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
    parser.add_argument(
        "--dpt-variant",
        choices=("vitl14", "vits14"),
        default=None,
        help="override depth.dpt_variant",
    )
    parser.add_argument("--epochs", type=int, default=None, help="override training.epochs")
    parser.add_argument(
        "--loss-space",
        choices=("linear", "log", "inverse"),
        default=None,
        help="override depth.loss_space for the controlled O05 loss-parameterization ablation",
    )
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
    if args.dpt_variant is not None:
        cfg.setdefault("depth", {})["dpt_variant"] = str(args.dpt_variant)
    if args.dpt_pretrained is not None:
        cfg.setdefault("depth", {})["dpt_pretrained"] = str(args.dpt_pretrained)
    if args.loss_space is not None:
        cfg.setdefault("depth", {})["loss_space"] = str(args.loss_space)
    training, depth_cfg = cfg["training"], cfg["depth"]
    if not 1 <= int(training["epochs"]) <= 20:
        raise ValueError("training.epochs must be in [1, 20]")
    random.seed(training["seed"])
    np.random.seed(training["seed"])
    torch.manual_seed(training["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone_cfg = read_yaml(cfg["backbone_config"])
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
            dpt_variant=depth_cfg.get("dpt_variant", "vitl14"),
            adapter_hidden_channels=depth_cfg.get("adapter_hidden_channels", 256),
            adapter_readout_bottleneck_channels=depth_cfg.get(
                "adapter_readout_bottleneck_channels", 128
            ),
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
    module_counts = {
        "backbone": sum(parameter.numel() for parameter in model.backbone.parameters()),
        "neck": sum(parameter.numel() for parameter in model.neck.parameters()),
        "adapter": sum(parameter.numel() for parameter in model.spatial_adapter.parameters()),
        "adapter_readout": sum(
            parameter.numel()
            for parameter in model.spatial_adapter.readout_bottleneck.parameters()
        ),
        "adapter_latent_readout": sum(
            parameter.numel()
            for name, parameter in model.spatial_adapter.named_parameters()
            if name.startswith(("latent_query", "latent_pool", "latent_projection"))
        ),
        "dpt": sum(parameter.numel() for parameter in model.dpt_head.parameters()),
    }
    print("parameter counts:", module_counts)
    train_set = MVSECDepthDataset(
        cfg["dataset"]["root"],
        cfg["dataset"]["train_sequences"],
        event_window_ms=depth_cfg["event_window_ms"],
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
        min_events=depth_cfg["min_events"],
        frame_stride=cfg["dataset"]["val_frame_stride"],
        min_depth=depth_cfg["min_depth"],
        max_depth=depth_cfg["max_depth"],
        sensor_hw=cfg["dataset"].get("sensor_hw", (260, 346)),
    )
    train_loader, val_loader = make_loader(train_set, training, True), make_loader(
        val_set, training, False
    )
    optimizer, scheduler = build_depth_optimizer(model, training)
    print("optimizer groups:", optimizer_group_report(optimizer))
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
                    loss_space=depth_cfg.get("loss_space", "linear"),
                    min_depth=depth_cfg["min_depth"],
                    max_depth=depth_cfg["max_depth"],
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
                for group_index, group in enumerate(optimizer.param_groups):
                    group_name = str(group.get("name", f"group_{group_index}"))
                    writer.add_scalar(
                        f"train_step/lr/{group_name}",
                        float(group["lr"]),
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
            "adapter_architecture": "shared_readout_bottleneck",
            "optimizer_groups": optimizer_group_report(optimizer),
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
