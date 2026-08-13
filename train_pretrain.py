"""Step-driven distributed self-supervised pretraining entrypoint."""

from __future__ import annotations
import argparse, contextlib, math, os, random
from pathlib import Path
import numpy as np
import torch
import torch.distributed as distributed
import yaml
from torch.nn.parallel import DistributedDataParallel
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from data import GEN1EventDataset, packed_collate
from losses import SelfSupervisedCriterion, build_future_voxel_targets
from models import EventSSLModel
from strategies import (
    build_dynamic_image_sequence_targets,
    dynamic_image_to_display,
    filter_events_by_spatial_mask,
    mask_at_resolution,
    random_patch_mask,
)


def validate_configuration(configuration, backbone_config):
    training = configuration["training"]
    ssl = configuration["ssl"]
    model = backbone_config["model"]
    stages = model.get("num_stages", 4)
    layers_per_stage = model["local_layers_per_stage"]
    if stages != 4:
        raise ValueError("the current Backbone and pyramid require exactly four stages")
    if (
        model.get("num_local_layers", stages * layers_per_stage)
        != stages * layers_per_stage
    ):
        raise ValueError(
            "num_local_layers must equal num_stages * local_layers_per_stage"
        )
    if model["embed_dim"] % model["num_heads"]:
        raise ValueError("embed_dim must be divisible by num_heads")
    if model["embed_dim"] % 32:
        raise ValueError("embed_dim must be divisible by 32 for pyramid GroupNorm")
    stochastic_depth = model.get("stochastic_depth_max", 0.0)
    if not 0 <= stochastic_depth < 1:
        raise ValueError("stochastic_depth_max must be in [0,1)")
    pyramid = backbone_config.get("pyramid", {})
    if pyramid.get("channels", model["embed_dim"]) != model["embed_dim"]:
        raise ValueError("pyramid channels must equal model embed_dim")
    if len(pyramid.get("scales", [2, 4, 8, 16])) != 4:
        raise ValueError("the current spatial pyramid requires four scales")
    if not 0 < ssl["mask_ratio"] < 1:
        raise ValueError("mask_ratio must be strictly between zero and one")
    if ssl["patch_size"] <= 0 or ssl["future_bins"] <= 0 or ssl["voxel_px"] <= 0:
        raise ValueError("patch_size, future_bins, and voxel_px must be positive")
    if ssl.get("reconstruction_frames", 0) <= 0:
        raise ValueError("reconstruction_frames must be positive")
    levels = ssl.get("spatial_levels", [])
    if len(levels) != 4:
        raise ValueError("ssl.spatial_levels must contain P2, P4, P8 and P16")
    for level in levels:
        for name in ("weight", "pixel_weight", "gradient_weight", "focal_weight"):
            if level.get(name, -1) < 0:
                raise ValueError(f"spatial level {name} must be non-negative")
    if ssl.get("nonzero_threshold", 0) < 0 or ssl.get("focal_gamma", -1) < 0:
        raise ValueError("nonzero_threshold and focal_gamma must be non-negative")
    if ssl.get("spatial_to_time_ratio", 0) <= 0:
        raise ValueError("spatial_to_time_ratio must be positive")
    balance_min = ssl.get("spatial_balance_min", 0.1)
    balance_max = ssl.get("spatial_balance_max", 100.0)
    if not 0 < balance_min <= balance_max:
        raise ValueError("invalid spatial balance bounds")
    dynamic = ssl["dynamic_image"]
    if dynamic.get("mode") != "long_accumulated":
        raise ValueError("only TESPEC long_accumulated DynamicImage is supported")
    for name in (
        "time_step",
        "timestamp_scale",
        "cutoff_frequency",
        "events_per_frame",
        "max_abs_value",
    ):
        if dynamic[name] <= 0:
            raise ValueError(f"dynamic_image.{name} must be positive")
    if not 0 <= dynamic["low_percentile"] < dynamic["high_percentile"] <= 1:
        raise ValueError("invalid DynamicImage display percentile range")
    if training["warmup_steps"] >= training["total_steps"]:
        raise ValueError("warmup_steps must be smaller than total_steps")


def training_autocast(device, precision):
    precision = str(precision).lower()
    if device.type != "cuda" or precision in {"fp32", "float32", "32"}:
        return contextlib.nullcontext()
    if precision in {"bf16", "bfloat16"}:
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 training was requested but is not supported")
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    raise ValueError(f"unsupported precision: {precision}; use fp32 or bf16")


def build_loader(
    dataset_config, split_name, training_config, world_size, rank, shuffle
):
    options = {
        name: value
        for name, value in dataset_config.items()
        if name not in {"cache_indices", "cache_dir", "split"}
    }
    if not shuffle:
        options["augment"] = {}
    dataset = GEN1EventDataset(
        split=split_name, cache_dir=dataset_config["cache_dir"], **options
    )
    sampler = (
        DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=shuffle)
        if world_size > 1
        else None
    )
    workers = training_config["num_workers"]
    return DataLoader(
        dataset,
        batch_size=training_config["micro_batch_size"],
        sampler=sampler,
        shuffle=shuffle and sampler is None,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        prefetch_factor=training_config["prefetch_factor"] if workers else None,
        collate_fn=packed_collate,
    )


def maximum_future_ratio(training_step, total_steps=400000):
    first_stage_end = round(total_steps / 30)
    ramp_end = total_steps // 2
    if training_step <= first_stage_end:
        return 0.20
    if training_step >= ramp_end:
        return 0.50
    progress = (training_step - first_stage_end) / (ramp_end - first_stage_end)
    return 0.20 + 0.30 * progress


def split_visible_future(
    batch,
    training_step=0,
    total_steps=400000,
    visible_drop=None,
    randomize=True,
):
    visible, future, visible_ptr, future_ptr, cut_times = [], [], [0], [0], []
    maximum_ratio = maximum_future_ratio(training_step, total_steps)
    for sample_index in range(batch.window_t0.numel()):
        start = int(batch.event_ptr[sample_index])
        end = int(batch.event_ptr[sample_index + 1])
        event_count = end - start
        if event_count < 4096 + 512:
            raise ValueError(
                f"sample has {event_count} events; at least 4608 are required"
            )
        sample_events = batch.events[start:end]
        if randomize:
            future_ratio = 0.10 + torch.rand((), device=batch.events.device) * (
                maximum_ratio - 0.10
            )
        else:
            future_ratio = batch.events.new_tensor((0.10 + maximum_ratio) * 0.5)
        proposed_cut = batch.window_t1[sample_index] - future_ratio * (
            batch.window_t1[sample_index] - batch.window_t0[sample_index]
        )
        visible_count = int(
            torch.searchsorted(
                sample_events[:, 2].contiguous(), proposed_cut, right=True
            )
        )
        visible_count = min(max(visible_count, 4096), event_count - 512)
        visible_events = sample_events[:visible_count]
        if visible_drop:
            drop_probability, maximum_drop_ratio = visible_drop
            if torch.rand((), device=batch.events.device) < drop_probability:
                drop_ratio = (
                    torch.rand((), device=batch.events.device) * maximum_drop_ratio
                )
                keep_count = max(4096, int(visible_count * (1 - drop_ratio.item())))
                selected = (
                    torch.randperm(visible_count, device=batch.events.device)[
                        :keep_count
                    ]
                    .sort()
                    .values
                )
                visible_events = visible_events[selected]
        visible.append(visible_events)
        future.append(sample_events[visible_count:])
        visible_ptr.append(visible_ptr[-1] + len(visible_events))
        future_ptr.append(future_ptr[-1] + event_count - visible_count)
        if visible_count in (4096, event_count - 512):
            left = sample_events[visible_count - 1, 2]
            right = sample_events[visible_count, 2]
            proposed_cut = (left + right) * 0.5
        cut_times.append(proposed_cut)
    return (
        torch.cat(visible),
        torch.tensor(visible_ptr, device=batch.events.device),
        torch.cat(future),
        torch.tensor(future_ptr, device=batch.events.device),
        torch.stack(cut_times),
    )


def spatial_mask_for_batch(batch, ssl_config, seed=None):
    generator = None
    if seed is not None:
        generator = torch.Generator(device=batch.events.device).manual_seed(seed)
    return random_patch_mask(
        len(batch.sensor_hw),
        int(batch.sensor_hw[:, 0].max()),
        int(batch.sensor_hw[:, 1].max()),
        ssl_config.get("patch_size", 16),
        ssl_config.get("mask_ratio", 0.5),
        batch.events.device,
        generator=generator,
    )


def dynamic_image_sequence_for_visible(
    visible, visible_ptr, batch, cut_times, ssl_config
):
    settings = ssl_config.get("dynamic_image", {})
    return build_dynamic_image_sequence_targets(
        visible,
        visible_ptr,
        batch.sensor_hw,
        batch.window_t0,
        cut_times,
        frames=ssl_config.get("reconstruction_frames", 10),
        time_step=settings.get("time_step", 0.005),
        timestamp_scale=settings.get("timestamp_scale", 1.0e-6),
        cutoff_frequency=settings.get("cutoff_frequency", 5.0),
        events_per_frame=settings.get("events_per_frame", 1500.0),
        max_abs_value=settings.get("max_abs_value", 10.0),
    )


def prepare_spatial_masked_visible(visible, visible_ptr, batch, ssl_config, seed=None):
    patch_mask = spatial_mask_for_batch(batch, ssl_config, seed=seed)
    masked_visible, masked_ptr, removed = filter_events_by_spatial_mask(
        visible,
        visible_ptr,
        patch_mask,
        ssl_config.get("patch_size", 16),
    )
    return masked_visible, masked_ptr, patch_mask, removed


def loss_for_batch(
    output,
    batch,
    future_events,
    future_ptr,
    cut_times,
    criterion,
    image_targets,
    ssl_config=None,
    training_step=0,
):
    ssl_config = ssl_config or {}
    voxel_targets = build_future_voxel_targets(
        future_events,
        future_ptr,
        cut_times,
        batch.window_t1,
        batch.sensor_hw,
        voxel_size=ssl_config.get("voxel_px", 16),
        time_bins=ssl_config.get("future_bins", 8),
    )
    time_weight = ssl_config.get("time_weight", 1.0)
    loss, terms = criterion(
        output["voxel_predictions"],
        voxel_targets,
        output["image_predictions"],
        image_targets,
        output["image_mask"],
        patch_size=ssl_config.get("patch_size", 16),
        time_weight=time_weight,
        spatial_level_settings=ssl_config["spatial_levels"],
        max_abs_value=ssl_config["dynamic_image"].get("max_abs_value", 10.0),
        nonzero_threshold=ssl_config.get("nonzero_threshold", 1.0e-6),
        focal_gamma=ssl_config.get("focal_gamma", 2.0),
        spatial_to_time_ratio=ssl_config.get("spatial_to_time_ratio", 1.0),
        spatial_balance_min=ssl_config.get("spatial_balance_min", 0.1),
        spatial_balance_max=ssl_config.get("spatial_balance_max", 100.0),
    )
    regularizers = output["backbone"].regularizers
    regularizer_weight = (
        1e-4
        if training_step >= ssl_config.get("regularizer_start_steps", 66667)
        else 0.0
    )
    loss = loss + regularizer_weight * (
        regularizers["offset_mag"] + regularizers["kernel_repulsion"]
    )
    duration = (batch.window_t1 - batch.window_t0).clamp_min(1)
    future_ratio = ((batch.window_t1 - cut_times) / duration).mean()
    terms.update(
        total=loss.detach(),
        offset_magnitude=regularizers["offset_mag"].detach(),
        kernel_repulsion=regularizers["kernel_repulsion"].detach(),
        regularizer_weight=loss.new_tensor(regularizer_weight),
        empty_sample_ratio=regularizers["empty_sample_ratio"].detach(),
        future_ratio=future_ratio.detach(),
        visible_events=output["backbone"].event_ptr[-1].to(loss.dtype)
        / len(batch.window_t0),
        future_events=future_ptr[-1].to(loss.dtype) / len(batch.window_t0),
    )
    return loss, terms


@torch.no_grad()
def geometric_feature_metrics(pyramid, target_sequence):
    """Measure spatial diversity and alignment with target geometry per level."""
    metrics = {}
    final_target = target_sequence[:, -1:].float()
    for level, feature in enumerate(pyramid):
        prefix = f"geometry/p{2 ** (level + 1)}"
        value = feature.float()
        metrics[f"{prefix}_rms"] = value.square().mean().sqrt()
        metrics[f"{prefix}_spatial_std"] = (
            value.flatten(2).std(-1, unbiased=False).mean()
        )
        tokens = value.permute(0, 2, 3, 1).reshape(-1, value.shape[1])
        if len(tokens) > 4096:
            tokens = tokens[:: max(1, len(tokens) // 4096)][:4096]
        centered = tokens - tokens.mean(0, keepdim=True)
        covariance = centered.T @ centered / max(1, len(centered) - 1)
        eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0)
        probabilities = eigenvalues / eigenvalues.sum().clamp_min(1e-12)
        metrics[f"{prefix}_effective_rank"] = torch.exp(
            -(probabilities * probabilities.clamp_min(1e-12).log()).sum()
        )

        target = torch.nn.functional.interpolate(
            final_target,
            size=value.shape[-2:],
            mode="area",
        )[:, 0]
        feature_dx = (value[..., :, 1:] - value[..., :, :-1]).square().mean(1).sqrt()
        feature_dy = (value[..., 1:, :] - value[..., :-1, :]).square().mean(1).sqrt()
        target_dx = (target[..., :, 1:] - target[..., :, :-1]).abs()
        target_dy = (target[..., 1:, :] - target[..., :-1, :]).abs()
        feature_edges = torch.cat((feature_dx.flatten(), feature_dy.flatten()))
        target_edges = torch.cat((target_dx.flatten(), target_dy.flatten()))
        feature_edges = feature_edges - feature_edges.mean()
        target_edges = target_edges - target_edges.mean()
        metrics[f"{prefix}_edge_correlation"] = (
            feature_edges * target_edges
        ).mean() / (
            feature_edges.square().mean().sqrt() * target_edges.square().mean().sqrt()
            + 1e-6
        )
    return metrics


def build_optimizer(model, training):
    no_decay_names = (
        "latents",
        ".empty",
        ".scale",
        ".pol.",
        "mask_token",
        "level_embedding",
    )
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        use_no_decay = (
            parameter.ndim <= 1
            or name.endswith(".bias")
            or any(token in name for token in no_decay_names)
        )
        (no_decay if use_no_decay else decay).append(parameter)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": training["weight_decay"]},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=training["lr"],
        betas=tuple(training["betas"]),
        eps=training.get("eps", 1e-8),
    )


@torch.no_grad()
def validate(
    model,
    loader,
    iterator,
    device,
    criterion,
    global_step,
    writer,
    batches,
    ssl_config=None,
    precision="fp32",
    total_steps=400000,
):
    """Evaluate consecutive validation batches, continuing from the prior call."""
    model.eval()
    loss_sum = torch.zeros((), device=device, dtype=torch.float32)
    sample_count = torch.zeros((), device=device, dtype=torch.float32)
    term_sums = {}
    progress = tqdm(total=batches, disable=writer is None, desc="Validation")
    for batch_index in range(batches):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        batch = batch.to(device)
        visible, visible_ptr, future, future_ptr, cut_times = split_visible_future(
            batch,
            training_step=global_step,
            total_steps=total_steps,
            randomize=False,
        )
        image_targets = dynamic_image_sequence_for_visible(
            visible, visible_ptr, batch, cut_times, ssl_config or {}
        )
        masked_visible, masked_ptr, patch_mask, removed = (
            prepare_spatial_masked_visible(
                visible, visible_ptr, batch, ssl_config or {}, seed=global_step
            )
        )
        with training_autocast(device, precision):
            output = model(
                masked_visible,
                masked_ptr,
                batch.window_t0,
                cut_times,
                batch.sensor_hw,
                patch_mask=patch_mask,
            )
            loss, batch_terms = loss_for_batch(
                output,
                batch,
                future,
                future_ptr,
                cut_times,
                criterion,
                image_targets,
                ssl_config,
                global_step,
            )
        batch_terms["masked_event_ratio"] = removed.sum().float() / visible_ptr[
            -1
        ].clamp_min(1)
        if "pyramid" in output:
            batch_terms.update(
                geometric_feature_metrics(output["pyramid"], image_targets)
            )
        batch_size = len(batch.window_t0)
        loss_sum = loss_sum + loss.detach().float() * batch_size
        sample_count = sample_count + batch_size
        for name, value in batch_terms.items():
            detached = value.detach().float()
            term_sums[name] = (
                term_sums.get(name, detached.new_zeros(())) + detached * batch_size
            )
        progress.update(1)
        if batch_index == 0 and writer:
            display_frames = [
                0,
                image_targets.shape[1] // 2,
                image_targets.shape[1] - 1,
            ]
            finest_prediction = torch.nn.functional.interpolate(
                output["image_predictions"][0]["values"].float(),
                size=image_targets.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            max_abs = (ssl_config or {})["dynamic_image"].get("max_abs_value", 10.0)
            prediction_strip = torch.cat(
                [
                    (finest_prediction[0, index : index + 1] * 0.5 + 0.5).clamp(0, 1)
                    for index in display_frames
                ],
                dim=-1,
            )
            target_strip = torch.cat(
                [
                    (image_targets[0, index : index + 1] / max_abs * 0.5 + 0.5).clamp(
                        0, 1
                    )
                    for index in display_frames
                ],
                dim=-1,
            )
            writer.add_image(
                "val/dynamic_sequence_prediction", prediction_strip, global_step
            )
            writer.add_image("val/dynamic_sequence_target", target_strip, global_step)
            full_mask = mask_at_resolution(patch_mask, image_targets.shape[-2:])
            writer.add_image(
                "val/spatial_mask", full_mask[0, None].float(), global_step
            )
    progress.close()
    if distributed.is_initialized():
        distributed.all_reduce(loss_sum)
        distributed.all_reduce(sample_count)
        for value in term_sums.values():
            distributed.all_reduce(value)
    averaged_terms = {
        name: value / sample_count.clamp_min(1) for name, value in term_sums.items()
    }
    model.train()
    return loss_sum / sample_count.clamp_min(1), averaged_terms, iterator


def distributed_mean(value):
    value = value.detach().clone()
    if distributed.is_initialized():
        distributed.all_reduce(value)
        value /= distributed.get_world_size()
    return value


def checkpoint(path, model, optimizer, scheduler, global_step, configuration, device):
    target = model.module if isinstance(model, DistributedDataParallel) else model
    local_rng = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }
    if distributed.is_initialized():
        rank = distributed.get_rank()
        rng_by_rank = [None] * distributed.get_world_size() if rank == 0 else None
        distributed.gather_object(local_rng, rng_by_rank, dst=0)
        if rank != 0:
            return
    else:
        rng_by_rank = [local_rng]
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": target.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "global_step": global_step,
            "rng_by_rank": rng_by_rank,
            "configuration": configuration,
        },
        path,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pretrain_m.yaml")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--steps", type=int)
    arguments = parser.parse_args()
    configuration = yaml.safe_load(Path(arguments.config).read_text())
    training = configuration["training"]
    total_steps = arguments.steps or training["total_steps"]
    backbone_config = yaml.safe_load(
        Path(configuration["defaults"]["backbone"]).read_text()
    )
    dataset_config = yaml.safe_load(
        Path(configuration["defaults"]["dataset"]).read_text()
    )["dataset"]
    validate_configuration(configuration, backbone_config)
    local_rank = int(os.getenv("LOCAL_RANK", "0"))
    global_rank = int(os.getenv("RANK", "0"))
    world_size = int(os.getenv("WORLD_SIZE", "1"))
    seed = int(training.get("seed", 3407)) + global_rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    if world_size > 1:
        distributed.init_process_group("nccl")
    train_loader = build_loader(
        dataset_config, "train", training, world_size, global_rank, True
    )
    validation_loader = build_loader(
        dataset_config, "val", training, world_size, global_rank, False
    )
    settings = backbone_config["model"]
    model = EventSSLModel(
        embed_dim=settings["embed_dim"],
        num_heads=settings["num_heads"],
        layers_per_stage=settings["local_layers_per_stage"],
        sampling=backbone_config["sampling"],
        latent_tokens=backbone_config["latent"]["tokens"],
        dropout=settings["dropout"],
        voxel_size=configuration["ssl"]["voxel_px"],
        future_bins=configuration["ssl"]["future_bins"],
        patch_size=configuration["ssl"]["patch_size"],
        temporal_decoder_layers=configuration["ssl"].get("temporal_decoder_layers", 2),
        stochastic_depth_max=settings.get("stochastic_depth_max", 0.0),
        reconstruction_frames=configuration["ssl"].get("reconstruction_frames", 10),
    ).to(device)
    criterion = SelfSupervisedCriterion().to(device)
    model = (
        DistributedDataParallel(model, device_ids=[local_rank])
        if world_size > 1
        else model
    )
    optimizer = build_optimizer(model, training)
    warmup_steps = training["warmup_steps"]
    minimum_lr = training["min_lr"]
    scheduler = LambdaLR(
        optimizer,
        lambda step: (
            (step + 1) / warmup_steps
            if step < warmup_steps
            else minimum_lr / training["lr"]
            + (1 - minimum_lr / training["lr"])
            * 0.5
            * (
                1
                + math.cos(
                    math.pi * (step - warmup_steps) / max(1, total_steps - warmup_steps)
                )
            )
        ),
    )
    output_directory = Path(training["log_dir"])
    writer = SummaryWriter(output_directory) if global_rank == 0 else None
    global_step = 0
    if arguments.resume:
        state = torch.load(arguments.resume, map_location=device, weights_only=False)
        target = model.module if isinstance(model, DistributedDataParallel) else model
        target.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        global_step = state["global_step"]
        if "rng_by_rank" in state:
            rng = state["rng_by_rank"][global_rank % len(state["rng_by_rank"])]
            random.setstate(rng["python"])
            np.random.set_state(rng["numpy"])
            torch.set_rng_state(rng["torch"])
            if rng["cuda"] is not None:
                torch.cuda.set_rng_state(rng["cuda"], device)
        else:
            random.setstate(state["python_rng"])
            np.random.set_state(state["numpy_rng"])
            torch.set_rng_state(state["torch_rng"])
    elif arguments.weights:
        (
            model.module if isinstance(model, DistributedDataParallel) else model
        ).load_state_dict(
            torch.load(arguments.weights, map_location=device, weights_only=True)
        )
    train_cycle = global_step // max(1, len(train_loader))
    if isinstance(train_loader.sampler, DistributedSampler):
        train_loader.sampler.set_epoch(train_cycle)
    train_iterator = iter(train_loader)
    validation_iterator = iter(validation_loader)
    validation_batches = min(
        len(validation_loader),
        training.get("validation_batches", len(validation_loader)),
    )
    progress = tqdm(
        total=total_steps,
        initial=global_step,
        disable=global_rank != 0,
        desc="Training steps",
    )
    while global_step < total_steps:
        try:
            batch = next(train_iterator)
        except StopIteration:
            train_cycle += 1
            if isinstance(train_loader.sampler, DistributedSampler):
                train_loader.sampler.set_epoch(train_cycle)
            train_iterator = iter(train_loader)
            batch = next(train_iterator)
        batch = batch.to(device)
        visible, visible_ptr, future, future_ptr, cut_times = split_visible_future(
            batch,
            training_step=global_step,
            total_steps=total_steps,
            visible_drop=dataset_config.get("augment", {}).get("visible_event_drop"),
        )
        profile_enabled = (
            global_rank == 0 and global_step % training["profile_every_steps"] == 0
        )
        image_targets = dynamic_image_sequence_for_visible(
            visible, visible_ptr, batch, cut_times, configuration["ssl"]
        )
        masked_visible, masked_ptr, patch_mask, removed = (
            prepare_spatial_masked_visible(
                visible, visible_ptr, batch, configuration["ssl"]
            )
        )
        with training_autocast(device, training.get("precision", "fp32")):
            output = model(
                masked_visible,
                masked_ptr,
                batch.window_t0,
                cut_times,
                batch.sensor_hw,
                profile=profile_enabled,
                patch_mask=patch_mask,
            )
            loss, terms = loss_for_batch(
                output,
                batch,
                future,
                future_ptr,
                cut_times,
                criterion,
                image_targets,
                configuration["ssl"],
                global_step,
            )
        terms["masked_event_ratio"] = removed.sum().float() / visible_ptr[-1].clamp_min(
            1
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), training["grad_clip"])
        optimizer.step()
        scheduler.step()
        global_step += 1
        progress.update(1)
        if global_step % training["log_every_steps"] == 0:
            averaged_loss = distributed_mean(loss)
            averaged_terms = {
                name: distributed_mean(value) for name, value in terms.items()
            }
            if writer:
                writer.add_scalar("train/total_loss", averaged_loss.item(), global_step)
                writer.add_scalar("train/lr", scheduler.get_last_lr()[0], global_step)
                for name, value in averaged_terms.items():
                    writer.add_scalar(f"train/{name}", value.item(), global_step)
                for name, milliseconds in output["performance_ms"].items():
                    writer.add_scalar(
                        f"performance/{name}_ms", milliseconds, global_step
                    )
        if global_step % training["validation_every_steps"] == 0:
            validation_loss, validation_terms, validation_iterator = validate(
                model,
                validation_loader,
                validation_iterator,
                device,
                criterion,
                global_step,
                writer,
                validation_batches,
                configuration["ssl"],
                training.get("precision", "fp32"),
                total_steps,
            )
            if writer:
                writer.add_scalar("val/total_loss", validation_loss.item(), global_step)
                for name, value in validation_terms.items():
                    writer.add_scalar(f"val/{name}", value.item(), global_step)
        if global_step % training["checkpoint_every_steps"] == 0:
            checkpoint(
                output_directory / f"step_{global_step:07d}.ckpt",
                model,
                optimizer,
                scheduler,
                global_step,
                configuration,
                device,
            )
            checkpoint(
                output_directory / "last.ckpt",
                model,
                optimizer,
                scheduler,
                global_step,
                configuration,
                device,
            )
    if writer:
        writer.close()
    if distributed.is_initialized():
        distributed.destroy_process_group()


if __name__ == "__main__":
    main()
