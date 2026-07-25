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
    build_dynamic_image_targets,
    dynamic_image_to_display,
    mae_visualization,
    random_patch_mask,
    standardized_image_to_display,
)


def validate_configuration(configuration, backbone_config):
    training = configuration["training"]
    ssl = configuration["ssl"]
    model = backbone_config["model"]
    stages = model.get("num_stages", 4)
    layers_per_stage = model["local_layers_per_stage"]
    if stages != 4:
        raise ValueError("the current Backbone and pyramid require exactly four stages")
    if model.get("num_local_layers", stages * layers_per_stage) != stages * layers_per_stage:
        raise ValueError("num_local_layers must equal num_stages * local_layers_per_stage")
    if model["embed_dim"] % model["num_heads"]:
        raise ValueError("embed_dim must be divisible by num_heads")
    if model["embed_dim"] % 32:
        raise ValueError("embed_dim must be divisible by 32 for Motion Neck GroupNorm")
    stochastic_depth = model.get("stochastic_depth_max", 0.0)
    if not 0 <= stochastic_depth < 1:
        raise ValueError("stochastic_depth_max must be in [0,1)")
    pyramid = backbone_config.get("pyramid", {})
    if pyramid.get("channels", model["embed_dim"]) != model["embed_dim"]:
        raise ValueError("pyramid channels must equal model embed_dim")
    if len(pyramid.get("scales", [2, 4, 8, 16])) != 4:
        raise ValueError("the current Motion Neck requires four pyramid scales")
    if not 0 < ssl["mask_ratio"] < 1:
        raise ValueError("mask_ratio must be strictly between zero and one")
    if ssl["patch_size"] <= 0 or ssl["future_bins"] <= 0 or ssl["voxel_px"] <= 0:
        raise ValueError("patch_size, future_bins, and voxel_px must be positive")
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
            future_ratio = 0.10 + torch.rand(
                (), device=batch.events.device
            ) * (maximum_ratio - 0.10)
        else:
            future_ratio = batch.events.new_tensor((0.10 + maximum_ratio) * 0.5)
        proposed_cut = batch.window_t1[sample_index] - future_ratio * (
            batch.window_t1[sample_index] - batch.window_t0[sample_index]
        )
        visible_count = int(
            torch.searchsorted(sample_events[:, 2].contiguous(), proposed_cut, right=True)
        )
        visible_count = min(max(visible_count, 4096), event_count - 512)
        visible_events = sample_events[:visible_count]
        if visible_drop:
            drop_probability, maximum_drop_ratio = visible_drop
            if torch.rand((), device=batch.events.device) < drop_probability:
                drop_ratio = torch.rand((), device=batch.events.device) * maximum_drop_ratio
                keep_count = max(4096, int(visible_count * (1 - drop_ratio.item())))
                selected = torch.randperm(
                    visible_count, device=batch.events.device
                )[:keep_count].sort().values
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


def dynamic_image_for_batch(batch, ssl_config):
    settings = ssl_config.get("dynamic_image", {})
    return build_dynamic_image_targets(
        batch.events,
        batch.event_ptr,
        batch.sensor_hw,
        time_step=settings.get("time_step", 0.005),
        timestamp_scale=settings.get("timestamp_scale", 1.0e-6),
        cutoff_frequency=settings.get("cutoff_frequency", 5.0),
        events_per_frame=settings.get("events_per_frame", 1500.0),
        max_abs_value=settings.get("max_abs_value", 10.0),
    )


def loss_for_batch(
    output,
    batch,
    future_events,
    future_ptr,
    cut_times,
    criterion,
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
    image_targets = dynamic_image_for_batch(batch, ssl_config)
    ramp_start = ssl_config.get("image_weight_ramp_start", 20000)
    ramp_end = ssl_config.get("image_weight_ramp_end", 66667)
    initial_image_weight = ssl_config.get("image_weight_initial", 0.5)
    ramp_progress = min(
        1.0,
        max(0.0, (training_step - ramp_start) / max(1, ramp_end - ramp_start)),
    )
    image_weight = initial_image_weight + (1.0 - initial_image_weight) * ramp_progress
    loss, terms = criterion(
        output["voxel_predictions"],
        voxel_targets,
        output["image_predictions"],
        image_targets,
        output["image_mask"],
        patch_size=ssl_config.get("patch_size", 16),
        image_weight=image_weight,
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
    all_counts = torch.cat([target["counts"] for target in voxel_targets])
    predicted_counts = torch.nn.functional.softplus(
        output["voxel_predictions"][..., 2:4].float()
    )
    duration = (batch.window_t1 - batch.window_t0).clamp_min(1)
    future_ratio = ((batch.window_t1 - cut_times) / duration).mean()
    terms.update(
        total=loss.detach(),
        offset_magnitude=regularizers["offset_mag"].detach(),
        kernel_repulsion=regularizers["kernel_repulsion"].detach(),
        regularizer_weight=loss.new_tensor(regularizer_weight),
        empty_sample_ratio=regularizers["empty_sample_ratio"].detach(),
        image_weight=loss.new_tensor(image_weight),
        future_ratio=future_ratio.detach(),
        visible_events=output["backbone"].event_ptr[-1].to(loss.dtype)
        / len(batch.window_t0),
        future_events=future_ptr[-1].to(loss.dtype) / len(batch.window_t0),
        nonempty_voxel_ratio=(all_counts > 0).float().mean(),
        mean_true_count=all_counts.float().mean(),
        mean_pred_count=predicted_counts.mean(),
        motion_abs_mean=output["velocity"].float().abs().mean(),
        motion_abs_max=output["velocity"].float().abs().max(),
    )
    for level, density in enumerate(output["density"]):
        terms[f"splat_occupied_ratio_l{level + 1}"] = (
            density > 0
        ).float().mean()
    return loss, terms


def build_optimizer(model, training):
    no_decay_names = (
        "latents",
        ".empty",
        ".scale",
        ".pol.",
        "mask_embedding",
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
    freeze_steps,
    ssl_config=None,
    precision="fp32",
    total_steps=400000,
):
    """Evaluate consecutive validation batches, continuing from the prior call."""
    model.eval()
    loss_sum = torch.zeros((), device=device, dtype=torch.float32)
    sample_count = torch.zeros((), device=device, dtype=torch.float32)
    term_sums = {}
    progress = tqdm(
        total=batches, disable=writer is None, desc="Validation"
    )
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
        with training_autocast(device, precision):
            output = model(
                visible,
                visible_ptr,
                batch.window_t0,
                batch.window_t1,
                batch.sensor_hw,
                global_step,
                motion_freeze_steps=freeze_steps,
                patch_mask=spatial_mask_for_batch(
                    batch, ssl_config or {}, seed=0
                ),
            )
            loss, batch_terms = loss_for_batch(
                output,
                batch,
                future,
                future_ptr,
                cut_times,
                criterion,
                ssl_config,
                global_step,
            )
        batch_size = len(batch.window_t0)
        loss_sum = loss_sum + loss.detach().float() * batch_size
        sample_count = sample_count + batch_size
        for name, value in batch_terms.items():
            detached = value.detach().float()
            term_sums[name] = (
                term_sums.get(name, detached.new_zeros(()))
                + detached * batch_size
            )
        progress.update(1)
        if batch_index == 0 and writer:
            image_target = dynamic_image_for_batch(batch, ssl_config or {})
            reconstruction, normalized_target = mae_visualization(
                output["image_predictions"],
                image_target,
                output["image_mask"],
                (ssl_config or {}).get("patch_size", 16),
            )
            writer.add_image(
                "val/dynamic_image_prediction",
                standardized_image_to_display(reconstruction[0, None].detach()),
                global_step,
            )
            writer.add_image(
                "val/dynamic_image_target",
                standardized_image_to_display(normalized_target[0, None].detach()),
                global_step,
            )
            dynamic_settings = (ssl_config or {}).get("dynamic_image", {})
            writer.add_image(
                "val/dynamic_image_raw_target",
                dynamic_image_to_display(
                    image_target,
                    dynamic_settings.get("low_percentile", 0.01),
                    dynamic_settings.get("high_percentile", 0.99),
                )[0, None].detach(),
                global_step,
            )
            patch_size = (ssl_config or {}).get("patch_size", 16)
            mask_height = math.ceil(image_target.shape[-2] / patch_size)
            mask_width = math.ceil(image_target.shape[-1] / patch_size)
            spatial_mask = torch.nn.functional.interpolate(
                output["image_mask"].view(
                    len(image_target), 1, mask_height, mask_width
                ).float(),
                size=image_target.shape[-2:],
                mode="nearest",
            )
            writer.add_image("val/spatial_mask", spatial_mask[0], global_step)
    progress.close()
    if distributed.is_initialized():
        distributed.all_reduce(loss_sum)
        distributed.all_reduce(sample_count)
        for value in term_sums.values():
            distributed.all_reduce(value)
    averaged_terms = {
        name: value / sample_count.clamp_min(1)
        for name, value in term_sums.items()
    }
    model.train()
    return loss_sum / sample_count.clamp_min(1), averaged_terms, iterator


def distributed_mean(value):
    value = value.detach().clone()
    if distributed.is_initialized():
        distributed.all_reduce(value)
        value /= distributed.get_world_size()
    return value


def clear_frozen_motion_gradients(model):
    """Prevent AdamW and optimizer state from changing the frozen motion head."""
    target = model.module if isinstance(model, DistributedDataParallel) else model
    for parameter in target.neck.motion.parameters():
        parameter.grad = None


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
        spatial_decoder_layers=configuration["ssl"].get(
            "spatial_decoder_layers", 4
        ),
        spatial_sampling_points=configuration["ssl"].get(
            "spatial_sampling_points", 4
        ),
        temporal_decoder_layers=configuration["ssl"].get(
            "temporal_decoder_layers", 2
        ),
        stochastic_depth_max=settings.get("stochastic_depth_max", 0.0),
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
    validation_interval = training["validation_every_steps"]
    remaining_validation_runs = max(
        1, total_steps // validation_interval - global_step // validation_interval
    )
    validation_batches = max(
        training["validation_batches"],
        math.ceil(len(validation_loader) / remaining_validation_runs),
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
            visible_drop=dataset_config.get("augment", {}).get(
                "visible_event_drop"
            ),
        )
        profile_enabled = (
            global_rank == 0 and global_step % training["profile_every_steps"] == 0
        )
        with training_autocast(device, training.get("precision", "fp32")):
            output = model(
                visible,
                visible_ptr,
                batch.window_t0,
                batch.window_t1,
                batch.sensor_hw,
                global_step,
                profile=profile_enabled,
                motion_freeze_steps=training["motion_freeze_steps"],
                patch_mask=spatial_mask_for_batch(batch, configuration["ssl"]),
            )
            loss, terms = loss_for_batch(
                output,
                batch,
                future,
                future_ptr,
                cut_times,
                criterion,
                configuration["ssl"],
                global_step,
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if global_step < training["motion_freeze_steps"]:
            clear_frozen_motion_gradients(model)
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
                training["motion_freeze_steps"],
                configuration["ssl"],
                training.get("precision", "fp32"),
                total_steps,
            )
            if writer:
                writer.add_scalar(
                    "val/total_loss", validation_loss.item(), global_step
                )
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
