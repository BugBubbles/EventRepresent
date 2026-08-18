"""Causal, stream-contiguous TESPEC-style pretraining for the raw-event backbone."""
from __future__ import annotations

import argparse
import contextlib
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as distributed
import yaml
from torch.nn.parallel import DistributedDataParallel
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import (
    GEN1TESPECSequenceDataset,
    TESPECStreamBatchSampler,
    tespec_sequence_collate,
)
from losses import TESPECMAELoss
from models import EventSSLModel
from strategies import (
    dynamic_image_to_display,
    filter_events_by_spatial_mask,
    random_patch_mask,
    update_dynamic_image_state,
)
from utils.tensorboard import make_summary_writer
from utils import resolve_run_layout, prune_step_checkpoints


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text())


def validate_configuration(configuration, backbone_config):
    training = configuration["training"]
    ssl = configuration["ssl"]
    data_cfg = configuration["dataset"]
    model = backbone_config["model"]
    if model.get("num_stages", 4) != 4:
        raise ValueError("the current event backbone requires exactly four stages")
    if model["embed_dim"] % model["num_heads"]:
        raise ValueError("embed_dim must be divisible by num_heads")
    if model["embed_dim"] % 32:
        raise ValueError("embed_dim must be divisible by 32 for GroupNorm")
    if len(backbone_config.get("pyramid", {}).get("scales", [2, 4, 8, 16])) != 4:
        raise ValueError("DPT-compatible pyramid must contain P2/P4/P8/P16")
    if int(data_cfg["sequence_length"]) <= 0 or float(data_cfg["stage_duration_ms"]) <= 0:
        raise ValueError("sequence_length and stage_duration_ms must be positive")
    if not 0 < float(ssl["mask_ratio"]) < 1:
        raise ValueError("mask_ratio must be in (0,1)")
    if int(ssl["patch_size"]) <= 0:
        raise ValueError("patch_size must be positive")
    dynamic = ssl["dynamic_image"]
    for name in ("bin_size_ms", "cutoff_frequency", "normalization_factor", "contrast_threshold"):
        if float(dynamic[name]) <= 0:
            raise ValueError(f"dynamic_image.{name} must be positive")
    if int(training["warmup_steps"]) >= int(training["total_steps"]):
        raise ValueError("warmup_steps must be smaller than total_steps")
    if int(training.get("tbptt_stages", 1)) <= 0:
        raise ValueError("tbptt_stages must be positive")


def training_autocast(device, precision):
    precision = str(precision).lower()
    if device.type != "cuda" or precision in {"fp32", "float32", "32"}:
        return contextlib.nullcontext()
    if precision in {"bf16", "bfloat16"}:
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 training was requested but is not supported")
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    raise ValueError(f"unsupported precision: {precision}")


def build_dataset(dataset_cfg, split):
    augment = dataset_cfg.get("augment", {}) if split == "train" else {}
    return GEN1TESPECSequenceDataset(
        root=dataset_cfg["root"],
        split=split,
        sensor_hw=dataset_cfg.get("sensor_hw", (240, 304)),
        stage_duration_ms=dataset_cfg.get("stage_duration_ms", 50.0),
        sequence_length=dataset_cfg.get("sequence_length", 15),
        min_events_per_stage=dataset_cfg.get("min_events_per_stage", 64),
        max_events_per_stage=dataset_cfg.get("max_events_per_stage", 30000),
        cache_dir=dataset_cfg.get("cache_dir", ".cache/gen1_tespec_indices"),
        cache_indices=dataset_cfg.get("cache_indices", True),
        augment=augment,
        max_open_files=dataset_cfg.get("max_open_files", 8),
    )


def build_loader(dataset, training_cfg, rank, world_size, shuffle_streams):
    sampler = TESPECStreamBatchSampler(
        dataset,
        int(training_cfg["micro_batch_size"]),
        rank=rank,
        world_size=world_size,
        shuffle_streams=shuffle_streams,
        seed=int(training_cfg.get("seed", 3407)),
        drop_last=True,
    )
    workers = int(training_cfg.get("num_workers", 0))
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        prefetch_factor=int(training_cfg.get("prefetch_factor", 2)) if workers else None,
        collate_fn=tespec_sequence_collate,
    )
    return loader, sampler


def build_model(configuration, backbone_config):
    settings = backbone_config["model"]
    return EventSSLModel(
        embed_dim=settings["embed_dim"],
        num_heads=settings["num_heads"],
        layers_per_stage=settings["local_layers_per_stage"],
        sampling=backbone_config["sampling"],
        latent_tokens=backbone_config["latent"]["tokens"],
        dropout=settings.get("dropout", 0.0),
        stochastic_depth_max=settings.get("stochastic_depth_max", 0.0),
        decoder_hidden_channels=configuration["ssl"].get("decoder_hidden_channels"),
    )


def build_optimizer(model, training):
    # TESPEC reports Adam; keep weight decay explicit and zero by default.
    return torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(training["peak_lr"]),
        betas=tuple(training.get("betas", (0.9, 0.999))),
        eps=float(training.get("eps", 1e-8)),
        weight_decay=float(training.get("weight_decay", 0.0)),
    )


def build_scheduler(optimizer, training, total_steps):
    peak = float(training["peak_lr"])
    initial = float(training.get("initial_lr", peak / 25.0))
    final = float(training.get("final_lr", peak / 1000.0))
    warmup = int(training.get("warmup_steps", 2000))

    def factor(step):
        if step < warmup:
            alpha = (step + 1) / max(1, warmup)
            return (initial + alpha * (peak - initial)) / peak
        progress = (step - warmup) / max(1, total_steps - warmup)
        return (peak + progress * (final - peak)) / peak

    return LambdaLR(optimizer, factor)


def ensure_tube_mask_has_visible_events(batch, patch_mask, patch_size):
    """Unmask the minimum number of occupied patches needed by the raw-event encoder."""
    mask = patch_mask.clone()
    for sample_index in range(batch.batch_size):
        for stage in range(batch.sequence_length):
            start = int(batch.stage_ptrs[stage][sample_index])
            end = int(batch.stage_ptrs[stage][sample_index + 1])
            sample = batch.stage_events[stage][start:end]
            rows = (sample[:, 1].long() // patch_size).clamp_max(mask.shape[1] - 1)
            cols = (sample[:, 0].long() // patch_size).clamp_max(mask.shape[2] - 1)
            if bool(mask[sample_index, rows, cols].all()):
                mask[sample_index, rows[0], cols[0]] = False
    return mask


def tube_mask_for_batch(batch, ssl_cfg, seed=None):
    generator = None
    if seed is not None:
        generator = torch.Generator(device=batch.sensor_hw.device).manual_seed(int(seed))
    mask = random_patch_mask(
        batch.batch_size,
        int(batch.sensor_hw[:, 0].max()),
        int(batch.sensor_hw[:, 1].max()),
        int(ssl_cfg.get("patch_size", 32)),
        float(ssl_cfg.get("mask_ratio", 0.5)),
        batch.sensor_hw.device,
        generator=generator,
    )
    return ensure_tube_mask_has_visible_events(batch, mask, int(ssl_cfg.get("patch_size", 32)))


def mask_stage(events, ptr, patch_mask, patch_size):
    masked, masked_ptr, removed = filter_events_by_spatial_mask(
        events, ptr, patch_mask, patch_size
    )
    return masked, masked_ptr, removed


def reset_carried_state(recurrent_state, dynamic_state, continuation):
    reset = ~continuation.bool()
    if recurrent_state is not None:
        recurrent_state = recurrent_state.detach()
        if recurrent_state.shape[0] != len(continuation):
            recurrent_state = None
    if dynamic_state is not None:
        dynamic_state = dynamic_state.detach().clone()
        if dynamic_state.shape[0] != len(continuation):
            dynamic_state = None
        elif reset.any():
            dynamic_state[reset] = 0
    return recurrent_state, dynamic_state, reset


def distributed_mean(value):
    value = value.detach().float().clone()
    if distributed.is_initialized():
        distributed.all_reduce(value)
        value /= distributed.get_world_size()
    return value


def checkpoint(path, model, optimizer, scheduler, global_step, configuration):
    if distributed.is_initialized() and distributed.get_rank() != 0:
        return
    target = model.module if isinstance(model, DistributedDataParallel) else model
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": target.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "global_step": int(global_step),
            "configuration": configuration,
        },
        path,
    )


def run_sequence(
    model,
    batch,
    criterion,
    ssl_cfg,
    training_cfg,
    recurrent_state,
    dynamic_state,
    *,
    train,
    profile=False,
    deterministic_mask_seed=None,
):
    recurrent_state, dynamic_state, reset = reset_carried_state(
        recurrent_state, dynamic_state, batch.continuation
    )
    patch_size = int(ssl_cfg.get("patch_size", 32))
    patch_mask = tube_mask_for_batch(batch, ssl_cfg, seed=deterministic_mask_seed)
    dynamic_cfg = ssl_cfg["dynamic_image"]
    stage_duration_us = float(batch.stage_t1[0] - batch.stage_t0[0])
    tbptt = int(training_cfg.get("tbptt_stages", 1))
    sequence_loss = batch.stage_events[0].new_zeros((), dtype=torch.float32)
    term_sums = {}
    masked_event_sum = batch.stage_events[0].new_zeros((), dtype=torch.float32)
    event_sum = batch.stage_events[0].new_zeros((), dtype=torch.float32)
    last_output = None
    group_loss = None

    for stage in range(batch.sequence_length):
        full_events = batch.stage_events[stage]
        full_ptr = batch.stage_ptrs[stage]
        dynamic_state, target = update_dynamic_image_state(
            full_events,
            full_ptr,
            batch.sensor_hw,
            dynamic_state,
            stage_duration_us=stage_duration_us,
            bin_size_ms=float(dynamic_cfg.get("bin_size_ms", 5.0)),
            cutoff_frequency=float(dynamic_cfg.get("cutoff_frequency", 5.0)),
            normalization_factor=float(dynamic_cfg.get("normalization_factor", 5000.0)),
            contrast_threshold=float(dynamic_cfg.get("contrast_threshold", 1.0)),
            state_clip=dynamic_cfg.get("state_clip"),
        )
        masked_events, masked_ptr, removed = mask_stage(
            full_events, full_ptr, patch_mask, patch_size
        )
        with training_autocast(full_events.device, training_cfg.get("precision", "fp32")):
            output = model(
                masked_events,
                masked_ptr,
                batch.stage_t0,
                batch.stage_t1,
                batch.sensor_hw,
                patch_mask=patch_mask,
                recurrent_state=recurrent_state,
                recurrent_reset=reset if stage == 0 else None,
                profile=profile and stage == 0,
            )
            stage_loss, terms = criterion(output["image_prediction"], target, patch_mask)
            regularizer_weight = float(ssl_cfg.get("dga_regularizer_weight", 0.0))
            regs = output["backbone"].regularizers
            stage_total = stage_loss + regularizer_weight * (
                regs["offset_mag"] + regs["kernel_repulsion"]
            )
            scaled = stage_total / batch.sequence_length

        recurrent_state = output["recurrent_state"]
        sequence_loss = sequence_loss + stage_total.detach().float() / batch.sequence_length
        for name, value in terms.items():
            term_sums[name] = term_sums.get(name, value.new_zeros(())) + value.detach().float() / batch.sequence_length
        term_sums["offset_magnitude"] = term_sums.get("offset_magnitude", regs["offset_mag"].new_zeros(())) + regs["offset_mag"].detach().float() / batch.sequence_length
        term_sums["empty_sample_ratio"] = term_sums.get("empty_sample_ratio", regs["empty_sample_ratio"].new_zeros(())) + regs["empty_sample_ratio"].detach().float() / batch.sequence_length
        masked_event_sum += removed.sum().float()
        event_sum += full_ptr[-1].float()
        last_output = output

        if train:
            group_loss = scaled if group_loss is None else group_loss + scaled
            boundary = (stage + 1) % tbptt == 0 or stage + 1 == batch.sequence_length
            if boundary:
                group_loss.backward()
                recurrent_state = recurrent_state.detach()
                group_loss = None
        else:
            recurrent_state = recurrent_state.detach()
        dynamic_state = dynamic_state.detach()

    term_sums["masked_event_ratio"] = masked_event_sum / event_sum.clamp_min(1)
    term_sums["sequence_loss"] = sequence_loss.detach()
    return sequence_loss, term_sums, recurrent_state, dynamic_state, last_output, target, patch_mask


@torch.no_grad()
def validate(model, loader, sampler, device, criterion, ssl_cfg, training_cfg, global_step, writer, max_batches):
    model.eval()
    sampler.set_epoch(global_step + 10_000_000)
    recurrent_state = dynamic_state = None
    losses = []
    term_totals = {}
    count = 0
    last_visual = None
    for batch_index, batch in enumerate(loader):
        if batch_index >= max_batches:
            break
        batch = batch.to(device)
        result = run_sequence(
            model,
            batch,
            criterion,
            ssl_cfg,
            training_cfg,
            recurrent_state,
            dynamic_state,
            train=False,
            deterministic_mask_seed=global_step + batch_index,
        )
        loss, terms, recurrent_state, dynamic_state, output, target, patch_mask = result
        losses.append(loss)
        for name, value in terms.items():
            term_totals[name] = term_totals.get(name, value.new_zeros(())) + value
        count += 1
        if batch_index == 0:
            last_visual = (output["image_prediction"], target, patch_mask)
    if count == 0:
        raise RuntimeError("validation loader produced no batches")
    mean_loss = distributed_mean(torch.stack(losses).mean())
    mean_terms = {name: distributed_mean(value / count) for name, value in term_totals.items()}
    if writer and last_visual is not None:
        prediction, target, patch_mask = last_visual
        target_display = dynamic_image_to_display(target[:1])
        pred_display = (prediction[:1].float().clamp(-3, 3) + 3) / 6
        writer.add_image("val/tespec_target", target_display[0:1], global_step)
        writer.add_image("val/tespec_prediction", pred_display[0], global_step)
        mask_display = torch.nn.functional.interpolate(
            patch_mask[:1, None].float(), size=target.shape[-2:], mode="nearest"
        )
        writer.add_image("val/tube_mask", mask_display[0], global_step)
    model.train()
    return mean_loss, mean_terms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pretrain_m.yaml")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--steps", type=int)
    args = parser.parse_args()

    configuration = read_yaml(args.config)
    backbone_config = read_yaml(configuration["defaults"]["backbone"])
    validate_configuration(configuration, backbone_config)
    training = configuration["training"]
    ssl_cfg = configuration["ssl"]
    total_steps = int(args.steps or training["total_steps"])

    local_rank = int(os.getenv("LOCAL_RANK", "0"))
    global_rank = int(os.getenv("RANK", "0"))
    world_size = int(os.getenv("WORLD_SIZE", "1"))
    seed = int(training.get("seed", 3407)) + global_rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    if world_size > 1:
        if device.type != "cuda":
            raise RuntimeError("distributed pretraining currently requires CUDA/NCCL")
        distributed.init_process_group("nccl")

    def startup(message):
        if global_rank == 0:
            print(f"[startup] {message}", flush=True)

    startup(
        f"distributed ready: world_size={world_size}, device={device}, "
        f"precision={training.get('precision', 'fp32')}"
    )

    # Index construction is an expensive one-time CPU/I/O operation. In DDP only
    # rank 0 is allowed to create the shared cache; the remaining ranks wait and
    # then reopen the completed cache instead of racing to write the same .npz.
    train_dataset = val_dataset = None
    if world_size == 1 or global_rank == 0:
        startup("loading/building GEN1 train sequence index ...")
        train_dataset = build_dataset(configuration["dataset"], "train")
        startup(
            f"train index ready: {len(train_dataset):,} sequences, "
            f"{sum(bool(x) for x in train_dataset.records_by_file):,} recordings "
            f"({train_dataset.cache_file})"
        )
        startup("loading/building GEN1 val sequence index ...")
        val_dataset = build_dataset(configuration["dataset"], "val")
        startup(
            f"val index ready: {len(val_dataset):,} sequences, "
            f"{sum(bool(x) for x in val_dataset.records_by_file):,} recordings "
            f"({val_dataset.cache_file})"
        )
    if world_size > 1:
        distributed.barrier()
        if global_rank != 0:
            train_dataset = build_dataset(configuration["dataset"], "train")
            val_dataset = build_dataset(configuration["dataset"], "val")

    train_loader, train_sampler = build_loader(
        train_dataset, training, global_rank, world_size, True
    )
    val_loader, val_sampler = build_loader(
        val_dataset, training, global_rank, world_size, False
    )
    startup("building TESPEC model ...")
    model = build_model(configuration, backbone_config).to(device)
    trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    startup(f"model ready: {trainable_parameters / 1e6:.3f} M trainable parameters")
    criterion = TESPECMAELoss(int(ssl_cfg.get("patch_size", 32))).to(device)
    if world_size > 1:
        model = DistributedDataParallel(model, device_ids=[local_rank], find_unused_parameters=False)
    optimizer = build_optimizer(model, training)
    scheduler = build_scheduler(optimizer, training, total_steps)

    run = resolve_run_layout(
        configuration,
        task="pretrain",
        default_name=Path(args.config).stem,
    )
    if global_rank == 0:
        run.write_config(configuration)
    writer = make_summary_writer(run.tensorboard) if global_rank == 0 else None

    global_step = 0
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=False)
        target = model.module if isinstance(model, DistributedDataParallel) else model
        target.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        global_step = int(state["global_step"])
        if global_rank == 0:
            print("resume note: recurrent stream/DynamicImage state restarts at a stream boundary")
    elif args.weights:
        state = torch.load(args.weights, map_location=device, weights_only=True)
        weights = state.get("model", state) if isinstance(state, dict) else state
        (model.module if isinstance(model, DistributedDataParallel) else model).load_state_dict(weights, strict=True)

    best_validation = float("inf")
    epoch = 0
    train_sampler.set_epoch(epoch)
    iterator = iter(train_loader)
    recurrent_state = dynamic_state = None
    startup(
        f"starting training: steps={total_steps:,}, sequence_length={configuration['dataset']['sequence_length']}, "
        f"stage={configuration['dataset']['stage_duration_ms']} ms"
    )
    progress = tqdm(total=total_steps, initial=global_step, disable=global_rank != 0, desc="TESPEC steps")

    while global_step < total_steps:
        try:
            batch = next(iterator)
        except StopIteration:
            epoch += 1
            train_sampler.set_epoch(epoch)
            iterator = iter(train_loader)
            recurrent_state = dynamic_state = None
            batch = next(iterator)
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        profile = global_rank == 0 and global_step % int(training.get("profile_every_steps", 1000)) == 0
        loss, terms, recurrent_state, dynamic_state, output, _, _ = run_sequence(
            model,
            batch,
            criterion,
            ssl_cfg,
            training,
            recurrent_state,
            dynamic_state,
            train=True,
            profile=profile,
        )
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad],
            float(training.get("grad_clip", 1.0)),
        )
        optimizer.step()
        scheduler.step()
        global_step += 1
        progress.update(1)

        if global_step % int(training.get("log_every_steps", 50)) == 0:
            mean_loss = distributed_mean(loss)
            if writer:
                writer.add_scalar("train/loss", mean_loss.item(), global_step)
                writer.add_scalar("train/lr", scheduler.get_last_lr()[0], global_step)
                for name, value in terms.items():
                    writer.add_scalar(f"train/{name}", distributed_mean(value).item(), global_step)
                for name, milliseconds in output["performance_ms"].items():
                    writer.add_scalar(f"performance/{name}_ms", milliseconds, global_step)
                if device.type == "cuda":
                    writer.add_scalar("system/max_memory_gb", torch.cuda.max_memory_allocated(device) / 2**30, global_step)
                    torch.cuda.reset_peak_memory_stats(device)

        validation_every = int(training.get("validation_every_steps", 5000))
        if global_step % validation_every == 0:
            val_loss, val_terms = validate(
                model,
                val_loader,
                val_sampler,
                device,
                criterion,
                ssl_cfg,
                training,
                global_step,
                writer,
                int(training.get("validation_batches", 16)),
            )
            if writer:
                writer.add_scalar("val/loss", val_loss.item(), global_step)
                for name, value in val_terms.items():
                    writer.add_scalar(f"val/{name}", value.item(), global_step)
            if val_loss.item() < best_validation:
                best_validation = val_loss.item()
                checkpoint(run.checkpoints / "best.ckpt", model, optimizer, scheduler, global_step, configuration)

        checkpoint_every = int(training.get("checkpoint_every_steps", 5000))
        if global_step % checkpoint_every == 0 or global_step == total_steps:
            checkpoint(run.checkpoints / "last.ckpt", model, optimizer, scheduler, global_step, configuration)
            milestone_every = int(training.get("milestone_every_steps", 100000))
            if global_step % milestone_every == 0 or global_step == total_steps:
                checkpoint(run.checkpoints / f"step_{global_step:07d}.ckpt", model, optimizer, scheduler, global_step, configuration)
                if global_rank == 0:
                    prune_step_checkpoints(run.checkpoints, int(training.get("keep_milestones", 4)))

    progress.close()
    if writer:
        writer.close()
    if distributed.is_initialized():
        distributed.destroy_process_group()


if __name__ == "__main__":
    main()
