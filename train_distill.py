"""Step-driven EMA teacher-student distillation pretraining for GEN1 events."""

from __future__ import annotations

import argparse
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
from tqdm import tqdm
from utils.tensorboard import make_summary_writer
from utils import resolve_run_layout, prune_step_checkpoints

from losses import DistillationCriterion
from models import EventTeacherStudentModel
from strategies import mask_temporal_bins
from train_pretrain import build_loader, build_optimizer, training_autocast


def validate_configuration(configuration, backbone_configuration):
    model, training, settings = (
        backbone_configuration["model"],
        configuration["training"],
        configuration["distillation"],
    )
    if (
        model.get("num_stages", 4) != 4
        or model["embed_dim"] % model["num_heads"]
        or model["embed_dim"] % 32
    ):
        raise ValueError(
            "the encoder requires four stages and embed_dim divisible by heads and 32"
        )
    if settings["time_bins"] != 16:
        raise ValueError("time_bins must be 16 to match EventBackbone temporal pooling")
    if not 0 < settings["ema_momentum"] <= settings["ema_final_momentum"] <= 1:
        raise ValueError("invalid EMA momentum schedule")
    teacher_temperature_start = settings.get(
        "teacher_temperature_start", settings["teacher_temperature"]
    )
    if (
        settings["teacher_temperature"] <= 0
        or teacher_temperature_start <= 0
        or settings["student_temperature"] <= 0
        or settings.get("teacher_temperature_warmup_steps", 0) < 0
    ):
        raise ValueError("prototype temperatures must be positive")
    if settings.get("teacher_target_mode", "centered_softmax") not in {
        "centered_softmax",
        "sinkhorn",
    }:
        raise ValueError("teacher_target_mode must be centered_softmax or sinkhorn")
    if (
        settings.get("sinkhorn_epsilon", 0.05) <= 0
        or settings.get("sinkhorn_iterations", 3) < 1
    ):
        raise ValueError("Sinkhorn epsilon and iterations must be positive")
    regularizer_weights = (
        "projection_variance_weight",
        "projection_covariance_weight",
        "representation_variance_weight",
        "prototype_repulsion_weight",
    )
    if any(settings.get(name, 0.0) < 0 for name in regularizer_weights):
        raise ValueError("anti-collapse regularizer weights must be non-negative")
    if training["warmup_steps"] >= training["total_steps"]:
        raise ValueError("warmup_steps must be smaller than total_steps")
    if int(training.get("grad_accum_steps", 1)) < 1:
        raise ValueError("training.grad_accum_steps must be a positive integer")


def build_model(configuration, backbone_configuration):
    model, settings = backbone_configuration["model"], configuration["distillation"]
    return EventTeacherStudentModel(
        embed_dim=model["embed_dim"],
        num_heads=model["num_heads"],
        layers_per_stage=model["local_layers_per_stage"],
        sampling=backbone_configuration["sampling"],
        latent_tokens=backbone_configuration["latent"]["tokens"],
        dropout=model["dropout"],
        stochastic_depth_max=model.get("stochastic_depth_max", 0.0),
        time_bins=settings["time_bins"],
        prototypes=settings["prototypes"],
    )


def distributed_mean(value):
    value = value.detach().clone()
    if distributed.is_initialized():
        distributed.all_reduce(value)
        value /= distributed.get_world_size()
    return value


def ema_momentum(settings, step, total_steps):
    progress = min(1.0, step / max(1, total_steps - 1))
    return (
        settings["ema_final_momentum"]
        - (settings["ema_final_momentum"] - settings["ema_momentum"])
        * (math.cos(math.pi * progress) + 1)
        * 0.5
    )


def teacher_temperature(settings, step):
    start = float(
        settings.get("teacher_temperature_start", settings["teacher_temperature"])
    )
    end = float(settings["teacher_temperature"])
    warmup_steps = int(settings.get("teacher_temperature_warmup_steps", 0))
    if warmup_steps <= 0:
        return end
    progress = min(1.0, max(0, step) / warmup_steps)
    return start + (end - start) * progress


def make_masked_events(batch, settings, generator=None):
    return mask_temporal_bins(
        batch,
        time_bins=settings["time_bins"],
        min_deleted_bins=settings["min_deleted_bins"],
        max_deleted_bins=settings["max_deleted_bins"],
        suffix_probability=settings["suffix_probability"],
        middle_probability=settings["middle_probability"],
        prefix_probability=settings.get("prefix_probability", 0.0),
        min_student_events=settings.get("min_student_events", 256),
        generator=generator,
    )


def criterion_from_configuration(settings):
    return DistillationCriterion(
        patch_weight=settings["patch_weight"],
        temporal_weight=settings["temporal_weight"],
        visible_weight=settings["visible_weight"],
        occupancy_weight=settings["occupancy_weight"],
        prototype_weight=settings["prototype_weight"],
        context_weight=settings.get("context_weight", 0.0),
        teacher_temperature=settings.get(
            "teacher_temperature_start", settings["teacher_temperature"]
        ),
        student_temperature=settings["student_temperature"],
        teacher_target_mode=settings.get("teacher_target_mode", "centered_softmax"),
        sinkhorn_epsilon=settings.get("sinkhorn_epsilon", 0.05),
        sinkhorn_iterations=settings.get("sinkhorn_iterations", 3),
        projection_variance_weight=settings.get("projection_variance_weight", 0.0),
        projection_covariance_weight=settings.get("projection_covariance_weight", 0.0),
        representation_variance_weight=settings.get(
            "representation_variance_weight", 0.0
        ),
        prototype_repulsion_weight=settings.get("prototype_repulsion_weight", 0.0),
        weight_alpha=settings.get("weight_alpha", 1.0),
        weight_beta=settings.get("weight_beta", 0.5),
    )


def loss_for_batch(model, batch, settings, criterion, generator=None):
    masked = make_masked_events(batch, settings, generator)
    output = model(
        masked.events,
        masked.event_ptr,
        batch.events,
        batch.event_ptr,
        batch.window_t0,
        batch.window_t1,
        batch.sensor_hw,
        masked.temporal_mask,
        masked.mask_types,
    )
    target = model.module if isinstance(model, DistributedDataParallel) else model
    loss, terms, weights, occupancy_target = criterion(
        output, batch, masked, target.teacher_center
    )
    return loss, terms, output, masked, weights, occupancy_target


def feature_display(features):
    values = features.float().square().mean(1, keepdim=True).sqrt()
    return (values - values.amin((-2, -1), keepdim=True)) / (
        values.amax((-2, -1), keepdim=True) - values.amin((-2, -1), keepdim=True)
    ).clamp_min(1e-6)


@torch.no_grad()
def validate(
    model,
    loader,
    iterator,
    device,
    settings,
    criterion,
    global_step,
    writer,
    batches,
    precision,
    rank,
):
    model.eval()
    total_loss, sample_count, term_sums = (
        torch.zeros((), device=device),
        torch.zeros((), device=device),
        {},
    )
    generator = torch.Generator(device=device).manual_seed(100000 + global_step + rank)
    for index in range(batches):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        batch = batch.to(device)
        with training_autocast(device, precision):
            loss, terms, output, _, weights, occupancy_target = loss_for_batch(
                model, batch, settings, criterion, generator
            )
        batch_size = len(batch.window_t0)
        total_loss += loss.detach().float() * batch_size
        sample_count += batch_size
        for name, value in terms.items():
            term_sums[name] = (
                term_sums.get(name, value.detach().float().new_zeros(()))
                + value.detach().float() * batch_size
            )
        if index == 0 and writer:
            writer.add_image(
                "val/deleted_event_weight", weights[0, None].float(), global_step
            )
            writer.add_image(
                "val/occupancy_target",
                occupancy_target[0].amax(0, keepdim=True),
                global_step,
            )
            writer.add_image(
                "val/student_feature_norm",
                feature_display(output["student"].pyramid[0])[0],
                global_step,
            )
            writer.add_image(
                "val/teacher_feature_norm",
                feature_display(output["teacher"].pyramid[0])[0],
                global_step,
            )
            writer.add_image(
                "val/predicted_feature_norm",
                feature_display(output["prediction"]["spatial"][0])[0],
                global_step,
            )
    if distributed.is_initialized():
        distributed.all_reduce(total_loss)
        distributed.all_reduce(sample_count)
        for value in term_sums.values():
            distributed.all_reduce(value)
    averaged = {
        name: value / sample_count.clamp_min(1) for name, value in term_sums.items()
    }
    model.train()
    target = model.module if isinstance(model, DistributedDataParallel) else model
    target._freeze_teacher()
    return total_loss / sample_count.clamp_min(1), averaged, iterator


def checkpoint(path, model, optimizer, scheduler, global_step, configuration):
    """Save only weights-only compatible data; checkpoint loading is safe by default."""
    if distributed.is_initialized() and distributed.get_rank() != 0:
        return
    target = model.module if isinstance(model, DistributedDataParallel) else model
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "event_teacher_student_v1",
            "student": target.student_state_dict(),
            "teacher": target.teacher_state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "global_step": global_step,
            "configuration": configuration,
        },
        path,
    )


def load_resume(path, model, optimizer, scheduler, device):
    state = torch.load(path, map_location=device, weights_only=True)
    if state.get("format") != "event_teacher_student_v1":
        raise ValueError("--resume requires an event_teacher_student_v1 checkpoint")
    target = model.module if isinstance(model, DistributedDataParallel) else model
    target.load_state_dict(state["student"], strict=False)
    target.load_state_dict(state["teacher"], strict=False)
    target._freeze_teacher()
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    return int(state["global_step"])


def load_weights(path, model, device):
    state = torch.load(path, map_location=device, weights_only=True)
    state = state.get("student", state.get("model", state.get("state_dict", state)))
    target = model.module if isinstance(model, DistributedDataParallel) else model
    target.load_student_state_dict(state, strict=False)
    target.copy_student_to_teacher()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/distill_m.yaml")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--steps", type=int)
    arguments = parser.parse_args()
    configuration = yaml.safe_load(Path(arguments.config).read_text())
    backbone_configuration = yaml.safe_load(
        Path(configuration["defaults"]["backbone"]).read_text()
    )
    dataset_configuration = yaml.safe_load(
        Path(configuration["defaults"]["dataset"]).read_text()
    )["dataset"]
    validate_configuration(configuration, backbone_configuration)
    training, settings = configuration["training"], configuration["distillation"]
    total_steps = arguments.steps or training["total_steps"]
    local_rank, global_rank, world_size = (
        int(os.getenv("LOCAL_RANK", "0")),
        int(os.getenv("RANK", "0")),
        int(os.getenv("WORLD_SIZE", "1")),
    )
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    if world_size > 1:
        distributed.init_process_group("nccl")
    seed = int(training.get("seed", 3407)) + global_rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    train_loader = build_loader(
        dataset_configuration, "train", training, world_size, global_rank, True
    )
    validation_loader = build_loader(
        dataset_configuration, "val", training, world_size, global_rank, False
    )
    model = build_model(configuration, backbone_configuration).to(device)
    model = (
        DistributedDataParallel(model, device_ids=[local_rank])
        if world_size > 1
        else model
    )
    # DDP synchronizes trainable student parameters. The EMA teacher is frozen,
    # so initialize it from that synchronized student on every rank.
    target = model.module if isinstance(model, DistributedDataParallel) else model
    target.copy_student_to_teacher()
    criterion = criterion_from_configuration(settings).to(device)
    optimizer = build_optimizer(model, training)
    scheduler = LambdaLR(
        optimizer,
        lambda step: (
            (step + 1) / training["warmup_steps"]
            if step < training["warmup_steps"]
            else training["min_lr"] / training["lr"]
            + (1 - training["min_lr"] / training["lr"])
            * 0.5
            * (
                1
                + math.cos(
                    math.pi
                    * (step - training["warmup_steps"])
                    / max(1, total_steps - training["warmup_steps"])
                )
            )
        ),
    )
    global_step = (
        load_resume(arguments.resume, model, optimizer, scheduler, device)
        if arguments.resume
        else 0
    )
    if arguments.weights and not arguments.resume:
        load_weights(arguments.weights, model, device)
    run = resolve_run_layout(
        configuration,
        task="distill",
        default_name=Path(arguments.config).stem,
    )
    if global_rank == 0:
        run.write_config(configuration)
    writer = make_summary_writer(run.tensorboard) if global_rank == 0 else None
    grad_accum_steps = int(training.get("grad_accum_steps", 1))
    train_cycle = (global_step * grad_accum_steps) // max(1, len(train_loader))
    if isinstance(train_loader.sampler, torch.utils.data.DistributedSampler):
        train_loader.sampler.set_epoch(train_cycle)
    train_iterator, validation_iterator = iter(train_loader), iter(validation_loader)
    validation_batches = min(
        len(validation_loader),
        training.get("validation_batches", len(validation_loader)),
    )
    progress = tqdm(
        total=total_steps,
        initial=global_step,
        disable=global_rank != 0,
        desc="Distillation steps",
    )
    while global_step < total_steps:
        optimizer.zero_grad(set_to_none=True)
        accumulated_loss = None
        accumulated_terms = {}
        center_logits = []
        for _ in range(grad_accum_steps):
            try:
                batch = next(train_iterator)
            except StopIteration:
                train_cycle += 1
                if isinstance(train_loader.sampler, torch.utils.data.DistributedSampler):
                    train_loader.sampler.set_epoch(train_cycle)
                train_iterator = iter(train_loader)
                batch = next(train_iterator)
            batch = batch.to(device)
            criterion.teacher_temperature = teacher_temperature(settings, global_step)
            with training_autocast(device, training.get("precision", "fp32")):
                micro_loss, terms, output, _, _, _ = loss_for_batch(
                    model, batch, settings, criterion
                )
            (micro_loss / grad_accum_steps).backward()
            accumulated_loss = (
                micro_loss.detach().float()
                if accumulated_loss is None
                else accumulated_loss + micro_loss.detach().float()
            )
            for name, value in terms.items():
                value = value.detach().float()
                accumulated_terms[name] = accumulated_terms.get(name, value.new_zeros(())) + value
            if criterion.teacher_target_mode == "centered_softmax":
                center_logits.append(output["teacher_logits"].detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), training["grad_clip"])
        optimizer.step()
        scheduler.step()
        global_step += 1
        target = model.module if isinstance(model, DistributedDataParallel) else model
        momentum = ema_momentum(settings, global_step, total_steps)
        target.update_teacher(momentum)
        if criterion.teacher_target_mode == "centered_softmax":
            target.update_teacher_center(
                torch.cat(center_logits, dim=0), settings["center_momentum"]
            )
        progress.update(1)
        mean_loss = accumulated_loss / grad_accum_steps
        mean_terms = {
            name: value / grad_accum_steps
            for name, value in accumulated_terms.items()
        }
        if global_step % training["log_every_steps"] == 0:
            # All ranks must enter the collectives. Only TensorBoard I/O is
            # rank-zero-only; otherwise rank zero deadlocks in all_reduce.
            logged_loss = distributed_mean(mean_loss)
            logged_terms = {
                name: distributed_mean(value) for name, value in mean_terms.items()
            }
            if writer:
                writer.add_scalar("train/total_loss", logged_loss.item(), global_step)
                writer.add_scalar("train/lr", scheduler.get_last_lr()[0], global_step)
                writer.add_scalar("train/ema_momentum", momentum, global_step)
                if criterion.teacher_target_mode == "centered_softmax":
                    writer.add_scalar(
                        "train/teacher_temperature",
                        criterion.teacher_temperature,
                        global_step,
                    )
                writer.add_scalar(
                    "train/teacher_target_epsilon",
                    (
                        criterion.sinkhorn_epsilon
                        if criterion.teacher_target_mode == "sinkhorn"
                        else criterion.teacher_temperature
                    ),
                    global_step,
                )
                for name, value in logged_terms.items():
                    if name != "total":
                        writer.add_scalar(f"train/{name}", value.item(), global_step)
        if global_step % training["validation_every_steps"] == 0:
            criterion.teacher_temperature = teacher_temperature(settings, global_step)
            validation_loss, validation_terms, validation_iterator = validate(
                model,
                validation_loader,
                validation_iterator,
                device,
                settings,
                criterion,
                global_step,
                writer,
                validation_batches,
                training.get("precision", "fp32"),
                global_rank,
            )
            if writer:
                writer.add_scalar("val/total_loss", validation_loss.item(), global_step)
                for name, value in validation_terms.items():
                    if name != "total":
                        writer.add_scalar(f"val/{name}", value.item(), global_step)
        if global_step % training["checkpoint_every_steps"] == 0:
            checkpoint(
                run.checkpoints / "last.ckpt",
                model,
                optimizer,
                scheduler,
                global_step,
                configuration,
            )
            milestone_every = int(training.get("milestone_every_steps", 100000))
            if global_step % milestone_every == 0:
                checkpoint(
                    run.checkpoints / f"step_{global_step:07d}.ckpt",
                    model,
                    optimizer,
                    scheduler,
                    global_step,
                    configuration,
                )
                if global_rank == 0:
                    prune_step_checkpoints(
                        run.checkpoints, int(training.get("keep_milestones", 4))
                    )
    progress.close()
    if writer:
        writer.close()
    if distributed.is_initialized():
        distributed.destroy_process_group()


if __name__ == "__main__":
    main()
