"""Step-driven distributed self-supervised pretraining entrypoint."""

from __future__ import annotations
import argparse, math, os, random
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
from losses import (
    SelfSupervisedCriterion,
    build_future_voxel_targets,
    build_pseudo_gray_targets,
)
from models import EventSSLModel


def build_loader(
    dataset_config, split_name, training_config, world_size, rank, shuffle
):
    options = {
        name: value
        for name, value in dataset_config.items()
        if name not in {"cache_indices", "cache_dir", "split"}
    }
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


def split_visible_future(batch):
    visible, future, visible_ptr, future_ptr, cut_times = [], [], [0], [0], []
    for sample_index in range(batch.window_t0.numel()):
        start, end = (
            batch.event_ptr[sample_index].item(),
            batch.event_ptr[sample_index + 1].item(),
        )
        visible_count = max(4096, int((end - start) * 0.8))
        visible.append(batch.events[start : start + visible_count])
        future.append(batch.events[start + visible_count : end])
        visible_ptr.append(visible_ptr[-1] + visible_count)
        future_ptr.append(future_ptr[-1] + end - start - visible_count)
        cut_times.append(batch.events[start + visible_count - 1, 2])
    return (
        torch.cat(visible),
        torch.tensor(visible_ptr, device=batch.events.device),
        torch.cat(future),
        torch.tensor(future_ptr, device=batch.events.device),
        torch.stack(cut_times),
    )


def loss_for_batch(output, batch, future_events, future_ptr, cut_times, criterion):
    voxel_targets = build_future_voxel_targets(
        future_events, future_ptr, cut_times, batch.window_t1, batch.sensor_hw
    )
    image_targets = build_pseudo_gray_targets(
        batch.events, batch.event_ptr, batch.sensor_hw
    )
    loss, terms = criterion(
        output["voxel_predictions"], voxel_targets, output["pseudo_gray"], image_targets
    )
    regularizers = output["backbone"].regularizers
    loss = loss + 1e-4 * (regularizers["offset_mag"] + regularizers["kernel_repulsion"])
    terms.update(
        offset_magnitude=regularizers["offset_mag"].detach(),
        kernel_repulsion=regularizers["kernel_repulsion"].detach(),
    )
    return loss, terms


@torch.no_grad()
def validate(
    model, loader, iterator, device, criterion, global_step, writer, batches, freeze_steps
):
    """Evaluate consecutive validation batches, continuing from the prior call."""
    model.eval()
    losses = []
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
            batch
        )
        output = model(
            visible,
            visible_ptr,
            batch.window_t0,
            batch.window_t1,
            batch.sensor_hw,
            global_step,
            motion_freeze_steps=freeze_steps,
        )
        loss, _ = loss_for_batch(
            output, batch, future, future_ptr, cut_times, criterion
        )
        losses.append(loss)
        progress.update(1)
        if batch_index == 0 and writer:
            image_target = build_pseudo_gray_targets(
                batch.events, batch.event_ptr, batch.sensor_hw
            )
            image_target = torch.nn.functional.interpolate(
                image_target[:, None],
                size=output["pseudo_gray"].shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            writer.add_image(
                "val/pseudo_gray_prediction",
                output["pseudo_gray"][0].detach().clamp(-1, 1),
                global_step,
            )
            writer.add_image(
                "val/pseudo_gray_target",
                image_target[0].detach().clamp(-1, 1),
                global_step,
            )
    progress.close()
    model.train()
    return torch.stack(losses).mean(), iterator


def checkpoint(path, model, optimizer, scheduler, global_step, configuration):
    target = model.module if isinstance(model, DistributedDataParallel) else model
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": target.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "global_step": global_step,
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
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
    local_rank = int(os.getenv("LOCAL_RANK", "0"))
    world_size = int(os.getenv("WORLD_SIZE", "1"))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    if world_size > 1:
        distributed.init_process_group("nccl")
    train_loader = build_loader(
        dataset_config, "train", training, world_size, local_rank, True
    )
    validation_loader = build_loader(
        dataset_config, "val", training, world_size, local_rank, False
    )
    settings = backbone_config["model"]
    model = EventSSLModel(
        embed_dim=settings["embed_dim"],
        num_heads=settings["num_heads"],
        layers_per_stage=settings["local_layers_per_stage"],
        sampling=backbone_config["sampling"],
        latent_tokens=backbone_config["latent"]["tokens"],
        dropout=settings["dropout"],
    ).to(device)
    criterion = SelfSupervisedCriterion().to(device)
    model = (
        DistributedDataParallel(model, device_ids=[local_rank])
        if world_size > 1
        else model
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training["lr"],
        betas=tuple(training["betas"]),
        weight_decay=training["weight_decay"],
    )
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
    writer = SummaryWriter(output_directory) if local_rank == 0 else None
    global_step = 0
    if arguments.resume:
        state = torch.load(arguments.resume, map_location=device, weights_only=False)
        target = model.module if isinstance(model, DistributedDataParallel) else model
        target.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        global_step = state["global_step"]
    elif arguments.weights:
        (
            model.module if isinstance(model, DistributedDataParallel) else model
        ).load_state_dict(
            torch.load(arguments.weights, map_location=device, weights_only=True)
        )
    train_iterator = iter(train_loader)
    validation_iterator = iter(validation_loader)
    progress = tqdm(
        total=total_steps,
        initial=global_step,
        disable=local_rank != 0,
        desc="Training steps",
    )
    while global_step < total_steps:
        try:
            batch = next(train_iterator)
        except StopIteration:
            train_iterator = iter(train_loader)
            batch = next(train_iterator)
        batch = batch.to(device)
        visible, visible_ptr, future, future_ptr, cut_times = split_visible_future(
            batch
        )
        profile_enabled = (
            local_rank == 0 and global_step % training["profile_every_steps"] == 0
        )
        output = model(
            visible,
            visible_ptr,
            batch.window_t0,
            batch.window_t1,
            batch.sensor_hw,
            global_step,
            profile=profile_enabled,
            motion_freeze_steps=training["motion_freeze_steps"],
        )
        loss, terms = loss_for_batch(
            output, batch, future, future_ptr, cut_times, criterion
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), training["grad_clip"])
        optimizer.step()
        scheduler.step()
        global_step += 1
        progress.update(1)
        if writer and global_step % training["log_every_steps"] == 0:
            writer.add_scalar("train/total_loss", loss.item(), global_step)
            writer.add_scalar("train/lr", scheduler.get_last_lr()[0], global_step)
            for name, value in terms.items():
                writer.add_scalar(f"train/{name}", value.item(), global_step)
            for name, milliseconds in output["performance_ms"].items():
                writer.add_scalar(f"performance/{name}_ms", milliseconds, global_step)
        if global_step % training["validation_every_steps"] == 0:
            validation_loss, validation_iterator = validate(
                model,
                validation_loader,
                validation_iterator,
                device,
                criterion,
                global_step,
                writer,
                training["validation_batches"],
                training["motion_freeze_steps"],
            )
            if writer:
                writer.add_scalar(
                    "val/total_loss", validation_loss.item(), global_step
                )
        if local_rank == 0 and global_step % training["checkpoint_every_steps"] == 0:
            checkpoint(
                output_directory / f"step_{global_step:07d}.ckpt",
                model,
                optimizer,
                scheduler,
                global_step,
                configuration,
            )
            checkpoint(
                output_directory / "last.ckpt",
                model,
                optimizer,
                scheduler,
                global_step,
                configuration,
            )
    if writer:
        writer.close()


if __name__ == "__main__":
    main()
