"""Distributed pretraining entrypoint with validation, checkpoints and TensorBoard."""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))  # Add project root to sys.path
import argparse
import os
import random

from tqdm import tqdm
import numpy as np
import torch
import torch.distributed as distributed
import yaml
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from torch.utils.tensorboard import SummaryWriter

from data import GEN1EventDataset, packed_collate
from models import EventSSLModel


def build_data_loader(
    dataset_config, split_name, training_config, world_size, rank, shuffle
):
    dataset_options = {
        key: value
        for key, value in dataset_config.items()
        if key not in {"cache_indices", "cache_dir", "split"}
    }
    dataset = GEN1EventDataset(
        split=split_name, cache_dir=dataset_config["cache_dir"], **dataset_options
    )
    sampler = (
        DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=shuffle)
        if world_size > 1
        else None
    )
    worker_count = int(training_config["num_workers"])
    return (
        DataLoader(
            dataset,
            batch_size=training_config["micro_batch_size"],
            sampler=sampler,
            shuffle=shuffle and sampler is None,
            num_workers=worker_count,
            pin_memory=True,
            persistent_workers=worker_count > 0,
            prefetch_factor=(
                training_config["prefetch_factor"] if worker_count else None
            ),
            collate_fn=packed_collate,
        ),
        sampler,
    )


def select_visible_events(packed_batch, epoch_index):
    """Temporary deterministic prefix mask; replaced by target-aware mask generator."""
    visible_events, visible_offsets = [], [0]
    for sample_index in range(packed_batch.window_t0.numel()):
        event_start = packed_batch.event_ptr[sample_index].item()
        event_end = packed_batch.event_ptr[sample_index + 1].item()
        visible_count = max(4096, int((event_end - event_start) * 0.8))
        visible_events.append(
            packed_batch.events[event_start : event_start + visible_count]
        )
        visible_offsets.append(visible_offsets[-1] + visible_count)
    return torch.cat(visible_events), torch.tensor(
        visible_offsets, device=packed_batch.events.device, dtype=torch.long
    )


def compute_pretraining_loss(model_output):
    regularization = model_output["backbone"].regularizers
    feature_energy = model_output["backbone"].event_features[-1].square().mean()
    total_loss = (
        feature_energy
        + 1e-4 * regularization["offset_mag"]
        + 1e-4 * regularization["kernel_repulsion"]
    )
    return total_loss, {
        "feature_energy": feature_energy.detach(),
        "offset_magnitude": regularization["offset_mag"].detach(),
        "kernel_repulsion": regularization["kernel_repulsion"].detach(),
    }


def save_checkpoint(path, model, optimizer, epoch_index, global_step, configuration):
    unwrapped_model = (
        model.module if isinstance(model, DistributedDataParallel) else model
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": unwrapped_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch_index,
            "global_step": global_step,
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "configuration": configuration,
        },
        path,
    )


def restore_checkpoint(path, model, optimizer, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    target_model = model.module if isinstance(model, DistributedDataParallel) else model
    target_model.load_state_dict(checkpoint["model"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer"])
    random.setstate(checkpoint["python_rng"])
    np.random.set_state(checkpoint["numpy_rng"])
    torch.set_rng_state(checkpoint["torch_rng"])
    return checkpoint["epoch"] + 1, checkpoint["global_step"]


@torch.no_grad()
def validate(model, validation_loader, device, epoch_index, writer, global_step):
    model.eval()
    total_loss = torch.zeros((), device=device)
    batch_count = 0
    for packed_batch in tqdm(validation_loader, disable=writer is None, desc="Validation", total=len(validation_loader)):
        packed_batch = packed_batch.to(device)
        visible_events, visible_ptr = select_visible_events(packed_batch, epoch_index)
        model_output = model(
            visible_events,
            visible_ptr,
            packed_batch.window_t0,
            packed_batch.window_t1,
            packed_batch.sensor_hw,
            epoch_index,
        )
        batch_loss, _ = compute_pretraining_loss(model_output)
        total_loss += batch_loss
        batch_count += 1
        if batch_count == 1 and writer is not None:
            event_image = torch.zeros(
                tuple(packed_batch.sensor_hw[0].tolist()), device=device
            )
            sample_events = packed_batch.events[: packed_batch.event_ptr[1]]
            event_image.index_put_(
                (sample_events[:, 1].long(), sample_events[:, 0].long()),
                sample_events[:, 3],
                accumulate=True,
            )
            writer.add_image(
                "validation/events_signed",
                event_image.clamp(-5, 5).unsqueeze(0),
                global_step,
            )
    mean_loss = total_loss / max(batch_count, 1)
    model.train()
    return mean_loss


def main():
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--config", default="configs/pretrain_v1.yaml")
    argument_parser.add_argument("--steps", type=int, default=0)
    argument_parser.add_argument("--resume", type=Path)
    argument_parser.add_argument("--weights", type=Path)
    arguments = argument_parser.parse_args()
    configuration = yaml.safe_load(Path(arguments.config).read_text())
    training_config = configuration["training"]
    dataset_config = yaml.safe_load(
        Path(configuration["defaults"]["dataset"]).read_text()
    )["dataset"]
    local_rank = int(os.getenv("LOCAL_RANK", "0"))
    world_size = int(os.getenv("WORLD_SIZE", "1"))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    if world_size > 1:
        distributed.init_process_group("nccl")
    training_loader, training_sampler = build_data_loader(
        dataset_config, "train", training_config, world_size, local_rank, True
    )
    validation_loader, _ = build_data_loader(
        dataset_config, "val", training_config, world_size, local_rank, False
    )
    model = EventSSLModel().to(device)
    model = (
        DistributedDataParallel(model, device_ids=[local_rank])
        if world_size > 1
        else model
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config["lr"],
        betas=tuple(training_config["betas"]),
        weight_decay=training_config["weight_decay"],
    )
    output_directory = Path(training_config["log_dir"])
    writer = SummaryWriter(output_directory) if local_rank == 0 else None
    start_epoch, global_step = 0, 0
    if arguments.resume:
        start_epoch, global_step = restore_checkpoint(
            arguments.resume, model, optimizer, device
        )
    elif arguments.weights:
        (
            model.module if isinstance(model, DistributedDataParallel) else model
        ).load_state_dict(
            torch.load(arguments.weights, map_location=device, weights_only=True),
            strict=True,
        )
    for epoch_index in range(start_epoch, training_config["epochs"]):
        if training_sampler:
            training_sampler.set_epoch(epoch_index)
        model.train()
        for packed_batch in tqdm(training_loader, disable=local_rank != 0, desc=f"Epoch {epoch_index + 1}/{training_config['epochs']}", total=len(training_loader)):
            packed_batch = packed_batch.to(device)
            visible_events, visible_ptr = select_visible_events(
                packed_batch, epoch_index
            )
            model_output = model(
                visible_events,
                visible_ptr,
                packed_batch.window_t0,
                packed_batch.window_t1,
                packed_batch.sensor_hw,
                epoch_index,
            )
            loss, loss_terms = compute_pretraining_loss(model_output)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), training_config["grad_clip"]
            )
            optimizer.step()
            global_step += 1
            if writer and global_step % 20 == 0:
                writer.add_scalar("train/total_loss", loss.item(), global_step)
                for name, value in loss_terms.items():
                    writer.add_scalar(f"train/{name}", value.item(), global_step)
            if arguments.steps and global_step >= arguments.steps:
                break
        if local_rank == 0:
            save_checkpoint(
                output_directory / f"{epoch_index:03d}.ckpt",
                model,
                optimizer,
                epoch_index,
                global_step,
                configuration,
            )
        if (epoch_index + 1) % 5 == 0:
            validation_loss = validate(
                model, validation_loader, device, epoch_index, writer, global_step
            )
            if writer:
                writer.add_scalar(
                    "validation/total_loss", validation_loss.item(), global_step
                )
            if local_rank == 0:
                print(
                    f"epoch={epoch_index + 1} validation_loss={validation_loss.item():.5f}",
                    flush=True,
                )
        if arguments.steps and global_step >= arguments.steps:
            break
    if writer:
        writer.close()


if __name__ == "__main__":
    main()
