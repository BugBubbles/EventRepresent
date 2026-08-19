from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from data.tespec_sequence import TESPECSequenceBatch
from losses import TESPECMAELoss
from models import EventSSLModel
from train_pretrain import checkpoint, distributed_mean, run_sequence, validate


class _Sampler:
    def set_epoch(self, epoch):
        self.epoch = int(epoch)


class _Writer:
    def add_scalar(self, *args, **kwargs):
        return None

    def add_image(self, *args, **kwargs):
        return None


def _batch(sequence_length=1):
    count = 24
    stages = []
    ptrs = []
    for stage in range(sequence_length):
        index = torch.arange(count)
        events = torch.stack(
            (
                (index + stage).remainder(24).float(),
                (index // 2 + stage).remainder(24).float(),
                torch.linspace(0.0, 49_999.0, count),
                torch.where(index.remainder(2) == 0, 1.0, -1.0),
            ),
            1,
        )
        stages.append(events)
        ptrs.append(torch.tensor([0, count], dtype=torch.long))
    return TESPECSequenceBatch(
        stage_events=stages,
        stage_ptrs=ptrs,
        stage_t0=torch.tensor([0.0]),
        stage_t1=torch.tensor([50_000.0]),
        sensor_hw=torch.tensor([[32, 32]], dtype=torch.long),
        continuation=torch.tensor([False]),
        stream_ids=torch.tensor([0], dtype=torch.long),
        sensor_size=(32, 32),
        stage_duration_us=50_000.0,
    )


def _model():
    return EventSSLModel(
        embed_dim=32,
        num_heads=4,
        layers_per_stage=1,
        latent_tokens=8,
        dropout=0.0,
        sampling={
            "d": 4,
            "l": 4,
            "base_radius": [0.02, 0.04, 0.08, 0.12],
            "delta_radius": [0.03, 0.06, 0.12, 0.20],
            "support_radius": [0.06, 0.12, 0.24, 0.40],
            "sigma": [0.045, 0.09, 0.18, 0.30],
        },
        decoder_hidden_channels=32,
    )


def _worker(rank: int, world_size: int, init_file: str, checkpoint_path: str):
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        torch.manual_seed(10 + rank)
        model = DistributedDataParallel(_model(), broadcast_buffers=False)
        criterion = TESPECMAELoss(8)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)

        # Regression for the step-50 failure: every metric reduction happens on
        # every rank before rank 0 performs writer-only work.
        loss = torch.tensor(float(rank + 1))
        terms = {"a": torch.tensor(float(rank + 2)), "b": torch.tensor(3.0)}
        mean_loss = distributed_mean(loss)
        mean_terms = {name: distributed_mean(value) for name, value in terms.items()}
        if rank == 0:
            assert mean_loss.item() == 1.5
            assert mean_terms["a"].item() == 2.5
            writer = _Writer()
            writer.add_scalar("train/loss", mean_loss.item(), 50)
            for name, value in mean_terms.items():
                writer.add_scalar(f"train/{name}", value.item(), 50)
        else:
            writer = None

        ssl_cfg = {
            "patch_size": 8,
            "mask_ratio": 0.5,
            "dga_regularizer_weight": 0.0,
            "dynamic_image": {
                "bin_size_ms": 5.0,
                "cutoff_frequency": 5.0,
                "normalization_factor": 5000.0,
                "contrast_threshold": 1.0,
                "state_clip": None,
            },
        }
        training_cfg = {"precision": "fp32", "tbptt_stages": 1}

        # Multi-stage DDP training smoke: tbptt=1 should accumulate the early
        # stage gradients under no_sync() and synchronize on the final stage.
        optimizer.zero_grad(set_to_none=True)
        train_loss, _, _, _, _, _, _ = run_sequence(
            model, _batch(sequence_length=3), criterion, ssl_cfg, training_cfg,
            None, None, train=True, deterministic_mask_seed=17,
        )
        assert torch.isfinite(train_loss)
        optimizer.step()
        scheduler.step()

        # Parameters must still agree after the single final DDP reduction.
        probe = next(model.module.parameters()).detach().reshape(-1)[0].clone()
        gathered = [torch.zeros_like(probe) for _ in range(world_size)]
        dist.all_gather(gathered, probe)
        assert all(torch.equal(gathered[0], value) for value in gathered[1:])

        val_loss, val_terms = validate(
            model,
            [_batch()],
            _Sampler(),
            torch.device("cpu"),
            criterion,
            ssl_cfg,
            training_cfg,
            global_step=50,
            writer=writer,
            max_batches=1,
        )
        assert torch.isfinite(val_loss)
        assert "mae" in val_terms

        checkpoint(
            Path(checkpoint_path),
            model,
            optimizer,
            scheduler,
            50,
            {"test": True},
            best_validation=float(val_loss.item()),
        )
        if rank == 0:
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            assert state["global_step"] == 50
            assert "best_validation" in state

        # If validation/checkpoint left collectives mismatched, this collective
        # will hang/fail rather than complete on both ranks.
        marker = torch.tensor(1.0)
        dist.all_reduce(marker)
        assert marker.item() == float(world_size)
    finally:
        dist.destroy_process_group()


def test_logging_validation_and_checkpoint_keep_ddp_collectives_aligned(tmp_path):
    world_size = 2
    init_file = str(tmp_path / "gloo_init")
    checkpoint_path = str(tmp_path / "smoke.ckpt")
    mp.spawn(
        _worker,
        args=(world_size, init_file, checkpoint_path),
        nprocs=world_size,
        join=True,
    )
