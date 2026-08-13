import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from losses import SelfSupervisedCriterion, build_future_voxel_targets
from models import EventSSLModel
from strategies import build_dynamic_image_sequence_targets, filter_events_by_spatial_mask, random_patch_mask
from train_pretrain import checkpoint, training_autocast

local_rank = int(os.environ["LOCAL_RANK"])
rank = int(os.environ["RANK"])
torch.cuda.set_device(local_rank)
device = torch.device(f"cuda:{local_rank}")
dist.init_process_group("nccl")
random.seed(100 + rank)
np.random.seed(100 + rank)
torch.manual_seed(100 + rank)
model = EventSSLModel(embed_dim=32, num_heads=4, layers_per_stage=1, latent_tokens=8, voxel_size=8, future_bins=4, patch_size=8, temporal_decoder_layers=2, dropout=0.0).to(device)
model = DDP(model, device_ids=[local_rank])
criterion = SelfSupervisedCriterion()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
for step in range(2):
    count = 256
    full = torch.cat((torch.rand(count, 2, device=device) * 31, torch.linspace(0, 50000, count, device=device)[:, None], torch.where(torch.rand(count, 1, device=device) > 0.5, 1.0, -1.0)), 1)
    visible_count = 200
    shape = torch.tensor([[32, 32]], device=device)
    with training_autocast(device, "bf16"):
        visible = full[:visible_count]
        visible_ptr = torch.tensor([0, visible_count], device=device)
        spatial_mask = random_patch_mask(1, 32, 32, 8, 0.35, device)
        masked_visible, masked_ptr, _ = filter_events_by_spatial_mask(
            visible, visible_ptr, spatial_mask, 8
        )
        output = model(masked_visible, masked_ptr, torch.tensor([0.0], device=device), torch.tensor([full[visible_count-1, 2]], device=device), shape, patch_mask=spatial_mask)
        future_targets = build_future_voxel_targets(full[visible_count:], torch.tensor([0, count-visible_count], device=device), torch.tensor([full[visible_count-1, 2]], device=device), torch.tensor([50000.0], device=device), shape, voxel_size=8, time_bins=4)
        image_target = build_dynamic_image_sequence_targets(
            visible, visible_ptr, shape, torch.tensor([0.0], device=device),
            torch.tensor([full[visible_count-1, 2]], device=device), frames=10,
        )
        loss, _ = criterion(
            output["voxel_predictions"], future_targets,
            output["image_predictions"], image_target, output["image_mask"],
            patch_size=8,
            spatial_level_settings=[
                {"weight": 1.0, "pixel_weight": 1.0, "gradient_weight": 0.75, "focal_weight": 1.0},
                {"weight": 0.75, "pixel_weight": 1.0, "gradient_weight": 0.5, "focal_weight": 1.0},
                {"weight": 0.5, "pixel_weight": 1.0, "gradient_weight": 0.25, "focal_weight": 1.0},
                {"weight": 0.25, "pixel_weight": 1.0, "gradient_weight": 0.0, "focal_weight": 1.0},
            ],
        )
        loss = loss + 1e-4 * (output["backbone"].regularizers["offset_mag"] + output["backbone"].regularizers["kernel_repulsion"])
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    missing = [name for name, parameter in model.named_parameters() if parameter.requires_grad and parameter.grad is None]
    nonfinite = [name for name, parameter in model.named_parameters() if parameter.grad is not None and not torch.isfinite(parameter.grad.float()).all()]
    if missing or nonfinite:
        raise RuntimeError(f"rank={rank} missing={missing} nonfinite={nonfinite}")
    if model.module.backbone.pool_proj.weight.grad.float().abs().sum() == 0:
        raise RuntimeError("temporal pool received only zero gradients")
    optimizer.step()
    scheduler.step()
checkpoint_path = Path("/tmp/dst2_ddp_bf16_smoke.ckpt")
checkpoint(checkpoint_path, model, optimizer, scheduler, 2, {"smoke_test": True}, device)
dist.barrier()
if rank == 0:
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if len(state["rng_by_rank"]) != dist.get_world_size():
        raise RuntimeError("checkpoint did not gather every rank RNG state")
    if state["global_step"] != 2:
        raise RuntimeError("checkpoint global_step mismatch")
mean_loss = loss.detach().float()
dist.all_reduce(mean_loss)
if rank == 0:
    print(f"DDP BF16 smoke passed: steps=2 world_size=2 mean_loss={mean_loss.item()/dist.get_world_size():.6f} checkpoint_rng=ok")
dist.destroy_process_group()
