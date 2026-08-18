import subprocess
import sys

import torch

from data.packed_batch import PackedBatch
from losses import DistillationCriterion
from losses.distillation import distributed_sinkhorn
from models import EventTeacherStudentModel
from strategies import mask_temporal_bins
from strategies.distillation import deleted_occupancy_targets, spatial_deletion_weights


def make_batch(batch_size=2, event_count=96):
    samples = []
    for index in range(batch_size):
        time = torch.linspace(0, 16000, event_count)
        samples.append(
            torch.stack(
                (
                    torch.arange(event_count).remainder(32).float(),
                    (torch.arange(event_count) // 3).remainder(32).float(),
                    time,
                    torch.where(torch.arange(event_count).remainder(2) == 0, 1.0, -1.0),
                ),
                1,
            )
        )
    events = torch.cat(samples)
    return PackedBatch(
        events=events,
        event_ptr=torch.arange(batch_size + 1) * event_count,
        window_t0=torch.zeros(batch_size),
        window_t1=torch.full((batch_size,), 16000.0),
        sensor_hw=torch.tensor([[32, 32]]).repeat(batch_size, 1),
    )


def test_temporal_mask_removes_whole_bins_without_spatial_input():
    batch = make_batch(batch_size=1)
    masked = mask_temporal_bins(
        batch, time_bins=16, min_deleted_bins=2, max_deleted_bins=2,
        suffix_probability=1.0, middle_probability=0.0, generator=torch.Generator().manual_seed(9),
    )
    bins = (masked.events[:, 2] / 16000 * 16).long().clamp(0, 15)
    assert not masked.temporal_mask[0, bins].any()
    deleted_bins = (masked.deleted_events[:, 2] / 16000 * 16).long().clamp(0, 15)
    assert masked.temporal_mask[0, deleted_bins].all()
    assert len(masked.events) + len(masked.deleted_events) == len(batch.events)


def test_multiscale_deleted_event_targets_follow_neck_scale():
    events = torch.tensor([[30.0, 20.0, 1.0, 1.0]])
    pointer = torch.tensor([0, 1])
    weights, active = spatial_deletion_weights(
        events, pointer, events, pointer, [(20, 20)], spatial_scales=(2,)
    )
    assert active[0][0, 10, 15]
    assert weights[0][0, 10, 15] > 0
    target = deleted_occupancy_targets(
        events, pointer, torch.tensor([0.0]), torch.tensor([16.0]),
        time_bins=16, height=20, width=20, spatial_scale=2,
    )
    assert target[0, 1, 10, 15] == 1

def test_sinkhorn_assignments_are_normalized_and_balanced():
    generator = torch.Generator().manual_seed(0)
    assignments = distributed_sinkhorn(
        torch.randn(4, 16, 16, generator=generator), epsilon=0.05, iterations=50
    )
    assert torch.allclose(assignments.sum(-1), torch.ones_like(assignments[..., 0]), atol=1e-4)
    assert torch.allclose(
        assignments.mean((0, 1)), torch.full((16,), 1 / 16), atol=2e-3
    )


def test_teacher_student_distillation_backward_and_ema():
    torch.manual_seed(4)
    batch = make_batch()
    masked = mask_temporal_bins(
        batch, time_bins=16, min_deleted_bins=2, max_deleted_bins=2,
        suffix_probability=0.7, middle_probability=0.3, generator=torch.Generator().manual_seed(8),
    )
    model = EventTeacherStudentModel(
        embed_dim=32, num_heads=4, layers_per_stage=1, latent_tokens=8,
        dropout=0.0, prototypes=16,
    )
    criterion = DistillationCriterion(
        prototype_weight=0.1, context_weight=0.1,
        teacher_target_mode="sinkhorn", sinkhorn_iterations=5,
        projection_variance_weight=0.1, projection_covariance_weight=0.05,
        representation_variance_weight=0.1, prototype_repulsion_weight=5.0,
    )
    output = model(
        masked.events, masked.event_ptr, batch.events, batch.event_ptr,
        batch.window_t0, batch.window_t1, batch.sensor_hw,
        masked.temporal_mask, masked.mask_types,
    )
    loss, terms, weights, occupancy = criterion(output, batch, masked, model.teacher_center)
    assert torch.isfinite(loss)
    assert weights.shape == output["prediction"]["spatial"][0].shape[0:1] + output["prediction"]["spatial"][0].shape[-2:]
    assert occupancy.shape == output["prediction"]["occupancy"].shape
    loss.backward()
    assert model.student_encoder.backbone.embed.pol.weight.grad is not None
    assert all(parameter.grad is None for parameter in model.teacher_encoder.parameters())
    before = next(model.teacher_encoder.parameters()).detach().clone()
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad], lr=1e-3
    )
    optimizer.step()
    model.update_teacher(0.9)
    after = next(model.teacher_encoder.parameters()).detach()
    assert not torch.equal(before, after)
    model.update_teacher_center(output["teacher_logits"])
    assert torch.isfinite(model.teacher_center).all()
    assert terms["masked_bin_ratio"] > 0
    assert terms["projection_variance"] >= 0
    assert terms["projection_covariance"] >= 0
    assert terms["representation_variance"] >= 0
    assert terms["prototype_repulsion"] >= 0


def test_distillation_checkpoint_exports_reusable_encoder(tmp_path):
    model = EventTeacherStudentModel(
        embed_dim=32, num_heads=4, layers_per_stage=1, latent_tokens=8,
        dropout=0.0, prototypes=16,
    )
    checkpoint_path = tmp_path / "distill.ckpt"
    output_path = tmp_path / "descriptor.pt"
    torch.save({"student": model.student_state_dict()}, checkpoint_path)
    subprocess.run(
        [
            sys.executable, "export_descriptor.py", "--checkpoint", str(checkpoint_path),
            "--output", str(output_path),
        ],
        check=True,
    )
    descriptor = torch.load(output_path, weights_only=True)
    assert descriptor["format"] == "event_descriptor_v2"
    assert any(key.startswith("backbone.") for key in descriptor["state_dict"])
    assert any(key.startswith("neck.") for key in descriptor["state_dict"])
