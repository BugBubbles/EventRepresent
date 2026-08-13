import torch
from losses import SelfSupervisedCriterion, build_future_voxel_targets
from models import EventSSLModel
from strategies import build_dynamic_image_sequence_targets, random_patch_mask


def test_self_supervised_loss_backward():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(2)
    total_events = 512
    full_events = torch.cat(
        (
            torch.rand(total_events, 2, device=device)
            * torch.tensor([63, 63], device=device),
            torch.linspace(0, 100, total_events, device=device)[:, None],
            torch.where(torch.rand(total_events, 1, device=device) > 0.5, 1.0, -1.0),
        ),
        1,
    )
    visible_count = 410
    visible_events = full_events[:visible_count]
    visible_ptr = torch.tensor([0, visible_count], device=device)
    future_events = full_events[visible_count:]
    future_ptr = torch.tensor([0, total_events - visible_count], device=device)
    start_time = torch.tensor([0.0], device=device)
    end_time = torch.tensor([100.0], device=device)
    sensor_shapes = torch.tensor([[64, 64]], device=device)
    model = EventSSLModel(
        embed_dim=32,
        num_heads=4,
        layers_per_stage=1,
        latent_tokens=8,
    ).to(device)
    criterion = SelfSupervisedCriterion()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    output = model(
        visible_events,
        visible_ptr,
        start_time,
        end_time,
        sensor_shapes,
        run_neck=True,
        patch_mask=random_patch_mask(1, 64, 64, 16, 0.5, device),
    )
    targets = build_future_voxel_targets(
        future_events,
        future_ptr,
        torch.tensor([full_events[visible_count - 1, 2]], device=device),
        end_time,
        sensor_shapes,
    )
    dynamic_image = build_dynamic_image_sequence_targets(
        visible_events,
        visible_ptr,
        sensor_shapes,
        start_time,
        torch.tensor([visible_events[-1, 2]], device=device),
        frames=10,
        timestamp_scale=1.0,
    )
    loss, terms = criterion(
        output["voxel_predictions"],
        targets,
        output["image_predictions"],
        dynamic_image,
        output["image_mask"],
        patch_size=16,
        spatial_level_settings=[
            {"weight": 1.0, "pixel_weight": 1.0, "gradient_weight": 0.75, "focal_weight": 1.0},
            {"weight": 0.75, "pixel_weight": 1.0, "gradient_weight": 0.5, "focal_weight": 1.0},
            {"weight": 0.5, "pixel_weight": 1.0, "gradient_weight": 0.25, "focal_weight": 1.0},
            {"weight": 0.25, "pixel_weight": 1.0, "gradient_weight": 0.0, "focal_weight": 1.0},
        ],
    )
    optimizer.zero_grad()
    loss.backward()
    missing_gradients = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and parameter.grad is None
    ]
    assert not missing_gradients
    assert model.backbone.pool_proj.weight.grad.abs().sum() > 0
    optimizer.step()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(value) for value in terms.values())
    assert torch.allclose(
        terms["spatial_to_time_ratio_actual"], torch.ones_like(loss), atol=1e-4
    )
