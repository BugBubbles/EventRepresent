import torch
from losses import (
    SelfSupervisedCriterion,
    build_future_voxel_targets,
    build_pseudo_gray_targets,
)
from models import EventSSLModel


def test_self_supervised_loss_backward():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(2)
    total_events = 512
    full_events = torch.cat(
        (
            torch.rand(total_events, 2, device=device)
            * torch.tensor([303, 239], device=device),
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
    sensor_shapes = torch.tensor([[240, 304]], device=device)
    model = EventSSLModel().to(device)
    criterion = SelfSupervisedCriterion()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    output = model(
        visible_events, visible_ptr, start_time, end_time, sensor_shapes, run_neck=True
    )
    targets = build_future_voxel_targets(
        future_events,
        future_ptr,
        torch.tensor([full_events[visible_count - 1, 2]], device=device),
        end_time,
        sensor_shapes,
    )
    pseudo_gray = build_pseudo_gray_targets(
        full_events, torch.tensor([0, total_events], device=device), sensor_shapes
    )
    loss, terms = criterion(
        output["voxel_predictions"], targets, output["pseudo_gray"], pseudo_gray
    )
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(value) for value in terms.values())
