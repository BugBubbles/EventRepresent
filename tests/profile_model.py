"""Small GPU profile; run PYTHONPATH=. python tests/profile_model.py."""

import torch
from models import EventSSLModel
from strategies import random_patch_mask

device = torch.device("cuda")
torch.manual_seed(0)
event_count = 1024
events = torch.cat(
    (
        torch.rand(event_count, 2, device=device)
        * torch.tensor([303, 239], device=device),
        torch.linspace(0, 100, event_count, device=device)[:, None],
        torch.where(torch.rand(event_count, 1, device=device) > 0.5, 1.0, -1.0),
    ),
    1,
)
model = EventSSLModel().to(device).eval()
with torch.no_grad():
    result = model(
        events,
        torch.tensor([0, event_count], device=device),
        torch.tensor([0.0], device=device),
        torch.tensor([100.0], device=device),
        torch.tensor([[240, 304]], device=device),
        profile=True,
        patch_mask=random_patch_mask(1, 240, 304, 16, 0.5, device),
    )
for name, milliseconds in sorted(
    result["performance_ms"].items(), key=lambda item: item[1], reverse=True
):
    print(f"{name}: {milliseconds:.2f} ms")
