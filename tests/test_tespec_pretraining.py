import torch

from losses import TESPECMAELoss
from models import EventSSLModel
from strategies import update_dynamic_image_state


def make_events(count=48, duration=50_000.0):
    index = torch.arange(count)
    return torch.stack(
        (
            index.remainder(16).float(),
            (index // 2).remainder(12).float(),
            torch.linspace(0.0, duration - 1.0, count),
            torch.where(index.remainder(2) == 0, 1.0, -1.0),
        ),
        1,
    )


def test_dynamic_image_uses_total_bin_event_count_for_decay():
    # Opposite polarities cancel in E(x,y), but n=2 must still decay history.
    events = torch.tensor([[1.0, 1.0, 100.0, 1.0], [1.0, 1.0, 200.0, -1.0]])
    state = torch.ones(1, 4, 4)
    updated, target = update_dynamic_image_state(
        events,
        torch.tensor([0, 2]),
        torch.tensor([[4, 4]]),
        state,
        stage_duration_us=50_000.0,
        bin_size_ms=5.0,
        cutoff_frequency=5.0,
        normalization_factor=5000.0,
    )
    assert updated[0, 1, 1] < 1.0
    assert torch.equal(updated, target)


def test_mae_ignores_unmasked_patches():
    criterion = TESPECMAELoss(patch_size=4)
    target = torch.arange(64, dtype=torch.float32).reshape(1, 8, 8)
    mask = torch.tensor([[[True, False], [False, False]]])
    first = torch.zeros(1, 1, 8, 8)
    second = first.clone()
    second[..., 4:, 4:] = 1000.0
    loss_a, _ = criterion(first, target, mask)
    loss_b, _ = criterion(second, target, mask)
    assert torch.allclose(loss_a, loss_b)


def test_recurrent_latent_state_changes_next_stage_without_future_leakage():
    torch.manual_seed(3)
    model = EventSSLModel(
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
    ).eval()
    ptr = torch.tensor([0, 48])
    t0 = torch.tensor([0.0])
    t1 = torch.tensor([50_000.0])
    hw = torch.tensor([[24, 32]])
    mask = torch.zeros(1, 1, 1, dtype=torch.bool)
    stage1 = make_events()
    stage2 = make_events().clone()
    stage2[:, 0] = (stage2[:, 0] + 3).remainder(16)
    with torch.no_grad():
        first = model(stage1, ptr, t0, t1, hw, patch_mask=mask)
        carried = model(
            stage2, ptr, t0, t1, hw, patch_mask=mask,
            recurrent_state=first["recurrent_state"],
        )
        reset = model(stage2, ptr, t0, t1, hw, patch_mask=mask)
    assert first["recurrent_state"].shape == (1, 8, 32)
    assert not torch.allclose(carried["image_prediction"], reset["image_prediction"])


def test_carried_recurrent_stage_keeps_learned_initializer_in_autograd_graph():
    """Regression for DDP reducer failures on stage > 0.

    The learned latent initializer is numerically inactive when a recurrent state is
    carried, but DDP still requires it to participate in every stage graph when
    ``find_unused_parameters=False``. Its carried-stage gradient should therefore be
    present and exactly zero rather than ``None``.
    """
    torch.manual_seed(7)
    model = EventSSLModel(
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
    ptr = torch.tensor([0, 48])
    t0 = torch.tensor([0.0])
    t1 = torch.tensor([50_000.0])
    hw = torch.tensor([[24, 32]])
    mask = torch.zeros(1, 1, 1, dtype=torch.bool)
    stage = make_events()

    with torch.no_grad():
        initial = model(stage, ptr, t0, t1, hw, patch_mask=mask)
    carried_state = initial["recurrent_state"].detach()

    model.zero_grad(set_to_none=True)
    output = model(
        stage,
        ptr,
        t0,
        t1,
        hw,
        patch_mask=mask,
        recurrent_state=carried_state,
    )
    output["recurrent_state"].sum().backward()
    gradient = model.backbone.latents.grad
    assert gradient is not None
    assert torch.count_nonzero(gradient) == 0


def test_obsolete_distillation_temporal_pooling_is_removed_from_backbone():
    model = EventSSLModel(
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
    parameter_names = dict(model.named_parameters())
    assert "backbone.pool_proj.weight" not in parameter_names
    assert "backbone.pool_proj.bias" not in parameter_names
