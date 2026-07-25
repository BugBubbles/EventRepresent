import torch

from losses import SelfSupervisedCriterion, build_future_voxel_targets
from models import EventSSLModel
from models.deformable_graph_attention import DGA
from strategies import build_dynamic_image_targets, dynamic_image_to_display


def test_future_target_polarity_order_is_positive_then_negative():
    events = torch.tensor(
        [[1.0, 1.0, 0.5, 1.0], [1.0, 1.0, 0.6, -1.0], [1.0, 1.0, 0.7, 1.0]]
    )
    target = build_future_voxel_targets(
        events,
        torch.tensor([0, 3]),
        torch.tensor([0.0]),
        torch.tensor([1.0]),
        torch.tensor([[16, 16]]),
        voxel_size=16,
        time_bins=1,
    )[0]
    assert target["counts"].tolist() == [[2.0, 1.0]]


def test_future_density_is_trilinear_and_mass_preserving():
    events = torch.tensor(
        [
            [3.0, 5.0, 0.5, -1.0],
            [12.0, 7.0, 1.5, 1.0],
            [25.0, 21.0, 3.2, 1.0],
        ]
    )
    target = build_future_voxel_targets(
        events,
        torch.tensor([0, len(events)]),
        torch.tensor([0.0]),
        torch.tensor([4.0]),
        torch.tensor([[32, 32]]),
        voxel_size=16,
        time_bins=4,
    )[0]
    assert not torch.equal(target["density"], target["counts"])
    assert torch.allclose(
        target["density"].sum(0), target["counts"].sum(0), atol=1e-6
    )


def test_loss_uses_both_polarity_centroids_and_nonempty_nb_only():
    counts = torch.zeros(3, 2)
    counts[0, 0] = 2
    counts[1, 1] = 3
    centroids = torch.zeros(3, 2, 3)
    centroids[0, 0] = torch.tensor([0.2, -0.1, 0.3])
    centroids[1, 1] = torch.tensor([-0.3, 0.25, -0.2])
    target = {
        "counts": counts,
        "density": counts.clone(),
        "centroids": centroids,
        "valid_centroids": counts > 0,
    }
    prediction = torch.zeros(1, 3, 14, requires_grad=True)
    criterion = SelfSupervisedCriterion()
    loss, terms = criterion(prediction, [target])
    loss.backward()
    assert prediction.grad[0, :, 8:11].abs().sum() > 0
    assert prediction.grad[0, :, 11:14].abs().sum() > 0

    changed_empty = prediction.detach().clone()
    empty = counts == 0
    for channel in (2, 3, 4, 5):
        polarity = channel % 2
        changed_empty[0, empty[:, polarity], channel] = 20
    _, changed_terms = criterion(changed_empty, [target])
    assert torch.allclose(terms["time_nb"], changed_terms["time_nb"])


def test_dynamic_image_matches_tespec_long_accumulated_update():
    events = torch.tensor(
        [
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.2, 1.0],
            [0.0, 0.0, 0.4, -1.0],
            [1.0, 0.0, 1.0, -1.0],
        ]
    )
    image = build_dynamic_image_targets(
        events,
        torch.tensor([0, 4]),
        torch.tensor([[1, 2]]),
        time_step=1.0,
        timestamp_scale=1.0,
        cutoff_frequency=2.0,
        events_per_frame=4.0,
        max_abs_value=10.0,
    )
    beta = torch.exp(torch.tensor(-0.5))
    assert torch.allclose(image, torch.tensor([[beta, -1.0]]).view(1, 1, 2))


def test_dynamic_image_uses_signed_count_and_tespec_clipping():
    cancelling = torch.tensor(
        [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, -1.0]]
    )
    cancelled = build_dynamic_image_targets(
        cancelling,
        torch.tensor([0, 2]),
        torch.tensor([[1, 1]]),
        time_step=1.0,
        timestamp_scale=1.0,
    )
    assert cancelled.item() == 0.0

    positive = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(20, 1)
    clipped = build_dynamic_image_targets(
        positive,
        torch.tensor([0, 20]),
        torch.tensor([[1, 1]]),
        time_step=1.0,
        timestamp_scale=1.0,
        max_abs_value=3.0,
    )
    assert clipped.item() == 3.0


def test_dynamic_image_display_is_visualization_only():
    image = torch.tensor([[[-10.0, 0.0, 10.0]]])
    displayed = dynamic_image_to_display(image, 0.0, 1.0)
    assert torch.allclose(displayed, torch.tensor([[[0.0, 0.5, 1.0]]]), atol=1e-6)


def test_loss_weights_and_bfloat16_backward_are_consistent():
    counts = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    target = {
        "counts": counts,
        "density": counts.clone(),
        "centroids": torch.zeros(2, 2, 3),
        "valid_centroids": counts > 0,
    }
    prediction = torch.zeros(1, 2, 14, dtype=torch.bfloat16, requires_grad=True)
    criterion = SelfSupervisedCriterion()
    total, terms = criterion(prediction, [target])
    expected = (
        terms["time_occ"]
        + terms["time_nb"]
        + 0.25 * terms["time_density"]
        + 2.0 * terms["time_centroid"]
    )
    assert total.dtype == torch.float32
    assert torch.allclose(total, expected.float())
    total.backward()
    assert prediction.grad is not None
    assert torch.isfinite(prediction.grad.float()).all()


def test_dynamic_image_rejects_unsorted_events():
    events = torch.tensor(
        [[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0]]
    )
    try:
        build_dynamic_image_targets(
            events,
            torch.tensor([0, 2]),
            torch.tensor([[1, 1]]),
            timestamp_scale=1.0,
        )
    except ValueError as error:
        assert "sorted" in str(error)
    else:
        raise AssertionError("unsorted DynamicImage events were accepted")


def test_reduced_kernel_is_centered_and_repulsion_ignores_diagonal():
    attention = DGA(
        32, 4, d=4, l=1, base=0.02, delta=0.03, support=0.06, sigma=0.045
    )
    assert torch.allclose(attention.base.mean(0), torch.zeros(3))
    assert attention._repulse(attention.base[None]).item() == 0
    expected_minimum = attention.base.abs().max() * 0.5
    expected_collapsed = expected_minimum.square()
    collapsed = torch.zeros_like(attention.base)[None]
    assert torch.allclose(attention._repulse(collapsed), expected_collapsed)


def test_ssl_grid_shape_follows_configuration():
    event_count = 64
    events = torch.cat(
        (
            torch.rand(event_count, 2) * 31,
            torch.linspace(0, 10, event_count)[:, None],
            torch.where(torch.rand(event_count, 1) > 0.5, 1.0, -1.0),
        ),
        1,
    )
    model = EventSSLModel(
        embed_dim=32,
        num_heads=4,
        layers_per_stage=1,
        latent_tokens=8,
        voxel_size=8,
        future_bins=4,
        patch_size=8,
        spatial_decoder_layers=1,
        spatial_sampling_points=4,
    )
    output = model(
        events,
        torch.tensor([0, event_count]),
        torch.tensor([0.0]),
        torch.tensor([10.0]),
        torch.tensor([[32, 32]]),
        run_neck=False,
    )
    assert output["voxel_predictions"].shape == (1, 4 * 4 * 4, 14)
