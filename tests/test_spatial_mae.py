import torch

from models.pyramid_neck import SpatialPyramidNeck
from strategies import (
    mae_visualization,
    normalized_image_patches,
    random_patch_mask,
    standardized_image_to_display,
)


def test_random_mask_has_exact_ratio_and_visible_patches():
    mask = random_patch_mask(3, 32, 32, 8, 0.5, torch.device("cpu"))
    assert mask.shape == (3, 4, 4)
    assert torch.equal(mask.flatten(1).sum(1), torch.tensor([8, 8, 8]))
    assert (~mask).any()


def test_seeded_validation_mask_is_reproducible():
    first = random_patch_mask(
        2, 32, 32, 8, 0.5, torch.device("cpu"),
        generator=torch.Generator().manual_seed(7),
    )
    second = random_patch_mask(
        2, 32, 32, 8, 0.5, torch.device("cpu"),
        generator=torch.Generator().manual_seed(7),
    )
    assert torch.equal(first, second)


def test_patch_targets_are_independently_normalized_and_visualizable():
    image = torch.arange(32 * 32, dtype=torch.float32).view(1, 32, 32)
    patches, _ = normalized_image_patches(image, 8)
    assert torch.allclose(patches.mean(-1), torch.zeros(1, 16), atol=1e-5)
    assert torch.allclose(
        patches.var(-1, unbiased=False), torch.ones(1, 16), atol=1e-4
    )
    mask = torch.zeros(1, 16, dtype=torch.bool)
    mask[:, ::2] = True
    prediction = patches[mask].view(1, 8, 64)
    reconstruction, target = mae_visualization(prediction, image, mask, 8)
    assert torch.allclose(reconstruction, target)



def test_bfloat16_prediction_can_be_visualized_with_float32_target():
    image = torch.arange(32 * 32, dtype=torch.float32).view(1, 32, 32)
    patches, _ = normalized_image_patches(image, 8)
    mask = torch.zeros(1, 16, dtype=torch.bool)
    mask[:, ::2] = True
    prediction = patches[mask].view(1, 8, 64).to(torch.bfloat16)
    reconstruction, target = mae_visualization(prediction, image, mask, 8)
    assert reconstruction.dtype == torch.float32
    assert torch.allclose(reconstruction, target, atol=1e-2)


def test_standardized_tensorboard_mapping_uses_full_display_range():
    image = torch.tensor([-4.0, -3.0, 0.0, 3.0, 4.0])
    displayed = standardized_image_to_display(image)
    assert torch.equal(displayed[[0, 1]], torch.zeros(2))
    assert displayed[2] == 0.5
    assert torch.equal(displayed[[3, 4]], torch.ones(2))


def test_random_mask_rejects_single_patch_images():
    try:
        random_patch_mask(1, 8, 8, 8, 0.5, torch.device("cpu"))
    except ValueError as error:
        assert "at least two" in str(error)
    else:
        raise AssertionError("single-patch MAE mask should be rejected")


def test_spatial_pyramid_current_forward_interface():
    torch.manual_seed(3)
    dim = 32
    event_count = 8
    coords = torch.tensor(
        [[4.0 + index * 0.1, 4.0, float(index)] for index in range(event_count)]
    )
    features = [torch.randn(event_count, dim) for _ in range(4)]
    neck = SpatialPyramidNeck(dim=dim).eval()
    sensor_hw = torch.tensor([[32, 32]])
    with torch.no_grad():
        pyramid, density, masks = neck(
            features, sensor_hw, coords[:, :2], torch.tensor([0, event_count])
        )
    assert len(pyramid) == len(density) == len(masks) == 4
    assert all(value.shape[0] == 1 and value.shape[1] == dim for value in pyramid)
    assert all(value.shape[0] == 1 for value in masks)

