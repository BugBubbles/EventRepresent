import torch

from data.mvsec_depth import mvsec_depth_collate


def test_mvsec_collate_uses_sample_window_instead_of_20ms_constant():
    sample = {
        "events": torch.tensor([[1.0, 2.0, 49_999.0, 1.0]]),
        "t0": 0.0,
        "t1": 50_000.0,
        "hw": (260, 346),
        "depth": torch.ones(1, 2, 2),
        "image": torch.zeros(1, 2, 2),
        "valid": torch.ones(1, 2, 2, dtype=torch.bool),
    }
    batch = mvsec_depth_collate([sample])
    assert batch.window_t1.item() == 50_000.0
    assert tuple(batch.sensor_hw[0].tolist()) == (260, 346)
