import math
import torch
from losses import depth_metric_sums, finalize_depth_metrics, merge_depth_metric_sums


def test_dataset_metrics_are_partition_invariant():
    prediction = torch.tensor([[[[1.0, 4.0, 8.0, 2.0]]]])
    target = torch.tensor([[[[2.0, 2.0, 4.0, 1.0]]]])
    valid = torch.ones_like(prediction, dtype=torch.bool)
    direct = finalize_depth_metrics({k: float(v) for k, v in depth_metric_sums(prediction, target, valid).items()})
    accumulated = {}
    for start, end in ((0, 1), (1, 4)):
        merge_depth_metric_sums(accumulated, depth_metric_sums(
            prediction[..., start:end], target[..., start:end], valid[..., start:end]
        ))
    merged = finalize_depth_metrics(accumulated)
    for name in direct:
        assert math.isclose(direct[name], merged[name], rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(merged["rmse"], math.sqrt(22.0 / 4.0), rel_tol=1e-12)


def test_global_rmse_is_not_mean_of_batch_rmse():
    total = {}
    for pred, truth in ((torch.tensor([1.0]), torch.tensor([0.1])),
                        (torch.tensor([1.0, 1.0, 1.0]), torch.tensor([1.0, 1.0, 1.0]))):
        shape = (1, 1, 1, pred.numel())
        merge_depth_metric_sums(total, depth_metric_sums(
            pred.reshape(shape), truth.reshape(shape), torch.ones(shape, dtype=torch.bool)
        ))
    assert math.isclose(finalize_depth_metrics(total)["rmse"], math.sqrt(0.9**2 / 4.0), rel_tol=1e-7)
