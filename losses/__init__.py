from .self_supervised import SelfSupervisedCriterion, build_future_voxel_targets
from .depth import (
    depth_metric_sums,
    depth_metrics,
    finalize_depth_metrics,
    merge_depth_metric_sums,
    multiscale_depth_loss,
)

from .distillation import DistillationCriterion
__all__ = [
    "SelfSupervisedCriterion", "build_future_voxel_targets",
    "DistillationCriterion", "multiscale_depth_loss", "depth_metrics",
    "depth_metric_sums", "merge_depth_metric_sums", "finalize_depth_metrics",
]
