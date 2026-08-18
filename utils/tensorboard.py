"""TensorBoard compatibility helper for minimal debug environments."""
from __future__ import annotations


class _NullSummaryWriter:
    def __init__(self, *args, **kwargs):
        self.log_dir = str(args[0]) if args else str(kwargs.get("log_dir", ""))

    def add_scalar(self, *args, **kwargs):
        return None

    def add_image(self, *args, **kwargs):
        return None

    def close(self):
        return None


def make_summary_writer(log_dir):
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ModuleNotFoundError:
        print("warning: tensorboard is not installed; scalar/image logging is disabled")
        return _NullSummaryWriter(log_dir)
    return SummaryWriter(log_dir)
