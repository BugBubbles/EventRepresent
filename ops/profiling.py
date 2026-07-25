from contextlib import contextmanager, nullcontext
import time
import torch


class PerformanceProfile:
    def __init__(self, enabled=False):
        self.enabled = enabled
        self.milliseconds = {}

    @contextmanager
    def measure(self, name, device):
        if not self.enabled:
            yield
            return
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        yield
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        self.milliseconds[name] = (
            self.milliseconds.get(name, 0.0) + (time.perf_counter() - started) * 1000
        )

    def scope(self, name, device):
        return self.measure(name, device) if self.enabled else nullcontext()
