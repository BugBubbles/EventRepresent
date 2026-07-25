from dataclasses import dataclass
from typing import List
import torch


@dataclass
class PackedBatch:
    events: torch.Tensor  # [N,4] x,y,t,p; complete events
    event_ptr: torch.Tensor  # [B+1]
    window_t0: torch.Tensor
    window_t1: torch.Tensor
    sensor_hw: torch.Tensor

    def to(self, device, non_blocking=True):
        return PackedBatch(
            *[
                getattr(self, field_name).to(device, non_blocking=non_blocking)
                for field_name in self.__dataclass_fields__
            ]
        )


def packed_collate(samples: List[dict]) -> PackedBatch:
    sample_events = [sample["events"] for sample in samples]
    event_counts = torch.tensor(
        [events.shape[0] for events in sample_events], dtype=torch.long
    )
    return PackedBatch(
        torch.cat(sample_events, 0),
        torch.cat([torch.zeros(1, dtype=torch.long), event_counts.cumsum(0)]),
        torch.tensor([sample["t0"] for sample in samples], dtype=torch.float32),
        torch.tensor([sample["t1"] for sample in samples], dtype=torch.float32),
        torch.tensor([sample["hw"] for sample in samples], dtype=torch.long),
    )
