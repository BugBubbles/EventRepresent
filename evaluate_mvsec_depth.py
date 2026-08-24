"""Evaluate MVSEC depth checkpoints with exact dataset-level metrics."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from data import MVSECDepthDataset, mvsec_depth_collate
from losses import depth_metric_sums, finalize_depth_metrics, merge_depth_metric_sums
from models import EventDepthModel, build_backbone
from models.event_depth import LegacyDPTSpatialAdapter
from train_mvsec_depth import autocast, read_yaml


def safe_load(path):
    safe = [np.core.multiarray.scalar, np.core.multiarray._reconstruct, np.ndarray, np.dtype]
    if hasattr(np, "dtypes"):
        safe.extend(getattr(np.dtypes, name) for name in dir(np.dtypes) if name.endswith("DType"))
    with torch.serialization.safe_globals(safe):
        return torch.load(path, map_location="cpu", weights_only=True)


def build_model(checkpoint, device):
    configuration = checkpoint["configuration"]
    depth = configuration["depth"]
    # The depth checkpoint already contains the complete model state.  Build the
    # architecture from a deterministic random initialization and then strict-load
    # the saved state so evaluation does not depend on the original SSL checkpoint
    # still being present on disk.
    backbone, neck = build_backbone(
        read_yaml(configuration["backbone_config"]),
        None,
        depth["frozen_backbone"],
        pretrained_components=(),
        initialization_seed=depth.get("encoder_initialization_seed"),
    )
    model = EventDepthModel(
        backbone, neck, patch_size=depth.get("patch_size", 16),
        freeze_dpt=depth.get("freeze_dpt", False), dpt_trainable_tail=depth.get("dpt_trainable_tail", 0),
        dpt_variant=depth.get("dpt_variant", "vitl14"),
        adapter_hidden_channels=depth.get("adapter_hidden_channels", 256),
        adapter_readout_bottleneck_channels=depth.get(
            "adapter_readout_bottleneck_channels", 128
        ),
        adapter_initialization_seed=depth.get("adapter_initialization_seed"),
        dpt_initialization_seed=depth.get("dpt_initialization_seed"),
        min_depth=depth["min_depth"], max_depth=depth["max_depth"],
    )
    state = checkpoint["model"]
    legacy_readout = any(
        name.startswith("spatial_adapter.readout.") for name in state
    )
    shared_readout = any(
        name.startswith("spatial_adapter.readout_bottleneck.") for name in state
    )
    if legacy_readout and shared_readout:
        raise RuntimeError(
            "checkpoint contains both legacy and shared-bottleneck adapter readout keys"
        )
    if legacy_readout:
        model.spatial_adapter = LegacyDPTSpatialAdapter(
            in_channels=backbone.dim,
            out_channels=model.dpt_feature_dim,
            hidden_channels=depth.get("adapter_hidden_channels", 256),
        )
        print(
            "WARNING: loading legacy MVSEC adapter checkpoint with four independent "
            f"{model.dpt_feature_dim}->{model.dpt_feature_dim} readout projections; "
            "new training uses the shared bottleneck."
        )
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), configuration


def evaluate(model, loader, device, configuration):
    totals = {}
    depth = configuration["depth"]
    with torch.no_grad():
        for batch in tqdm(loader, desc="evaluate", leave=False):
            batch = batch.to(device)
            with autocast(device, configuration["training"]["precision"]):
                prediction = model(batch.events, batch.event_ptr, batch.window_t0, batch.window_t1, batch.sensor_hw)
            merge_depth_metric_sums(totals, depth_metric_sums(
                prediction, batch.depth, batch.valid, depth["min_depth"], depth["max_depth"]
            ))
    return finalize_depth_metrics(totals)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {}
    for path_string in args.checkpoints:
        path = Path(path_string)
        checkpoint = safe_load(path)
        model, configuration = build_model(checkpoint, device)
        depth, dataset_cfg, training = configuration["depth"], configuration["dataset"], configuration["training"]
        dataset = MVSECDepthDataset(
            dataset_cfg["root"], dataset_cfg["val_sequences"], event_window_ms=depth["event_window_ms"],
            max_events=depth["max_events"], min_events=depth["min_events"],
            frame_stride=dataset_cfg["val_frame_stride"], min_depth=depth["min_depth"], max_depth=depth["max_depth"],
            sensor_hw=dataset_cfg.get("sensor_hw", (260, 346)),
        )
        loader = DataLoader(
            dataset, batch_size=args.batch_size or int(training["batch_size"]), shuffle=False,
            num_workers=training["num_workers"] if args.num_workers is None else args.num_workers,
            pin_memory=device.type == "cuda", collate_fn=mvsec_depth_collate,
        )
        metrics = evaluate(model, loader, device, configuration)
        results[str(path)] = {"saved_validation": checkpoint.get("validation"), "global_validation": metrics}
        print(path, json.dumps(metrics, sort_keys=True))
        del model
        if device.type == "cuda": torch.cuda.empty_cache()
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
