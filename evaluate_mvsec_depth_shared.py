"""Fast exact re-evaluation when checkpoints share a frozen encoder and DPT."""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import torch
import torch.nn.functional as functional
from torch.utils.data import DataLoader
from tqdm import tqdm
from data import MVSECDepthDataset, mvsec_depth_collate
from evaluate_mvsec_depth import build_model, safe_load
from losses import depth_metric_sums, finalize_depth_metrics, merge_depth_metric_sums
from train_mvsec_depth import autocast


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoints = [safe_load(path) for path in args.checkpoints]
    reference = checkpoints[0]["model"]
    shared_prefixes = ("backbone.", "neck.", "dpt_head.")
    for index, checkpoint in enumerate(checkpoints[1:], 1):
        for name, value in reference.items():
            if name.startswith(shared_prefixes) and not torch.equal(value, checkpoint["model"][name]):
                raise RuntimeError(f"checkpoint {index} does not share frozen tensor {name}")
    model, configuration = build_model(checkpoints[0], device)
    adapters = []
    for checkpoint in checkpoints:
        adapter = copy.deepcopy(model.spatial_adapter)
        adapter.load_state_dict({
            name.removeprefix("spatial_adapter."): value
            for name, value in checkpoint["model"].items()
            if name.startswith("spatial_adapter.")
        }, strict=True)
        adapters.append(adapter.to(device).eval())
    depth, dataset_cfg, training = configuration["depth"], configuration["dataset"], configuration["training"]
    dataset = MVSECDepthDataset(
        dataset_cfg["root"], dataset_cfg["val_sequences"], event_window_ms=depth["event_window_ms"],
        min_events=depth["min_events"],
        frame_stride=dataset_cfg["val_frame_stride"], min_depth=depth["min_depth"], max_depth=depth["max_depth"],
        sensor_hw=dataset_cfg.get("sensor_hw", (260, 346)),
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size or int(training["batch_size"]), shuffle=False,
        num_workers=training["num_workers"] if args.num_workers is None else args.num_workers,
        pin_memory=device.type == "cuda", collate_fn=mvsec_depth_collate,
    )
    totals = [{} for _ in checkpoints]
    with torch.no_grad():
        for batch in tqdm(loader, desc="shared evaluation"):
            batch = batch.to(device)
            with autocast(device, training["precision"]):
                encoded = model.backbone(batch.events, batch.event_ptr, batch.window_t0, batch.window_t1, batch.sensor_hw)
                pyramid, _, _ = model.neck(encoded.event_features, batch.sensor_hw,
                                            encoded.visible_coords_pixel[:, :2], encoded.event_ptr)
                for total, adapter in zip(totals, adapters):
                    tokens, readout_tokens, spatial_shapes = adapter(
                        pyramid,
                        batch.sensor_hw,
                        model.patch_size,
                        latent_pyramid=encoded.latent_features,
                    )
                    prediction = model.dpt_head(
                        tokens,
                        spatial_shapes=spatial_shapes,
                        readout_tokens=readout_tokens,
                    )
                    prediction = functional.interpolate(
                        prediction, size=(int(batch.sensor_hw[:, 0].max()), int(batch.sensor_hw[:, 1].max())),
                        mode="bilinear", align_corners=False,
                    )
                    prediction = model.decode_metric_depth(prediction)
                    merge_depth_metric_sums(total, depth_metric_sums(
                        prediction, batch.depth, batch.valid, depth["min_depth"], depth["max_depth"]
                    ))
    results = {}
    for path, checkpoint, total in zip(args.checkpoints, checkpoints, totals):
        metrics = finalize_depth_metrics(total)
        results[path] = {"saved_validation": checkpoint.get("validation"), "global_validation": metrics}
        print(path, json.dumps(metrics, sort_keys=True))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
