# MVSEC Experiment 2: Discriminative Learning Rates

This experiment compares the TESPEC-10k initialized M encoder against the same
architecture with random encoder initialization while fine-tuning with
module-specific learning rates.

## Profiles

The base LR is `1e-4`; `min_lr=1e-6`. Multipliers are applied to the base LR.
The cosine schedule preserves the multiplier ratios throughout training.

| profile | backbone | neck | adapter | DPT |
|---|---:|---:|---:|---:|
| conservative | 0.10x | 0.25x | 1.00x | 0.25x |
| aggressive | 0.50x | 0.75x | 1.00x | 1.00x |

Within each profile, the pretrained/random pair is identical except for
`pretrained_backbone`, `depth.pretrained_components`, run name, and comparison
variant. Both branches use the current shared `1024 -> 128 -> 1024` adapter
readout bottleneck.

## Four-GPU runner

Run a safe smoke first:

```bash
python scripts/run_mvsec_experiment2_discriminative_lr.py \
  --smoke --overwrite --gpus 2,3,4,5 \
  --mvsec-root /path/to/MVSEC \
  --pretrained-checkpoint /path/to/tespec_m_10k_best.ckpt \
  --dpt-checkpoint /path/to/dinov2_vitl14_kitti_dpt_head.pth
```

`--smoke` appends `_smoke` to run names so it cannot overwrite the full-run
checkpoints by accident.

After smoke succeeds, run the full experiment:

```bash
python scripts/run_mvsec_experiment2_discriminative_lr.py \
  --overwrite --gpus 2,3,4,5 \
  --mvsec-root /path/to/MVSEC \
  --pretrained-checkpoint /path/to/tespec_m_10k_best.ckpt \
  --dpt-checkpoint /path/to/dinov2_vitl14_kitti_dpt_head.pth
```

The shell wrapper is equivalent:

```bash
./scripts/run_mvsec_experiment2_discriminative_lr.sh --overwrite --gpus 2,3,4,5 [...]
```

## Stale-checkpoint protection

Before evaluation, every `best.ckpt` is inspected. New Experiment-2 runs must
contain `spatial_adapter.readout_bottleneck.*`. Historical checkpoints with
`spatial_adapter.readout.{0..3}.*` are rejected before evaluation, with an
instruction to retrain using `--overwrite`.

The standalone `evaluate_mvsec_depth.py` remains backward compatible and can
strict-load historical checkpoints with `LegacyDPTSpatialAdapter`. This is for
historical evaluation only; it must not be used to mix old adapters into a new
Experiment-2 comparison.
