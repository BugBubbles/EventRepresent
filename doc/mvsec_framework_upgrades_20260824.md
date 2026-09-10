# MVSEC stateless full-event DGA depth upgrades (2026-08-24)

This document records the **current-only** implementation selected from the manually reviewed
`MVSEC_depth_framework_issue_tracker.xlsx`. Historical configurations, checkpoint migration,
legacy adapters, and legacy output branches have been removed rather than supported.

Hard constraints remain:

- one independent forward pass per depth timestamp; no recurrent state is used by MVSEC depth;
- the encoder consumes the continuous raw event stream directly;
- no voxel grid, temporal binning, or other spatiotemporal rasterization is introduced before DGA;
- MVSEC uses raw events with `depth_image_raw` / `depth_image_raw_ts` only;
- the existing `SpatialMapRMSNorm` is retained because it stabilizes feature-amplitude growth observed as pretraining progresses.

## E04 / E06 — raw geometry and preserve all events

`MVSECDepthDataset` exposes only the raw/raw data product. There is no geometry switch and no
`max_events` argument. Every event inside the configured time window is passed to the continuous
DGA encoder. This prevents downstream uniform thinning from corrupting the neighborhood-density
statistics used by DGA and the pyramid neck.

## D01 — learnable per-layer coordinate metric

Each DGA layer owns a learnable positive scale for `(x, y, t)`, initialized at `(1, 1, 1)` and
bounded by `sampling.metric_scale_min/max`. Relative coordinates are rescaled before neighborhood
scoring, so each layer can learn how strongly spatial and temporal displacement should contribute
without changing the full-event representation.

## D03 / D04 — real-neighbor relative event attention

Each deformable sampling point keeps all queried KD neighbors until learned aggregation. For every
real neighbor the layer encodes both:

- neighbor minus sampling point `(dx, dy, dt)`; and
- neighbor minus center event `(dx, dy, dt)`.

These six continuous relative coordinates contribute to neighbor-score and neighbor-value residuals.
The radial distance kernel remains a geometric prior, but it no longer performs the final fixed
neighbor average by itself.

## D05 / D06 — sampling capacity scales with the backbone

The current backbone configurations are:

| Backbone | d | l | sampling groups |
| --- | ---: | ---: | ---: |
| S | 4 | 4 | 1 |
| M | 8 | 12 | 2 |
| L | 8 | 16 | 4 |

Each sampling group owns a separate residual deformable offset, allowing different groups to learn
different local event geometries. There is no migration from the former `d=4,l=8` layout: SSL
checkpoints must be produced with the matching current backbone configuration and are loaded with
`strict=True`.

## N05 — backbone latents provide DPT readout tokens

P2/P4/P8/P16 event maps still provide the native spatial DPT tokens. The four within-window global
latent sets produced by the backbone are separately attention-pooled and projected to the DPT
feature width to form the four DPT readout tokens. These are current-window latents only; downstream
inference remains stateless.

## A03 — native KITTI DPT metric output

`EventDepthModel` has one output rule only:

```text
depth = min_depth + ReLU(raw_depth)
```

The previous Softplus branch has been removed. The DPT head itself also exposes only the native
P2/P4/P8/P16 event-pyramid interface. Official resize/reassembly parameters remain in its state dict
only because the published DINOv2 KITTI decoder checkpoint contains them; they are not used to
manufacture an equal-grid pyramid in the event path.

## O03 — reduce gradient-loss dominance

All active MVSEC configurations use:

```yaml
depth:
  gradient_weight: 0.1
```

The metric-depth regression term therefore remains dominant while an edge-aware auxiliary term is
retained.

## O05 — short controlled loss-space experiment

The network always emits metric depth using the native ReLU rule above. The short experiment changes
only the space in which the training error is computed:

- `linear`: metric depth;
- `log`: log metric depth;
- `inverse`: inverse metric depth.

Validation metrics are always computed in meters. This isolates target/loss parameterization from
architecture changes and from DPT output calibration.

Dry-run:

```bash
./scripts/run_mvsec_loss_space_ablation.sh --dry-run --gpus 0,1,2
```

Three-GPU short experiment:

```bash
./scripts/run_mvsec_loss_space_ablation.sh \
  --gpus 0,1,2 \
  --epochs 3 \
  --mvsec-root /path/to/MVSEC \
  --pretrained-checkpoint /path/to/current_architecture_tespec_m.ckpt \
  --dpt-checkpoint /path/to/dinov2_vitl14_kitti_dpt_head.pth \
  --overwrite
```

Real-data pipeline smoke:

```bash
./scripts/run_mvsec_loss_space_ablation.sh \
  --smoke --overwrite --gpus 0,1,2 \
  --mvsec-root /path/to/MVSEC \
  --pretrained-checkpoint /path/to/current_architecture_tespec_m.ckpt \
  --dpt-checkpoint /path/to/dinov2_vitl14_kitti_dpt_head.pth
```

## Validation requirement

CPU/reference validation:

```bash
python -m compileall -q .
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 EVENT_SSL_DISABLE_CUDA_EXT=1 PYTHONPATH=. pytest -q tests
```

The configured `l` values do not exceed the CUDA KD-query limit of 16. On a CUDA training host,
run the extension smoke before a long experiment:

```bash
PYTHONPATH=. python tests/test_cuda_ops.py
```
