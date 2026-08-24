# MVSEC depth with DINOv2 ViT-S/14 KITTI DPT

The downstream depth stack now supports both the historical ViT-L/14 KITTI DPT
head and the smaller ViT-S/14 KITTI DPT head. Existing configs remain ViT-L/14
unless `depth.dpt_variant: vits14` is explicitly selected.

## ViT-S configuration

Expected checkpoint path:

```text
pretrained/dinov2_vits14_kitti_dpt_head.pth
```

ViT-S uses a 384-wide DINO interface and reassembly channels
`48/96/192/384`. The native P2/P4/P8/P16 spatial geometry is unchanged; the M
adapter changes from `96 -> 192 -> 1024` to `96 -> 192 -> 384`.

Ready-to-run config:

```bash
python train_mvsec_depth.py --config configs/mvsec_depth_m_vits14.yaml
```

Equivalent CLI override:

```bash
python train_mvsec_depth.py \
  --config configs/mvsec_depth_m.yaml \
  --dpt-variant vits14 \
  --dpt-pretrained pretrained/dinov2_vits14_kitti_dpt_head.pth
```

The loader validates feature width and all four reassembly widths before strict
loading. ViT-S and ViT-L checkpoints therefore cannot be silently crossed.

Expected DPT decoder parameter counts:

- ViT-L/14: `34,190,017`
- ViT-S/14: `13,961,377`

For M with `adapter_hidden_channels=192` and readout bottleneck 128, the ViT-S
adapter has `470,528` parameters.

## Smoke tests

Fast S-backbone smoke:

```bash
EVENT_SSL_DISABLE_CUDA_EXT=1 PYTHONPATH=. \
python scripts/smoke_vits14_dpt.py
```

M-backbone smoke matching the Experiment-3 interface:

```bash
EVENT_SSL_DISABLE_CUDA_EXT=1 PYTHONPATH=. \
python scripts/smoke_vits14_dpt.py \
  --backbone-config configs/backbone_m.yaml \
  --adapter-hidden-channels 192
```

Controlled aggressive-LR pair:

```text
configs/ablation/experiment3/mvsec_exp3_vits14_10k.yaml
configs/ablation/experiment3/mvsec_exp3_vits14_random.yaml
```

## Experiment-3 multi-GPU one-command runner

Use the shell wrapper to run the controlled ViT-S/14 pair concurrently:

```bash
./scripts/run_mvsec_experiment3_vits14.sh --overwrite --gpus 0,1
```

GPU mapping for the default pair is:

```text
GPU 0 -> vits14_aggressive / pretrained_10k
GPU 1 -> vits14_aggressive / random
```

The runner follows the Experiment-2 conventions: it writes generated effective
configs under the report directory, isolates every child with one
`CUDA_VISIBLE_DEVICES` entry, terminates sibling jobs if any child fails, checks
the TESPEC global step and strict-loads the ViT-S DPT checkpoint before launch,
then validates every produced `best.ckpt` before full-validation evaluation.

For a pipeline smoke on the real MVSEC data:

```bash
./scripts/run_mvsec_experiment3_vits14.sh \
  --smoke --overwrite --gpus 0,1
```

For command/config/GPU validation without opening MVSEC:

```bash
./scripts/run_mvsec_experiment3_vits14.sh --dry-run --gpus 0,1
```

Multiple independent A/B pairs can be launched in the same command. Each seed
uses two GPUs and receives unique run names:

```bash
./scripts/run_mvsec_experiment3_vits14.sh \
  --seeds 3407,3417 --overwrite --gpus 0,1,2,3
```

This maps `seed3407` pretrained/random to GPUs 0/1 and `seed3417`
pretrained/random to GPUs 2/3. This is useful for adding replication without
changing the checked-in default Experiment-3 pair.
