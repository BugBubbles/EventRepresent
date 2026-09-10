# MVSEC depth with DINOv2 ViT-S/14 KITTI DPT

The current event-depth stack supports ViT-L/14 and ViT-S/14 KITTI DPT decoder checkpoints through
the same native P2/P4/P8/P16 event-pyramid interface. There are no historical Experiment-3 configs
or legacy runners.

## Current ViT-S configuration

Use:

```text
configs/mvsec_depth_m_vits14.yaml
```

Expected official decoder checkpoint:

```text
pretrained/dinov2_vits14_kitti_dpt_head.pth
```

Run:

```bash
python train_mvsec_depth.py --config configs/mvsec_depth_m_vits14.yaml
```

Or override the M ViT-L configuration explicitly:

```bash
python train_mvsec_depth.py \
  --config configs/mvsec_depth_m.yaml \
  --dpt-variant vits14 \
  --dpt-pretrained /path/to/dinov2_vits14_kitti_dpt_head.pth
```

ViT-S uses feature width 384 and reassembly channels `48/96/192/384`; ViT-L uses feature width
1024 and `128/256/512/1024`. `load_kitti_dpt_head()` validates those dimensions and strict-loads the
56 decoder tensors, so a ViT-S checkpoint cannot be loaded into a ViT-L head or vice versa.

The DPT forward path is current-only: it requires explicit native `spatial_shapes` and four readout
tokens. The readout tokens come from attention pooling of the four within-window event-backbone
latent sets.

Run the focused CPU/reference tests with:

```bash
EVENT_SSL_DISABLE_CUDA_EXT=1 PYTHONPATH=. \
pytest -q tests/test_dpt_native_pyramid.py tests/test_mvsec_depth_upgrades.py
```
