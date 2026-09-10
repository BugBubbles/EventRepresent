# EventRepresent: causal event pretraining + stateless MVSEC depth

当前工程以 **continuous raw-event DGA backbone** 为主体。预训练使用因果、流连续的 TESPEC 风格 masked intensity reconstruction；MVSEC 下游保持**单窗口、stateless、全事件流**前向，不使用 voxel / 时空网格，也不使用 recurrent state。

开始修改工程前按 `AGENTS.md` 要求阅读 `record.md` 与 `doc/`。

## 当前唯一有效配置

```text
configs/backbone_s.yaml       configs/pretrain_s.yaml       configs/mvsec_depth_s.yaml
configs/backbone_m.yaml       configs/pretrain_m.yaml       configs/mvsec_depth_m.yaml
configs/backbone_l.yaml       configs/pretrain_l.yaml       configs/mvsec_depth_l.yaml
configs/mvsec_depth_m_vits14.yaml
```

历史 `legacy` / `ablation` 配置已经删除，不再提供旧 checkpoint 迁移或旧 adapter/output 接口。

## 当前 DGA

- S/M/L sampling capacity：`(d,l,groups) = (4,4,1) / (8,12,2) / (8,16,4)`；
- 每个 DGA layer 学习独立的 `x/y/t` anisotropic metric；
- KD-tree 返回的真实邻居在聚合前保留，显式编码 neighbor→sample 与 neighbor→center 的连续 `(dx,dy,dt)`；
- sampling groups 使用独立 deformable offsets；
- MVSEC 50 ms 窗口内不再做 `max_events` 截断。

## 预训练

```bash
python train_pretrain.py --config configs/pretrain_m.yaml
```

多卡：

```bash
torchrun --standalone --nproc_per_node=4 \
  train_pretrain.py --config configs/pretrain_m.yaml
```

**注意：新 DGA 参数形状与旧 checkpoint 不兼容。** 预训练 checkpoint 必须由当前 S/M/L 配置生成，否则 strict load 会直接报错。

## MVSEC depth

```bash
python train_mvsec_depth.py --config configs/mvsec_depth_m.yaml
```

当前下游固定使用：

- raw events + `depth_image_raw`；
- 窗口内全部事件；
- P2/P4/P8/P16 native spatial pyramid；
- backbone 当前窗口的四级 global latents 生成 DPT readout tokens；
- KITTI DPT 原生 `min_depth + ReLU(raw)` metric-depth 参数化；
- `gradient_weight = 0.1`。

ViT-S/14 DPT：

```bash
python train_mvsec_depth.py --config configs/mvsec_depth_m_vits14.yaml
```

## O05：linear / log / inverse loss-space 短训练

三个分支保持模型输出和推理接口一致，只改变训练误差所在的深度空间；验证始终转回米制 RMSE 等指标。

```bash
./scripts/run_mvsec_loss_space_ablation.sh \
  --gpus 0,1,2 \
  --epochs 3 \
  --mvsec-root /path/to/MVSEC \
  --pretrained-checkpoint /path/to/current_architecture_tespec_m.ckpt \
  --dpt-checkpoint /path/to/dinov2_vitl14_kitti_dpt_head.pth \
  --overwrite
```

先检查命令与生成配置：

```bash
./scripts/run_mvsec_loss_space_ablation.sh --dry-run --gpus 0,1,2
```

真实数据短冒烟：

```bash
./scripts/run_mvsec_loss_space_ablation.sh \
  --smoke --overwrite --gpus 0,1,2 \
  --mvsec-root /path/to/MVSEC \
  --pretrained-checkpoint /path/to/current_architecture_tespec_m.ckpt \
  --dpt-checkpoint /path/to/dinov2_vitl14_kitti_dpt_head.pth
```

## Debug / verification

```bash
python -m compileall -q .
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 EVENT_SSL_DISABLE_CUDA_EXT=1 PYTHONPATH=. pytest -q tests
```

本交付环境没有 CUDA 时，只能验证 CPU/reference path。修改 DGA 后仍需在服务器执行：

```bash
PYTHONPATH=. python tests/test_cuda_ops.py
```
