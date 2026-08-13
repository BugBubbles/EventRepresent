# EventRepresent / dst2

基于原始事件点的自监督事件描述器预训练工程。GEN1 事件先由局部可变形图注意力和全局 latent token 编码，再按原始事件坐标构建二维多尺度特征；时间分支预测未来事件体素，空间分支以 TESPEC `DynamicImage` 为目标执行 masked autoencoding。

详细说明：

- [框架设计](doc/framework.md)
- [自监督训练、损失与验证](doc/ssl.md)
- [教师–学生自蒸馏](doc/distillation.md)
- [蒸馏逐项实现细节](detail.md)

## 当前实现范围

已实现 GEN1 `.dat` 内存映射读取、uint32 时间戳解绕、packed batch、参考/CUDA 算子、四阶段事件 Backbone、Global Latent Attention、真实受监督的 temporal pooling、两层未来体素 decoder、带 raw-splat 防泄露 mask 的空间特征金字塔、多尺度 deformable spatial MAE、TESPEC long-accumulated `DynamicImage`，以及基于时间片删除、EMA 教师和多尺度潜变量监督的教师–学生自蒸馏预训练。

模型结构位于 `models/`；随机 mask、DynamicImage 目标和可视化等训练策略位于 `strategies/`，两者不混放。


当前推荐的稳健掩码预训练配置为 configs/pretrain_m_mask_stage2.yaml。它使用真实事件删除、10 帧 TESPEC DynamicImage 以及 P2/P4/P8/P16 分层像素/梯度重建；用于消融梯度项的阶段一配置为 configs/pretrain_m_mask_stage1.yaml。


稀疏目标修正版在 masked nonzero positions 上计算数值和梯度 L1，并在全部 masked positions 上使用 focal zero/nonzero 分类。空间 loss 会动态对齐 temporal loss 幅度。由于增加 occupancy heads，旧 runs/pretrain_m_mask_stage2 检查点不能原地 resume；新配置写入 runs/pretrain_m_mask_stage2_nonzero。

## 安装

先安装与本机 CUDA 匹配的 PyTorch，再安装其余依赖。由于使用了自定义的CUDA核函数，所以需要安装cuda-toolkit相关编译工具：

```bash
conda create -n dst python=3.11 cuda-toolkit=12.8
conda activate dst
python -m pip install -r requirements.txt
```

CUDA 扩展首次使用时按源码哈希编译到 `.cache/cuda_extensions`。可强制使用 PyTorch 参考实现：

```bash
export EVENT_SSL_DISABLE_CUDA_EXT=1
```

## 数据与配置

```text
<gen1-root>/
├── train/*_td.dat
└── val/*_td.dat
```

数据根目录在 `configs/dataset_gen1.yaml` 中设置。M/L 训练配置分别为 `configs/pretrain_m.yaml` 和 `configs/pretrain_l.yaml`，模型配置为对应的 `configs/backbone_*.yaml`。训练进度只使用 global step。

教师–学生自蒸馏使用 `configs/distill_m.yaml`，与原有图像/体素重建预训练相互独立。

## 训练

原始 DynamicImage/体素重建预训练：

```bash
python train_pretrain.py --config configs/pretrain_m.yaml
torchrun --standalone --nproc_per_node=4 train_pretrain.py --config configs/pretrain_m.yaml
```

教师–学生自蒸馏 v3：

```bash
python train_distill.py --config configs/distill_m.yaml
CUDA_VISIBLE_DEVICES=2,5,6,7 torchrun --standalone --nproc_per_node=4 train_distill.py --config configs/distill_m.yaml
```

v3 使用跨卡 Sinkhorn 均衡目标、投影方差/去相关约束和 prototype 分离损失，默认写入 `runs/distill_m_v3`。v2 的 optimizer/teacher 状态已经发生 prototype 崩塌，不应通过 `--resume` 延续；请从头启动 v3。

新架构训练应从头开始。恢复同架构 checkpoint 或只加载权重：

```bash
python train_pretrain.py --config configs/pretrain_m.yaml --resume runs/pretrain_m/last.ckpt
python train_pretrain.py --config configs/pretrain_m.yaml --weights path/to/weights.pt
```

启动 TensorBoard：

```bash
tensorboard --logdir runs
```

所有验证项使用 `val/`，包括全部 loss/健康统计以及：

- `val/dynamic_image_prediction`：可见 target patch 与 masked prediction 的组合图；
- `val/dynamic_image_target`：实际参与 MSE 的逐 patch 标准化目标；
- `val/dynamic_image_raw_target`：TESPEC 1%/99% 显示归一化后的原始状态；
- `val/spatial_mask`：空间遮挡。

验证 iterator 会跨验证 step 连续推进，并自动提高每次 batch 数，确保剩余验证 step 能覆盖完整验证分片。

## 测试与导出

```bash
EVENT_SSL_DISABLE_CUDA_EXT=1 PYTHONPATH=. pytest -q tests
EVENT_SSL_DISABLE_CUDA_EXT=1 PYTHONPATH=. torchrun --standalone --nproc_per_node=2 tests/ddp_bf16_smoke.py
python export_descriptor.py --checkpoint runs/pretrain_m/last.ckpt --output exports/event_descriptor.pt
EVENT_SSL_DISABLE_CUDA_EXT=1 PYTHONPATH=. pytest -q tests/test_distillation.py
EVENT_SSL_DISABLE_CUDA_EXT=1 PYTHONPATH=. torchrun --standalone --nproc_per_node=2 tests/distill_ddp_bf16_smoke.py
```
