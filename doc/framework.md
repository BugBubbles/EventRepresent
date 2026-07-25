# 事件描述器框架

## 输入与精度

单个样本是 `E[N,4] = (x,y,t,p)`，极性为 `-1/+1`；batch 以 `event_ptr[B+1]` 打包，不对事件数 padding。GEN1 uint32 时间戳在转 float32 前先解绕并减去窗口起点，避免绝对大时间戳造成精度损失。空间和窗口时间归一化到 `[-1,1]`，几何查询坐标保持 FP32。

训练默认使用 CUDA BF16 autocast。线性层、attention、CNN 和普通重建计算可使用 BF16；KD 坐标/距离、forward-splat 累加、DynamicImage 状态、分位数，以及负二项中的 `log/lgamma` 保持 FP32。BF16 不使用 GradScaler。

## 组件关系

```text
visible packed events
        │
        ▼
EventEmbedding → 4-stage EventBackbone
        │              ├── F1..F4 event features
        │              ├── Z4 latent tokens
        │              └── T4 temporal pooled tokens
        │                         │
        │             TemporalSSLDecoder (2 layers)
        │                         └── future voxel [pos,neg] statistics
        ▼
masked MotionPyramidNeck → four-scale visible pyramid
        │
        ▼
SpatialMAEDecoder → masked DynamicImage patches
```

### EventBackbone

每个 stage 包含局部 Deformable Graph Attention 和非对称 Global Latent Block。DGA 在 packed KD-forest 中查询连续采样点邻域；M 配置的四核点使用中心对称四面体，核点排斥只统计非对角点对。L 配置在 local layers 上使用从 0 线性增长到 0.1 的 stochastic depth。

Global Latent Block 按 `latent→events`、latent self-attention、`events→latent` 顺序更新。两个 latent FFN 不共享参数，event FFN 使用 pre-norm。每阶段还按完整窗口边界输出 16 个 mean/max/log-count temporal tokens。

### 时间 SSL decoder

所有未来体素均生成 query，包括空体素。query 由 3D sine/cosine 位置编码、可学习 query content 和 task embedding 相加。两层 decoder 均执行 query self-attention、对 memory 的 cross-attention和 FFN。memory 为 `[Z4,T4]`，因此 temporal pooling 获得真实非零梯度，而不是仅为满足 DDP 建立零值连接。

14 维输出通道严格使用 `[positive, negative]` 顺序：occupancy 2、NB mean 2、dispersion 2、density 2、positive centroid 3、negative centroid 3。

### MotionPyramidNeck 与空间 MAE

Motion Neck 预测相对完整窗口末端的二维位移，并在尺度 2/4/8/16 上进行归一化双线性 forward splat。运动头在配置的冻结 step 前输出严格为零；反向归约后其梯度被设为 `None`，所以 AdamW 和 weight decay 也不会改变冻结参数。

独立 patch mask 在 raw splat 后、density Conv/ResStem/FPN 前应用，并膨胀一个网格以覆盖双线性跨边界贡献。masked feature 替换为尺度独立 mask embedding，density 置零。四层 deformable spatial decoder 只把 masked patch 作为 query，并通过 validity mask 从可见多尺度特征采样。

## 分布式与恢复

DDP 不启用 `find_unused_parameters`。所有训练参数必须真实参与 loss；双进程测试还检查 temporal pool 梯度范数非零。`RANK` 用于 DistributedSampler、日志和 checkpoint 所有权，`LOCAL_RANK` 只选择设备，支持多节点语义。

checkpoint 保存模型、优化器、scheduler、global step、完整配置以及每个 rank 独立的 Python/NumPy/CPU Torch/CUDA RNG 状态。同架构 resume 可恢复随机 mask 序列；旧 dense-image 或旧 temporal decoder checkpoint 与当前结构不兼容。

验证 mask 使用固定 seed，未来切点使用确定性课程中点。验证 iterator 跨 step 延续，统计按样本数而非 batch 数加权；最后一个不满 batch 不会获得过大的权重。

## 代码职责

| 路径 | 职责 |
| --- | --- |
| `data/` | GEN1 读取、时间戳解绕、packed batch |
| `models/` | 仅可训练结构：Backbone、Neck、temporal/spatial decoder |
| `strategies/tespec.py` | TESPEC DynamicImage 目标和显示归一化 |
| `strategies/spatial_mae.py` | 随机 mask、patch target、重建和显示映射 |
| `losses/` | 未来体素目标与联合自监督损失 |
| `ops/` | KD 查询、forward splat、CUDA dispatch 和 profiling |
| `train_pretrain.py` | step 课程、BF16、DDP、验证、日志和 checkpoint |
