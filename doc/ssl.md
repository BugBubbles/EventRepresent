# 当前自监督学习策略、伪标签与损失说明

本文严格按照当前代码实现描述 GEN1/EventRepresent 的事件流自监督预训练流程。主要入口是 `train_pretrain.py`，伪标签和目标构造位于 `strategies/tespec.py`、`strategies/spatial_mae.py`、`losses/self_supervised.py`，模型结构位于 `models/ssl_model.py`、`models/event_backbone.py`、`models/pyramid_neck.py`、`models/spatial_mae.py` 和 `models/temporal_ssl.py`。

文中“伪标签”特指由同一事件窗口中的事件直接聚合得到的训练目标，不是人工标注，也不是另一个教师网络输出的标签。


## 0. 当前多帧、多尺度掩码重建（本节优先于旧单帧说明）

当前空间自监督已由单帧 patch MAE 更新为 TESPEC 风格的多帧 DynamicImage 重建。模型先对未遮挡的 E_visible 按 TESPEC long-accumulated 递推生成 10 个时间快照；同一样本的 10 帧共享同一空间 patch mask。随后按照事件 (x,y) 所在 patch 真正删除 masked events 并重建 event_ptr，因此 backbone、global latent 和 pyramid 都无法看到被遮挡区域的事件。空间目标只来自 E_visible，未来事件仍只用于 temporal voxel loss。

P2、P4、P8、P16 分别通过独立的浅层卷积 head 输出 [B,10,H_s,W_s]。所有尺度采用相同的 DynamicImage 目标和 masked L1 形式，但尺度权重和像素/梯度组成不同：

```text
P2 : weight 1.00, pixel 1.0, gradient 0.75
P4 : weight 0.75, pixel 1.0, gradient 0.50
P8 : weight 0.50, pixel 1.0, gradient 0.25
P16: weight 0.25, pixel 1.0, gradient 0.00
```

目标先除以 max_abs_value，再用 area aggregation 对齐各层空间尺寸。mask 使用 nearest 映射，避免生成软 mask。每层仅在 masked pixels 计算像素 L1；梯度 L1 仅计算水平或垂直相邻点均被 mask 的位置。总空间损失是四层损失的加权和，不再执行逐 patch 标准化，也不再使用单个跨尺度 deformable MAE decoder。

验证额外记录每层 pixel/gradient L1、edge cosine、特征 RMS、空间标准差、有效秩，以及特征梯度与最终 DynamicImage 边缘强度的相关性。TensorBoard 图像为 val/dynamic_sequence_prediction、val/dynamic_sequence_target 和 val/spatial_mask。阶段一配置 configs/pretrain_m_mask_stage1.yaml 只启用像素 L1；阶段二配置 configs/pretrain_m_mask_stage2.yaml 加入上述分层梯度项，是推荐的正式训练配置。


### 0.1 稀疏目标修正：非零重建与占用分类

由于细尺度 DynamicImage 的 masked target 大部分为零，当前损失不再对所有 masked pixels 平权回归。每层 decoder 使用共享卷积 trunk 和两个独立输出头：values 预测多帧 DynamicImage 数值，occupancy_logits 预测每个尺度、每一帧位置是否非零。

数值 L1 只在 mask=True 且 abs(target)>nonzero_threshold 的位置计算。水平和垂直梯度 L1 只在相邻位置均属于 mask、并且对应 target gradient 绝对值大于 nonzero_threshold 的位置计算。因此零像素和零梯度不会再把 value head 推向全零解。

所有 masked positions（包括零和非零）都计算 class-balanced focal BCE。正类为非零 DynamicImage 位置，负类为零位置；alpha 根据当前尺度 masked target 的正类比例动态平衡，focal gamma 默认 2.0。验证日志记录 target/predicted nonzero rate、precision、recall 和 focal loss。

空间 raw loss 先累积 P2/P4/P8/P16 的非零 pixel L1、非零 gradient L1 和 focal occupancy。随后使用 detached 幅度系数：

```text
balance = clamp(
    temporal_loss * spatial_to_time_ratio / spatial_raw.detach(),
    spatial_balance_min,
    spatial_balance_max,
)
spatial_balanced = balance * spatial_raw
total = temporal_loss + spatial_balanced
```

默认 spatial_to_time_ratio=1.0、balance 范围 [0.1,100]，因此空间项与时间项在 loss 数值幅度上相当，同时 balance 本身不参与反向传播。对应 TensorBoard 项为 spatial_raw、spatial_balance_weight、spatial_balanced 和 spatial_to_time_ratio_actual。

这一改动增加了 occupancy heads，不能用旧单头 checkpoint 原地恢复 optimizer；应从新日志目录重新训练。推荐配置仍为 configs/pretrain_m_mask_stage2.yaml，默认输出改为 runs/pretrain_m_mask_stage2_nonzero。

## 1. 总体流程

每个数据样本首先提供一个按时间排序的完整事件窗口：

```text
完整事件窗口 E_full
        │
        ├── 按时间切分 ──► E_visible ──► EventBackbone
        │                         │
        │                         ├── SpatialPyramidNeck + forward splat
        │                         │       └── Spatial MAE 预测 DynamicImage patch
        │                         │
        │                         └── latent/temporal feature
        │                                 └── Temporal SSL Decoder 预测未来体素
        │
        ├── E_full ──► TESPEC DynamicImage 伪标签
        │
        └── E_future ──► 未来体素 count/density/centroid 伪标签
```

总损失由空间图像重建任务和未来事件预测任务组成：

$$
L_{total}=L_{time}+\lambda_{image}L_{image}
          +\lambda_{reg}(L_{offset}+L_{repulsion}).
$$

其中：

$$
L_{time}=L_{occ}+L_{NB}+0.25L_{density}+2L_{centroid}.
$$

训练只使用 `global_step`，没有 epoch 语义。当前 M 配置为 BF16、micro batch size 2、最多 400000 steps、学习率 `2e-4`、warmup 10000 steps，最低学习率 `1e-6`。

## 2. 输入事件窗口与数据增强

### 2.1 GEN1 事件格式

`data/event_dataset.py` 读取 GEN1 的 `*_td.dat` 文件。每个事件解码为 `[x, y, t, p]`：

- `x`：像素横坐标；
- `y`：像素纵坐标；
- `t`：相对于当前窗口第一个事件的时间戳；
- `p`：极性，编码为 `+1` 或 `-1`。

当前 M 配置的传感器尺寸为 `240×304`，每个窗口最多 30000 个事件。一个可参与预训练的窗口至少需要 4096 个事件用于 visible 部分和 512 个事件用于 future 部分，因此最小有效窗口数为 4608。

事件窗口由事件数量和 stride 建立索引：

```yaml
min_events: 4096
future_min_events: 512
max_events: 30000
window_stride_events: 30000
```

事件按照时间排序。`PackedBatch` 将不同样本的事件拼接成一个 `[N,4]` 张量，并用 `event_ptr` 保存每个样本的起止位置；模型和伪标签构造都通过 `event_ptr` 保持 batch 样本隔离。

### 2.2 数据增强

训练配置允许：

- 以 0.5 概率水平翻转像素横坐标；
- 对时间尺度乘以 `[0.9,1.1]` 范围内的随机值；
- visible 事件随机丢弃：配置为 `[0.1,0.05]` 时，先以 0.1 概率触发，再从 visible 事件中随机丢弃最多 5%。

验证阶段不使用这些增强。

## 3. Visible/Future 时间切分

`split_visible_future()` 在每个完整窗口内独立采样 future 比例。切分不是按固定事件数量，而是按事件时间戳进行 `searchsorted`。

### 3.1 课程学习上限

设当前 step 为 `s`、总步数为 `S`，则 future 比例上限为：

```text
s <= S/30       : maximum_ratio = 0.20
s >= S/2        : maximum_ratio = 0.50
中间区间         : 0.20 到 0.50 线性增长
```

每个训练样本实际采样：

$$
r_f\sim Uniform(0.10, maximum\_ratio).
$$

切点为：

$$
t_{cut}=t_1-r_f(t_1-t_0).
$$

然后：

```text
E_visible = events[t <= t_cut]
E_future  = events[t >  t_cut]
```

为保证 temporal 任务可计算，最终会强制：

```text
visible_count >= 4096
future_count  >= 512
```

如果切点触发了这两个边界，代码用相邻事件时间中点重新设置 `cut_times`，避免 target 时间区间与真实分割位置不一致。

### 3.2 训练和验证的差异

训练使用随机 `r_f`。验证使用当前最大 future 比例对应区间的中点，不使用随机切点，因此验证纵向比较更稳定。

需要注意：训练循环传入模型的事件始终是 `E_visible`，而完整 batch 仍保留在 `batch.events` 中用于目标构造。

## 4. EventBackbone 编码器

`EventBackbone` 只接收 visible 事件，并为每个事件产生多尺度特征，同时产生 batch-level latent/temporal memory。

### 4.1 坐标归一化

对于样本 `b`：

$$
x' = 2x/(W-1)-1,
\quad y' = 2y/(H-1)-1,
$$

$$
t' = 2(t-t_0)/(t_1-t_0)-1.
$$

归一化结果用于 KD forest 和 deformable graph attention。极性 `p` 作为 EventEmbedding 的独立输入。

### 4.2 四个局部阶段

每个 stage 包含配置指定数量的 LocalLayer。每个 LocalLayer 顺序执行：

1. `LayerNorm`；
2. deformable graph attention；
3. residual connection 和 DropPath；
4. `LayerNorm`、两层 FFN、第二个 residual connection。

DGA 以 KD forest 查询局部邻域，并学习采样偏移。当前记录的：

- `offset_magnitude`：DGA 学习偏移的平方幅度；
- `kernel_repulsion`：采样点之间的排斥正则；
- `empty_sample_ratio`：采样点没有有效邻居的比例。

每个 stage 结束后，还通过 GlobalLatentBlock 更新 batch 的 latent tokens，并保留：

- `event_features[stage]`：每个 visible 事件的 stage 特征；
- `latent_features[stage]`：latent token 特征；
- `temporal_features[stage]`：按时间 bin 汇聚的特征。

当前 M 配置使用 `embed_dim=64`、4 个 stage、每个 stage 1 个局部层、8 个 attention heads。

## 5. 空间特征金字塔

`SpatialPyramidNeck` 不学习坐标偏移；它直接把每个 visible 事件的各 stage 特征按原始像素坐标泼洒到二维网格。

### 5.1 多尺度 forward splat

四个 stage 分别使用尺度 `[2,4,8,16]`。对于尺度 `s`：

```text
H_s = ceil(H/s)
W_s = ceil(W/s)
```

每个事件的特征先经过独立 Linear 投影，再按 `(x_i/s,y_i/s)` 使用双线性 forward splat：

$$
w_{ir}=max(0,1-|r_x-x_i'/s|)\,max(0,1-|r_y-y_i'/s|).
$$

泼洒产生：

- 特征加权和 `a`；
- 权重/密度 `d`；
- hard occupied count。

归一化特征为：

$$
\hat a = a/(d+10^{-6}).
$$

代码进一步使用：

$$
g=d/(d+0.25),
\quad p=g\hat a+(1-g)(empty+scale).
$$

随后把 `p` 与 `log1p(d)` 拼接，经每尺度 density 1×1 convolution、BasicStem，并从粗尺度向细尺度进行 FPN 式融合，得到 `pyramid[0..3]`。

### 5.3 空间 mask 的施加位置

空间 mask 在进入每尺度 CNN stem 之前施加：

1. 原始 splat 完成后，将 mask 上的特征替换为独立 `mask_embedding`；
2. mask 区域的 density 置 0；
3. mask 先按最近邻插值到各尺度，再做 3×3 max-pool 膨胀；
4. 处理后的特征才进入 stem 和 FPN。

这样可以避免 CNN/FPN 先混合完整目标区域事件，再把 mask token 删除造成的信息泄露。

## 6. 空间 MAE 的 mask、伪标签与监督

### 6.1 Patch mask

默认 patch 为 `16×16`，mask ratio 为 0.5。GEN1 `240×304` 被补齐/划分为：

```text
ceil(240/16) × ceil(304/16) = 15 × 19 = 285 patches
```

每个样本精确 mask：

```text
round(285 × 0.5) = 142 patches
```

`random_patch_mask()` 为每个样本独立产生随机 score，并取最小的 142 个 patch。训练时不传 seed，使用当前设备 RNG，因此不同训练 step 的 mask 会变化。

验证时调用：

```python
spatial_mask_for_batch(..., seed=0)
```

因此验证 mask 对每次验证调用是可复现且固定的。验证样本本身会随着持续 iterator 推进，因此固定 mask 不意味着每次验证使用相同样本，但相同空间尺寸下 mask 模板相同。

### 6.2 TESPEC DynamicImage 伪标签

空间目标由 `dynamic_image_for_batch()` 对 `batch.events` 生成，也就是当前实现使用完整窗口 `E_full`，不是仅使用 `E_visible`。这是一个重要语义：空间 MAE 的输入不包含 future 事件，但其 DynamicImage target 包含完整窗口的事件累积，因此该任务同时混入了空间补全和部分未来内容预测。

TESPEC long-accumulated 状态在每个 batch 样本内从零初始化。设第 `k` 个非空 5 ms 时间 bin 的像素 signed accumulation 为：

$$
s_k(x,y)=N_{positive,k}(x,y)-N_{negative,k}(x,y).
$$

当前配置：

```yaml
time_step: 0.005
# 原始事件时间戳为微秒，因此 bin_width = 0.005 / 1e-6 = 5000
timestamp_scale: 1.0e-6
cutoff_frequency: 5.0
events_per_frame: 1500.0
max_abs_value: 10.0
```

该 bin 的 signed event 总量为：

$$
n_k=\sum_{x,y}|s_k(x,y)|.
$$

衰减系数：

$$
\beta_k=\exp\left(-f_c\frac{n_k}{N_0}\Delta t\right).
$$

状态更新：

$$
I_k=clip(\beta_kI_{k-1}+s_k,-10,10).
$$

代码只遍历实际存在的非空 bin。空 bin 的更新为恒等映射，因此跳过不会改变结果。状态、signed accumulation 和指数计算使用 FP32；事件按每个样本独立处理，不跨数据集窗口传递 state。

### 6.3 训练目标的 patch 标准化

DynamicImage 原始状态 `I` 不是直接作为普通灰度图进行 MSE。首先按 `16×16` patch 划分并对每个 patch 独立标准化：

$$
\tilde I_p=(I_p-\mu_p)/\sqrt{Var(I_p)+10^{-6}}.
$$

边缘不整除的图像先使用 replicate padding，loss 计算前保留原始图像区域。

SpatialMAE decoder 只输出 masked patch，每个输出长度为 `16×16=256`。损失目标从标准化 patch 中按 mask 选出，与 decoder 输出逐元素对齐。

### 6.4 MAE decoder

SpatialMAE 为每个 masked patch 建立：

- 可学习 `mask_token`；
- 2D sine-cosine 位置编码；
- 多尺度 level embedding；
- reference point 和 reference scale。

四层 `DeformableMAELayer` 使用：

1. masked query self-attention；
2. 每尺度 value projection；
3. 学习采样偏移和 attention 权重；
4. 多尺度 grid sampling；
5. 输出 projection 和 FFN。

每个 query 最终输出 256 维 patch prediction。

### 6.5 空间损失

设 `P_mask` 为预测 patch，`T_mask` 为标准化目标 patch：

$$
L_{image}=MSE(P_{mask},T_{mask}).
$$

只在 `mask=True` patch 上计算，不对 visible patch 直接计算 loss。代码会显式检查预测和目标 shape 一致，否则立即报错。

为了可视化，验证阶段会生成：

- `val/dynamic_image_prediction`：visible 区域使用 target，masked 区域使用 prediction；
- `val/dynamic_image_target`：标准化后的真实 target；
- `val/dynamic_image_raw_target`：原始 DynamicImage 仅做 1%/99% 分位数显示归一化；
- `val/spatial_mask`：原图尺寸的 mask。

这些图像不是普通相机灰度图。尤其是标准化后每个 patch 被独立改变了均值和对比度，因此只能用于观察 MAE loss-domain 重建，不应直接解释为绝对灰度重建。

## 7. 未来体素伪标签

未来监督使用 `E_future`，与空间 DynamicImage 的完整窗口 target 不同。

### 7.1 体素网格

当前配置：

```yaml
voxel_px: 16
future_bins: 8
sensor: 240 × 304
```

因此每个样本有：

```text
rows    = ceil(240/16) = 15
columns = ceil(304/16) = 19
time    = 8
voxel_count = 8 × 15 × 19 = 2280
```

空间索引：

$$
x_{bin}=clamp(\lfloor x/16\rfloor,0,18),
\quad y_{bin}=clamp(\lfloor y/16\rfloor,0,14).
$$

时间索引：

$$
t_{bin}=clamp\left(
\left\lfloor\frac{t-t_{cut}}{t_1-t_{cut}}8\right\rfloor,
0,7\right).
$$

极性映射为：

```text
channel 0: positive events
channel 1: negative events
```

### 7.2 Hard count target

每个事件按整数 `(time_bin,y_bin,x_bin,polarity)` 进入一个 voxel：

$$
C[v,p]=\sum_{i\in v,p}1.
$$

该 count target 用于 occupancy 和 Negative-Binomial count loss。

### 7.3 Trilinear density target

为了保留连续坐标，代码还把每个事件的归一化坐标分配到相邻的最多 8 个体素。对每个轴使用 lower coordinate 与 fractional part，三轴权重相乘：

$$
w_{abc}=w_x(a)w_y(b)w_t(c),
\quad a,b,c\in\{0,1\}.
$$

靠近边界的坐标通过 clamp 合并到边界 voxel，因此不会因越界丢失质量。该 density target 使用连续坐标，不等于 hard count。

### 7.4 Centroid target

每个事件相对于其 hard voxel 中心计算归一化 offset：

$$
o_i=\frac{(x_i,y_i,t_i)-(x_c,y_c,t_c)}{(16,16,\Delta t/8)}.
$$

对每个 voxel、每个 polarity 累加 offset，再除以该 polarity 的 count：

$$
\bar o[v,p]=\frac{\sum_{i\in v,p}o_i}{max(C[v,p],1)}.
$$

`valid_centroids = counts > 0`，因此空 voxel 不参与 centroid MSE。

## 8. Temporal SSL Decoder 与预测格式

Temporal decoder 的 memory 为：

```text
concat(latent_features[-1], temporal_features[-1])
```

对未来网格的每个 `(time,y,x)` 生成归一化坐标 query，并加入：

- 3D sine/cosine position encoding；
- query content；
- task embedding。

每层 TemporalDecoderLayer 执行：

1. query self-attention；
2. query 对 backbone memory 的 cross-attention；
3. FFN。

最终输出维度为 14，通道定义为：

```text
0       positive occupancy logit
1       negative occupancy logit
2       positive NB mean parameter
3       negative NB mean parameter
4       positive NB dispersion parameter
5       negative NB dispersion parameter
6       positive density parameter
7       negative density parameter
8:11    positive centroid dx, dy, dt
11:14   negative centroid dx, dy, dt
```

注意代码中的 `prediction[:, 8:14].view(-1,2,3)` 是按 polarity 重排 centroid 通道的实际实现。

## 9. 时间任务损失

### 9.1 Occupancy BCE

对每个 polarity：

$$
y_{occ}=1[C[v,p]>0].
$$

预测使用 logits，调用 `binary_cross_entropy_with_logits`。正样本权重为：

$$
pos\_weight=clip\left(
\frac{N_{empty}}{max(N_{nonempty},1)},1,20\right).
$$

正负 polarity 的 BCE 相加。

### 9.2 Negative-Binomial count loss

count prediction 的前两个参数和 dispersion 参数先经过 softplus：

$$
\mu=softplus(z_{mean})+10^{-4},
\quad r=softplus(z_{disp})+10^{-4}.
$$

两者均 clamp 到最大 `1e4`。代码在 FP32 中计算：

$$
\log P(C|\mu,r)=
\log\Gamma(C+r)-\log\Gamma(r)-\log\Gamma(C+1)
+r(\log r-\log(r+\mu))
+C(\log\mu-\log(r+\mu)).
$$

只在对应 polarity 的 `C>0` voxel 上取负对数似然；每个 polarity 的 NB loss 取平均，再对样本平均。

### 9.3 Density SmoothL1

density prediction 先 softplus，预测和 target 都取 `log1p`：

$$
L_{density,p}=SmoothL1(\log(1+softplus(z_{density,p})),\log(1+D_p)).
$$

两种 polarity 的 density loss 相加。空 voxel 也参与该项，因此该项会抑制没有事件位置的虚假密度。

### 9.4 Centroid MSE

只对 `valid_centroids` 位置计算每种 polarity 的 3D centroid MSE：

$$
L_{centroid,p}=MSE(\hat o_{v,p},\bar o_{v,p}),
\quad C[v,p]>0.
$$

正负 polarity 的 centroid loss 相加。

### 9.5 时间损失加权

代码实际使用：

$$
L_{time}=L_{occ}+L_{NB}+0.25L_{density}+2L_{centroid}.
$$

因此 centroid 的梯度权重最高，density 的显式系数最低；但每个 component 内部是否使用两 polarity 的和或平均，必须以上述实现为准：occupancy 相加、NB 两 polarity 平均、density 相加、centroid 相加。

## 10. 总损失与权重调度

### 10.1 Image loss 权重

配置：

```yaml
image_weight_initial: 0.5
image_weight_ramp_start: 20000
image_weight_ramp_end: 66667
```

实际：

```text
step < 20000       : lambda_image = 0.5
20000–66667        : 0.5 线性增长到 1.0
step >= 66667     : lambda_image = 1.0
```

因此 `total_loss` 上升不必然表示某个未加权子损失变差；在 ramp 阶段，`image_mse` 即使下降，`lambda_image * image_mse` 仍可能上升。

### 10.2 Backbone DGA regularizer

`loss_for_batch()` 从 backbone 读取：

```text
regularizers["offset_mag"]
regularizers["kernel_repulsion"]
```

step 达到 `regularizer_start_steps=66667` 后，额外加入：

$$
10^{-4}(L_{offset}+L_{repulsion}).
$$

这两个正则仅约束 deformable graph attention 的采样偏移和采样点排斥。

### 10.3 最终实现形式

实际实现顺序为：

1. `criterion()` 返回：
   $$
   L_{criterion}=L_{time}+\lambda_{image}L_{image}
   $$
2. `loss_for_batch()` 再加：
   $$
   L_{final}=L_{criterion}+10^{-4}(L_{offset}+L_{repulsion})
   $$
   （只有达到 regularizer start step 后）。

记录的 `terms["total"]` 是加入 regularizer 后的 loss；`terms["time_total"]` 和 `terms["image_mse"]` 是未将 image weight 混入各自命名的子项。

## 11. 优化、精度与 DDP

### 11.1 Optimizer

`build_optimizer()` 只把 `requires_grad=True` 的参数交给 AdamW。低维参数、bias、显式列出的 embedding 参数不使用 weight decay，其余参数使用配置的 `weight_decay=0.05`。

梯度流程为：

```text
loss.backward()
grad_clip_norm=1.0
optimizer.step()
scheduler.step()
```

### 11.2 学习率

前 `warmup_steps=10000` 个 step 线性 warmup，之后使用 cosine 衰减到 `min_lr=1e-6`。学习率按 step 更新，不按 epoch 更新。

### 11.3 BF16

CUDA 且配置为 `bf16` 时使用 `torch.autocast(dtype=torch.bfloat16)`。需要稳定性的计算仍显式使用 FP32：

- DynamicImage 状态和 signed accumulation；
- Negative-Binomial `softplus/log/lgamma`；
- count target、density target、centroid target 的关键累积；
- 统计和日志中的 loss/指标均转为 FP32。

当前没有使用 GradScaler，因为 BF16 不需要 FP16 的 loss scaling。

### 11.4 DDP

多 GPU 时：

- `DistributedSampler` 对训练/验证数据分片；
- `RANK` 决定 sampler、writer 和 checkpoint 保存者；
- `LOCAL_RANK` 只用于选择 CUDA device；
- loss 和 term 在 rank 间 all-reduce 后再归一化。


## 12. 验证流程与可视化

`validate()` 使用一个跨调用持续推进的 validation iterator：

1. 每次从上次位置继续取 batch；
2. iterator 到末尾后才重新开始；
3. 验证使用中点 future ratio，不随机切分；
4. 验证空间 mask 使用 `seed=0`；
5. `model.eval()` 下计算 loss 和各 term；
6. rank 间汇总并按实际样本数归一化；
7. 验证结束后恢复 `model.train()`。

验证 batch 数不会永久固定为 loader 开头的前若干 batch。主训练逻辑根据剩余验证次数自动计算：

$$
validation\_batches\ge
ceil(\frac{len(validation\_loader)}{remaining\_validation\_runs}).
$$

因此多次验证会持续覆盖整个验证 loader。

TensorBoard 标签使用：

```text
train/total_loss
train/time_occ
train/time_nb
train/time_density
train/time_centroid
train/time_total
train/image_mse
train/image_weight
train/future_ratio
train/visible_events
train/future_events
train/mean_true_count
train/mean_pred_count
train/splat_occupied_ratio_l1..l4
train/offset_magnitude
train/kernel_repulsion
train/regularizer_weight

val/<同名标量>
```

验证图像使用 `val/` 前缀：

```text
val/dynamic_image_prediction
val/dynamic_image_target
val/dynamic_image_raw_target
val/spatial_mask
```

## 13. Checkpoint 与恢复

每次 checkpoint 保存：

- `model.state_dict()`；
- optimizer state；
- scheduler state；
- 当前 `global_step`；
- 每个 rank 的 Python、NumPy、CPU Torch、CUDA RNG 状态；
- 当前 YAML configuration。

恢复训练时会恢复 optimizer、scheduler、step 和 RNG。加载纯权重则只加载 `model` state。

由于当前代码包含 backbone、空间金字塔、spatial MAE 和 temporal decoder 的完整结构，checkpoint 必须和对应模型结构严格匹配。结构改变后不应强行 resume 旧 checkpoint。

## 14. 当前实现的关键边界与解释注意事项

### 14.1 DynamicImage target 与 visible 输入不完全对称

当前 `loss_for_batch()` 的：

```python
image_targets = dynamic_image_for_batch(batch, ssl_config)
```

使用的是完整 `batch.events`。模型 backbone 使用的是 `visible`。所以空间 MAE target 含有 future 事件，而空间 decoder 没有直接看到这些 future 事件。这是当前实现的联合时空自监督设计，但它不等价于“只对 visible DynamicImage 做空间补全”。


### 14.2 MAE 图像不是绝对灰度图

DynamicImage 是 signed event accumulation，之后又执行逐 patch 标准化。`val/dynamic_image_target` 和组合图处于 loss domain，不保留全局亮度和 patch 间绝对尺度；`val/dynamic_image_raw_target` 才是未标准化的 TESPEC 状态显示，但也不是普通相机灰度真值。

### 14.3 验证 mask 固定

固定 seed 有利于比较模型在同一遮挡位置上的变化，但不适合单独估计对所有随机 mask 的期望性能。若要无偏地评估 mask 泛化，需要额外运行多个 seed 或将验证 loss 与可视化 mask 分离。

### 14.4 Total loss 的含义

必须同时观察：

```text
train/total_loss
train/time_total
train/image_mse
train/image_weight
train/regularizer_weight
```

在 image weight ramp、future ratio curriculum 或验证数据覆盖变化期间，total loss 的变化不能直接解释为某一个子损失发生同方向变化。

## 15. 代码级验证

当前自监督实现应至少通过以下检查：

- 空间 mask 每样本 mask 数量一致；
- image prediction 与标准化 target shape 一致；
- DynamicImage 事件按时间排序且每窗口独立初始化；
- voxel density 三线性分配在边界 clamp 后质量不丢失；
- NB、density、centroid 在 FP32/BF16 下保持有限；
- 两个 polarity 的 occupancy/count/density/centroid 通道都参与损失；
- DDP 下所有 rank 完成 reduction，不能出现未完成 reduction；
- 验证 iterator 跨调用推进并覆盖整个验证 loader；
- TensorBoard 使用 `val/` 前缀并输出原始 DynamicImage、标准化 target、预测组合图和 mask。
