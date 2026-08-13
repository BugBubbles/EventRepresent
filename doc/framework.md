# 当前事件自监督模型框架与数据流

本文描述当前代码真正执行的网络结构，从事件流进入模型开始，经过事件级 embedding、局部 deformable attention、全局 latent attention、原始坐标的二维 forward splat，直到产生二维多尺度特征，并说明它如何与 `doc/ssl.md` 中的空间 MAE 和时间预测任务连接。

预训练主入口为 `train_pretrain.py`，网络封装为 `models/ssl_model.py` 中的 `EventSSLModel`。代码中的 `EventBackbone` 只编码 visible 事件；完整窗口事件只在伪标签构造时使用。模型不是把稀疏事件简单转换成一张普通灰度图，而是先保持事件级 token，再通过可学习几何采样和 forward splat 产生二维特征金字塔。


## 0. 空间重建接口更新

当前训练入口会在 backbone 前根据一个序列内固定的 patch mask 真实删除 E_visible 中的事件，并重建 packed pointer。未删除的原始 E_visible 只用于生成 10 帧 TESPEC DynamicImage 监督。neck 仍保持 forward(event_features, hw, coordinates, event_ptr) 接口不变；P2/P4/P8/P16 输出分别进入独立的 MultiScaleDynamicImageDecoder 卷积 head，而不再进入旧的 SpatialMAEDecoder。各 head 直接在自身分辨率接受 masked pixel 和 masked gradient 监督，因此每层都有独立梯度路径。详细损失和监控见 doc/ssl.md 第 0 节。


### 0.1 多尺度双头输出

MultiScaleDynamicImageDecoder 的每层由一个 3x3 Conv+GELU trunk、一个 values 1x1 Conv 和一个 occupancy_logits 1x1 Conv 构成，两个 head 均输出 reconstruction_frames 个通道。values 只接受 masked nonzero pixel/gradient 回归梯度；occupancy_logits 在全部 masked positions 接受 zero/nonzero focal 分类梯度。空间 raw loss 经 detached 动态系数调整到与 temporal loss 相同幅度。旧单 value-head checkpoint 与该 decoder 结构不兼容，训练需要使用新的日志目录重新开始。

## 1. 总体数据流

```text
GEN1 .dat
  │
  ├─ 解码 [x,y,t,p]、时间解绕、窗口相对化
  ├─ batch 拼接为 events[N,4] + event_ptr[B+1]
  └─ visible/future 时间切分
          │
          ├─ visible[Nv,4]
          │      │
          │      └─ EventEmbedding
          │              │
          │              ├─ Stage 1 DGA → GlobalLatentBlock → F1, Z1, T1
          │              ├─ Stage 2 DGA → GlobalLatentBlock → F2, Z2, T2
          │              ├─ Stage 3 DGA → GlobalLatentBlock → F3, Z3, T3
          │              └─ Stage 4 DGA → GlobalLatentBlock → F4, Z4, T4
          │                       │
          │             ┌─────────┴─────────┐
          │             │                   │
          │      Temporal SSL Decoder   SpatialPyramidNeck
          │             │                   │
          │      future voxel output   original-coordinate four-scale splat
          │                                     │
          │                             density/CNN/FPN
          │                                     │
          │                           P2, P4, P8, P16
          │                                     │
          │                              Spatial MAE decoder
          │                                     │
          │                           masked image patches
          │
          ├─ full window events ──► TESPEC DynamicImage target
          └─ future events ───────► count/density/centroid voxel targets
```

其中：

- `F1..F4` 是每个 visible 事件的事件级特征，不是二维图；
- `Z4` 和 `T4` 是时间任务使用的 batch-level memory；
- `P2,P4,P8,P16` 是由事件坐标泼洒后得到的真正二维空间特征图；
- Spatial MAE 只预测 masked patch；Temporal SSL Decoder 只预测 future voxel。

完整的伪标签构造和损失公式见 [ssl.md](/home/chenbofei/Code/EventRepresent/dst2/doc/ssl.md)。

## 2. 事件流输入格式与预处理

### 2.1 原始事件

每个事件表示为：

```text
[x, y, t, p]
```

当前 GEN1 数据读取器 `data/event_dataset.py` 将 packed `.dat` 记录解码为 float32：

- `x`：`[0,W-1]` 的像素横坐标；
- `y`：`[0,H-1]` 的像素纵坐标；
- `t`：窗口内部的相对时间；
- `p`：`+1` 或 `-1`。

GEN1 原始时间戳是 uint32。读取时先处理 timestamp wrap，再减去窗口首事件时间，最后转为 float32。这样不会把大绝对时间戳直接转换成 float32 导致微秒级时间信息丢失。

默认 M 配置的传感器尺寸为 `H×W=240×304`，窗口最多 30000 个事件，batch 不做事件 padding：

```text
events    : [N_total, 4]
event_ptr : [B+1]
```

样本 `b` 的事件范围是：

```text
events[event_ptr[b] : event_ptr[b+1]]
```

所有 attention、splat 和伪标签操作都使用 `event_ptr` 做 batch 隔离。

### 2.2 时间切分前的增强

训练集可执行水平翻转、时间尺度增强和 visible 事件丢弃。验证阶段关闭这些增强。时间增强只改变窗口内部时间，不改变事件排序和 `event_ptr` 结构。

### 2.3 Visible/Future 切分

`train_pretrain.py::split_visible_future()` 按当前 step 产生 future 比例课程。切点：

$$
t_{cut}=t_1-r_f(t_1-t_0),
\quad r_f\sim Uniform(0.10,r_{max}(step)).
$$

`r_max` 在训练前期为 0.20，随后线性增加，达到总训练过程的一半时为 0.50。通过 `searchsorted` 得到：

```text
visible = events[t <= t_cut]
future  = events[t >  t_cut]
```

最终强制 visible 至少 4096 事件、future 至少 512 事件。模型 forward 的第一个参数始终是 `visible`；`future` 不进入 backbone，只用于构造 temporal 伪标签。

## 3. EventEmbedding：事件如何变成 token

`models/event_embedding.py::EventEmbedding` 同时编码归一化几何坐标和极性。

### 3.1 三维坐标归一化

对每个 batch 样本，backbone 在 `EventBackbone.normalize()` 中计算：

$$
\bar x=2x/(W-1)-1,
\quad
\bar y=2y/(H-1)-1,
$$

$$
\bar t=2(t-t_0)/(t_1-t_0)-1.
$$

坐标顺序为 `(x,y,t)`，全部位于约 `[-1,1]`。KD forest、DGA 相对采样和 temporal pooling 都基于这份归一化坐标。

### 3.2 Fourier/sine-cosine 位置特征

频率为：

```text
[1,2,4,8,16,32,64,128] × π
```

对三个坐标分别产生 8 个频率的 sine/cosine：

```text
3 coordinates × 8 frequencies × 2 = 48 dimensions
```

极性通过 `nn.Embedding(2,16)` 编码，其中正极性映射到 index 1、负极性映射到 index 0。最终拼接为：

```text
48 positional dimensions + 16 polarity dimensions = 64 dimensions
```

然后经过：

```text
Linear(64, embed_dim)
GELU
LayerNorm(embed_dim)
Linear(embed_dim, embed_dim)
```

当前 M 配置的 `embed_dim=64`，因此第一个事件 token 张量为：

```text
x: [N_visible, 64]
```

EventEmbedding 只负责产生初始 token，不会把事件直接栅格化成二维图。

## 4. EventBackbone 的四阶段结构

`EventBackbone` 每个 stage 都由两部分构成：

1. 事件级 LocalLayer：DGA + FFN；
2. batch 内 GlobalLatentBlock：事件与 latent token 的双向交互。

当前 M 配置：

```text
stage 数量             : 4
每 stage local layers  : 1
attention heads        : 8
latent tokens          : 64
```

第 `s` 个 stage 的输入是上一 stage 的事件特征 `x` 和 latent `z`，输出：

```text
F_s = event features for all visible events
Z_s = latent features for each batch sample
T_s = 16 temporal pooled tokens for each batch sample
```

因此 EventBackbone 最终返回：

```text
event_features : [F1,F2,F3,F4]
latent_features: [Z1,Z2,Z3,Z4]
temporal_features: [T1,T2,T3,T4]
visible_coords_pixel
visible_coords_norm
event_ptr
regularizers
```

### 4.1 LocalLayer 的残差顺序

代码执行：

```text
u = DGA(LN(x), coords)
x = x + DropPath(u)
x = x + DropPath(FFN(LN(x)))
```

FFN 为：

```text
Linear(dim, 2*dim) → GELU → Dropout → Linear(2*dim, dim)
```

因此每个事件 token 始终保留其事件级身份，DGA 只提供局部几何邻域的信息更新。

## 5. DGA：逐层局部注意力如何计算

DGA 实现在 `models/deformable_graph_attention.py`。它不是规则二维卷积，也不是对全部事件做全局 self-attention，而是对每个事件生成若干个连续可学习采样点，再在每个采样点附近查询有限邻居。

### 5.1 采样点生成

给定事件归一化坐标 `c_i` 和 token `x_i`：

1. 每个 stage 有固定 base offsets；
2. `offset` MLP 从 `x_i` 预测 `3d` 个偏移；
3. 最后一层为 Tanh，再乘以该 stage 的 `delta`；
4. 得到 `d` 个连续采样坐标：

$$
s_{i,j}=c_i+b_j+\Delta_{i,j},
\quad j=1,\ldots,d.
$$

M 配置使用 `d=4`，base offset 选择正四面体的四个角；L 配置使用 `d=8`，使用立方体八角点。offset 最后一层初始化为 0，因此初始采样点位于固定 base offset。

### 5.2 KD forest 邻域查询

所有事件的归一化坐标按 batch 样本分别构建 KD forest。对每个采样点 `s_{i,j}` 查询至多 `l` 个邻居，限制半径为当前 stage 的 `support`。

查询结果包括：

```text
neighbor_indices: [N, d, l]
valid_neighbors : [N, d, l]
```

KD 查询不会跨样本边界，因为 `event_ptr` 同时描述 point set 和 query set。

### 5.3 距离核和邻域聚合

邻居到采样点的距离：

$$
d_{i,j,k}=\|c_{neighbor}-s_{i,j}\|_2.
$$

线性 compact kernel：

$$
w_{i,j,k}=max(0,1-d_{i,j,k}/\sigma)\cdot valid_{i,j,k}.
$$

归一化：

$$
\hat w_{i,j,k}=w_{i,j,k}/(\sum_k w_{i,j,k}+10^{-6}).
$$

如果某采样点所有邻域权重都接近 0，key/value 会替换为可学习 `empty` 向量。

对邻居事件特征使用：

```text
K = Linear_k(x_neighbor)
V = Linear_v(x_neighbor)
```

分别按 `hat_w` 聚合得到采样点 key/value。

### 5.4 相对编码与多头注意力

采样点相对当前事件的位移通过：

```text
Linear(3,64) → GELU → Linear(64,dim)
```

得到 relative encoding，同时加到 sampled key 和 sampled value 上。

当前事件 query：

```text
Q = Linear_q(x_i)
```

将 Q、每个采样点的 sampled key/value 按 `heads` 拆分。设 head dimension 为 `dim/heads`：

$$
score_{i,h,j}=Q_{i,h}\cdot K_{i,j,h}/\sqrt{dim/heads}+bias_h(x_i).
$$

其中 bias 由当前事件 feature 经过 `Linear(dim,heads)` 产生。softmax 在 `d` 个 deformable sampling points 上进行：

$$
\alpha_{i,h,j}=softmax_j(score_{i,h,j}).
$$

输出：

$$
y_i=Linear_{out}\left(
Concat_h\sum_j\alpha_{i,h,j}V_{i,j,h}
\right).
$$

最后由 LocalLayer 加到事件 residual 上。

### 5.5 DGA 正则

每个 DGA 返回：

```text
offset_mag       = mean(sum(learned_offset^2))
kernel_repulsion = non-diagonal sample-point repulsion
empty_ratio      = empty sampling-point ratio
```

`offset_mag` 和 `kernel_repulsion` 会在四个 stage/所有 local layer 上平均，传入 `BackboneOutput.regularizers`。这些正则仅约束 DGA 采样。

## 6. GlobalLatentBlock：事件与全局 token 的交互

每个 stage 的局部 DGA 更新后，`GlobalLatentBlock.forward(x,z,ptr)` 对 batch 中每个样本独立操作，不让不同样本的事件进入同一个 attention。

对样本 `b`：

```text
f = x[event_ptr[b]:event_ptr[b+1]]      # [N_b, dim]
zz = z[b]                                # [latent_tokens, dim]
```

### 6.1 latent → event cross-attention

latent 作为 query，事件特征作为 key/value：

```text
zz = zz + MHA(LN(zz), LN(f), LN(f))
zz = zz + FFN_cross(LN(zz))
```

这一步把当前样本的事件上下文汇聚到 latent tokens。

### 6.2 latent self-attention

```text
zz = zz + MHA(LN(zz), LN(zz), LN(zz))
zz = zz + FFN_self(LN(zz))
```

latent tokens 在样本内部做全局交互。

### 6.3 event → latent cross-attention 和 gated update

事件作为 query，latent 作为 key/value：

```text
g = MHA(LN(f), zz, zz)
gate = sigmoid(Linear(concat(f,g)))
f = f + gate * g
f = f + FFN_event(LN(f))
```

这样每个事件重新得到全局上下文，但 gate 允许网络控制全局信息注入强度。

GlobalLatentBlock 返回更新后的事件特征和 latent。其 attention 不改变事件数量，不产生二维 feature map。

## 7. Temporal pooled feature 的形成

每个 stage 还把事件特征汇聚成 temporal tokens，供 future voxel prediction 使用。先把归一化时间 `\bar t∈[-1,1]` 分成 16 个 bin：

```text
bin_i = clamp(((t_norm + 1) * 0.5 * 16).long(), 0, 15)
```

每个时间 bin 计算：

```text
mean(event feature)
max(event feature)
log1p(event count)
```

拼接维度为：

```text
dim + dim + 1 = 2*dim+1
```

再通过：

```text
pool_proj: Linear(2*dim+1, dim)
```

得到：

```text
T_s: [B,16,dim]
```

最终 temporal memory 为：

```text
memory = concat(Z4, T4, dim=-1)
```

形状为：

```text
[B, latent_tokens + 16, 2*dim]
```

在当前 M 配置中为 `[B,80,128]`。它不经过二维 splat，而是供 TemporalSSLDecoder 的 cross-attention 使用。

## 8. 从事件特征产生二维空间特征

这是当前网络将稀疏事件变成二维特征的关键路径。

### 8.1 原始事件坐标

`SpatialPyramidNeck` 不预测坐标偏移，直接使用每个 visible 事件的原始像素坐标：

$$
q_i=(x_i,y_i).
$$

### 8.2 每个尺度的 forward splat

对 stage `s`，使用 `F_s` 经过独立 Linear 投影后的特征，按照：

```text
scale = 2, 4, 8, 16
q_s = (x,y) / scale
H_s = ceil(H / scale)
W_s = ceil(W / scale)
```

泼洒到二维网格。GEN1 M 的具体尺寸为：

| scale | feature map size |
|---:|---:|
| 2 | `120×152` |
| 4 | `60×76` |
| 8 | `30×38` |
| 16 | `15×19` |

双线性 forward splat 对每个事件最多贡献给相邻四个像素：

$$
w_{ir}=max(0,1-|r_x-q_{s,x}|)max(0,1-|r_y-q_{s,y}|).
$$

输出：

```text
sum    : [B, dim, H_s, W_s]
density: [B, 1, H_s, W_s]
hard   : [B, 1, H_s, W_s]
```

特征归一化：

$$
A_s=sum/(density+10^{-6}).
$$

密度门控：

$$
g_s=density/(density+0.25).
$$

低密度位置使用每层可学习的 `empty + scale` base feature；高密度位置使用 splat feature。之后把 `log1p(density)` 作为额外通道与 feature 拼接。

### 8.3 Mask 在二维特征上的作用

原始 splat 完成后，full-resolution patch mask 被插值到当前 scale，并通过 3×3 max-pool 膨胀。mask 区域：

```text
feature → mask_embedding[level]
density → 0
```

然后才进入：

```text
density Conv(dim+1,dim,1)
BasicStem(dim)
```

这一步保证空间 MAE 中的 masked 区域不会通过 CNN 的邻域混合泄露完整事件特征。

### 8.4 多尺度 CNN/FPN 融合

每个尺度先经过两层 residual BasicStem：

```text
Conv3×3 → GroupNorm(32) → GELU
Conv3×3 → GroupNorm(32)
residual add → GELU
```

然后从最粗尺度 `s=16` 向最细尺度 `s=2` 反向融合：

```text
z4 = stem(raw4)
z3 = fuse3(z3 + interpolate(z4))
z2 = fuse2(z2 + interpolate(z3))
z1 = fuse1(z1 + interpolate(z2))
```

最终保存为按尺度排列的二维 feature pyramid：

```text
pyramid[0] : [B, dim, H/2,  W/2]
pyramid[1] : [B, dim, H/4,  W/4]
pyramid[2] : [B, dim, H/8,  W/8]
pyramid[3] : [B, dim, H/16, W/16]
```

这就是当前模型由事件流产生的二维空间特征。它不是通过 DynamicImage 伪标签直接生成，而是由事件级 backbone feature、运动坐标、forward splat、density gate、mask 和多尺度 CNN/FPN 共同产生。

## 9. Spatial MAE 如何消费二维特征

`SpatialMAEDecoder` 接收：

```text
pyramid[0..3]
pyramid_masks[0..3]
patch_mask[B,15,19]
```

### 9.1 Masked query

对每个 masked patch：

```text
mask_token + patch 2D sine-cosine position
```

query 数量等于 masked patch 数量。由于每个样本都 mask 精确相同数量，batch 内 query shape 一致。

### 9.2 Deformable spatial attention

每层空间 decoder：

1. masked query self-attention；
2. 对每个尺度预测 `heads × levels × points × 2` offsets；
3. 对每个尺度的二维 feature map 进行 `grid_sample`；
4. 用 attention logits 对所有 level/point 做 softmax；
5. 用 validity mask 去除被 mask 或越界采样点；
6. output projection + FFN。

每个尺度输入先加二维 sine-cosine feature position 和 level embedding。`valid_masks` 为 `~pyramid_masks`，因此 decoder 不能把 masked 区域作为有效 memory 读取。

最终：

```text
LayerNorm → Linear(dim, 16×16)
```

只输出 masked patch 的 256 维标准化 DynamicImage prediction，交给 `SelfSupervisedCriterion` 计算 masked-only MSE。

## 10. Temporal SSL 如何消费事件/latent feature

Temporal decoder 不消费二维 pyramid，而是消费：

```text
Z4 + T4
```

对于每个未来体素 `(time_bin,y_bin,x_bin)`，生成 3D normalized coordinate query。query 加上：

```text
3D sine-cosine position
learnable query_content
learnable task_embedding
```

两层 TemporalDecoderLayer 顺序为：

```text
query self-attention
→ query-to-memory cross-attention
→ FFN
```

所有未来体素都生成 query，包括真实 target 为空的体素。输出 14 个统计量：

```text
positive/negative occupancy logits       2
positive/negative NB mean                2
positive/negative NB dispersion         2
positive/negative density                2
positive centroid dx,dy,dt               3
negative centroid dx,dy,dt               3
```

这些输出与 `losses/self_supervised.py::build_future_voxel_targets()` 生成的 hard count、trilinear density、centroid target 对齐。

## 11. 训练框架的一致性核对

当前网络数据流与自监督策略保持如下对应关系：

| 网络输入/输出 | 自监督策略中的作用 |
|---|---|
| `visible` events | 唯一进入 EventBackbone 的事件，防止 temporal target future 直接泄露 |
| `future` events | 只构造未来 voxel count/density/centroid target |
| `batch.events` full window | 当前实现用于 TESPEC DynamicImage image target |
| `F1..F4` | 空间金字塔的多尺度事件特征和 splat 输入 |
| `Z4,T4` | Temporal SSL Decoder memory |
| `pyramid[0..3]` | Spatial MAE 多尺度二维 memory |
| `patch_mask` | 在 splat 后、CNN/FPN 前屏蔽空间信息，同时确定 MAE query |
| `image_predictions` | masked normalized DynamicImage patch prediction |
| `voxel_predictions` | future voxel 的 14 维统计预测 |

几个语义边界必须保持一致：

1. **backbone 输入是 visible，不是完整窗口。** 完整窗口只保留在 trainer 中供伪标签构造使用。
2. **空间二维特征不是灰度图。** 其来源是事件 feature 的坐标 splat 和 FPN；DynamicImage 只是 image loss target。
3. **Spatial MAE target 当前来自完整窗口。** 因此空间任务同时包含空间补全和一部分 future 内容预测，不能描述成纯 visible-only inpainting。
4. **Temporal memory 不经过二维 splat。** 它直接由 latent token 与时间汇聚 token 送入 TemporalDecoder。
5. **DGA regularizer 只约束 DGA 采样。** 当前 loss 加入 `offset_magnitude` 和 `kernel_repulsion`。
6. **验证使用确定性中点 future split 和 seed=0 spatial mask。** 这样便于纵向比较，但不是对所有随机 mask 的无偏平均。

## 12. 精度、梯度与分布式边界

### 12.1 BF16/FP32

训练在 CUDA 上默认使用 BF16 autocast。以下内容保持 FP32 或显式转换到 FP32：

- normalized geometric coordinates；
- KD forest 距离和邻域权重；
- forward splat 的累加与 density；
- TESPEC DynamicImage state；
- voxel count/density/centroid 累积；
- Negative-Binomial 的 `log/lgamma`；
- loss 统计和 TensorBoard scalar。

普通 Linear、MHA、CNN 和 decoder activation 可以在 BF16 下执行。

### 12.2 梯度路径

空间任务的梯度路径为：

```text
masked patch MSE
→ SpatialMAEDecoder
→ pyramid deformable sampling
→ CNN/FPN
→ masked splat feature
→ forward splat event feature
→ SpatialPyramidNeck / EventBackbone
```

Temporal 任务的梯度路径为：

```text
voxel losses
→ TemporalSSLDecoder
→ Z4/T4 memory
→ GlobalLatentBlock
→ EventBackbone
```

因此 backbone 同时接受空间和时间任务梯度；空间 splat 路径直接向空间金字塔和 backbone 反传。

### 12.3 DDP 与 batch 隔离

`event_ptr` 和 per-sample loops 保证：

- DGA KD 查询不跨样本；
- GlobalLatent attention 不跨样本；
- forward splat 不跨样本；
- DynamicImage/voxel target 不跨样本。

DDP 通过 `DistributedSampler` 切分数据，并在日志和验证时 all-reduce 统计。checkpoint 保存 model、optimizer、scheduler、global step、完整配置和每个 rank 的 RNG。

## 13. 文件职责

| 文件 | 当前职责 |
|---|---|
| `data/event_dataset.py` | GEN1 `.dat` 解码、窗口索引、时间处理、增强 |
| `data/packed_batch.py` | packed events、`event_ptr`、窗口元数据 |
| `models/event_embedding.py` | 坐标 Fourier encoding + polarity embedding |
| `models/deformable_graph_attention.py` | KD 邻域、连续采样点、局部多头 attention |
| `models/latent_global_attention.py` | latent→event、latent self、event→latent attention |
| `models/event_backbone.py` | 四 stage 事件级 backbone 和 temporal pooling |
| `models/pyramid_neck.py` | 原始坐标 forward splat、density、mask、FPN |
| `models/spatial_mae.py` | masked 多尺度 deformable spatial decoder |
| `models/temporal_ssl.py` | future voxel query decoder |
| `models/ssl_model.py` | 组合 backbone、neck、两个 SSL decoder |
| `strategies/tespec.py` | DynamicImage target 和显示归一化 |
| `strategies/spatial_mae.py` | patch mask、patch 标准化和 MAE 可视化 |
| `losses/self_supervised.py` | future voxel target、四项时间损失和总损失 |
| `train_pretrain.py` | step curriculum、前向、反向、验证、TensorBoard、checkpoint |
| `ops/` | KD 查询、forward splat、CUDA dispatch 和 profiling |

## 14. 结构验证要求

修改网络后至少应检查：

1. 事件张量为 `[N,4]`，`event_ptr[-1]==N`；
2. 归一化坐标、DGA 邻域和 splat 的 batch 边界不串样本；
3. `F1..F4` 的事件数量始终等于 visible 事件数；
4. GEN1 M 的二维 feature map 尺寸为 `120×152、60×76、30×38、15×19`；
5. patch mask 是 `[B,15,19]`，空间 decoder 输出 masked patch 数量一致；
6. temporal memory 维度为 `[B,80,128]`（M 配置）；
7. voxel prediction 最后维度为 14；
8. 空间金字塔的所有参数参与优化器更新；
9. BF16 forward/backward 的 loss 和 gradient 均有限；
10. spatial/temporal 两条梯度路径都能到达 backbone；
11. 验证使用 `val/` 标签，且 iterator 跨调用持续覆盖验证数据；
12. checkpoint 可在同一结构下恢复 step、optimizer、scheduler 和 RNG。
