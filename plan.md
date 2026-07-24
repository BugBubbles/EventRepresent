# 数据集路径
MVSEC 数据集：/home/temp/EBMV2026/mvsec
Cached的MVSEC数据集位于：/docker/chenbofei/datasets/mvsec_cache，可快速访问
GEN1 数据集：/home/temp/EBMV2026/gen1。读取 `.dat` 事件流使用 `data/event_dataset.py` 的独立内存映射加载器。

# 可参考工程路径
可参考TESPEC的合成图像生成代码，其工程路径位于：/home/chenbofei/Code/EventRepresent/TESPEC
可参考dst的栅格计数值自监督实现逻辑，其工程路径位于：/home/chenbofei/Code/EventRepresent/dst

# 执行计划
请你严格按照以下文档说明的内容，分步骤完成所有模型框架代码的构建以及训练数据集的加载。我需要你在GEN1数据集上完成预训练，在MVSEC数据集上完成深度估计的微调。但是，你现在不需要为我编写有关深度估计的代码，我仅需要你在GEN1上完成预训练即可，同时，你也不需要为我编写消融实验相关的内容，我只需要你完成模型搭建与自监督训练。

# 事件流描述器与自监督预训练实施计划

> 文档状态：实现基线 v1.0  
> 目标读者：负责实现、训练、测试和性能优化的工程 Agent  
> 核心原则：先实现可验证的稳定基线，再逐项开启可变形采样、运动偏移和多任务训练。

---

## 0. 文档目标

本计划用于实现一个以原始事件点为基本 token 的事件流描述器。模型由三部分组成：

1. **事件域 Backbone**：对输入事件点执行局部可变形图注意力和全局 latent 注意力，输出多阶段事件级特征。
2. **空间 Neck**：预测参考时间条件下的事件运动偏移，将多阶段事件特征前向泼洒到二维网格，并构建多尺度空间金字塔。
3. **自监督解码器**：
   - 时间分支根据可见事件预测被删除未来尾段的体素统计；
   - 空间分支根据金字塔特征重建 TESPEC 式伪灰度目标的被遮盖 patch。

所有首版参数均在本文中给出。未明确说明时，Agent 必须使用本文默认值，不得自行改变网络宽度、层数、损失形式或掩码策略。任何修改必须在配置文件中显式记录，并作为独立实验运行。

---

## 1. 固定设计决策

### 1.1 输入格式

单个样本的原始事件流：

```text
E: FloatTensor [N, 4]
E[:, 0] = x，范围 [0, W-1]
E[:, 1] = y，范围 [0, H-1]
E[:, 2] = t，单调非降，单位由数据集决定
E[:, 3] = p，取值 {-1, +1}
```

约束：

```text
N_min = 4096
N_max = 30000
```

当原始窗口事件数超过 `N_max` 时，优先缩短物理时间窗口，不使用随机下采样。只有数据集接口无法调整窗口时，才允许进行均匀时间分层采样，并保存采样率作为元数据。

### 1.2 批处理格式

禁止将不同样本 padding 到 `N_max`。使用 packed representation：

```text
coords_raw      [N_total, 3]
polarity        [N_total, 1]
event_ptr       [B + 1]       # 前缀和
window_t0       [B]
window_t1       [B]
sensor_hw       [B, 2]
```

其中：

```text
N_total = sum_b N_b
```

KD 树使用一组 packed KD-forest，每个样本一棵树。

### 1.3 默认模型规模

```yaml
model:
  embed_dim: 128
  num_local_layers: 12
  num_stages: 4
  local_layers_per_stage: 3
  num_heads: 8
  head_dim: 16
  ffn_ratio: 2.0
  dropout: 0.1
  attention_dropout: 0.0
  stochastic_depth_max: 0.1

local_sampling:
  num_sample_points_d: 8
  knn_neighbors_l: 8
  temporal_metric_scale: 1.0
  use_base_kernel_offsets: true

latent_global:
  num_latent_tokens: 64
  num_heads: 8
  latent_self_layers: 1
  ffn_ratio: 2.0

pyramid:
  num_levels: 4
  output_dim: 128
  scales: [2, 4, 8, 16]
```

阶段划分：

```text
Stage 1: Local Layers 1-3  -> Global Latent Block -> F_1
Stage 2: Local Layers 4-6  -> Global Latent Block -> F_2
Stage 3: Local Layers 7-9  -> Global Latent Block -> F_3
Stage 4: Local Layers 10-12 -> Global Latent Block -> F_4
```

首版统一使用：

```text
F_s: [N_total, 128], s = 1..4
```

不在 Backbone 内减少事件节点数量。事件节点下采样作为后续独立消融，不进入 v1.0。

---

## 2. 项目目录结构

Agent 必须按以下目录组织代码：

```text
project_root/
├── configs/
│   ├── backbone_v1.yaml
│   ├── pretrain_v1.yaml
│   └── dataset_<name>.yaml
├── data/
│   ├── event_dataset.py
│   ├── packed_batch.py
│   ├── temporal_mask.py
│   ├── voxel_targets.py
│   └── tespec_target.py
├── ops/
│   ├── kd_forest/
│   │   ├── kd_forest.cpp
│   │   ├── kd_forest_cuda.cu
│   │   └── bindings.py
│   ├── deformable_sampling/
│   │   ├── deform_sample.cpp
│   │   ├── deform_sample_cuda.cu
│   │   └── bindings.py
│   └── forward_splat/
│       ├── splat.cpp
│       ├── splat_cuda.cu
│       └── bindings.py
├── models/
│   ├── event_embedding.py
│   ├── deformable_graph_attention.py
│   ├── latent_global_attention.py
│   ├── event_backbone.py
│   ├── motion_neck.py
│   ├── pyramid_neck.py
│   ├── temporal_ssl_decoder.py
│   └── pyramid_ssl_decoder.py
├── losses/
│   ├── negative_binomial.py
│   ├── voxel_ssl_loss.py
│   ├── patch_mae_loss.py
│   └── deformation_regularization.py
├── trainers/
│   ├── pretrain_trainer.py
│   └── checkpointing.py
├── tests/
│   ├── test_kd_forest.py
│   ├── test_sampling_grad.py
│   ├── test_splat_mass.py
│   ├── test_mask_leakage.py
│   ├── test_nb_loss.py
│   └── test_end_to_end.py
└── train_pretrain.py
```

---

## 3. 数据预处理与坐标归一化

### 3.1 窗口定义

每个训练样本必须有固定的物理起止时间：

```text
t_0 = 样本窗口起始时间
t_1 = 样本窗口结束时间
T = t_1 - t_0
```

要求：

```text
T > 0
事件按 t 升序排列
```

若使用固定事件数窗口，仍必须保存实际物理时长 `T`。时间归一化始终使用预先确定的窗口边界 `t_0, t_1`，不得使用掩码后事件的最小或最大时间。

### 3.2 归一化公式

对每个事件：

\[
\bar{x}_i = 2\frac{x_i}{W-1}-1,
\]

\[
\bar{y}_i = 2\frac{y_i}{H-1}-1,
\]

\[
\bar{t}_i = 2\frac{t_i-t_0}{t_1-t_0}-1.
\]

KD 树坐标：

\[
\mathbf q_i=(\bar x_i,\bar y_i,\lambda_t\bar t_i),
\qquad \lambda_t=1.0.
\]

保存两套坐标：

```text
coords_norm [N, 3]  # KD-tree 与位置编码
coords_pixel [N, 3] # x、y 为像素，t 为原始时间；用于泼洒与目标生成
```

### 3.3 极性编码

极性保持为 `-1/+1`，同时建立一个两类 embedding：

```text
polarity_id = 0 if p == -1 else 1
polarity_embedding_dim = 16
```

---

## 4. 自监督尾段掩码生成

### 4.1 掩码形式

编码器只观察窗口前段，完整删除未来尾段：

\[
E_{\mathrm{visible}}=\{e_i:t_i\le t_c\},
\]

\[
E_{\mathrm{future}}=\{e_i:t_i>t_c\}.
\]

`KD-tree`、输入 embedding、局部邻域、全局 latent 和 Neck 输入全部只允许使用 `E_visible`。

### 4.2 未来段比例课程

定义：

\[
r_f=\frac{t_1-t_c}{t_1-t_0}.
\]

训练以完整迭代一轮数据集作为一个epoch，共计训练300个epoch

课程：

```text
epoch 0 - 10 :
  r_max = 0.20
epoch 10 - 150:
  r_max 线性从 0.20 墠长到 0.50
epoch 150 - 300:
  r_max = 0.50
```

每个样本实际采样：

```text
r_f ~ Uniform(0.10, r_max)
t_c = t_1 - r_f * (t_1 - t_0)
```

不得始终使用固定 50% 分界点。

### 4.3 有效样本检查

掩码后必须满足：

```text
visible_event_count >= 4096
future_event_count >= 512
```

若不满足：

1. 最多重新采样 `r_f` 5 次；
2. 仍不满足则丢弃该样本并从 DataLoader 补采。

### 4.4 防数据泄露要求

以下对象只能由 `E_visible` 生成：

- KD-tree；
- 近邻索引；
- 所有事件 token；
- 时间池化特征；
- 空间 Neck 的输入；
- 金字塔 visible tokens。

以下对象允许由完整事件流生成，但只能作为 loss target：

- 未来体素硬计数；
- 未来体素三线性密度；
- 未来体素质心；
- TESPEC 伪灰度目标。

---

## 5. 输入事件嵌入

### 5.1 Fourier 位置编码

对 `x_norm, y_norm, t_norm` 分别使用 8 个频率：

```text
frequencies = [1, 2, 4, 8, 16, 32, 64, 128] * pi
```

单个标量编码：

\[
\mathrm{PE}(a)=
[\sin(\omega_1a),\cos(\omega_1a),\ldots,
\sin(\omega_8a),\cos(\omega_8a)].
\]

每个坐标产生 16 维，三坐标共 48 维。

拼接：

```text
48-D coordinate PE
16-D polarity embedding
总计 64-D
```

投影 MLP：

```text
Linear(64, 128)
GELU
LayerNorm(128)
Linear(128, 128)
```

输出：

```text
F_0 [N_visible_total, 128]
```

### 5.2 初始化

- Linear：truncated normal，标准差 0.02；
- LayerNorm：weight=1，bias=0；
- polarity embedding：normal，标准差 0.02。

---

## 6. GPU Packed KD-Forest

### 6.1 构建时机

每个 forward 中，完成尾段删除后，只构建一次 KD-forest：

```text
KDTree(coords_norm_visible)
```

12 个 Local Layer 共用同一组树结构。每层仅改变查询坐标，不重建树。

### 6.2 数据布局

使用扁平 Structure-of-Arrays：

```text
left_child       int32 [M_total]
right_child      int32 [M_total]
parent           int32 [M_total]   # 可选，供无栈回溯
split_axis       uint8 [M_total]
split_value      float32 [M_total]
leaf_begin       int32 [M_total]
leaf_count       int16/int32 [M_total]
point_index      int32 [N_total]
tree_ptr         int32 [B+1]
root_index       int32 [B]
```

禁止使用设备指针连接节点。

### 6.3 构建参数

```yaml
kd_tree:
  leaf_capacity: 16
  max_depth: 32
  coordinate_dtype: float32
  index_dtype: int32
  layout: breadth_first
```

### 6.4 查询 API

```python
neighbor_idx, neighbor_dist2, valid_mask = kd_knn_query(
    tree,
    query_coords,       # [Q, 3]
    query_batch_ptr,
    k=8,
    max_radius=radius,
)
```

输出：

```text
neighbor_idx   [Q, 8] int32
neighbor_dist2 [Q, 8] float32
valid_mask     [Q, 8] bool
```

距离必须在 CUDA/PyTorch 可微路径中根据坐标重新计算。KD 算子返回的 `neighbor_dist2` 仅用于调试，不得直接作为最终核权重来源。

---

## 7. Deformable Graph Attention

### 7.1 阶段参数

每个阶段使用不同最大位移和支持半径。坐标均处于 `[-1, 1]` 归一化空间：

| Stage | 基础核半径 `r_base` | 最大残差偏移 `r_delta` | 查询支持半径 `r_support` | 核宽 `sigma` |
|---|---:|---:|---:|---:|
| 1 | 0.020 | 0.030 | 0.060 | 0.045 |
| 2 | 0.040 | 0.060 | 0.120 | 0.090 |
| 3 | 0.080 | 0.120 | 0.240 | 0.180 |
| 4 | 0.120 | 0.200 | 0.400 | 0.300 |

### 7.2 基础核点初始化

`d=8` 个基础核点使用三维立方体 8 个角：

```text
(-1,-1,-1), (-1,-1,+1), (-1,+1,-1), (-1,+1,+1),
(+1,-1,-1), (+1,-1,+1), (+1,+1,-1), (+1,+1,+1)
```

乘以当前阶段 `r_base`。

偏移头输出残差：

```text
LayerNorm(C)
Linear(C, C)
GELU
Linear(C, 3*d)
Tanh
```

最终采样位置：

\[
\mathbf a_{im}
=
\mathbf q_i+
\mathbf r_m^{(s)}+
\mathbf r_{\Delta}^{(s)}\odot
\tanh(\widehat{\Delta\mathbf q}_{im}).
\]

最后一层 Linear 的 weight 和 bias 初始化为 0，使初始采样点等于基础核点。

### 7.3 KNN 查询

每个节点产生 8 个查询点：

```text
query_coords [N, 8, 3] -> reshape [N*8, 3]
```

每个采样点查询 8 个近邻。超过当前 `r_support` 的邻居标记为无效。

### 7.4 KPConv 式连续影响函数

重新计算距离：

\[
d_{imj}=\left\|\mathbf q_j-\mathbf a_{im}\right\|_2.
\]

连续核：

\[
h_{imj}=\max\left(0,1-\frac{d_{imj}}{\sigma_s}\right).
\]

归一化：

\[
\beta_{imj}=
\frac{h_{imj}}{\sum_k h_{imk}+10^{-6}}.
\]

若：

\[
\sum_j h_{imj}<10^{-4},
\]

则该采样点使用全局共享的可学习空采样向量：

```text
empty_sample_embedding [128]
```

注意：空采样条件由“支持范围内无有效事件”决定，不由预测偏移幅值直接决定。

### 7.5 采样特征

先对所有节点一次性投影：

```text
K_all = Linear(F) [N, 128]
V_all = Linear(F) [N, 128]
```

对每个采样点：

\[
\widetilde K_{im}=\sum_j\beta_{imj}K_j,
\]

\[
\widetilde V_{im}=\sum_j\beta_{imj}V_j.
\]

禁止显式长期保存 `[N, d, l, C]` 的 K/V 张量。CUDA fused kernel 必须边读取邻居、边加权累计，只输出：

```text
sampled_K [N, d, C]
sampled_V [N, d, C]
```

### 7.6 相对位置编码

相对坐标：

\[
\mathbf r_{im}=\mathbf a_{im}-\mathbf q_i.
\]

编码：

```text
MLP_rel: Linear(3, 64) -> GELU -> Linear(64, 128)
```

将其作为 K/V 的加性位置项，并产生每头 attention bias：

```text
bias_rel: Linear(128, num_heads)
```

### 7.7 采样点注意力

当前节点作 Query，对 8 个采样特征作注意力：

```text
Q [N, heads, head_dim]
K [N, d, heads, head_dim]
V [N, d, heads, head_dim]
```

\[
\alpha_{imh}=
\operatorname{softmax}_{m}
\left(
\frac{Q_{ih}^{\top}K_{imh}}{\sqrt{16}}
+b_{imh}
\right).
\]

输出：

\[
O_i=\operatorname{Concat}_h
\sum_m\alpha_{imh}V_{imh}.
\]

### 7.8 Local Transformer Layer

使用 Pre-Norm：

```text
F = F + DropPath(DeformableGraphAttention(LayerNorm(F)))
F = F + DropPath(FFN(LayerNorm(F)))
```

FFN：

```text
Linear(128, 256)
GELU
Dropout(0.1)
Linear(256, 128)
```

DropPath 在 12 层中从 0 线性增至 0.1。

### 7.9 偏移正则

训练中加入：

1. 偏移幅值：

\[
\mathcal L_{\mathrm{offset-mag}}
=
\operatorname{mean}_{i,m}
\|\Delta\mathbf q_{im}\|_2^2.
\]

2. 核点排斥：

\[
\mathcal L_{\mathrm{rep}}
=
\operatorname{mean}_{i,m\ne n}
\max(0,r_{\min}-\|a_{im}-a_{in}\|_2)^2.
\]

默认：

```text
r_min = 0.5 * r_base(stage)
lambda_offset_mag = 1e-4
lambda_kernel_repulsion = 1e-4
```

---

## 8. 非对称全局 Latent Attention

### 8.1 Latent 初始化

```text
Z_0 [64, 128]
```

64 个 token 均为独立可学习参数，相当于唯一 identity embedding。首版不加入显式时空锚点。

每个样本拥有同一组参数副本，在 batch 中广播为：

```text
Z [B, 64, 128]
```

### 8.2 跨阶段状态

Latent 状态在 4 个阶段之间连续传递：

```text
Z_s = GlobalLatentBlock(F_local_s, Z_{s-1})
```

不得在每个阶段重新初始化为 `Z_0`。

### 8.3 三步注意力

#### 步骤 A：Latent 查询事件

```text
Q = Z
K = F
V = F
```

复杂度：`O(N*M*C)`。

#### 步骤 B：Latent 内自注意力

```text
Q = K = V = Z
```

只在 64 个 token 内计算。

#### 步骤 C：事件查询 Latent

```text
Q = F
K = Z
V = Z
```

结果作为事件特征修正项。

### 8.4 残差结构

```text
Z = Z + CrossAttn(LN(Z), LN(F), LN(F))
Z = Z + FFN(LN(Z))
Z = Z + SelfAttn(LN(Z))
Z = Z + FFN(LN(Z))
G = CrossAttn(LN(F), LN(Z), LN(Z))
F = F + sigmoid(Gate([F, G])) * G
F = F + FFN(LN(F))
```

Gate：

```text
Linear(256, 128) -> Sigmoid
```

### 8.5 阶段输出

每次全局块后记录：

```text
F_s [N_total, 128]
Z_s [B, 64, 128]
```

Backbone 最终输出结构：

```python
BackboneOutput(
    event_features=[F_1, F_2, F_3, F_4],
    latent_features=[Z_1, Z_2, Z_3, Z_4],
    visible_coords_pixel,
    visible_coords_norm,
    event_ptr,
)
```

---

## 9. 时间序列读取特征

虽然时间自监督解码器默认查询最终 latent `Z_4`，Backbone 仍必须提供显式时间池化输出，供下游时序任务使用。

### 9.1 时间桶

```text
num_temporal_pool_bins = 16
```

按完整窗口固定边界 `[t_0, t_1]` 分桶；未来桶在可见输入中为空。

### 9.2 池化

每个阶段每个时间桶计算：

- mean pooling；
- max pooling；
- `log(1 + count)`。

拼接后投影回 128 维：

```text
[mean(128), max(128), log_count(1)]
-> Linear(257, 128)
```

输出：

```text
T_s [B, 16, 128]
```

该模块是 Backbone readout，不替代事件级 `F_s`。

---

## 10. 运动偏移 Neck

### 10.1 参考时间

自监督预训练固定使用：

```text
t_ref = t_1
```

即完整窗口结束时刻，而非可见段结束时刻。

归一化时间差：

\[
\Delta\tau_i=
\operatorname{clip}
\left(
\frac{t_{ref}-t_i}{t_1-t_0},
0,
1.5
\right).
\]

### 10.2 运动头

输入最终事件特征 `F_4`：

```text
LayerNorm(128)
Linear(128, 128)
GELU
Linear(128, 64)
GELU
Linear(64, 2)
Tanh
```

最大整窗运动位移：

```text
motion_radius_px = 32.0
```

预测：

\[
(u_i,v_i)=32\cdot\tanh(\operatorname{MLP}(F_{4,i})).
\]

最终位移：

\[
\delta x_i=u_i\Delta\tau_i,
\qquad
\delta y_i=v_i\Delta\tau_i.
\]

运动坐标：

\[
x_i'=x_i+\delta x_i,
\qquad
y_i'=y_i+\delta y_i.
\]

### 10.3 初始化与冻结

运动头最后一层 weight、bias 初始化为 0。

训练：

```text
epoch 0 - 10:
  冻结 motion head 参数；输出严格为 0
epoch 50 以后:
  正常更新
```

## 11. 归一化前向泼洒

### 11.1 输出尺度

对 `s=1..4`：

```text
scale_s = [2, 4, 8, 16]
H_s = ceil(H / scale_s)
W_s = ceil(W / scale_s)
```

同一组运动坐标 `x',y'` 用于所有阶段，按对应尺度缩放：

\[
x_{i,s}'=x_i'/\mathrm{scale}_s,
\qquad
y_{i,s}'=y_i'/\mathrm{scale}_s.
\]

### 11.2 特征投影

每个阶段：

```text
F_s [N, 128]
Linear_s(128, 128)
```

### 11.3 双线性权重

每个事件向四个相邻像素贡献：

\[
w_{ir}=
\max(0,1-|r_x-x_{i,s}'|)
\max(0,1-|r_y-y_{i,s}'|).
\]

只写入合法网格坐标。

### 11.4 累加量

特征和：

\[
A_s(r)=\sum_i w_{ir}W_sF_{s,i}.
\]

权重质量：

\[
D_s(r)=\sum_i w_{ir}.
\]

硬事件计数仅用于监控，不用于归一化：

\[
C_s(r)=\sum_i\mathbf 1[w_{ir}>0].
\]

### 11.5 归一化

\[
\overline P_s(r)=
\frac{A_s(r)}{D_s(r)+10^{-6}}.
\]

禁止使用整数事件数 `C_s` 作为分母。

### 11.6 空嵌入软门控

每个尺度独立参数：

```text
empty_grid_embedding_s [128]
scale_embedding_s      [128]
```

门控：

\[
g_s(r)=\frac{D_s(r)}{D_s(r)+0.25}.
\]

输出：

\[
P_s^{raw}(r)
=
g_s(r)\overline P_s(r)
+[1-g_s(r)](E_{empty}^{(s)}+E_{scale}^{(s)}).
\]

附加密度通道：

```text
concat(P_raw_s, log1p(D_s)) -> Conv1x1(129, 128)
```

### 11.7 CUDA 接口

```python
feat_sum, weight_sum, hard_count = forward_splat_bilinear(
    features,          # [N, C]
    xy_warped,         # [N, 2]
    batch_ptr,
    output_hw,
)
```

要求：

- forward 支持 FP16/BF16 features，累加使用 FP32；
- backward 对 features 和 xy_warped 可微；
- weight_sum 使用 FP32；
- 边界外贡献直接忽略；
- 为保证可复现，提供 deterministic reduction 调试模式；正式训练允许 atomicAdd。

---

## 12. 二维金字塔构建

### 12.1 每尺度 ResNet Stem

每层 `P_raw_s` 输入两个 BasicBlock：

```text
Conv3x3(128,128), GroupNorm(32), GELU
Conv3x3(128,128), GroupNorm(32)
Residual + GELU
```

使用 GroupNorm，不使用 BatchNorm，以适应变长事件和较小 batch。

### 12.2 自顶向下融合

从 `s=4` 到 `s=1`：

```text
P_4 = ResStem(P_raw_4)
P_s = ResStem(P_raw_s) + BilinearUpsample(P_{s+1})
P_s = Conv3x3(P_s)
```

所有输出通道均为 128：

```text
P_1 [B,128,H/2,W/2]
P_2 [B,128,H/4,W/4]
P_3 [B,128,H/8,W/8]
P_4 [B,128,H/16,W/16]
```

---

## 13. 时间自监督目标生成

### 13.1 体素网格

默认空间体素大小：

```text
voxel_size_x = 16 pixels
voxel_size_y = 16 pixels
```

空间格数：

```text
X_v = ceil(W / 16)
Y_v = ceil(H / 16)
```

未来时间段划分：

```text
T_v = 8 future bins
```

未来体素总数：

```text
G = T_v * Y_v * X_v
```

所有空间位置和未来时间位置都必须生成查询，包括真实为空的体素。

### 13.2 硬整数计数

每个未来事件唯一分配到一个主体素：

```text
ix = floor(x / 16)
iy = floor(y / 16)
it = floor((t - t_c) / (t_1 - t_c) * T_v)
it clamp 到 [0, T_v-1]
```

分别统计：

```text
k_pos [T_v,Y_v,X_v] int32
k_neg [T_v,Y_v,X_v] int32
```

负二项 NLL 只能使用以上硬整数计数。

### 13.3 三线性连续密度

另外构建三线性质量：

```text
d_pos [T_v,Y_v,X_v] float32
d_neg [T_v,Y_v,X_v] float32
```

每个事件向相邻 8 个体素贡献三线性权重。此目标只用于 Smooth L1 辅助损失，不进入负二项 NLL。

### 13.4 体素内部质心

正负极性分别统计。对极性 `c` 且 `k_g^c>0`：

\[
\mu_g^c=
\frac{1}{k_g^c}
\sum_{i\in g,p_i=c}(x_i,y_i,t_i).
\]

转换为体素内部相对坐标：

\[
\delta x_g=
\frac{\mu_x-x_{center,g}}{16},
\]

\[
\delta y_g=
\frac{\mu_y-y_{center,g}}{16},
\]

\[
\delta t_g=
\frac{\mu_t-t_{center,g}}{(t_1-t_c)/T_v}.
\]

目标范围通常在 `[-0.5,0.5]`。

输出 target：

```text
centroid_pos [G,3]
centroid_neg [G,3]
centroid_valid_pos [G]
centroid_valid_neg [G]
```

---

## 14. 时间自监督解码器

### 14.1 查询 token

为全部未来体素构建查询：

```text
Q_future [B, G, 128]
```

查询内容由三部分相加：

- 3D 正弦余弦位置编码；
- 可学习 query content；
- polarity-neutral task embedding。

不得只为非空未来体素创建查询。

### 14.2 Memory

默认仅查询最终全局 latent：

```text
Memory = Z_4 [B,64,128]
```

不直接对全部事件 token 做全局交叉注意力。

### 14.3 解码器结构

```yaml
temporal_ssl_decoder:
  num_layers: 2
  embed_dim: 128
  num_heads: 8
  ffn_dim: 256
  dropout: 0.1
```

每层：

```text
Q = Q + SelfAttn(LN(Q))
Q = Q + CrossAttn(LN(Q), LN(Z_4), LN(Z_4))
Q = Q + FFN(LN(Q))
```

若 `G > 12000`，关闭 query self-attention，只保留窗口化 self-attention：

- 每个时间 bin 独立；
- 空间窗口 `8x8` 体素；
- shifted window 在第二层使用偏移 4。

### 14.4 输出头

每个体素输出：

```text
occ_logits_pos, occ_logits_neg  # 2
log_mu_pos, log_mu_neg          # 2
log_disp_pos, log_disp_neg      # 2
trilinear_density_pos/neg       # 2
centroid_pos                    # 3
centroid_neg                    # 3
总输出 14 维
```

参数化：

```text
mu = softplus(log_mu) + 1e-4
dispersion = softplus(log_disp) + 1e-4
```

训练时 clamp：

```text
mu <= 1e4
dispersion <= 1e4
```

---

## 15. 时间自监督损失

### 15.1 占用损失

正负极性分别定义：

```text
occupancy = 1[k > 0]
```

使用带正样本权重的 BCE：

```text
pos_weight = num_empty / max(num_nonempty, 1)
pos_weight clamp 到 [1, 20]
```

\[
\mathcal L_{occ}=\mathrm{BCE}_{pos}+\mathrm{BCE}_{neg}.
\]

### 15.2 条件负二项 NLL

仅在对应极性非空体素上计算。采用 mean/dispersion 参数化：

\[
\log p(k|\mu,r)=
\log\Gamma(k+r)-\log\Gamma(r)-\log\Gamma(k+1)
+r\log\frac{r}{r+\mu}
+k\log\frac{\mu}{r+\mu}.
\]

损失：

\[
\mathcal L_{NB}=-\operatorname{mean}_{k>0}\log p(k|\mu,r).
\]

正、负极性取平均。

### 15.3 三线性密度损失

\[
\mathcal L_{density}
=
\operatorname{SmoothL1}(\hat d^+,d^+)
+
\operatorname{SmoothL1}(\hat d^-,d^-).
\]

目标和预测先进行：

```text
log1p(value)
```

### 15.4 质心损失

只在对应极性 `k>0` 时计算：

\[
\mathcal L_{centroid}
=
\operatorname{MSE}(\hat\delta^+,\delta^+)
+
\operatorname{MSE}(\hat\delta^-,\delta^-).
\]

### 15.5 时间分支总损失

```text
L_time =
    1.0 * L_occ
  + 1.0 * L_NB
  + 0.25 * L_density
  + 2.0 * L_centroid
```

所有子损失必须分别按有效元素数归一化后再加权。

---

## 16. TESPEC 式伪灰度目标

### 16.1 目标数据

伪灰度目标使用完整未掩码事件流 `E_full` 构建，只作为监督，不进入 Backbone 输入。

### 16.2 时间分箱

将完整窗口划分为：

```text
pseudo_gray_bins = 16
Delta_t = (t_1 - t_0) / 16
```

每个 bin 构建 signed event accumulation：

\[
E_k(x,y)=n_k^+(x,y)-n_k^-(x,y).
\]

全局事件数：

\[
n_k=\sum_{x,y}[n_k^+(x,y)+n_k^-(x,y)].
\]

### 16.3 TESPEC 更新

初始化：

```text
L_0(x,y) = 0
```

每个 bin：

\[
L_k(x,y)=
\exp\left(
-\alpha\Delta t\frac{n_k}{N_0}
\right)L_{k-1}(x,y)
+C\,E_k(x,y).
\]

默认：

```text
alpha = 1.0
C = 1.0
N_0 = 5000
```

若数据分辨率和事件率与 1Mpx 数据差异较大，允许按训练集每 bin 事件数中位数调整 `N_0`：

```text
N_0 = median_bin_event_count
```

但首个实验必须保留 5000，并记录平均 `n_k/N_0`。

最终目标：

```text
I_target = L_16 [H,W]
```

将每个样本的 `I_target` 全局裁剪到 0.5% 与 99.5% 分位数，再线性归一化到 `[-1,1]`。

### 16.4 目标缓存

若数据增强不改变事件时间和空间坐标，可离线缓存伪灰度目标。若使用随机裁剪、翻转或旋转，必须先对事件做增强，再在线构建目标，确保严格对齐。

---

## 17. 金字塔空间掩码

### 17.1 掩码独立性

空间掩码必须独立于未来事件占用和伪灰度内容，不得根据被删除事件坐标生成。

### 17.2 基础 patch

默认以原图尺度定义：

```text
spatial_patch_size = 16 pixels
spatial_mask_ratio = 0.50
```

构建非重叠 patch 网格并随机遮盖 50%。

### 17.3 多尺度对齐

从同一张原图 mask 生成四尺度 mask：

```text
M_s = max_pool(M_full, kernel=scale_s, stride=scale_s)
```

只要某个粗尺度位置覆盖任一被遮盖原图像素，该 token 视为 masked。

### 17.4 掩码施加位置

为避免 CNN 特征泄露，必须在空间混合前施加：

1. 先完成 raw splat：`P_raw_s`；
2. 在进入 ResNet Stem 前，将 masked 位置替换为独立 `spatial_mask_embedding_s`；
3. masked 位置的 `D_s` 和 `log1p(D_s)` 置零；
4. 对 mask 膨胀 1 个网格像素，缓解双线性泼洒边界泄露；
5. 再进入每尺度 ResNet 和 FPN。

禁止在完整 ResNet/FPN 已经处理后，才简单删除 masked token。

### 17.5 运动头梯度

epoch 0-10 运动输出为零。
epoch 10 后，空间重建损失可以传入运动头，但受第 10.4 节正则约束。

---

## 18. 金字塔 MAE 解码器

### 18.1 Visible memory

每层 `P_s` 切分为 patch token。默认 patch 在各尺度取一个特征位置，不再做额外 patch pooling。

仅保留未遮盖位置：

```text
visible_tokens_s
```

为每个 token 加：

- 2D sine-cosine 位置编码；
- 唯一 pyramid level embedding；
- occupancy/density 投影。

### 18.2 Masked query

仅为被遮盖的 `P_1` patch 生成 query：

```text
Q_mask [B, num_masked_patches, 128]
```

query 包含：

- learnable mask content；
- 原图 patch 中心位置编码。

### 18.3 Deformable Transformer

默认：

```yaml
pyramid_ssl_decoder:
  num_layers: 4
  embed_dim: 128
  num_heads: 8
  num_feature_levels: 4
  num_sampling_points_per_head_per_level: 4
  ffn_dim: 256
  dropout: 0.1
```

每个 masked query 在每层、每头、每尺度预测 4 个采样位置，从可见金字塔特征中双线性采样。禁止对全部金字塔 token 做标准平方复杂度 self-attention。

### 18.4 输出

每个原图 patch 大小 `16x16`，输出：

```text
Linear(128, 16*16)
```

重建单通道伪灰度 patch。

---

## 19. Patch 归一化 MSE

对每个目标 patch：

\[
\widetilde I_p=
\frac{I_p-\mu_p}{\sqrt{\sigma_p^2+10^{-6}}}.
\]

预测目标同样对应标准化空间。损失只在 masked patch 上计算：

\[
\mathcal L_{img}=
\frac{1}{|\Omega|}
\sum_{p\in\Omega}
\|\hat I_p-\widetilde I_p\|_2^2.
\]

首版不加入 SSIM、感知损失或对抗损失。

---

## 20. 总损失

### 20.1 epoch 0-10

运动冻结：

```text
L_total =
    1.0 * L_time
  + 0.5 * L_img
```

### 20.2 epoch 10-50

逐步开启空间损失：

```text
lambda_img 从 0.5 线性增至 1.0
```

### 20.3 epoch 50 以后

```text
L_total =
    1.0 * L_time
  + 1.0 * L_img
  + 1e-4 * L_offset_mag
  + 1e-4 * L_kernel_repulsion
```

每 1000 step 记录各分支对 Backbone 最后一层参数梯度的余弦相似度：

\[
\rho=
\frac{\nabla L_{time}\cdot\nabla L_{img}}
{\|\nabla L_{time}\|\|\nabla L_{img}\|+10^{-8}}.
\]

若连续 5000 step 的滑动均值 `< -0.2`，不得自动更改网络；先生成诊断报告，之后运行独立动态权重实验。

---

## 21. 训练配置

### 21.1 优化器

```yaml
optimizer:
  name: AdamW
  lr: 2.0e-4
  betas: [0.9, 0.95]
  eps: 1.0e-8
  weight_decay: 0.05
```

不施加 weight decay：

- bias；
- LayerNorm/GroupNorm 参数；
- latent tokens；
- empty embeddings；
- position/scale embeddings。

### 21.2 学习率调度

```text
warmup_steps = 5000
总epochs = 300
warmup: linear 0 -> 2e-4
之后: cosine decay 到 1e-6
```

### 21.3 精度与梯度

```text
precision = BF16，硬件不支持时使用 FP16
gradient_clip_norm = 1.0
gradient_checkpointing = true（12个 local layers 和 global blocks）
```

KD-tree 坐标、距离、softmax 归一化、splat 权重累计和负二项 loss 强制使用 FP32。

### 21.4 Batch

默认有效 batch：

```text
effective_batch_size = 8
```

根据 GPU 显存调整 micro batch 和 gradient accumulation，但不得改变有效 batch。

样本按事件数分桶：

```text
[4096, 8000)
[8000, 16000)
[16000, 24000)
[24000, 30000]
```

每个 mini-batch 优先从同一桶取样，减少负载不均。

### 21.5 EMA

首版不开启 teacher 或模型 EMA。仅保存常规模型权重。

---

## 22. 数据增强

所有增强必须同时作用于输入事件和完整目标事件。

默认：

```text
horizontal_flip: p=0.5
spatial_crop_resize: 关闭（v1.0）
time_scale: Uniform(0.9, 1.1)
event_drop_visible_only: p=0.1，drop ratio Uniform(0,0.05)
polarity_flip: 关闭
coordinate_jitter: 关闭
```

时间缩放后重新计算时间戳和固定窗口边界，但保持事件顺序。

未来监督事件不得额外随机删除。

---

## 23. Checkpoint 与日志

### 23.1 Checkpoint

每 5000 step 保存：

- model；
- optimizer；
- scheduler；
- GradScaler（FP16 时）；
- 当前 step；
- 随机数状态；
- 配置文件完整副本。

保留：

```text
last.ckpt
best_time_loss.ckpt
best_image_loss.ckpt
best_joint_val.ckpt
```

### 23.2 必须记录的标量
所以日志请使用tensorboard一并记录

```text
loss/total
loss/time_occ
loss/time_nb
loss/time_density
loss/time_centroid
loss/image_mse
loss/offset_mag
loss/kernel_repulsion
stats/future_ratio
stats/visible_events
stats/future_events
stats/nonempty_voxel_ratio
stats/mean_pred_count
stats/mean_true_count
stats/motion_abs_mean
stats/motion_abs_max
stats/oob_ratio
stats/empty_sample_ratio_per_stage
stats/splat_occupied_ratio_per_level
stats/grad_cos_time_image
```

### 23.3 可视化

每 10000 step 保存固定验证样本：

- 原始可见事件图；
- 真实未来正/负计数图；
- 预测未来正/负计数图；
- 真实/预测体素质心；
- TESPEC 伪灰度目标；
- 空间 mask；
- 重建 patch；
- 运动位移矢量；
- 四层 splat density。

---

## 24. CUDA 与性能实施顺序

### Phase A：正确性原型

先使用 PyTorch/CPU 参考实现：

1. `torch.cdist` 或小样本 brute-force kNN；
2. PyTorch gather 实现连续核；
3. `scatter_add` 实现 forward splat；
4. 在 `N<=1024` 上通过数值测试。

### Phase B：CUDA KD-Forest

实现：

1. batched tree build；
2. fixed-k radius-constrained query；
3. 与 brute-force 最近邻结果比对；
4. 在随机坐标上要求前 8 近邻完全一致率 `>=99.99%`。

### Phase C：Fused sampling

融合：

```text
neighbor index read
coordinate distance recompute
KPConv weight
K/V gather
weighted reduction
```

只输出 `[N,d,C]`。

### Phase D：CUDA splat

实现 FP32 accumulation 和 coordinate backward。

### Phase E：Profiling

在 `N=30000, C=128, d=8, l=8, L=12` 上分别报告：

- KD build time；
- 每层 KD query time；
- fused sampling time；
- local attention time；
- latent block time；
- splat time；
- peak memory；
- backward time。

不得只报告总吞吐。

---

## 25. 单元测试与验收标准

### 25.1 坐标归一化

- 四角像素映射到 `(-1,-1)` 和 `(1,1)`；
- `t_0 -> -1`，`t_1 -> 1`；
- 掩码后时间归一化不改变。

### 25.2 KD-tree 防泄露

构造一个未来事件位于孤立空间区域的样本：

- 掩码后 KD-tree 节点数必须等于 visible 数；
- 查询结果不得返回未来事件索引；
- tree storage 中不得存在未来坐标。

### 25.3 采样偏移梯度

用 `N=64` 随机点：

- loss 对 offset head 的梯度范数必须 `>1e-8`；
- `l=1` 的退化配置仅作负例；
- 有效邻居变化前后不得出现 NaN。

### 25.4 空采样

查询点远离所有事件：

- `valid_mask` 全 false；
- 输出严格等于 `empty_sample_embedding`；
- 坐标梯度为 0 或有限值，不得 NaN。

### 25.5 Splat 质量守恒

全部事件位于合法范围且不考虑边界：

\[
\sum_rD_s(r)=N.
\]

容差：

```text
relative_error < 1e-5 (FP32 reference)
relative_error < 1e-3 (BF16/FP16 CUDA)
```

### 25.6 空网格

`D_s=0` 位置输出应为对应尺度的空嵌入与尺度编码组合，不得出现除零。

### 25.7 运动冻结

epoch 0-10：

```text
max(abs(u)) == 0
max(abs(v)) == 0
motion head grad is None or zero
```

### 25.8 负二项损失

- 合成 NB 数据上拟合均值和 dispersion；
- `k=0`、大计数和小 dispersion 不得 NaN；
- 三线性小数 target 若误传 NB loss，测试必须主动报错。

### 25.9 空体素查询

未来查询数量必须严格等于：

```text
B * T_v * Y_v * X_v
```

不能依赖真实非空体素数量。

### 25.10 空间 mask 防泄露

- mask 在读取未来占用前生成；
- mask 施加于 ResNet 前；
- 被 mask 的 raw splat feature 不得进入 visible memory；
- 多尺度 mask 必须由同一基础 mask 下采样。

### 25.11 小数据过拟合

使用 16 个样本训练：

- 2000 step 内总损失明显下降；
- NB 预测计数与真实计数相关系数 `>0.8`；
- masked patch MSE 可降至初始值 30% 以下；
- 不得出现运动全部跑出边界或所有事件聚集到单点。

---

## 26. 训练执行阶段

### Milestone 1：Backbone 无自监督目标

完成：

- embedding；
- KD-tree；
- Local DGA；
- Global latent；
- 输出形状验证。

验收：随机输入 forward/backward 无 NaN。

### Milestone 2：时间分支

完成：

- 尾段 mask；
- hard count；
- trilinear density；
- centroid；
- temporal decoder；
- hurdle NB loss。

先只训练 `L_time` 20k step，验证未来事件统计可学习。

### Milestone 3：Neck

完成：

- motion head，保持冻结；
- forward splat；
- empty gate；
- ResNet/FPN。

以零运动跑通所有尺度。

### Milestone 4：TESPEC 分支

完成：

- 伪灰度 target；
- independent spatial mask；
- Deformable decoder；
- normalized patch MSE。

先冻结 Backbone，仅验证 decoder 能在固定特征上过拟合小样本。

### Milestone 5：联合训练

按第 20、21 节正式训练 300 epoch。

### Milestone 6：运动解冻

确认 epoch 10 后：

- 位移从 0 平滑增长；
- OOB ratio 保持 `<5%`；
- density entropy 不发生灾难性下降；
- image loss 下降不是仅由极大位移导致。

---

## 27. 首轮消融矩阵

完成基线后，按顺序运行，禁止并行一次修改多个变量。

### 27.1 局部采样

1. 固定 kNN，无偏移；
2. 可变形偏移 + KPConv 核；
3. `l=4/8/16`；
4. `d=4/8/16`；
5. 无空采样嵌入。

### 27.2 全局模块

1. 无全局 latent；
2. `M=32/64/128`；
3. latent 每阶段重置 vs 递归状态；
4. 无 latent self-attention。

### 27.3 运动与 Neck

1. 永久零运动；
2. 20k 解冻；
3. 无平滑正则；
4. 无空嵌入；
5. sum splat vs normalized splat。

### 27.4 自监督

1. 仅时间分支；
2. 仅图像分支；
3. 联合分支；
4. 固定未来比率 vs 课程；
5. NB vs Poisson；
6. 无 density 辅助；
7. 单帧 TESPEC vs 4 个时间锚点。

---

## 28. 常见失败模式与处理

### 28.1 Offset head 梯度过小

检查：

- 是否错误使用 KD 返回距离参与权重；
- 是否 `l=1`；
- KPConv 核是否全部为 0；
- offset 是否被 `detach`；
- 权重是否过早 one-hot。

处理：增大 `sigma`，确认距离在可微张量运算中重算。

### 28.2 所有采样点聚集

检查 `kernel_repulsion`；可将权重从 `1e-4` 增至 `1e-3`。

### 28.3 未来计数全预测为零

检查：

- 空体素比例；
- occupancy pos_weight；
- NB 是否只在非空体素计算；
- future ratio 是否过大。

### 28.4 NB loss 爆炸

检查：

- 是否误用 fractional trilinear target；
- `mu/r` 是否未 clamp；
- 大计数是否未使用 FP32；
- `loggamma` 是否使用稳定实现。

### 28.5 伪灰度目标全黑或饱和

检查：

- 极性符号；
- `N_0`；
- 时间 bin；
- 分位数裁剪；
- `E_k` 是否使用 signed accumulation。

### 28.6 运动偏移塌缩

表现：事件全部集中、密度熵显著降低。

处理：

- 恢复最近 checkpoint；
- 将 motion learning rate 乘 0.1；
- 提高 smooth/mag regularization；
- 延长冻结期；
- 将 `motion_radius_px` 从 32 降至 16。

### 28.7 图像损失下降但时间损失恶化

记录梯度余弦。先将 `lambda_img` 从 1.0 降至 0.5，不立即改网络结构。

---

## 29. 下游接口

预训练完成后丢弃两个 SSL decoder。保留：

```text
EventBackbone
MotionPyramidNeck（可选）
```

### 29.1 时间任务

输入：

```text
T_s 或 Z_4
```

建议先冻结 Backbone 训练 head，再进行部分微调。

### 29.2 空间任务

输入：

```text
P_1, P_2, P_3, P_4
```

迁移必须报告三种设置：

1. Backbone frozen，训练 Neck+Head；
2. 仅解冻 Stage 4 + latent + Neck+Head；
3. 全模型小学习率微调。

不得只报告 frozen 结果并断言 Backbone 不需要微调。

---

## 30. 最终交付物

Agent 完成任务后必须交付：

1. 可运行代码和完整配置；
2. CUDA op 的 CPU reference 与单元测试；
3. 400k 训练日志；
4. 关键可视化；
5. 显存与速度 profiling；
6. 基线与首轮消融表；
7. 防数据泄露检查报告；
8. 下游 frozen/partial/full 三种迁移结果。

---

## 31. 参考工作

实现概念主要对应以下工作方向：

- KPConv: Flexible and Deformable Convolution for Point Clouds，ICCV 2019。
- Deformable DETR: Deformable Transformers for End-to-End Object Detection，ICLR 2021。
- Perceiver / Set Transformer：利用 latent 或 inducing token 降低全局集合交互复杂度。
- EventMG: Efficient Multilevel Mamba-Graph Learning for Spatiotemporal Event Representation，NeurIPS 2025。
- TESPEC: Temporally-Enhanced Self-Supervised Pretraining for Event Cameras，arXiv:2508.00913。
- Masked Autoencoders Are Scalable Vision Learners，CVPR 2022。

本文所述运动偏移和前向泼洒为面向当前架构的扩展实现，不应描述为对 EventMG 或 TESPEC 的逐模块复现。

---

## 32. 默认配置汇总

```yaml
input:
  min_events: 4096
  max_events: 30000
  packed_batch: true

backbone:
  dim: 128
  layers: 12
  stages: 4
  layers_per_stage: 3
  heads: 8
  ffn_ratio: 2.0
  dropout: 0.1
  drop_path_max: 0.1

sampling:
  d: 8
  l: 8
  temporal_metric_scale: 1.0
  base_radius: [0.02, 0.04, 0.08, 0.12]
  delta_radius: [0.03, 0.06, 0.12, 0.20]
  support_radius: [0.06, 0.12, 0.24, 0.40]
  sigma: [0.045, 0.09, 0.18, 0.30]

latent:
  tokens: 64
  heads: 8
  self_layers: 1

motion:
  radius_px: 32
  freeze_epochs: 10

pyramid:
  levels: 4
  scales: [2, 4, 8, 16]
  channels: 128
  empty_gate_tau: 0.25

future_ssl:
  spatial_voxel_px: 16
  time_bins: 8
  min_future_ratio: 0.10
  max_future_ratio_final: 0.50
  temporal_decoder_layers: 2

image_ssl:
  tespec_bins: 16
  tespec_alpha: 1.0
  tespec_C: 1.0
  tespec_N0: 5000
  patch_size: 16
  mask_ratio: 0.50
  deform_decoder_layers: 4
  sampling_points_per_head_level: 4

training:
  total_epochs: 300
  effective_batch_size: 8
  optimizer: AdamW
  lr: 2.0e-4
  betas: [0.9, 0.95]
  weight_decay: 0.05
  warmup_steps: 5000
  min_lr: 1.0e-6
  precision: bf16
  grad_clip: 1.0
```
