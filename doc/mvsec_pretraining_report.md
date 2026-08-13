# MVSEC 深度估计预训练迁移实验综合报告

更新时间：2026-08-13

## 1. 结论摘要

当前 Stage3 的 12/12 组实验均已完成，Tail2–5 现在都具备 Random、原始 SSL 和新 nonzero SSL 三方严格基线。

主要结论：

1. 新 `nonzero_ssl` 不是无效预训练。限制 DPT 到 Tail2/3 时，它相对随机 encoder 的最佳 RMSE 分别提升 3.82% 和 2.48%，相对原始 SSL 分别提升 3.28% 和 0.38%。
2. 新方法的优势不随 DPT 可训练范围增加而扩大。Tail4/5 时原始 SSL 的 RMSE 分别比新 SSL 好 1.28% 和 1.62%；原始 SSL Tail5 达到当前全局最佳 RMSE 7.3184，相对 Random Tail5 明确提升 2.90%。
3. 新 SSL 更像“容易被浅层头读取的特征”，而不是具有更高可适配上限的特征。其最佳点为 Tail3，继续开放 DPT 并没有提高 RMSE。
4. 原始 SSL 的迁移能力随 Tail2 -> Tail5 持续增强，说明它需要更强下游适配，但适配后的绝对 RMSE 上限目前更高。
5. 三种 encoder 权重均数值有限，冻结状态正确，没有权重崩塌或意外更新。主要问题是空间特征同质化、几何梯度学习不足、MVSEC 训练/验证域偏移、Tail5 强烈的早期过拟合，以及目前仍只有单随机种子。

当前推荐：若追求最低 RMSE，使用 `pretrain_m_tail5/best.ckpt`；若更重视 SiLog、AbsRel 和 Delta 指标及更少可训练参数，使用 `nonzero_ssl_tail3/best.ckpt`。

## 2. 实验设置与可比性

Stage3 固定：

- MVSEC 训练：`outdoor_day2`；验证：`outdoor_day1` 和三个 night 序列；
- 20 ms 事件窗，最大 30,000 事件；
- 相同随机 DPT、adapter 初始化、数据顺序、优化器、BF16 和 10 epoch；
- backbone 与 neck 冻结，adapter 始终训练；
- Tail2/3/4/5 分别开放 36,929 / 331,969 / 922,049 / 3,347,137 个 DPT 参数；
- RMSE 与 SiLog 使用全验证集精确累积。

Encoder 变量：

- `random_m`：随机 backbone + 随机 neck；
- `pretrain_m`：原始 SSL backbone + 迁移后的历史 neck；
- `nonzero_ssl`：新多尺度、多帧、非零掩码 SSL backbone + neck。

原始 neck 迁移会复用同构参数，删除已经从架构中移除的 motion 分支，并将新增 RMSNorm scale 初始化为 1。因此“新旧 SSL”的差异同时包含训练目标和 neck 代际差异，不能全部归因于 nonzero/focal loss。

## 3. Stage3 最佳结果

| Encoder | Tail | 最佳 epoch | RMSE ↓ | SiLog ↓ | AbsRel ↓ | Delta1 ↑ | Delta2 ↑ | Delta3 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random | 2 | 8 | 7.6771 | 42.5372 | 0.3843 | 0.5438 | 0.7553 | 0.8723 |
| 原始 SSL | 2 | 8 | 7.6344 | 42.1038 | 0.3994 | 0.5582 | 0.7538 | 0.8689 |
| 新 nonzero SSL | 2 | 5 | **7.3842** | **40.9921** | **0.3640** | **0.5572** | **0.7671** | **0.8843** |
| Random | 3 | 9 | 7.5713 | 41.7225 | 0.3714 | 0.5570 | 0.7648 | 0.8797 |
| 原始 SSL | 3 | 8 | 7.4118 | 41.5490 | 0.3732 | 0.5604 | 0.7626 | 0.8786 |
| 新 nonzero SSL | 3 | 5 | **7.3836** | **40.2387** | **0.3469** | **0.5710** | **0.7771** | **0.8910** |
| Random | 4 | 9 | 7.5516 | 41.4393 | 0.3634 | 0.5600 | 0.7669 | 0.8821 |
| 原始 SSL | 4 | 9 | **7.3521** | **41.1520** | **0.3583** | **0.5633** | **0.7681** | **0.8840** |
| 新 nonzero SSL | 4 | 2 | 7.4460 | 41.1953 | 0.3896 | 0.5491 | 0.7599 | 0.8776 |
| Random | 5 | 1 | 7.5370 | 41.5891 | **0.3560** | 0.5501 | 0.7641 | 0.8825 |
| 原始 SSL | 5 | 1 | **7.3184** | 41.1058 | 0.3819 | 0.5596 | 0.7612 | 0.8772 |
| 新 nonzero SSL | 5 | 5 | 7.4369 | **40.6474** | **0.3439** | **0.5680** | **0.7784** | **0.8910** |

注意：表中同一行的指标取自“RMSE 最佳 epoch”，不是每项指标各自的最优值。

### 3.1 相对提升

| Tail | 原始 SSL 相对 Random RMSE | 新 SSL 相对 Random RMSE | 新 SSL 相对原始 SSL RMSE |
|---:|---:|---:|---:|
| 2 | +0.56% | **+3.82%** | **+3.28%** |
| 3 | +2.11% | **+2.48%** | **+0.38%** |
| 4 | **+2.64%** | +1.40% | -1.28% |
| 5 | **+2.90%** | +1.33% | -1.62% |

新 SSL 的收益集中在低容量下游头；原始 SSL 则随着开放更多 DPT 层持续改善。补齐 Random Tail5 后，原始 SSL Tail5 相对同容量随机基线的提升已经成立，但仍需多随机种子判断稳定性。

## 4. 收敛与过拟合

最佳点及最终回退：

| 实验 | 最佳 epoch | 最佳 RMSE | Epoch10 RMSE | 回退 |
|---|---:|---:|---:|---:|
| nonzero Tail2 | 5 | 7.3842 | 7.3901 | 0.08% |
| nonzero Tail3 | 5 | 7.3836 | 7.6069 | 3.02% |
| nonzero Tail4 | 2 | 7.4460 | 7.6339 | 2.52% |
| nonzero Tail5 | 5 | 7.4369 | 7.6559 | 2.94% |
| Random Tail5 | 1 | 7.5370 | 7.6586 | 1.61% |
| 原始 Tail2 | 8 | 7.6344 | 7.6841 | 0.65% |
| 原始 Tail3 | 8 | 7.4118 | 7.4545 | 0.58% |
| 原始 Tail4 | 9 | 7.3521 | 7.4291 | 1.05% |
| 原始 Tail5 | 1 | 7.3184 | 7.5495 | 3.16% |
Tail2 最稳定但适配能力有限；Tail3 是新 SSL 的最佳折中；原始 Tail4 比 Tail5 稳定。三种 Tail5 均在早期达到最佳：Random/原始 SSL 为 epoch1，新 SSL 为 epoch5，说明大尾层显著加剧早期过拟合。Random Tail5 训练总损失从 7.47 持续降至 6.15，但验证 RMSE 从 epoch1 的 7.5370 后最高恶化到 8.1853，验证变化不是训练未收敛，而是泛化下降。

所有组的训练 L1 都明显下降，但梯度 L1 下降很少。例如 nonzero Tail3：训练 L1 约从 4.57 降至 3.21，梯度 L1 仅从 3.42 降至 3.37。说明下游仍主要拟合深度值/场景尺度，深度边缘和局部几何学习不足。

## 5. 权重与特征检查

### 5.1 权重健康度

所有最佳检查点：

- backbone/neck 保持冻结且跨 tail 数值一致；
- 所有参数均 finite；
- optimizer 只包含 adapter 与指定 DPT tail；
- 没有特征幅度爆炸或训练崩塌证据。

### 5.2 固定 MVSEC day/night 样本的特征统计

以下为 4 个 day1 + 4 个 night1 固定样本的平均值。RMSNorm 使随机和迁移后原始 neck 的各层 RMS 为 1；新 SSL 学到的 RMSNorm scale 使幅度逐层下降。

| Encoder | 层 | RMS day/night | 有效秩 day/night | 空间余弦 day/night |
|---|---:|---:|---:|---:|
| Random | P2 | 1.00 / 1.00 | 43.85 / 46.35 | 0.298 / 0.318 |
| Random | P4 | 1.00 / 1.00 | 43.15 / 46.31 | 0.296 / 0.336 |
| Random | P8 | 1.00 / 1.00 | 43.11 / 46.39 | 0.396 / 0.447 |
| Random | P16 | 1.00 / 1.00 | 43.42 / 44.54 | 0.328 / 0.363 |
| 原始 SSL | P2 | 1.00 / 1.00 | 43.92 / 45.37 | 0.359 / 0.328 |
| 原始 SSL | P4 | 1.00 / 1.00 | 30.91 / 32.23 | 0.324 / 0.321 |
| 原始 SSL | P8 | 1.00 / 1.00 | 18.69 / 19.03 | 0.565 / 0.574 |
| 原始 SSL | P16 | 1.00 / 1.00 | 13.63 / 13.56 | 0.738 / 0.742 |
| 新 nonzero SSL | P2 | 0.970 / 0.970 | 21.49 / 22.16 | 0.733 / 0.778 |
| 新 nonzero SSL | P4 | 0.702 / 0.702 | 22.78 / 23.46 | 0.743 / 0.788 |
| 新 nonzero SSL | P8 | 0.678 / 0.678 | 23.72 / 25.75 | 0.842 / 0.891 |
| 新 nonzero SSL | P16 | 0.650 / 0.650 | 29.29 / 28.18 | 0.577 / 0.659 |

解释：

- 新 SSL 没有尺度漂移，但学到了逐层不同的固定幅度；adapter 必须同时校准域与尺度。
- 新 SSL 的 P2/P4/P8 空间余弦显著偏高，空间位置之间更相似，说明细节特征同质化；P8 最严重。
- 原始 SSL 的浅层 P2/P4 区分度较好，但深层 P8/P16 有效秩下降；它可能保留了更多浅层几何，随后通过 Tail4/5 完成深层适配。
- 新 SSL 的 P16 有效秩高于原始 SSL，但浅中层空间同质化限制了像素级深度边缘。
- night 样本通常具有更高密度覆盖，且新 SSL 的空间余弦进一步升高，提示事件密度/占用驱动的域偏移。

这些证据与预训练阶段发现的 occupancy 高召回、低 precision、空间膨胀一致：模型容易判断“有事件的区域”，但边缘与非零值结构不够精确。

## 6. 与 Stage1/Stage2 及历史微调的关系

- Stage2 完整 DPT（约 35.3M 可训练参数）中，Random 最佳全局 RMSE 7.3700，原始 SSL 7.4096，新 SSL 7.4585。大容量 DPT 会覆盖 encoder 差异并快速过拟合。
- Stage3 限制 DPT 后，新 SSL 在 Tail2/3 显著超过 Random，证明它包含可迁移信息；原始 SSL 在 Tail4/5 达到更低 RMSE，证明其适配上限更高。
- 旧 Stage1 和 adapter-only 日志使用历史“batch RMSE/SiLog 再平均”口径，数值会低估全局误差，不能与 Stage2/3 直接按绝对值排序。已重算的新 SSL adapter-only 最佳全局 RMSE 为 7.3469，而不是旧日志的 7.2301。
- 当前真正可比的最佳全局 RMSE 排名为：原始 SSL Tail5 7.3184、原始 SSL Tail4 7.3521、Stage2 Random 7.3700、新 SSL Tail3 7.3836、新 SSL Tail5 7.4369、Random Tail5 7.5370。
- 补齐 Random Tail5 后，原始 SSL Tail5 相对 Random Tail5 的单种子提升为 2.90%，新 SSL Tail5 的提升为 1.33%。不过原始 Tail5 的最佳值出现在 epoch1，且仍只有一个种子，因此提升幅度与稳定性需要配对多种子复现。

## 7. 现存主要问题

1. **单随机种子。** 虽然原始 Tail5 相对 Random Tail5 已有 2.90% 优势，但原始 Tail5 对原始 Tail4仅提升 0.46%，新 Tail3 对新 Tail2 仅提升 0.009%；候选之间的细粒度排序仍可能受随机波动影响。
2. **Tail5 早期过拟合。** Random 和原始 SSL 均在 epoch1 最佳，新 SSL 在 epoch5 最佳；训练损失继续下降时验证集明显回退，必须使用 early stopping 和更低 DPT 学习率。
3. **按聚合验证集选模型。** day/night 和不同序列可能互相抵消；目前不知道提升来自哪一个域。
4. **新 SSL 浅中层空间同质化。** P2/P4/P8 空间余弦过高，可能由 occupancy focal 权重、目标平滑和多层加权造成。
5. **几何梯度学习不足。** 训练梯度 L1 基本停滞，预训练和下游都没有充分强化边缘。
6. **新旧 neck 代际混杂。** 原始 RMSNorm 是迁移时恒等初始化，新 RMSNorm 是预训练所得；目标改动与结构改动没有完全解耦。
7. **训练/验证域偏移。** 仅用 outdoor_day2 训练、day1+night 验证，模型容易学习序列特定尺度和事件密度。
8. **RMSE 与相对指标冲突。** 原始 Tail5 RMSE 最好，但新 Tail3/5 的 SiLog、AbsRel、Delta 指标明显更好。单一 RMSE 不能完整代表几何质量。

## 8. 下一步实验方案（按优先级）

### P0：验证提升的统计可靠性

#### A. 三随机种子复现四个候选

优先复现最有信息量的 4 个配置，而不是全部 12 组：

- Random Tail5；
- 原始 SSL Tail4；
- 原始 SSL Tail5；
- 新 SSL Tail3。

推荐种子：3407、3408、3409；当前 3407 已完成，只需新增 3408、3409。同步改变训练 seed、adapter seed 和 DPT seed，encoder 权重保持固定。报告 mean ± std，并计算每个 seed 下原始/新 SSL 相对 Random 的配对差值。判定标准：RMSE 平均提升至少 1%，且 3/3 种子方向一致，才称为可靠提升。

### P1：定位新 SSL 的性能瓶颈

#### B. 分序列验证

为 outdoor_day1、night1、night2、night3 分别累计六项指标，并记录每个序列有效像素数。优先评估四个候选最佳权重。若新 SSL 只在 night 提升，说明 occupancy/事件密度适配是主因；若 day/night 都提升但 RMSE 较差，说明绝对尺度是主因。

#### C. 解耦 neck 与 backbone

运行 2×2 组合，DPT 固定 Tail3：

- 原始 backbone + 原始迁移 neck；
- 原始 backbone + 新 neck；
- 新 backbone + 原始迁移 neck；
- 新 backbone + 新 neck。

这样可判断提升/退化来自 backbone 还是 neck/RMSNorm。仅在结构同维且严格加载时执行，不允许静默随机参数。

#### D. 固定或重置 RMSNorm scale

对新 SSL Tail3 增加两个只读/微调对照：

- 加载新 encoder 后把四层 RMSNorm scale 重置为 1；
- 保留预训练 scale（当前基线）。

如果重置后 Tail4/5 改善，说明逐层幅度接口妨碍 DPT；若无变化，主因是空间同质化而非幅度。

### P2：改进预训练，而不是继续增加下游容量

#### F. 降低 occupancy 对空间损失的支配

当前证据显示 occupancy 学得快，但空间余弦过高。建议先做最小消融：保持现有目标不变，仅将 occupancy focal 项权重降低到当前的 0.5 和 0.25 两档，并相应提高非零 pixel/gradient 的归一化贡献，使每层数值+梯度合计与 occupancy 量级接近。不要引入新自监督目标。

监控重点：

- P2/P4/P8 空间余弦应下降；
- 非零位置数值和梯度误差应优于零预测基线；
- occupancy precision 提升，同时 recall 不显著坍塌；
- Tail3 深度 RMSE/SiLog 是否同步改善。

#### G. 改进非零梯度掩码

梯度损失应只在梯度边两端至少一端为非零目标、且属于 masked 区域时计算，并按每图/每尺度有效边数归一化。避免大量平坦边缘继续稀释几何监督。先通过合成稀疏图测试零区域不产生梯度贡献。

#### H. 重新平衡多尺度权重

基于当前特征，优先提高 P2/P4 的非零 pixel/gradient 权重、降低 P8 occupancy 权重；P8 空间余弦最高（day 0.842、night 0.891），最需要减少占用驱动的同质化。保持目标种类不变，仅调整层级权重。

### P3：改善 MVSEC 微调泛化

#### I. 使用 early stopping

- 新 SSL Tail3：建议 patience 2，最佳通常在 epoch5；
- 原始 Tail4：可训练到 epoch9；
- 原始 Tail5：patience 2，当前最佳在 epoch1。

保存 RMSE-best 与 SiLog-best 两份权重，因为二者不总一致。

#### J. 降低尾层学习率并使用分组 LR

adapter 与 DPT tail 不应使用完全相同 LR。建议：

- adapter：1e-4；
- DPT tail：2e-5 或 3e-5；
- weight decay 保持一致；
- 先在原始 Tail5、新 Tail3 上测试。

该设置可减少早期破坏预训练特征和 epoch1 后回退。

#### K. 分层解冻而非进一步扩大 tail

若需要提升上限，先训练 adapter 1–2 epoch，再开放选定 tail；不要从 step0 同时训练。比较当前联合训练与两阶段训练，保持总 optimizer step 相同。

## 9. 明确的停止/继续标准

下一轮预训练修改只有同时满足以下条件才值得扩大训练：

1. 固定特征样本上 P2/P4/P8 空间余弦较当前下降至少 0.05；
2. 非零数值与梯度恢复均优于零预测基线；
3. 三种子 Tail3 全局 RMSE 平均优于 Random Tail3 至少 1%；
4. SiLog/AbsRel 不因 RMSE 改善而系统退化；
5. day/night 至少三个验证序列方向一致。

若只改善 occupancy loss 或训练重建 loss，而上述条件不满足，不应继续扩大预训练步数。

## 10. 推荐权重

- 最低 RMSE：`stage3_logs/pretrain_m_tail5/best.ckpt`，RMSE 7.3184；需多种子复现。
- 更稳健的原始 SSL：`stage3_logs/pretrain_m_tail4/best.ckpt`，RMSE 7.3521，最佳在 epoch9。
- 新 SSL 最佳折中：`stage3_logs/nonzero_ssl_tail3/best.ckpt`，RMSE 7.3836、SiLog 40.2387、AbsRel 0.3469、Delta1 0.5710；仅约 1.45M 可训练参数。
- 不建议：新 SSL Tail4/5；增加 DPT 容量未带来 RMSE 收益且回退更明显。

## 11. 数据来源

- `stage3_logs/*/events.out.tfevents.*`：训练与验证曲线；
- `stage3_logs/*/best.ckpt`：最佳权重、内嵌配置与验证指标；
- `stage2_logs/*`：完整 DPT 严格对照；
- 固定 MVSEC 特征检查：outdoor_day1 与 outdoor_night1 各 4 个时间点，共 8 个样本；
- 所有 Stage3 RMSE/SiLog 均采用全验证集累计口径。
