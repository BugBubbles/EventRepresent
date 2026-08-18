# Historical experiment configs

这些配置仅用于追溯 2026-08-18 之前的 random/pretrained、nonzero SSL、DPT-tail 等实验。

它们引用的是旧预训练协议、旧 checkpoint 路径以及旧 `backbone_m` 结构；当前 `train_pretrain.py` 与 `configs/backbone_m.yaml` 已经重构，因此**不保证这些历史 YAML 可以直接重新运行**。

当前正式入口请使用：

- `configs/pretrain_{s,m,l}.yaml`
- `configs/mvsec_depth_{s,m,l}.yaml`
- `configs/backbone_{s,m,l}.yaml`

需要复现实验时应先根据对应历史 checkpoint 恢复当时的 backbone/config，而不是直接把此目录下文件指向当前模型。
