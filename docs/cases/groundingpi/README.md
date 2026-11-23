# GroundingPI 训练与定位验证

本机已通过 FlorenceForge 的 `groundingpi` 后端加载 GroundingPI 权重，完成图像定位、一次 LoRA 训练和重载复测。使用上次归档的 192 张双任务训练图，batch 1、梯度累积 4、48 次更新、种子 314159。LoRA rank 8、alpha 16，训练 2,949,120 个参数，AdamW 学习率 0.0002。每个任务有 128 张 COCO val2017 留出图，正负各 64 张。

| 共同有效的留出图 | 基座 F1 | LoRA F1 | 基座召回 | LoRA 召回 | 负图误报基座 → LoRA |
|---|---:|---:|---:|---:|---:|
| 交通灯，123 张 | 47.74% | 57.55% | 52.70% | 50.62% | 64 → 7 |
| 杯子，125 张 | 47.73% | 61.94% | 66.04% | 60.38% | 64 → 7 |

适配器交通灯有 5 条、杯子有 3 条生成输出不符合完整格式或遭截断，上表在两侧均排除了对应图片。两项有效子集均包含全部 64 张负图。格式无效仍是部署上需要处理的失败，不能视为无目标。LoRA 降低了误报，两个任务的召回也有所下降，未通过召回不降的选择判据。这里使用一个种子，适用范围为固定 COCO 场景。

逐图输出保留模型原始 token。解析要求结束标记、完整结构和有效坐标，拒绝不完整文本。评估使用项目检测计分器、IoU ≥ 0.5 和同类别一对一匹配。基座与 LoRA 使用 128 个生成 token 上限。[完整对照与指纹](verified_metrics.json) · [训练日志](training.json)

使用仓库环境运行分数回放，回放不需要图像或 GPU。

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python docs/cases/groundingpi/replay.py
```

模型与训练复现需要 CUDA、PyTorch、PEFT 及 Transformers 5.7.0。设置 `MODEL` 为 GroundingPI 权重目录，`COCO` 为含 `train2017`、`val2017` 的目录，`ADAPTER` 为新输出目录。

```bash
python docs/cases/groundingpi/train.py --model "$MODEL" --coco "$COCO" --adapter "$ADAPTER"
python docs/cases/groundingpi/evaluate.py --model "$MODEL" --coco "$COCO" --out outputs/groundingpi/base_eval
python docs/cases/groundingpi/evaluate.py --model "$ADAPTER" --coco "$COCO" --adapter --out outputs/groundingpi/adapter_eval
```

本次模型来自本机官方权重，环境为 RTX 4090 D、BF16、Transformers 5.7.0 和 PyTorch 2.5.1。官方包列出 PyTorch ≥2.8，本次运行采用现有版本，仅验证了这里的训练和推理路径。[模型说明](https://github.com/groundingpi/GroundingPI)
