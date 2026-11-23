# WeVisOne-VL 定位与 LoRA 验证

使用 WeVisOne-VL-2B 真实权重，通过 FlorenceForge 的 `wevisone-vl` 后端完成目标框推理、48 步 LoRA 训练、导出重载与复测。训练使用归档的 192 张双任务图，种子 314159，batch 1、梯度累积 4。两份 COCO 留出集各含 64 张正图和 64 张负图。

| 128 张留出图 | 基座 F1 | LoRA F1 | 基座召回 | LoRA 召回 | 负图误报基座 → LoRA |
|---|---:|---:|---:|---:|---:|
| 交通灯 | 54.27% | 56.95% | 49.80% | 49.02% | 6 → 1 |
| 杯子 | 66.10% | 69.62% | 71.34% | 62.20% | 23 → 1 |

全部输出通过结束标记和框格式校验。适配器减少负图误报，两个任务的召回下降，因此未通过召回不降的替换判据。这是一组固定数据和一个种子的结果。[原始预测指纹及详细指标](verified_metrics.json) · [训练记录](training.json)

模型的框坐标使用 0–1000，评估前换算到项目的 0–999 坐标系。图像与文本输入沿用官方 detection 提示词，解码上限 128 个 token。评估采用类别一致、IoU ≥ 0.5 的一对一匹配。输出格式无效的图片会计入失败，并从配对分数中排除。

在仓库根目录复算，无需 GPU：

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python docs/cases/wevisone/replay.py
```

准备 Transformers 5.7.0、PyTorch 和 PEFT 环境，设置 `MODEL`、`COCO` 和 `ADAPTER` 后可重新训练和评估。

```bash
python docs/cases/wevisone/train.py --model "$MODEL" --coco "$COCO" --adapter "$ADAPTER"
python docs/cases/wevisone/evaluate.py --model "$MODEL" --coco "$COCO" --out outputs/wevisone/base_eval
python docs/cases/wevisone/evaluate.py --model "$ADAPTER" --coco "$COCO" --adapter --out outputs/wevisone/adapter_eval
```

本次验证覆盖文本查询和目标框。权重的分割及抠图功能需要官方像素解码器，尚未纳入本实验。[WeVisOne-VL 官方项目](https://github.com/Tencent/WeVisOne-VL)
