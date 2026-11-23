# LocateAnything 基座定位验证

使用 NVIDIA LocateAnything-3B 原始权重，在 RTX 4090 D 上通过 FlorenceForge `locateanything` 后端执行目标定位。测试使用原生 PyTorch、SDPA 注意力、逐 token 的 `slow` 生成模式和 128 个 token 上限。两份 COCO 留出集各含 64 张正图、64 张负图。

| 128 张留出图 | F1 | 召回率 | 负图误报 / 64 |
|---|---:|---:|---:|
| 交通灯 | 51.24% | 40.39% | 1 |
| 杯子 | 57.85% | 57.32% | 9 |

256 条输出均满足模型的完整输出格式。模型为同一标签连续输出多个 `<box>` 标签，评估逐框解析，再将 0–1000 坐标转换到项目的 0–999 范围。IoU ≥ 0.5 时按类别一对一匹配。[原始指标](metrics.json) · [交通灯预测](traffic.jsonl) · [杯子预测](cup.jsonl)

随后在同一份 192 张双任务训练图上完成 48 步 LoRA。训练使用通用 PEFT 包装，语言头保持评估模式并启用语言主体的训练模式，以适配该模型的块注意力路径。这是一次实验性逐 token 训练，生成仍使用 slow 模式。适配器重载复测中交通灯 F1 为 51.24%，杯子 F1 为 57.41%，负图误报分别为 1 张和 10 张。两项均未通过完整替换判据。全部输出格式有效。[配对分数](verified_metrics.json) · [训练记录](training.json)

使用兼容的 Transformers 4.57.1、PEFT、decord 与 lmdb 环境，设置模型和 COCO 路径后可重新评估：

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python docs/cases/locateanything/train.py --model "$MODEL" --coco "$COCO" --adapter "$ADAPTER"
python docs/cases/locateanything/evaluate.py --model "$MODEL" --coco "$COCO" --out outputs/locateanything/base_eval
python docs/cases/locateanything/evaluate.py --model "$ADAPTER" --coco "$COCO" --adapter --out outputs/locateanything/adapter_eval
```

模型和官方源码附带 NVIDIA 的许可条款，使用前应查看对应权重的许可证。[LocateAnything 官方项目](https://github.com/NVlabs/Eagle/tree/main/Embodied)
