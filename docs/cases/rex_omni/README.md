# Rex-Omni 训练与定位验证

使用本机 Rex-Omni 原始权重，经 FlorenceForge 的 `rex-omni` 后端在 COCO 交通灯和杯子场景执行推理。LoRA 训练采用上一轮固定的 192 张双任务图像，batch 1、累积 4、48 次更新、种子 314159。每个留出集包含 128 张图、正负各半。基座与适配器在相同图像上评估。

| 共同有效图像 | 基座 F1 | LoRA F1 | 基座召回 | LoRA 召回 | 负图误报基座 → LoRA |
|---|---:|---:|---:|---:|---:|
| 交通灯，127 张 | 52.14% | 49.88% | 49.00% | 43.37% | 18 → 2 |
| 杯子，127 张 | 57.54% | 59.71% | 63.58% | 51.23% | 30 → 2 |

每个任务的适配器各有一条格式无效或截断的输出，比较时两侧排除对应图片。两组共同有效样本各有 64 张负图。尽管误报减少，两个任务的召回均下降，适配器未通过召回不降的选择判据。这是一个种子的测试，不能推断其他配置的结果。[完整逐项指标](verified_metrics.json) · [训练记录](training.json)

重载 Rex-Omni 适配器时保留原始嵌入层尺寸。该权重的 tokenizer 词表大于模型的嵌入层，盲目按 tokenizer 长度扩展会改变生成分布。本次评估使用修正后的重载路径。原始模型和适配器均使用 SDPA、BF16、贪心解码和 128 个新 token 上限。输出必须包含完整终止标记和有效框，格式无效的回答单独计数。

分数回放无需 GPU 与图像：

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python docs/cases/rex_omni/replay.py
```

设置 `MODEL` 为 Rex-Omni 权重目录、`COCO` 为 COCO 2017 根目录、`ADAPTER` 为新目录。使用兼容 Qwen2.5-VL 的 Transformers 4.57.1 和 PEFT 0.14.0 环境。

```bash
python docs/cases/rex_omni/train.py --model "$MODEL" --coco "$COCO" --adapter "$ADAPTER"
python docs/cases/rex_omni/evaluate.py --model "$MODEL" --coco "$COCO" --out outputs/rex_omni/base_eval
python docs/cases/rex_omni/evaluate.py --model "$ADAPTER" --coco "$COCO" --adapter --out outputs/rex_omni/adapter_eval
```

本次采用 RTX 4090 D 和 PyTorch 2.5.1。实际提示词参照 Rex-Omni 官方目标检测模板。[Rex-Omni 官方项目](https://github.com/IDEA-Research/Rex-Omni)
