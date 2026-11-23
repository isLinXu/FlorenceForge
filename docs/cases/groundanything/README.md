# GroundAnything 原生扩散训练与推理验证

使用官方 GroundAnything 扩散权重和官方 PyTorch 参考服务，在 RTX 4090 D 上执行自推测解码。训练从该扩散权重出发，使用原生扩散损失、LoRA rank 8、alpha 16、192 张双任务训练图、种子 314159 和 48 个优化步。训练完成后，重新注入导出的适配器并用相同服务复测。

两份 COCO 留出集各为 128 张，其中正负图各 64 张。输入采用官方客户端的指代表达框查询，短语分别为 `traffic light` 和 `cup`。

| 128 张留出图 | 基座 F1 | LoRA F1 | 基座召回 | LoRA 召回 | 负图误报基座 → LoRA |
|---|---:|---:|---:|---:|---:|
| 交通灯 | 7.83% | 37.85% | 5.88% | 26.27% | 64 → 1 |
| 杯子 | 17.12% | 7.95% | 15.24% | 4.27% | 64 → 1 |

全部基座和适配器输出均通过官方客户端的格式校验。适配器在交通灯通过相对基座的 F1、召回和负图误报三项判据，杯子召回下降，未通过判据。一次训练使用一个固定种子。该实验使用指代表达提示，其他四个案例使用类别检测提示。[完整配对指标与指纹](verified_metrics.json) · [训练记录](training.json)

另一轮单图试验使用熵引导解码，模型输出被官方解析器判为不完整。本次完整评估采用自推测解码。实验使用的 PyTorch 2.5.1 低于官方参考环境建议版本，关闭了 TorchDynamo 编译以避免注意力编译失败，因此这里没有报告速度对比。[官方运行指南](https://github.com/groundingpi/GroundAnything)

仓库根目录复算已归档的原始结果，无需图像、服务或 GPU：

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python docs/cases/groundanything/replay.py
```

重新运行时先准备官方源码和其内置的 Transformers 5.7.0 依赖，并将它们加入 Python 路径。设置 `BASE_MODEL` 为 GroundAnything-VLM 基座，`DLM_CHECKPOINT` 为完整扩散权重目录，`COCO` 为 COCO 2017 根目录。下面的训练使用官方原生 DLM 目标与本项目训练清单。

```bash
export BASE_MODEL DLM_CHECKPOINT
export DLM_QWEN3_ATTN_IMPLEMENTATION=sdpa
export TORCHDYNAMO_DISABLE=1
python docs/cases/groundanything/train.py --coco "$COCO" --out outputs/groundanything/repeat_adapter
export GROUNDANYTHING_ADAPTER="$PWD/outputs/groundanything/repeat_adapter"
export DLM_INFERENCE_MODE=speculative
python docs/cases/groundanything/serve_adapter.py
# 在另一个终端，使用服务所在环境的官方 grounding_anything 客户端
python docs/cases/groundanything/evaluate.py --coco "$COCO" --base-url http://127.0.0.1:8101/v1 --out outputs/groundanything/repeat_eval
```
