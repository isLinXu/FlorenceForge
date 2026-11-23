# 双模型合并规则的新样本验证

固定上一轮的合并规则，在此前未用于项目案例的 256 张 COCO 图像上验证。相对旧适配器，交通灯多找回 4 个标注框，杯子多找回 2 个框，两项负图误报张数都维持为零。交通灯正图上的误检框同时从 44 个增加至 58 个。

| 任务与模型 | 框级召回 | 匹配 / 漏检框 | 总误检框 | 误报负图 / 64 | F1 |
|---|---:|---:|---:|---:|---:|
| 交通灯 · 基座 | 53.21% | 83 / 73 | 56 | 0 | 56.27% |
| 交通灯 · 旧适配器 | 44.87% | 70 / 86 | 44 | 0 | 51.85% |
| 交通灯 · 合并 | 47.44% | 74 / 82 | 58 | 0 | 51.39% |
| 杯子 · 基座 | 69.23% | 90 / 40 | 24 | 5 | 73.77% |
| 杯子 · 旧适配器 | 57.69% | 75 / 55 | 7 | 0 | 70.75% |
| 杯子 · 合并 | 59.23% | 77 / 53 | 8 | 0 | 71.63% |

合并相对旧适配器的交通灯召回提高 **2.56 个百分点**，按正负组分层、逐图配对重采样 10,000 次的 95% 区间为 **+0.59 至 +5.03 个百分点**。杯子召回提高 **1.54 个百分点**，区间为 **0 至 +4.00 个百分点**。两项相对基座的召回仍低。256 组预测全部通过格式校验。[完整指标与预测指纹](metrics.json) · [交通灯逐图结果](traffic_cases.jsonl) · [杯子逐图结果](cup_cases.jsonl)

本次固定的是上一轮已实现的规则：旧适配器输出空框时，返回空；它输出框时保留这些框，再按顺序补入基座中与已保留同类别框 IoU 小于 0.5 的框。这一规则保持旧适配器的负图误报张数，同时可能在已有误报的负图或有目标的图上增加误检框。每张图需要两次模型推理，本次未测量耗时。[规则实现](../../../florence_forge/deployment/grounding_fusion.py) · [预先固定的验证协议](protocol.json)

## 样本与范围

每个任务从 COCO val2017 各选 64 张正图和 64 张负图。排除目标的 crowd 标注，按固定种子抽样，并与此前案例和本轮另一任务按图像 ID、文件 SHA-256 去重。两任务分别有 156 个交通灯框和 130 个杯子框。图像清单在模型推理前固定。[交通灯清单](cohorts/traffic/cohort.jsonl) · [杯子清单](cohorts/cup/cohort.jsonl)

此前案例的交通灯场景要求画面有汽车；由于这次排除了既有图像，交通灯正图中仅 2 张标有汽车。杯子正图中有 14 张标有餐桌。这次检验扩大了图像场景，但仍使用同一公开数据集。公开模型预训练时是否接触这些图像未知。正负各半是实验抽样比例，负图是否有误报的比例不能直接当作线上告警率。

## 回放与复现

所有基座和旧适配器的逐图原始文本已保存。以下命令无需 GPU 或图像，重算所有配对结果并核验清单和预测文件指纹。

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python docs/cases/wevisone_fusion_validation/score.py --verify
python docs/cases/wevisone_fusion_validation/cases.py --verify
```

重跑模型需要上一轮 WeVisOne-VL-2B 基座、旧适配器和 COCO 图片。设置 `COCO`、`BASE` 与 `ADAPTER` 后可使用新输出目录复测；原始结果与模型文件指纹见各自目录。[权重指纹与环境](provenance.json) · [旧适配器训练记录](../wevisone/training.json)

```bash
CASE=docs/cases/wevisone_fusion_validation
python docs/cases/wevisone/evaluate.py --model "$BASE" --coco "$COCO" \
  --cohorts "$CASE/cohorts" --out outputs/wevisone_fusion_validation/base
python docs/cases/wevisone/evaluate.py --model "$ADAPTER" --adapter --coco "$COCO" \
  --cohorts "$CASE/cohorts" --out outputs/wevisone_fusion_validation/balanced
```

实验使用 RTX 4090 D、BF16、贪心解码和每图 128 个新 token 上限。所有盒子按类别与 IoU ≥ 0.5 一对一匹配。新的文件输出不会自动替换归档预测；要复算新运行结果，需将它们放到脚本期望的对应预测目录。
