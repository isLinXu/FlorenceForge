# 空输出后的分块视觉证据探索

对适配器整图定位为空的图像，尝试把图像切成 4 个重叠区域，各运行一次相同适配器，将框投影回整图并按 IoU 0.5 去重。分块、顺序和坐标规则在推理前固定；原始模型输出与裁剪范围均有记录。[正图协议](protocol.json) · [负图协议](negative_protocol.json) · [正图原始轨迹](records.jsonl) · [负图原始轨迹](negative_records.jsonl)

在此前挖掘并已观察的 7 张空输出正图上：

| 动作 | 真阳性 | 误检框 | 漏检 | 附加模型调用 |
| --- | ---: | ---: | ---: | ---: |
| 保持弃答 | 0 | 0 | 7 | 0 |
| 整图基座 | 1 | 6 | 6 | 7 |
| 四块适配器 | 3 | 0 | 4 | 28 |

对此前已固定的 31 张适配器空输出、无交通灯标注图，四块适配器产生 **3/31 张误报、4 个误检框**，共需 124 次附加模型调用。负图是未标注目标，不保证绝对没有目标。[正图逐图](cases.jsonl) · [正图指标](metrics.json) · [负图逐图](negative_cases.jsonl) · [负图指标](negative_metrics.json)

这为分块作为备选恢复动作提供了初步线索，但正例仅 7 张且是按已知漏检挑选的；负图取自另一批此前观察过的数据。两组不能拼成总体准确率，也不能推断线上误报率或部署收益。采集使用 COCO train2017，未保证场景或预训练隔离；推理是在共享 GPU 上执行，未测量真实在线端到端延迟。四块分割会增加调用成本、可能切断目标或产生重复框，本实验没有修改 Agent 的默认行为。

复核结果及投影测试：

```bash
PYTHONPATH=. python docs/cases/agentic_crop_recovery/score.py --verify
PYTHONPATH=. python docs/cases/agentic_crop_recovery/negative_score.py --verify
PYTHONPATH=. pytest tests/test_crop_recovery_projection.py -q
```

下一步需要提前固定一批新场景的正负样本，在同一批数据上比较整图、基座恢复和分块动作，并测量真实端到端延迟；同时评估是否能在达到预算上限前停止采集。
