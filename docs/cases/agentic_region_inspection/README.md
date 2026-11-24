# 从目标定位到区域检查

`AdaptiveFlorenceAgent.inspect_target` 把模型已有的目标定位与区域描述串成两步：只在定位恰好得到一个有效非退化框时，向 `REGION_TO_DESCRIPTION` 传入该框的 `<loc_*>` 坐标。多个框不会任意选取；空框、无效输出、预算不足和调用失败均保留已有证据并返回 `incomplete`。调用记录包括任务、输入、模型（使用路由器时）、原始输出和错误。HTTP 接口为 `POST /agentic/inspect`。

区域任务可能返回“标签加坐标”而非纯文字。Agent 只在能解析出一个标签、恰好四个位置标记且输出框与输入框完全一致时提取标签，标记来源为 `native_structured_region` 并保留原文；不匹配或畸形的输出视为无效。提取的标签不一定是详细描述。如果调用者显式启用 `allow_crop_fallback=True`（HTTP：`crop_fallback=true`），且原生输出无效、预算仍有一次调用，则裁剪预测框并执行 `DETAILED_CAPTION`。回退结果注明来源和像素裁剪坐标；裁剪可能太小、模糊或遗漏上下文，生成文字也可能不正确。`complete` 只表示链路获得格式可用的结果，**不证明定位或描述正确**。

## 真实模型冒烟

使用此前已用过的 8 张 COCO 交通灯正图和 Florence-2-base-ft，贪心生成、128 token，验证任务链与输出格式；不是独立准确率评估。3 张得到多个框而停止；5 张得到唯一框并调用原生区域描述。这 5 次均返回标签及与输入相同的坐标，目前均可提取文本标签；并未产生更丰富的区域描述。[当前记录](structured/records.jsonl) · [最初严格拒绝结构化输出的记录](validated/records.jsonl)

在此前严格拒绝结构化输出的实现下，同样 8 张启用裁剪回退，5 张唯一框均返回了可解析文字；其中 3 张仅描述画面模糊，另外两张输出分别指向数字显示板和十字图案，未做人工真值核验，不能认为成功理解了交通灯。当前实现能解析匹配的结构化结果，因此这些例子不会触发回退。[历史回退调用与原文](crop_fallback/records.jsonl) · [权重和环境](crop_fallback/provenance.json)

进一步诊断记录了实际编码后的提示词：区域任务和定位任务的编码不同；同一张图将区域从交通灯位置改为另一位置后，输出标签由交通灯变为汽车，输出坐标也相应改变。[提示词与原始输出](prompt_diagnostic.json) 说明该样本上结果对区域输入有响应，但不足以证明分类正确或模型普遍具备可靠的区域推理能力。此次只验证流程和输出解析，不证明准确率提升；小目标裁剪质量尤其有限。

使用相同 COCO 和模型文件可复跑（输出目录必须尚无记录）：

```bash
PYTHONPATH=. python docs/cases/agentic_region_inspection/smoke.py \
  --base /path/to/Florence-2-base-ft --coco /path/to/coco2017 \
  --out /tmp/region-inspection --crop-fallback
```
