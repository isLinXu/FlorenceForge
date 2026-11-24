# Agent 路由、交通灯误报及真实场景 OCR 跟进

## 路由修复

基于上一轮 35 条诊断题的错误，区分通用目标检测与指定对象定位，增加 `what is in the picture`、`what does the sign say` 和“车在哪里”等形式的识别。原有 35 条从 30/35 变为 35/35；这是用于修复的开发集，不能用来估计泛化能力。

另外手工构造的 40 条变体在修改前后分别正确 24/40 和 29/40：5 条改善、0 条退化。修改前已运行并查看过这组结果，因此它是**非盲探索性对照**，不是严格独立测试集；问题本身也不代表真实用户分布。仍错误的 11 题包括 `detect all the cars`、`what does the poster say?`、“杯子在哪”和 `compare the two objects`。后者目前会误触发检测，说明未知请求仍可能被错误路由。

[固定问题](holdout_routes.jsonl) · [修改前逐题结果](holdout_before.jsonl) · [修改后逐题结果](holdout_routes_after.jsonl) · [原诊断题修改后结果](routes_after.jsonl)

## 交通灯误报：相同样本的事后比较

直接重放此前保存的 Florence-2 基座及其 traffic-light LoRA 输出，在上一轮的 16 张正图和 16 张负图上按相同方式重新统计：

| 模型 | 召回 | 精确率 | 负图误报 | 误检框 |
| --- | --- | --- | --- | --- |
| 基座 | 15/40 = 37.5% | 38.46% | 16/16 | 24 |
| 交通灯 LoRA | 16/40 = 40.0% | 69.57% | 2/16 | 7 |

配对 bootstrap 的召回率差 95% 区间为 -6.45 至 +9.76 个百分点，包含零。两个模型正图的框数与标注数一致的图片均为 8/16。该比较发生在观察基座误报后，样本和预测都曾用于项目实验，属于事后分析；适配器也没有在当前 agent 的其他任务上重新验证，因此不应自动替换整个多任务模型。[逐图比较](traffic_adapter_cases.jsonl) · [完整指标](traffic_adapter_comparison.json)

## 真实场景 OCR 与故障恢复

使用 [COCO-Text V2.0](https://bgshih.github.io/cocotext/) 验证标注，按固定种子选取 32 张可在本机 COCO 图像中找到、含 1–5 处可读英文标注的图像，并按内容哈希排除此前项目样本。COCO-Text 标注采用 CC BY 4.0，原始图像仍遵循各自许可；本案例保存清单和必要转写，不附带图像。预训练是否见过这些图像未知。

根据预测与标注的归一化词集合比较，不考虑阅读顺序和位置；大小写及标点不计。区域 OCR 正常运行与人为注入区域调用异常后回退到纯文本 OCR 使用同一批图片：

| 模式 | 完全匹配图片 | 匹配词 | 额外词 | 漏词 | 词精确率 | 词召回率 |
| --- | --- | --- | --- | --- | --- | --- |
| 区域 OCR 正常 | 17/32 | 57 | 20 | 27 | 74.03% | 67.86% |
| 注入异常后回退 | 13/32 | 38 | 20 | 46 | 65.52% | 45.24% |

两种模式各有 32/32 次输出可解析；逐图匹配词数比较，回退在 10 张变少、22 张相同、0 张增加。能返回结果不等于识别质量得到保持。正常调用平均 296 ms，注入异常后回退平均 146 ms；异常是在推理前立即注入，不能用这个差值判断真实故障成本。词级统计不验证位置，标注可能不穷尽，128 token 生成上限也可能影响结果。简单样本选择、未知预训练重叠和小样本均限制结论。

[筛选及溯源](real_ocr_provenance.json) · [验证协议](real_ocr_protocol.json) · [固定样本](real_ocr.jsonl) · [原始输出](real_ocr_records.jsonl) · [逐图词统计](real_ocr_cases.jsonl) · [汇总](real_ocr_metrics.json)

复核已保存结果（需项目依赖环境）：

```bash
PYTHONPATH=. python docs/cases/agentic_multitask/score.py --verify
PYTHONPATH=. python docs/cases/agentic_multitask/score_real_ocr.py --verify
```

复跑模型需要下载 COCO-Text V2 标注并准备匹配的 COCO 图像，再使用 `prepare_real_ocr.py` 和 `evaluate_real_ocr.py`。模型推理会覆盖输出且耗时会变化；仅核验历史结果使用上述评分命令。
