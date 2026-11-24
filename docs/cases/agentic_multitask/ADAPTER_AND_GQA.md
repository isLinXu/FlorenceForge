# GQA 未支持问题与专用 LoRA 跨任务验证

## GQA 安全弃答

从本地 [GQA](https://cs.stanford.edu/people/dorarad/gqa/index.html) testdev balanced 问题按固定种子抽取 100 条，过滤明确的计数、OCR 和整图描述问题。剩余问题按 GQA 的视觉问答语义视为当前 agent 不支持的关系、属性或语义推理任务，预期是不调用工具并返回 incomplete。GQA 问题由场景图构造，不能称为真实用户问题；这是只覆盖不支持任务的弃答测试，也不能代表所有路由的准确率。

使用固定输出的模拟后端，仅评估路由和状态，不读取图像、不验证模型实际答案。**98/100** 未调用工具并返回 incomplete；2/100 调用了定位工具，且在模拟输出有效时标记 complete。例如 `Where is the woman?` 的 GQA 参考答案是 `grass`，但当前 agent 只会返回人物框；`Where is that table standing on?` 也被误提取为定位短语。两例说明位置框不能替代空间关系回答。`complete` 的统计依赖模拟后端，真实模型可能返回空或失败。

抽样基于上一轮路由规则修改后固定，不据此继续调整规则。问题可能存在语义歧义，且样本少、分布经筛选；本结果只说明该子集上的拒答表现。[抽样说明及哈希](gqa_provenance.json) · [样本](gqa_abstention.jsonl) · [逐题结果](gqa_cases.jsonl) · [汇总](gqa_metrics.json)

## 交通灯 LoRA 的其他任务表现

同一基座分别使用此前的基座输出和本次加载交通灯 LoRA 的输出，在相同图像、提示词及贪心解码设置下配对比较。COCO 通用检测与描述各 16 张，COCO-Text 场景 OCR 32 张。基座与适配器在不同时间运行；数据和训练权重此前已被项目使用，预训练重叠未知。结果是探索性比较，不是独立模型选择验证。

| 任务 | 基座 | 交通灯 LoRA |
| --- | --- | --- |
| 通用检测框级 F1 | 68.10%（111 TP、38 FP、66 FN） | 67.86%（114 TP、45 FP、63 FN） |
| 描述最佳参考 unigram F1 均值 | 25.23% | 24.44% |
| 场景 OCR 词召回 | 57/84 = 67.86% | 57/84 = 67.86% |
| 场景 OCR 额外词 / 完全匹配图 | 20 / 17 | 18 / 17 |

每组输出均可解析。通用检测的配对 F1 差（适配器减基座）95% bootstrap 区间为 -2.55 至 +2.01 个百分点；描述词汇 F1 均值差区间为 -2.54 至 +0.65 个百分点，均包含零。OCR 两模型的汇总召回相同。词语重合不是描述语义准确率，检测类别要求精确名称，OCR 不核验位置。样本量小，结果不能证明适配器对全部能力无影响，也未测量多适配器切换开销。

这说明可以继续探索按任务选择适配器，但目前没有足够证据自动把交通灯适配器用于所有请求；也尚未实现动态切换或评估并发安全。[协议](adapter_transfer_protocol.json) · [模型与输入指纹](adapter_transfer_provenance.json) · [原始输出](adapter_transfer_records.jsonl) · [逐图对照](adapter_transfer_cases.jsonl) · [指标](adapter_transfer_metrics.json)

复核记录（在项目依赖环境中）：

```bash
PYTHONPATH=. python docs/cases/agentic_multitask/score_gqa.py --verify --suffix _router
PYTHONPATH=. python docs/cases/agentic_multitask/score_adapter_transfer.py --verify
```

重新生成 GQA 子集需本地 questions1.2.zip；重跑适配器评估需要本地权重与 COCO 图像。上述 GQA 命令验证后续路由器修复后的记录；本文原始 98/100 结果保存在无后缀文件中。运行细节见相应脚本。
