# GQA 512 题独立冻结五臂实验报告

## 结论

本次实验在独立冻结的 512 道 GQA 题上完成了五个真实 PaliGemma 模型臂的配对评测。**预设唯一主要比较未达到支持门槛**：`agentic:corrective` 相对 `agentic:retry` 的 EM 差为 **−1.367 个百分点**，95% 配对 bootstrap 区间为 **[−3.906，+1.172] 个百分点**，两者平均模型调用完全相同。

这是一项针对当前 corrective 策略和当前系统配置的负面结果，不应写成 corrective 有效，也不能泛化为所有 Agentic 视觉推理方法无效。所有 1005 个 corrective 故障步骤都改变了生成参数，但最终准确率没有改善。跨策略比较第二次真实模型生成时，817 / 1005 次输出不同、188 次相同；这说明“行动改变”和“结构恢复”不能替代任务效果。首次尝试只保存注入的 `__ERROR__`，不能用首次错误字符串与第二次正常输出的差异证明 Beam Search 改变了有效内容。

## 数据、模型与冻结协议

- 数据：`data/gqa/val_balanced_holdout_seed20261027_n512/`，共 **512 题、489 张图片**，来自官方 GQA `val_balanced`。
- 独立性：排除全部 32 个开发题，最终审计确认题目 ID 重叠为 **0**。
- 难度：2 步 158 题、3+ 步 354 题；本批没有 1 步题。
- 问题文件 SHA-256：`7c510431f05e20aac9235b17fec2269cc3228b99e30c21797eed98de93225c06`。
- 协议：`configs/gqa_paligemma_holdout_v1.json`，状态为 `frozen`；模型、核心代码、数据、图片和运行参数按协议进行哈希校验。
- 模型与设备：本地 PaliGemma 3B Mix 224，Apple MPS。
- 预算：每题最多 5 次模型调用，包含最终 VQA；每个子任务最多额外尝试 1 次，direct 固定调用 1 次。
- 故障：仅向 `DETAILED_CAPTION` 首次尝试注入 `error`，故障率 1.0、种子 42；direct 和最终 VQA 不注入。
- 解码：常规 `max_new_tokens=16`、`num_beams=1`；corrective 在故障步骤的第二次尝试改为 `num_beams=2`。
- 统计：相同样本 ID 逐题配对，2000 次 paired percentile bootstrap，种子 42，95% 置信区间。执行异常与空答案保留在分母中。

完整采样、绑定、防漂移和决策规则见 [GQA 独立冻结评测协议](gqa_holdout_protocol.md)。

## 五臂主要结果

| 实验臂 | 正确数 / 512 | EM | 95% EM CI | 平均模型调用 | 注入故障恢复 |
| --- | ---: | ---: | ---: | ---: | ---: |
| direct | 382 | 74.609% | [70.898%, 78.320%] | 1.000 | — |
| fixed_pipeline:retry | 215 | 41.992% | [37.695%, 46.484%] | 4.480 | 512 / 512 |
| fixed_pipeline:corrective | 208 | 40.625% | [36.523%, 44.922%] | 4.480 | 512 / 512 |
| agentic:retry | 229 | 44.727% | [40.625%, 49.219%] | 4.254 | 493 / 493 |
| agentic:corrective | 222 | 43.359% | [39.453%, 47.656%] | 4.254 | 493 / 493 |

### 预设主要比较

唯一主要终点为 `agentic:corrective − agentic:retry` 的配对 EM 差。最低支持条件预先设为：提升至少 5 个百分点、95% 区间不跨 0、最大调用预算不增加。

| candidate − baseline | Δ EM | 95% CI | 仅 baseline 答对 | 仅 candidate 答对 | 平均调用差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Agentic corrective − retry | **−1.367 pp** | **[−3.906, +1.172] pp** | 26 | 19 | 0 |

观察差为负、区间包含 0，且没有达到至少 +5 pp 的重要提升，因此 `primary_support_threshold_met=false`。该结果不证明两种策略严格等效，但明确不支持当前 corrective 策略达到预设收益。

### 次要与描述性比较

| candidate − baseline | Δ EM | 95% CI | 仅 baseline 答对 | 仅 candidate 答对 | 平均调用差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 固定链 corrective − retry | −1.367 pp | [−3.906, +1.367] pp | 27 | 20 | 0 |
| 固定链 corrective 下：Agentic − 固定链 | +2.734 pp | [+1.367, +4.297] pp | 0 | 14 | −0.227 |
| 固定链 retry 下：Agentic − 固定链 | +2.734 pp | [+1.367, +4.297] pp | 0 | 14 | −0.227 |

固定链的 corrective 相对 retry 同样没有显示收益。Agentic 在两个次要同策略比较中均高于固定链，但这些次要结果不能替代未达到门槛的主要终点，也不能单独证明恢复机制有效。

direct 比四个 pipeline 臂高约 30–34 个百分点，但 direct 与 pipeline 同时改变了推理路径、提示结构、工具输出、计算成本和故障条件：所有 pipeline 均注入目标首次故障，direct 没有。该差距存在明显条件混杂，只作描述性参考，不能单独归因于多步架构或故障恢复。它提示当前系统可能存在错误传播或答案转换问题，不构成对所有 Agentic 方法的普遍否定；后续必须增加无故障 pipeline 对照。

### 难度分层描述

| 实验臂 | 2 步正确数 / 158 | 2 步 EM | 3+ 步正确数 / 354 | 3+ 步 EM |
| --- | ---: | ---: | ---: | ---: |
| direct | 131 | 82.911% | 251 | 70.904% |
| fixed_pipeline:retry | 79 | 50.000% | 136 | 38.418% |
| fixed_pipeline:corrective | 82 | 51.899% | 126 | 35.593% |
| agentic:retry | 81 | 51.266% | 148 | 41.808% |
| agentic:corrective | 84 | 53.165% | 138 | 38.983% |

这些分层为次要描述，未进行独立多重检验；不能据此选择性宣称某一恢复策略有效。

## 完整性与恢复行动审计

最终独立审计脚本检查了 `predictions.jsonl` 的全部预测与轨迹，并结合五臂清单、冻结协议及配对统计进行断言验证，结果通过：

- 共 **2560 条预测**，五臂各 512 条，题目 ID 与顺序完全一致；开发集重叠 **0**。
- 执行错误 **0**，超过 5 次模型调用 **0**，`<image>`／`<eos>` 特殊 token 污染 **0**。
- direct 每题恰好调用 1 次；四个 pipeline 臂共有 **4 条空预测**，每臂各 1 条，均保留并按错误计入 EM。
- 固定链两种臂各发生 512 次目标故障，Agentic 两种臂各发生 493 次；共 2010 次注入故障均由后续尝试通过现有结构验证。
- Agentic 每臂少 19 次故障，是因为这些题目的规划没有目标 `DETAILED_CAPTION` 步骤，而非漏审或删除样本。
- 两个 corrective 臂合计 **1005** 个故障步骤，第二次尝试均实际改为 `num_beams=2`。
- 首次尝试在真实模型生成前抛出注入异常，轨迹记录为 `__ERROR__`。因此，首次错误字符串与第二次正常输出必然不同，不能把原先统计的 1005 次“原始输出变化”解释为 Beam Search 改变了有效内容。
- 跨 retry／corrective 比较第二次真实模型生成：固定链 416 / 512 次不同，Agentic 401 / 493 次不同，合计 **817 / 1005** 次不同、188 次相同。
- retry 保持工具调用和生成参数不变；corrective 只改变生成参数，未更换工具。

这里的“恢复”只表示后续输出通过现有结构验证，不代表视觉证据语义正确，也不代表最终答案正确。真实恢复生成的跨策略差异与主要终点无收益并存，才是本实验合理的机制诊断口径。

## 检测与答案质量诊断

| 实验臂 | 空预测 | 检测步骤 | 结构验证通过且非空框 | 检测带查询 | 编排成功标记 | `via` 预测 | 超过 4 词 | 最长答案 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| direct | 0 | 0 | 0 | 0 | 不适用 | 0 | 0 | 2 词 |
| fixed_pipeline:retry | 1 | 512 | 266 | 512 | 266 | 21 | 74 | 16 词 |
| fixed_pipeline:corrective | 1 | 512 | 266 | 512 | 266 | 25 | 75 | 16 词 |
| agentic:retry | 1 | 425 | 209 | 425 | 277 | 8 | 63 | 16 词 |
| agentic:corrective | 1 | 425 | 209 | 425 | 277 | 13 | 63 | 16 词 |

所有已执行检测均带查询文本，但检测“非空且结构通过”不等于定位到正确对象。固定链和 Agentic 的非空检测分别只有 266 / 512 和 209 / 425；同时仍存在 `via`、描述性长答案及空预测。当前瓶颈不仅在于重试策略，也在于检测有效性、证据相关性和最终短答案转换。

## 补充配对与选择性分析

以下分析均为事后描述，不属于预设主要终点：

- Agentic corrective vs retry 的双侧精确 McNemar 检验为 `p=0.371`，固定链对应比较为 `p=0.382`；均未显示 corrective 优越，也不能据此证明 corrective 显著更差。
- 四 pipeline 臂组成 2×2 因子设计。规划与恢复的交互点估计为 0，事后配对 bootstrap 95% CI 为 **[−0.781，+0.781] pp**；这不等于证明两种机制在逐题层面独立。
- 两个 Agentic 候选答案的 Oracle 逐题选择为 **248 / 512 = 48.438% EM**，只比最佳单臂高 **3.711 pp**。该上界仅适用于已经生成的两个答案，不是未来方法的理论上限。
- Direct 答错的 130 题中，Agentic retry 和 corrective 分别答对 13、15 题。Direct 与单个 Agentic 臂的 Oracle 选择上界分别为 77.148%、77.539%；Direct 与两个 Agentic 答案共同选择为 400 / 512 = 78.125%。这些都是使用标签的事后上界，不是可部署方法效果。
- Agentic retry 相对固定链 retry 的 14 道增益题全部伴随更少检测步骤和更少模型调用，其中 6 题没有目标 Caption 故障。这支持进一步研究“按需跳过无益证据”，但轨迹关联不是因果归因。
- 按 489 张图片聚类重抽样的事后敏感性分析中，主要差值的 95% CI 为 **[−3.914，+1.165] pp**，与逐题 bootstrap 一致，仍未达到支持门槛。

完整机器可读结果见 `runs/gqa_holdout_seed20261027_n512/final/supplementary_analysis.json`。

## 执行设施与结果边界

长运行使用了四题片段级断点续跑和合并辅助脚本，以避免单个八题批次失败造成整批重复计算。该设施只改变执行粒度并保留部分输出，不改变模型、题目、故障计划、解码参数或最大调用预算；五臂最终产物由既有分片合并入口统一生成。

本批数据在模型运行前冻结，五臂完成后未根据结果修改提示、模型、判定规则或哈希覆盖的核心代码。后续若依据本批失败样本调参，本批即降级为开发数据；任何新方法的确认实验必须另取独立 holdout，不能继续在这 512 题上反复调参并沿用“独立验证”表述。

当前结论适用于：PaliGemma 3B Mix 224、现有规则规划与结构验证器、当前查询提取及答案提示、仅改变故障步骤 beam 数的 corrective 策略，以及本报告声明的 GQA 样本和故障设置。它不支持关于其他模型、语义恢复策略或全部 Agentic 方法的广泛结论。

## 真实计算成本账本

根据逐题逻辑调用、故障事件和轨迹重新审计：故障注入在模型后端执行前发生，因此真实前向数等于逻辑调用减去注入调用。beam-call units 是各次真实生成的 `num_beams` 之和，只作为解码负载代理，不是 FLOPs。

| 臂 | 逻辑调用 | 注入但未前向 | 真实前向 | beam-call units | 平均前向／题 | P50／P95 延迟（秒） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| direct | 512 | 0 | 512 | 512 | 1.000 | 0.753／1.439 |
| fixed_pipeline:retry | 2294 | 512 | 1782 | 1782 | 3.480 | 7.622／23.654 |
| fixed_pipeline:corrective | 2294 | 512 | 1782 | 2294 | 3.480 | 6.682／41.500 |
| agentic:retry | 2178 | 493 | 1685 | 1685 | 3.291 | 7.794／24.795 |
| agentic:corrective | 2178 | 493 | 1685 | 2182 | 3.291 | 6.136／21.366 |

两种 corrective 与对应 retry 的真实前向数相同，但 beam-call units 更高；这进一步说明“逻辑调用预算相同”不等于“解码计算相同”。延迟来自各臂独立运行，只作描述，不能与 beam units 混为严格硬件性能测量。历史产物未保存真实生成 token 和峰值内存，覆盖率均为 0 / 512，账本保留 `null`，未使用文本长度估算冒充实测。

成本产物位于 `runs/gqa_holdout_seed20261027_n512/final/cost/`，生成入口为 `scripts/build_gqa_cost_ledger.py`。

## 可复现产物

- 五臂预测与轨迹：`runs/gqa_holdout_seed20261027_n512/final/predictions.jsonl`
- 汇总指标与配对区间：`runs/gqa_holdout_seed20261027_n512/final/comparison.json`
- 人类可读比较表：`runs/gqa_holdout_seed20261027_n512/final/comparison.md`
- 完整性审计：`runs/gqa_holdout_seed20261027_n512/final/audit.json`
- 失败机制统计：`runs/gqa_holdout_seed20261027_n512/final/failure_analysis.json`
- 补充配对、Oracle 与真实生成审计：`runs/gqa_holdout_seed20261027_n512/final/supplementary_analysis.json`
- 审计入口：`temp/audit_gqa_holdout512.py`

```bash
.venv/bin/python scripts/merge_gqa_shards.py \
  --output runs/gqa_holdout_seed20261027_n512/final \
  runs/gqa_holdout_seed20261027_n512/shards/direct \
  runs/gqa_holdout_seed20261027_n512/shards/fixed_retry \
  runs/gqa_holdout_seed20261027_n512/shards/fixed_corrective \
  runs/gqa_holdout_seed20261027_n512/shards/agentic_retry \
  runs/gqa_holdout_seed20261027_n512/shards/agentic_corrective

.venv/bin/python temp/audit_gqa_holdout512.py
```

后续论文工作应优先呈现负面结果与失败机制，或在重新设计证据验证和恢复方法后使用新的独立样本验证，而不是在本批上继续调参追求正向区间。
