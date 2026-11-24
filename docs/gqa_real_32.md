# GQA 32 题真实模型五臂恢复对照先导实验

## 结论边界

本次工作完成了真实 PaliGemma 模型上的五臂对照、故障恢复审计和配对统计。它仍是一次**工程先导实验**，用于暴露端到端链路问题并验证实验设施，不是论文级效果证明。

- 32 题不足以支持统计显著性、普适性或机制层面的结论。
- 其中 4 题曾用于提示与检测调试，问题 ID 为 `14192896`、`17596714`、`161065162`、`08651263`。因此本批不是完全未触碰的干净评测集，结果可能受到调试选择影响。
- 后续论文实验应冻结代码和提示，在独立、更大规模且未参与调试的数据上重新评测。
- 本批最重要的结果是：故障注入后的结构恢复链路可运行，但没有观察到 retry 到 corrective 的稳定准确率收益；direct 明显高于四个 pipeline 臂也只是本批观察，不能据此宣称 Agentic 方法无效。

最终产物位于 `runs/gqa_real_32/final/`，旧的 4 题报告与结果另行保留，不与本批混用。

## 数据、模型与实验协议

- 数据：`data/gqa/val_balanced_seed42_n32/questions.json`，共 32 题及对应原始图片。
- 数据 SHA-256：`4044ac30d270dd33975586b0999004f2f7085256ffa9d9e084fa17290c33c138`。
- 模型：`models/paligemma-3b-mix-224`，即 PaliGemma 3B Mix 224。
- 设备：Apple MPS；数据随机种子为 42。
- 五臂：direct、固定链原样重试、固定链策略修正、Agentic 原样重试、Agentic 策略修正。
- 预算：每个样本最多 5 次模型调用，包含最终 VQA；direct 固定调用 1 次。每个子任务最多额外尝试 1 次。
- 解码：常规生成使用 `max_new_tokens=16`、`num_beams=1`；corrective 在被注入故障的步骤改用 `num_beams=2`。
- 故障：只向 `DETAILED_CAPTION` 的首次尝试注入 `error`，`fault_rate=1.0`、`fault_seed=42`；direct 和最终 VQA 均不注入。
- 统计：32 个相同样本 ID 配对，2000 次 paired percentile bootstrap，种子 42，95% 置信区间。执行异常保留在 EM 分母中。
- 各臂独立加载模型，延迟只作描述，不作为严格性能对比。

历史批次清单中的 `fault_tools` 因 CLI 参数叠加重复记录了两次 `DETAILED_CAPTION`，实际故障目标集合不受影响；分批入口已修复后续运行的重复记录问题，原始批次清单保留不改。

## 五臂结果

| 配对臂 | 正确数 / N | EM | 95% EM CI | 平均模型调用 | 注入故障恢复 |
| --- | ---: | ---: | ---: | ---: | ---: |
| direct | 20 / 32 | 62.50% | [43.75%, 78.125%] | 1.000 | — |
| fixed_pipeline:retry | 9 / 32 | 28.125% | [12.50%, 43.75%] | 4.438 | 32 / 32 |
| fixed_pipeline:corrective | 10 / 32 | 31.25% | [15.625%, 46.875%] | 4.438 | 32 / 32 |
| agentic:retry | 9 / 32 | 28.125% | [12.50%, 43.75%] | 4.094 | 32 / 32 |
| agentic:corrective | 9 / 32 | 28.125% | [12.50%, 46.875%] | 4.094 | 32 / 32 |

### 重点配对比较

| 比较（candidate − baseline） | Δ EM | 95% CI | 仅 baseline 答对 | 仅 candidate 答对 |
| --- | ---: | ---: | ---: | ---: |
| 固定链 corrective − retry | +3.125 pp | [0, +9.375] pp | 0 | 1 |
| Agentic corrective − retry | 0 pp | [−9.375, +9.375] pp | 1 | 1 |

固定链只净增 1 道正确题，且置信区间包含 0；Agentic 两种恢复策略各有 1 题互异答对，净差为 0。两者都没有证明 corrective 相对 retry 有稳定收益。调用次数在这些配对中相同，说明差异不是额外预算带来的。

direct 比四个 pipeline 臂高 31.25–34.375 个百分点。这提示当前多步视觉证据链可能存在错误累积、检测失效或提示适配问题，但不能把小样本、含调试样本且推理路径不同的对照解释为 Agentic 方法的普遍劣势。

## 运行完整性与恢复行动审计

对最终 160 条预测及其轨迹进行了独立断言审计，结果全部通过：

- 5 个配对臂各 32 条，问题 ID 和顺序一致；无重复或缺失配对。
- 执行异常 0，空预测 0，超过 5 次模型调用 0。
- direct 每题恰好调用 1 次模型。
- 原始输出和最终预测中的 `<image>`／`<eos>` 污染为 0。
- 四个 pipeline 臂各发生 32 次目标故障，共 128 次；全部由同一子任务的后续尝试通过现有验证。
- 两个 corrective 臂共 64 个故障步骤，第二次尝试均使用 `num_beams=2`，且 64 次原始输出都实际不同于首次尝试。
- retry 臂的工具调用和生成参数保持一致；corrective 只改变生成参数，未换成另一种工具。

这里的“恢复”只表示后续尝试通过现有结构验证，不表示证据语义正确，也不表示最终答案正确。64 次输出改变与几乎不变的 EM 正好说明：**行动发生变化不等于任务效果改善**。

## 检测与答案质量诊断

- 固定链每题均执行检测：18 / 32 个检测步骤通过验证且返回非空框；Agentic 执行了 23 次检测，其中 13 次通过验证且返回非空框。
- 所有检测步骤都带查询文本，查询感知调用已覆盖固定链和 Agentic。
- Agentic 的整体编排成功标记为 21 / 32，固定链为 18 / 32；该标记仍依赖当前结构验证器。
- 四个 pipeline 臂仍共出现 9 个异常短答 `via`，且部分预测仍是完整描述句，最长达到 14–16 个词。短答案提示有改善，但尚未彻底解决答案格式问题。
- 检测为空会削弱后续证据质量；当前结构验证不能判断框是否指向正确对象，也不能判断描述是否与问题相关。

这些诊断比单看 EM 更有助于定位后续优化方向：应先提高检测有效性和证据到短答案的转换质量，再评价规划或恢复策略本身。

## 本轮修复

1. **PaliGemma 任务前缀适配**：在 `detect`、`answer` 等任务前缀与查询之间加入空格；Florence 原生提示保持原行为。
2. **查询感知检测**：从问题文本启发式提取对象查询，并传递给 PaliGemma 的 `detect/open_detect`；不读取 GQA semantic 或 oracle 标注。Florence 原生开放检测保持原调用方式。
3. **短答案证据提示**：有视觉上下文时明确要求一个短语而非句子或解释，并分开组织问题、视觉观察和答案。
4. **定位 token 解析**：支持裸 `<loc0262>` 形式，将 PaliGemma 的 0–1023 bin 映射到共享的 0–999 坐标空间，同时修复 `<loc1022>` 被误丢弃的问题。
5. **可恢复批量执行**：每 8 题保存一批，可跳过已完成批次，合并后恢复完整数据路径、样本哈希和清单。
6. **分片合并**：同一臂允许合并不相交批次，跨臂合并仍要求完全相同的样本 ID；非 direct 臂统一规范化为 `mode:recovery_strategy`，避免同一实验臂被拆分统计。
7. **实验配置清理**：修复 `--fault-tool` 默认值与显式参数叠加导致的重复记录，不改变既有预测。

## 局限与后续优化建议

1. **建立独立冻结测试集**：保留本批作为开发集，重新抽样更大的未触碰集合，冻结提示、查询提取和验证器后再运行。
2. **把检测质量纳入主指标**：除“非空／结构通过”外，增加框级人工审计或带标注的检测指标，区分空调用、错误查询和错误定位。
3. **单独优化最终 VQA**：评估短答案约束、证据裁剪和输出归一化，避免把描述句、`via` 等格式失败误当成推理能力差异。
4. **隔离故障恢复收益**：先选择无故障时证据质量足够的样本，再比较 retry 与 corrective，避免用底层感知失败掩盖恢复策略差异。
5. **增加语义验证与消融**：当前 corrective 主要改变解码参数，应加入更有针对性的查询修正、工具替换或证据重取，并分别消融。
6. **扩大规模并报告配对效应**：保留逐题配对、bootstrap 区间和互异答对数，不以单一恢复率或平均 EM 代替机制分析。

## 复现入口

分批运行单个实验臂（将 `--arm` 换成其余臂名即可）：

```bash
.venv/bin/python scripts/run_gqa_batched.py \
  --arm fixed_corrective \
  --model models/paligemma-3b-mix-224 \
  --data data/gqa/val_balanced_seed42_n32/questions.json \
  --image-root data/gqa/val_balanced_seed42_n32/images \
  --output-root runs/gqa_real_32 \
  --batch-size 8 \
  --device mps \
  --max-model-calls 5 \
  --max-new-tokens 16 \
  --num-beams 1 \
  --seed 42 \
  --gqa-max-retries 1 \
  --fault-rate 1.0 \
  --fault-type error \
  --fault-seed 42 \
  --fault-tool DETAILED_CAPTION \
  --bootstrap-samples 2000 \
  --bootstrap-seed 42
```

可用臂名为 `direct`、`fixed_retry`、`fixed_corrective`、`agentic_retry`、`agentic_corrective`。完成五臂后合并：

```bash
.venv/bin/python scripts/merge_gqa_shards.py \
  --output runs/gqa_real_32/final \
  runs/gqa_real_32/shards/direct \
  runs/gqa_real_32/shards/fixed_retry \
  runs/gqa_real_32/shards/fixed_corrective \
  runs/gqa_real_32/shards/agentic_retry \
  runs/gqa_real_32/shards/agentic_corrective
```

最终数值以 `runs/gqa_real_32/final/comparison.json` 和 `predictions.jsonl` 为准，完整审计结果见 `runs/gqa_real_32/final/audit.json`。
