# GQA 真实模型恢复对照先导实验

## 结论边界

这是一次 **4 题真实模型先导实验**，用于验证数据、模型、故障注入、恢复行动和配对统计是否端到端可用。样本量远低于论文实验要求，不能据此宣称任何方法有效或无效，也不能外推到完整 GQA。

最终产物位于 `runs/gqa_real_pilot/final/`。修复前的诊断结果保留在 `runs/gqa_real_pilot/merged/`，不得与最终结果混用。

## 数据、模型与协议

- 数据：官方 GQA `val_balanced_questions.json`，从 Stanford 官方 ZIP 通过 HTTP Range 选择性下载。
- 本地子集：`data/gqa/val_balanced_seed42_n32/`，包含 32 题、32 张原始图片及 SHA-256 清单；本批实际评测其中按种子 42 选出的 4 题。
- 模型：PaliGemma 3B Mix 224，从 ModelScope 的 `AI-ModelScope/paligemma-3b-mix-224` 获取，项目内路径为 `models/paligemma-3b-mix-224/`。
- 设备与解码：Apple MPS，最终 VQA 使用贪心解码，`max_new_tokens=16`。
- 配对臂：direct、固定链原样重试、固定链策略修正、Agentic 原样重试、Agentic 策略修正。
- 预算：`max_model_calls=5`，每个子任务最多一次额外尝试，预算包含最终 VQA。
- 故障：仅对 `DETAILED_CAPTION` 的首次尝试注入异常，`fault_rate=1.0`、`fault_seed=42`；direct 和最终 VQA 不注入。
- 统计：相同样本 ID 配对，200 次 bootstrap，种子 42，95% 置信区间。各臂独立加载模型，延迟只作描述，不作严格性能比较。

## 最终结果

| 配对臂 | 正确数 / N | EM | 平均模型调用 | 注入故障恢复率 |
| --- | ---: | ---: | ---: | ---: |
| direct | 2 / 4 | 50.0% | 1.0 | — |
| fixed_pipeline:retry | 0 / 4 | 0.0% | 5.0 | 4 / 4（100%） |
| fixed_pipeline:corrective | 0 / 4 | 0.0% | 5.0 | 4 / 4（100%） |
| agentic:retry | 0 / 4 | 0.0% | 4.0 | 4 / 4（100%） |
| agentic:corrective | 0 / 4 | 0.0% | 4.0 | 4 / 4（100%） |

固定链和 Agentic 的 `retry → corrective` EM 差值均为 0，区间均为 `[0, 0]`。direct 的 95% EM 区间为 `[0%, 100%]`，直观反映了 4 题样本的不确定性。

所有 20 条预测均无执行异常，且均未超过 5 次模型调用。策略修正臂确实把失败后的生成参数从空覆盖改为 `num_beams=2`；原样重试臂的工具、输入和参数保持不变。恢复率只表示同一子任务后续通过现有结构验证，不表示答案语义正确。

## 真实运行暴露并修复的问题

1. **Decoder-only 输出污染**：PaliGemma 返回“输入 + 续写”，旧高层解码没有先移除输入，导致 `<image>`、prompt 和 `<eos>` 混入答案与工具输出。现在图片级生成会先按架构切除 prompt token，并清理序列边界标记，同时保留定位结构 token。
2. **状态簿记被误作视觉证据**：旧 GQA 上下文使用 `2 descriptions`、`1 pending issues` 等紧凑状态摘要，模型会复述这些元信息。现在最终 VQA 接收真实描述、检测框、OCR、定位和计数内容，不接收待处理问题计数。
3. **实验配置可复现性**：CLI 新增 `--max-new-tokens` 与 `--num-beams`；新增官方 GQA 选择性下载和分片合并脚本，保留来源、种子、哈希和源清单。

## 尚未解决的问题

- PaliGemma 的 `detect` 更适合指定对象查询，当前固定链的“检测全部对象”空调用返回空文本。检测步骤全部未通过结构验证，因此这批 pipeline 不是有效的全对象检测能力对照。
- 加入较长的视觉描述后，PaliGemma 在部分样本上生成描述性长句，而非 GQA 短答案；16 token 还会截断部分输出。需要单独优化证据提示和短答案约束，再开展规模实验。
- 恢复策略目前只改变确定性启发式动作。本批 `num_beams=2` 改变了部分输出，但没有带来正确答案；不能把恢复率 100% 解释为策略收益。
- 当前验证仍以结构和非空检查为主，没有语义验证、证据一致性人工审计或 oracle 恢复上限。

## 复现入口

准备小规模官方数据：

```bash
.venv/bin/python scripts/prepare_gqa_subset.py \
  --output data/gqa/val_balanced_seed42_n32 \
  --max-samples 32 \
  --seed 42
```

合并同配置、同样本的独立策略分片：

```bash
.venv/bin/python scripts/merge_gqa_shards.py \
  --output runs/gqa_real_pilot/final \
  runs/gqa_real_pilot/final_shards/direct \
  runs/gqa_real_pilot/final_shards/fixed_retry \
  runs/gqa_real_pilot/final_shards/fixed_corrective \
  runs/gqa_real_pilot/final_shards/agentic_retry \
  runs/gqa_real_pilot/final_shards/agentic_corrective
```

各分片的数据、预算、故障与统计参数保存在对应 `manifest.json`；最终合并清单保留所有源清单。模型与设备信息以本文协议记录为准，具体数值以 `comparison.json` 和 `predictions.jsonl` 为准。
