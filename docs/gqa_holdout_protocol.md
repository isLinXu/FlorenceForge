# GQA 独立冻结评测协议 v1

## 当前状态

协议文件：`configs/gqa_paligemma_holdout_v1.json`。

当前状态为 `frozen`：512 题、489 张图片已下载并完成一次性哈希绑定，独立校验全部通过。数据与全部 32 个开发题无交集，所有图片均可由数据加载器解析。五臂模型运行、合并与最终审计现已完成，结果见 [GQA 512 题独立冻结实验报告](gqa_holdout512.md)；预设主要比较未达到支持门槛。

问题文件 SHA-256 为 `7c510431f05e20aac9235b17fec2269cc3228b99e30c21797eed98de93225c06`，题目 ID 集合 SHA-256 为 `7c6ea45cdf76c1f27ee7e3136cde5e27b5cdbff9cb223caafd4faa0ce6d06ab6`。难度分层为 2 步 158 题、3+ 步 354 题，没有 1 步或 unknown 样本；后续不能报告本批的 1 步分层结果。此后代码、提示、模型、开发集清单或评测数据发生变化，校验都会失败。

## 独立性与样本规则

- 来源：官方 GQA `val_balanced`，与开发集相同分布。
- 新样本数：512；采样种子：`20261027`。
- 排除 `data/gqa/val_balanced_seed42_n32/subset_manifest.json` 中的全部 32 个开发题，而不只排除参与调试的 4 题。
- 先排除开发题，再用独立随机数生成器采样；保留题目在官方文件中的原始顺序。
- 新输出目录：`data/gqa/val_balanced_holdout_seed20261027_n512/`。
- 在冻结评测完成前，不根据新样本的预测、答案、检测框或失败案例修改系统。若据此调参，该批数据立即降级为开发数据，后续确认实验必须另取新样本。
- 512 题是下一道独立验证门槛，不预先宣称其统计功效足以支撑论文。若主要比较的效应较小，应如实报告精度不足或负面结果，不能反复扩样直到区间跨零。

## 对照与执行参数

五个配对臂保持不变：

1. `direct`：单次 VQA 参考基线；
2. `fixed_retry`：固定工具链，原样重试；
3. `fixed_corrective`：固定工具链，策略修正；
4. `agentic_retry`：Agentic 编排，原样重试；
5. `agentic_corrective`：Agentic 编排，策略修正。

| 参数 | 冻结值 |
| --- | --- |
| 模型 | 本地 PaliGemma 3B Mix 224，全部 11 个模型文件记录 SHA-256 |
| 设备 | Apple MPS |
| 最大模型调用 | 5，包含最终 VQA |
| 每个子任务额外尝试 | 1 |
| 常规解码 | `max_new_tokens=16`、`num_beams=1` |
| corrective | 故障步骤第二次尝试使用 `num_beams=2` |
| 故障 | 仅 `DETAILED_CAPTION` 首次尝试，`error` |
| 故障率与种子 | 1.0；42 |
| direct 与最终 VQA | 不注入故障 |
| 批大小 | 8，可跳过已完成批次 |
| 置信区间 | 2000 次 paired percentile bootstrap，95%，种子 42 |

各实验臂使用相同题目、模型、故障计划和最大调用预算。direct 与 pipeline 的推理路径和平均调用数不同，只作描述性参考，不作为恢复机制的直接证据。

## 主要终点与决策规则

### 唯一主要比较

`agentic:corrective − agentic:retry` 的逐题配对 EM 差值。

主要终点是 GQA 官方短答案经既定保守归一化后的 Exact Match。执行异常和空答案保留在分母中，不得删除失败样本。

当前阶段的最低支持条件预先设为：

- 观察到的 EM 提升至少 **5 个百分点**；
- 配对 95% bootstrap 区间不包含 0；
- 不增加最大模型调用预算；
- 同时公开逐题预测、工具轨迹、成本和失败记录。

若未满足，不宣称 corrective 有效。该门槛是工程决策规则，不等同于已经完成功效分析，也不保证结果具有论文级普适性。

### 次要与描述性分析

- 固定链 `corrective − retry`；
- 相同 corrective 策略下 `agentic − fixed_pipeline`；
- direct 与其余四臂的差异；
- 按真实结构步数分层的 EM；
- 注入故障恢复率、检测非空率、计划可执行率、异常短答率；
- 平均模型调用、P50/P95 延迟和单位正确答案成本。

恢复率、输出发生变化、检测非空和结构验证通过均不是主要终点，不能替代最终答案或语义证据质量。

## 防漂移机制

冻结协议记录：

- 11 个核心代码与执行脚本的 SHA-256；
- 本地模型目录内全部 11 个文件的 SHA-256，包括权重、配置和分词器文件；
- 32 题开发清单的哈希与排除 ID 集合哈希；
- 采样种子、样本数、五臂、预算、故障与统计配置。

绑定数据时再记录问题文件、子集清单和题目 ID 的 SHA-256。每次正式运行还逐张校验图片哈希。每个实验臂的合并清单记录冻结协议路径和协议文件哈希。

冻结校验只能发现已纳入哈希的文件变化，不能证明整个依赖环境绝对不变；Python、关键依赖、Git 脏状态和时间仍由运行清单补充记录。

## 执行步骤

### 1. 下载并生成独立子集

```bash
.venv/bin/python scripts/prepare_gqa_subset.py \
  --output data/gqa/val_balanced_holdout_seed20261027_n512 \
  --max-samples 512 \
  --seed 20261027 \
  --exclude-manifest data/gqa/val_balanced_seed42_n32/subset_manifest.json
```

这一步下载官方问题和对应图片，不运行模型。不得把输出目录改回 32 题开发目录。

### 2. 一次性绑定数据哈希

```bash
.venv/bin/python scripts/freeze_gqa_protocol.py \
  --protocol configs/gqa_paligemma_holdout_v1.json \
  --bind-data
```

绑定会检查样本数、种子、排除集合、题目顺序、问题文件和全部图片。重复绑定会被拒绝。

### 3. 正式运行前验证

```bash
.venv/bin/python scripts/freeze_gqa_protocol.py \
  --protocol configs/gqa_paligemma_holdout_v1.json \
  --verify
```

### 4. 分批运行五臂

```bash
for arm in direct fixed_retry fixed_corrective agentic_retry agentic_corrective; do
  .venv/bin/python scripts/run_gqa_batched.py \
    --protocol configs/gqa_paligemma_holdout_v1.json \
    --arm "$arm" || exit 1
done
```

使用 `--protocol` 时不允许覆盖模型、数据、预算、解码、故障或统计参数。断点续跑只跳过预测完整且题目 ID 顺序一致的批次。

### 5. 合并配对结果

```bash
.venv/bin/python scripts/merge_gqa_shards.py \
  --output runs/gqa_holdout_seed20261027_n512/final \
  runs/gqa_holdout_seed20261027_n512/shards/direct \
  runs/gqa_holdout_seed20261027_n512/shards/fixed_retry \
  runs/gqa_holdout_seed20261027_n512/shards/fixed_corrective \
  runs/gqa_holdout_seed20261027_n512/shards/agentic_retry \
  runs/gqa_holdout_seed20261027_n512/shards/agentic_corrective
```

合并后先核对五臂样本 ID、执行异常、预算和协议哈希，再读取主要比较。无论结果正负，都保留原始产物并更新研究报告。
