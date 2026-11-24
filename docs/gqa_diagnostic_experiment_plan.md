# GQA 新开发集因果诊断实验方案 v1

## 1. 目标与边界

本方案用于回答三个问题：

1. 当前 Pipeline 的性能损失主要来自多步架构、注入故障，还是工具证据质量？
2. 中间 Caption 长度和最终答案转换分别造成多少损失？
3. 后续研究应优先设计语义证据验证、选择性 Agent，还是最终答案消费模块？

这是一轮**开发集机制诊断**，不是新的独立确认实验。可以在本批上调整方法，但所有随后确认实验必须另取未触碰 holdout。不得继续使用已分析的 32 题或 512 题数据调参。

当前 512 题实验的唯一主要结论保持不变：Beam Corrective 未达到预设支持门槛。本方案不再重复验证该策略，而是解释系统瓶颈。

## 2. 数据与实验单元

256 题开发集已生成并通过完整性审计：

- 目录：`data/gqa/val_balanced_dev_seed20261028_n256/`；
- 题目来源：官方 GQA `val_balanced`；
- 种子：`20261028`；
- 与原 32 题开发集、已分析的 512 题集合分别及合并后的题目 ID 交集均为 0，共排除 544 个旧题目 ID；
- 256 个题目 ID 全部唯一，对应 253 张图片；250 张图片各 1 题，3 张图片各 2 题；
- 分层、图片哈希、排除约束和镜像映射记录保存在 `subset_manifest.json` 与 `subset_audit.json`；
- 后续实验按题目配对，同时记录图片 ID，统计时使用按图片聚类的敏感性分析。

采样与排除命令为：

```bash
.venv/bin/python scripts/prepare_gqa_subset.py \
  --output data/gqa/val_balanced_dev_seed20261028_n256 \
  --max-samples 256 \
  --seed 20261028 \
  --exclude-manifest data/gqa/val_balanced_seed42_n32/subset_manifest.json \
  --exclude-manifest data/gqa/val_balanced_holdout_seed20261027_n512/subset_manifest.json
```

官方逐图下载过慢，最终 253 张图片统一使用 Hugging Face `vikhyatk/gqa-val` Parquet 镜像，不与官方 JPEG 字节混合。镜像文件 SHA-256 为 `cc13305806b7318787ed34728731061c23fd7cb81914fe656d3b6653599a45d5`。252 张图片通过整张图片的官方完整 QA 集合唯一匹配；图片 `4268` 只有一道通用题，QA 对应多个镜像行，因此再用官方参考图取得唯一的同尺寸、最低解码 RGB 平均绝对误差匹配（候选行 5481，MAE 0.024688）。16 张官方参考图与对应镜像尺寸全部一致，像素 MAE 范围为 0.002828–5.922898；JPEG 字节均不同，说明存在重编码，不能声称字节一致。全部 253 张最终镜像图片均已通过解码与清单哈希验证。

镜像补齐复现命令为：

```bash
.venv/bin/python scripts/complete_gqa_subset_from_parquet.py \
  --subset data/gqa/val_balanced_dev_seed20261028_n256 \
  --official-questions data/gqa/_cache/val_balanced_questions.json \
  --parquet data/gqa/_cache/vikhyatk-gqa-val.parquet \
  --expected-parquet-sha256 cc13305806b7318787ed34728731061c23fd7cb81914fe656d3b6653599a45d5 \
  --exclude-manifest data/gqa/val_balanced_seed42_n32/subset_manifest.json \
  --exclude-manifest data/gqa/val_balanced_holdout_seed20261027_n512/subset_manifest.json
```

实际分层分布如下；完整全局／局部问题组计数见审计文件：

| 分层 | 分布 |
| --- | --- |
| 语义步数 | 2 步 76 题；3 步 124 题；4 步 21 题；5 步 25 题；7 步 10 题 |
| 语义步数组 | 2 步 76 题；3+ 步 180 题 |
| `types.structural` | query 140；verify 42；choose 35；logical 33；compare 6 |
| `types.semantic` | rel 114；attr 76；obj 33；cat 21；global 12 |
| 全局问题组 | 无全局组 119；其余计数完整保存在审计文件中 |

当前采样器是题目级随机采样，**没有按图片分组或问题类型强制分层**，以上只是冻结样本的实际分布。若要强制分层或组采样，需要另建并冻结新清单，不能静默替换本批。256 题用于机制筛查和工程决策，不预设其具有论文级统计功效。先运行 32–64 题冒烟以检查轨迹与成本账本，再完成全量；冒烟样本仍属于开发集。

## 3. 现有能力与实现缺口

| 实验能力 | 当前状态 | 使用限制 |
| --- | --- | --- |
| Direct、Fixed、Agentic | 已有 | 可复用同一题目和模型 |
| 无故障 Pipeline | 已有 | 使用 `--fault-rate 0` |
| 100% Caption 首次执行故障 | 已有 | 使用 `--fault-rate 1 --fault-type error` |
| 全局生成长度调整 | 已有 | `--max-new-tokens` 同时影响 Caption、Detection 和最终 VQA，不是 Caption 独立消融 |
| Caption 独立长度调整 | 未实现 | 需要按任务覆盖生成长度，并记录真实 token 数 |
| Oracle Evidence | 未实现 | 需要由 GQA 场景图与语义程序构造 answer-free 证据适配器 |
| Direct + 单项工具证据 | 未实现 | 需要独立证据注入臂，不能用现有 Fixed 结果代替 |
| 完整计算成本账本 | 部分已有 | 有逻辑调用和延迟；仍需真实前向调用、生成 token、beam 与峰值内存 |
| 跨故障条件配对分析 | 需适配 | 不同条件的同名臂不能直接合并，应按 `question_id` 做外部队列比较 |

**重要：**不要把无故障与有故障的 `fixed_pipeline:retry` 分片直接交给现有合并器。同名 `comparison_mode` 会被混合，破坏样本配对。应保留独立目录，再用诊断比较脚本按 ID 对齐。

## 4. 核心实验矩阵

### P0：最小因果拆解，最高优先级

| 编号 | 对照 | 固定条件 | 识别目标 |
| --- | --- | --- | --- |
| E1 | Direct vs 无故障 Fixed Retry | 同题、同模型、无故障 | 多步链路与答案转换的整体损失，不是纯规划因果效应 |
| E2 | 无故障 Fixed Retry vs 有故障 Fixed Retry | 仅改变目标故障条件 | 故障及后续重试对 EM 的影响 |
| E3 | 无故障 Agentic Retry vs 无故障 Fixed Retry | 仅改变规划器 | 当前动态规划在无故障条件下的描述性增益 |
| E6 | 原始证据 vs Oracle Evidence | 同计划、同最终 VQA、同预算 | 工具证据质量造成的损失上限 |

E1 仍同时包含分解、工具表示和提示差异，不能单独归因于“规划”。E3 才是当前规划器之间更直接的比较，但仍不代表通用 Agentic 方法。

建议第一轮先跑 E1–E3；E6 在证据适配器通过泄漏审计后运行。若只能优先一组新增实验，优先 E2；若只能优先一项新实现，优先 E6。

### P1：中间表示与答案接口诊断

| 编号 | 对照 | 主要用途 | 注意事项 |
| --- | --- | --- | --- |
| E4 | Caption tokens 16 / 32 / 64 | 判断中间证据是否被截断 | 必须实现 Caption 独立覆盖；128 仅在仍有明显截断时追加 |
| E5 | Direct、Direct + Caption、Direct + Detection | 判断单类证据是增益还是污染 | 新增臂需保持最终 VQA 提示与评分一致 |
| E7 | 当前答案接口 vs 问题类型约束接口 | 分离格式失败与视觉推理失败 | 保留原始 EM，另报格式合法率和规范化后 EM |

E4 不应直接用现有全局 `--max-new-tokens` 冒充 Caption-only 消融。若先做全局长度冒烟，必须明确它同时改变 Detection 和最终答案长度。

### P2：语义恢复与选择性 Agent

只有在 P0／P1 明确瓶颈后再进入：

- **语义证据验证**：分别检查 grounding、relevance、consistency、sufficiency，不再把非空框或合法 Caption 当作语义正确。
- **定向恢复**：重新查询目标、切换工具、拒绝无关证据或保留 Direct 答案，而非只改变 beam。
- **Direct-first Selective Agent**：默认 Direct，仅在预期收益经过开发集校准且超过成本阈值时调用工具。
- **成本—效果 Pareto**：同时报告 EM、真实前向调用、生成 token、延迟和峰值内存。

这些属于新方法研发，不能在本开发集上同时宣称独立确认。

## 5. 立即可执行的 P0 运行模板

以下命令仅生成各条件产物，不自动完成跨条件统计。模型、解码、调用预算与 512 题实验保持一致；无故障臂不注入故障。

新诊断入口会在每次真实后端生成时，从返回的 token 序列记录实际生成 token 数，并聚合到逐题 `cost_metrics`。CUDA 记录设备峰值内存；MPS／CPU 没有可用的设备峰值接口，因此记录生成期间每 `0.01` 秒采样的进程 RSS 峰值，并标记为 `process_rss_sampled`。进程 RSS 不是设备显存，不能与 CUDA 数值直接比较。旧 512 题账本中的 token／内存缺失值仍保留为 `null`，不会回溯估算。

真实模型冒烟已于 2026-10-30 完成：在既有 32 题开发集抽取 2 题，以 MPS 运行 PaliGemma、贪心解码和 `max_new_tokens=16`。Direct 共 2 次真实 VQA 调用，产生 5 个返回生成 token；无故障 Fixed Retry 每题执行两次 OD、一次 Caption 和一次最终 VQA，共 8 次真实调用，产生 85 个 token。100% 首次 Caption 故障的 Fixed Retry 共 10 次逻辑调用，其中 2 次注入故障未进入模型，剩余 8 次真实前向均成功记录，两题均完成恢复，实际生成 token 仍为 85。Agentic Retry 根据题目动态执行 4 次和 2 次真实调用，分别产生 46 和 37 个 token，合计 83 个；其中一题 `orchestrator_success=false`，该状态如实保留，不影响成本事件完整性。四臂全部真实生成事件的 `error` 均为 `null`，逐题事件序列、预测 `cost_metrics` 与四臂汇总账本完全一致，token／内存覆盖率均为 `2/2`，内存口径均为 `process_rss_sampled`。产物位于 `runs/gqa_cost_smoke_n2/`。本次仅验证测量链路，不构成模型效果或成本差异的统计结论；CUDA 设备峰值尚未实测。

批处理与续跑冒烟也已完成：从同一既有开发集构造独立 4 题输入，以每批 2 题运行 Direct，两批各记录 2 次真实生成，合并后共 4 次真实前向、8 个生成 token，token／内存覆盖率均为 `4/4`。原命令第二次执行时两个完整批次均被跳过，未重新加载模型；合并预测顺序、逐批事件和最终 manifest 中的成本测量说明一致。产物位于 `runs/gqa_cost_batch_smoke_n4/`。

```bash
DATA=data/gqa/val_balanced_dev_seed20261028_n256/questions.json
IMAGES=data/gqa/val_balanced_dev_seed20261028_n256/images
MODEL=models/paligemma-3b-mix-224

# Direct：整个新开发集只需运行一次。
.venv/bin/python scripts/run_gqa_diagnostic_batched.py \
  --arm direct --model "$MODEL" --data "$DATA" --image-root "$IMAGES" \
  --output-root runs/gqa_diagnostic_dev_v1/nofault \
  --batch-size 8 --device mps --max-model-calls 5 \
  --max-new-tokens 16 --num-beams 1 --seed 42 --gqa-max-retries 1 \
  --fault-rate 0 --fault-type error --fault-seed 42 \
  --bootstrap-samples 2000 --bootstrap-seed 42

# 无故障 Fixed。
.venv/bin/python scripts/run_gqa_diagnostic_batched.py \
  --arm fixed_retry --model "$MODEL" --data "$DATA" --image-root "$IMAGES" \
  --output-root runs/gqa_diagnostic_dev_v1/nofault \
  --batch-size 8 --device mps --max-model-calls 5 \
  --max-new-tokens 16 --num-beams 1 --seed 42 --gqa-max-retries 1 \
  --fault-rate 0 --fault-type error --fault-seed 42 \
  --bootstrap-samples 2000 --bootstrap-seed 42

# 无故障 Agentic。
.venv/bin/python scripts/run_gqa_diagnostic_batched.py \
  --arm agentic_retry --model "$MODEL" --data "$DATA" --image-root "$IMAGES" \
  --output-root runs/gqa_diagnostic_dev_v1/nofault \
  --batch-size 8 --device mps --max-model-calls 5 \
  --max-new-tokens 16 --num-beams 1 --seed 42 --gqa-max-retries 1 \
  --fault-rate 0 --fault-type error --fault-seed 42 \
  --bootstrap-samples 2000 --bootstrap-seed 42

# 有故障 Fixed：独立输出目录，禁止与无故障同名臂直接合并。
.venv/bin/python scripts/run_gqa_diagnostic_batched.py \
  --arm fixed_retry --model "$MODEL" --data "$DATA" --image-root "$IMAGES" \
  --output-root runs/gqa_diagnostic_dev_v1/fault \
  --batch-size 8 --device mps --max-model-calls 5 \
  --max-new-tokens 16 --num-beams 1 --seed 42 --gqa-max-retries 1 \
  --fault-rate 1 --fault-type error --fault-seed 42 \
  --fault-tool DETAILED_CAPTION --bootstrap-samples 2000 --bootstrap-seed 42
```

无故障三臂内部可以合并：

```bash
.venv/bin/python scripts/merge_gqa_shards.py \
  --output runs/gqa_diagnostic_dev_v1/nofault/final \
  runs/gqa_diagnostic_dev_v1/nofault/shards/direct \
  runs/gqa_diagnostic_dev_v1/nofault/shards/fixed_retry \
  runs/gqa_diagnostic_dev_v1/nofault/shards/agentic_retry
```

E2 使用已实现的跨条件入口读取两个同名臂，为条件名添加 `nofault:`／`fault:` 前缀后计算差值；原始预测保持不变：

```bash
.venv/bin/python scripts/compare_gqa_conditions.py \
  --output runs/gqa_diagnostic_dev_v1/fault_vs_nofault \
  --condition nofault=runs/gqa_diagnostic_dev_v1/nofault/shards/fixed_retry \
  --condition fault=runs/gqa_diagnostic_dev_v1/fault/shards/fixed_retry

.venv/bin/python scripts/build_gqa_cost_ledger.py \
  --output runs/gqa_diagnostic_dev_v1/cost \
  --condition direct=runs/gqa_diagnostic_dev_v1/nofault/shards/direct \
  --condition nofault_fixed=runs/gqa_diagnostic_dev_v1/nofault/shards/fixed_retry \
  --condition nofault_agentic=runs/gqa_diagnostic_dev_v1/nofault/shards/agentic_retry \
  --condition fault_fixed=runs/gqa_diagnostic_dev_v1/fault/shards/fixed_retry
```

比较入口要求各条件只有一个原始臂、题目 ID 及顺序完全一致，并拒绝数据哈希或非故障预算／解码配置变化。成本账本输出逐题 JSONL、汇总 JSON 和 Markdown；逻辑调用、真实前向、beam-call units、延迟与指标覆盖率分开记录。

## 6. Oracle Evidence 的实现约束

E6 是本方案最关键的新增诊断，但必须避免把答案直接泄漏给最终 VQA：

1. 输入仅使用图像、问题语义程序和场景图，不读取 `answer` 字段来构造证据。
2. 从语义程序确定目标、参考对象、属性与关系，再提取相应场景图节点和边。
3. 保存从问题程序到证据节点的可复核映射，不允许人工按 gold answer 挑选证据。
4. Oracle 臂与原始证据臂共享最终 VQA、提示、答案归一化和调用预算。
5. 分别替换 Detection、Caption／Relation 证据，优先做单项替换，再做全部替换。
6. 明确 Oracle Evidence 是诊断上界，不是可部署方法，也不计入公平算法优势。

建议输出三个臂：`raw_evidence`、`oracle_grounding`、`oracle_full`。如果 Oracle 提升很小，不应继续把主要精力投入更复杂的工具重试，而应检查计划表达和最终证据消费。

## 7. 指标、统计与成本账本

### 每个对照必须报告

- 配对 EM 差、95% paired bootstrap CI、仅 baseline／candidate 答对数；
- 双侧精确 McNemar 检验作为补充，不替代效应量与实际意义门槛；
- 按图片聚类 bootstrap 敏感性分析；
- 2 步／3+ 步及问题类型分层，全部标注为开发集描述；
- 空预测、超过 4 词、`via`、执行错误、检测非空率；
- Caption 真实生成 token 分布、命中长度上限比例、事实／相关性人工审计；
- 逻辑尝试数、真实模型前向数、生成 token、beam、P50／P95 延迟、峰值内存。

同一 Bootstrap 种子可沿用 42，重采样 2000 次。诊断阶段允许多组比较，但不得挑选显著结果包装成唯一主要终点；完整列出所有运行过的对照。

## 8. 工程决策规则

以下阈值用于下一轮工作排序，不是论文显著性结论：

| 观察 | 优先解释 | 下一步 |
| --- | --- | --- |
| 有故障 Fixed 相对无故障下降至少 5 pp，且区间不跨 0 | 故障与恢复确实造成明显损失 | 保留故障恢复研究，并加入语义故障 |
| 无故障 Fixed 仍明显低于 Direct | 损失不能归因于故障 | 优先检查分解、证据与答案接口 |
| Oracle Evidence 相对原始证据提升至少 10 pp | 工具证据质量是重要瓶颈 | 优先语义验证和定向重取证据 |
| Oracle Evidence 提升不足 5 pp，但 Pipeline 仍大幅落后 | 证据替换未解决主要问题 | 优先计划表达、最终 VQA 和答案接口 |
| Caption 增加长度降低截断但 EM 不升 | 长度不是充分条件 | 不再盲目增加 token，转向相关性与消费方式 |
| 答案接口修复长答案／`via` 后仍有大量共同错误 | 格式不是主要剩余瓶颈 | 转向视觉证据和关系推理 |
| Agentic 无故障增益仍存在且调用更少 | 选择性规划值得保留 | 研究按需跳过步骤，并另取确认集 |

不要为了让某一区间变正而反复扩样或删除异常样本。所有执行异常、空答案和失败恢复保留在分母中。

## 9. 推荐执行顺序

1. **诊断比较与成本账本已完成**：同名条件臂通过显式前缀配对，真实前向、beam-call units、延迟和测量覆盖率已可审计。
2. **真实 token／内存仪表已完成**：诊断运行入口直接记录返回序列中的实际生成 token；CUDA 使用设备峰值，MPS／CPU 使用带 `process_rss_sampled` 标记的进程 RSS 采样峰值。历史账本的缺失值仍保留为 `null`。
3. **新开发集 32 题 E1–E3 与失败审计已完成**：四条件产物、配对比较和成本账本见第 10 节，17 题逐题审计见第 11 节，不自动扩大样本。
4. **E7 答案接口固定轨迹重放已完成**：格式合法率由 23／32 增至 31／32，原始 EM 由 16／32 变为 17／32，新增答对 4 题、回归 3 题；仅保留为诊断变体，见第 12 节。
5. **E6 Oracle Full 已实现并完成 32 题真实重放**：原始 EM 由 E7 的 17／32 变为 23／32，但仍有 9 个错误和 1 个新增回归；数据、泄漏测试、配对比较与成本见第 13–14 节。
6. **E8 Target Order 单变量对照已完成**：完整 32 题上 EM 由 E6 的 23／32 变为 22／32，无新增答对、回归 1 题；简单目标优先重排未解决主要证据消费错误，见第 16 节。
7. **停止在同一 32 题上追逐顺序或提示收益**；冻结最终方法后另取新 holdout，预先声明唯一主要终点、最小重要提升和成本预算。

本轮不建议立即训练模型，也不建议继续扩大 Beam Corrective 实验。先用最小对照确定瓶颈，再决定算法创新方向。

## 10. 新开发集 32 题 E1–E3 真实模型冒烟（2026-10-31）

### 输入与固定配置

- 输入：`data/gqa/val_balanced_dev_seed20261028_n256/smoke_seed42_n32/questions.json`，SHA-256 为 `1474e0c424625c06ea9df97c0d091025e13cc010d94fd80c8c41daa5832b7126`。
- 共 32 题、32 图，其中 2 步 8 题、3+ 步 24 题；四个条件均按原输入顺序保留完整 32 题。
- 模型为 `models/paligemma-3b-mix-224`，MPS，贪心解码，`max_new_tokens=16`，`max_model_calls=5`，`gqa_max_retries=1`，数据与故障种子均为 42。
- 有故障条件仅对 `DETAILED_CAPTION` 首次尝试注入 error，参数为 `fault_rate=1`、`fault_type=error`、`fault_seed=42`；无故障条件不注入。
- 输出根目录为 `runs/gqa_diagnostic_dev_v1_smoke_n32/`。三臂对照位于 `nofault/final/`，E2 位于 `fault_vs_nofault/`，成本账本位于 `cost/`。

### 分片与超时处理

Direct 以 8 题一批运行。无故障 Fixed 采用批次与单题断点续跑；无故障 Agentic 的首两题来自 `nofault/batch_runs/agentic_retry/batch_00`，其余按原顺序合并 `agentic_singles/<questionId>/`。有故障 Fixed 全部使用独立的 `fault_fixed_singles/<questionId>/`，没有与无故障目录混合。

外部前台执行期限为 300 秒；超时只终止当前进程，已完成单题在续跑时跳过。以下样本保留为显式失败，空预测计入 EM 分母，没有删除或反复盲目重试：

- `09993428`：无故障 Fixed、无故障 Agentic、有故障 Fixed 均在长上下文执行中超过 300 秒。
- `06111367`：无故障 Agentic 超过 300 秒。

超时样本没有完整成本事件日志，token 与内存字段保持 `null`。无故障 Agentic 的两个超时行以及有故障 Fixed 的超时行，逻辑调用数使用 0 占位并标记 `logical_call_counts_unavailable=true`；有故障 Fixed 的该行另标记 `fault_recovery_unavailable=true`。无故障 Fixed 的超时行保留部分观测到的 2 次工具调用和 3 次逻辑模型调用，因此成本账本推导的 109 次前向包括这 3 次非完整实测调用；其余 31 题完整实测前向合计为 106 次。跨臂成本比较必须同时查看覆盖率，不能把缺失成本当作零成本。

### 观察结果

| 条件 | 正确／N | EM | 执行超时 | 重试总数 | 注入故障 | 完整实测恢复 | 成本账本前向 | 已测生成 token | token／内存覆盖 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 23／32 | 71.88% | 0 | 0 | 0 | — | 32 | 65 | 32／32 |
| 无故障 Fixed Retry | 16／32 | 50.00% | 1 | 13 | 0 | — | 109（含超时行 3 次部分观测） | 1811 | 31／32 |
| 无故障 Agentic Retry | 16／32 | 50.00% | 2 | 13 | 0 | — | 98 | 1701 | 30／32 |
| 有故障 Fixed Retry | 16／32 | 50.00% | 1 | 44 | 31 个完整计数，另 1 题不可判定 | 31／31 | 106 | 1811 | 31／32 |

已测 token 列是覆盖样本的部分合计，不是完整 32 题总成本；账本 JSON 在覆盖不完整时将完整总计保持为 `null`。内存口径均为 `process_rss_sampled`，不是 MPS 设备显存。

- **E1**：Direct 相对 Fixed 和 Agentic 的观察 EM 差均为 +21.88 个百分点；配对报告中反向差值的 95% percentile bootstrap 区间均为 `[-37.50, -6.25]` 个百分点。该现象支持优先排查多步证据与答案接口，但 32 题冒烟不构成统计确认或机制归因。
- **E2**：有无故障 Fixed 都是 16／32，逐题正误没有分歧。31 个具有完整结构化故障记录的样本均在同一步骤的后续尝试中通过现有验证器；`09993428` 的恢复状态不可判定。两种条件的 31 个完整成本样本均为 106 次真实前向、1811 个生成 token，故障注入本身没有进入模型后端。
- **E3**：Agentic 与 Fixed 都是 16／32，逐题正误没有分歧；两者超时数量与成本覆盖率不同，不能据此宣称 Agentic 降低成本。

本轮仅验证真实模型执行、断点合并、故障记录与成本测量链路。不得把这些描述性差值写成论文显著性结论，也不得为了扩大差异而删除超时或继续调参。是否扩样须在独立协议下另行决策。

## 11. 17 题逐题失败审计与下一步选择

已审计 Direct 独占答对 8 题、Pipeline 独占答对 1 题和共同错误 8 题。报告位于 `runs/gqa_diagnostic_dev_v1_smoke_n32/failure_audit/failure_audit.md`，完整轨迹与人工标签分别位于同目录 `key_cases.json` 和 `case_annotations.json`。

Fixed 的 16 个失败按主要候选瓶颈互斥分派为：E7 答案接口／证据消费 7 题、E6 目标／关系／细粒度证据 8 题、运行时上下文与超时 1 题。Fixed 全集合有 4 个长句、3 个 `via` 和 1 个超时；另有 1 个 yes／no 类型错误。至少 5 个错题的 Caption 已包含正确答案或强相关证据但最终答案错误，说明不能只靠替换证据解释全部差距。

**决策调整为先 E7、后 E6。** E7 先固定工具轨迹，只改变最终答案接口，隔离 `via`、长句、答案类型和证据消费问题；原始 EM 保持主指标，同义词或语义等价只作预先冻结的次要评估。E6 随后覆盖剩余属性、关系和类别证据失败，并须先补齐场景图及 answer-free 泄漏审计。`09993428` 与 Agentic 的 `06111367` 超时作为独立上下文／预算工程项处理。

这些标签来自 32 题事后审计，不是已测可恢复数量或预期提升；E7 仍先在同一冒烟集做工程验证，不扩展到 256 题。

## 12. E7 问题类型答案接口固定轨迹重放

实现位于 `florence_forge/evaluation/gqa_answer_interface.py` 与 `gqa_answer_replay.py`，入口为 `scripts/run_gqa_answer_replay.py`。接口只读取问题、`types.structural` 和选择题声明选项，不读取 `answer`／`fullAnswer`；机制是题型感知提示与表面格式验证，不是硬约束解码或语义答案修正。GQA 相关 71 项测试通过。

重放复用原 Fixed 工具轨迹，31 个可运行样本各调用一次最终 VQA，`09993428` 保持源超时。完整结果位于 `runs/gqa_diagnostic_dev_v1_smoke_n32/e7_answer_replay/`：

- 原始 EM：16／32 → 17／32，观察差 +3.12 个百分点，95% paired bootstrap CI 为 `[-12.50, +18.75]`，不宣称统计提升。
- 格式合法率：23／32 → 31／32；超过 4 词由 4 降为 0，`via` 由 3 降为 0；空预测和执行错误仍各为 1。
- 新增答对：`06111367`、`05935850`、`10351208`、`01582989`。
- 回归：`09270883`、`00754835`、`03680627`，后续实验必须保留为回归案例。
- 共 15 题预测文本改变。`09427145`、`04250828`、`07570468` 等虽然形式改善，原始 EM 仍未通过，不做事后同义词回填。
- 重放测量为 31 次真实最终 VQA 前向、68 个生成 token，31 次事件均无错误；这些是**最终答案重放成本，不是完整 Pipeline 成本**，通用比较报告中的调用与延迟差不能作端到端解释。

当前 E7 仅保留为诊断变体，不直接部署，也不继续在同一 32 题上调提示。下一步进入 E6，并保留最终 VQA 证据消费问题与超时问题作为独立诊断方向。

## 13. E6 Oracle Evidence 数据与适配器准备（2026-11-01）

本轮只完成场景图、answer-free 适配器、泄漏／映射测试与 32 题覆盖审计，**尚未运行 E6 真实模型对照，也未扩样**。实现位于 `florence_forge/evaluation/gqa_oracle_evidence.py`，产物入口为 `scripts/build_gqa_oracle_evidence.py`。

- 冻结的 32 题、32 图场景图位于 `data/gqa/val_balanced_dev_seed20261028_n256/smoke_seed42_n32/scene_graphs/`，问题 SHA-256 保持为 `1474e0c424625c06ea9df97c0d091025e13cc010d94fd80c8c41daa5832b7126`，缺失图像为 0。
- 官方站点分段下载持续超时／限流，因此本轮使用保留官方 `imageId`、对象 ID、属性、坐标与关系的 Parquet 镜像；镜像来源、上游官方 URL、文件 SHA-256 和逐图哈希均写入 `manifest.json`。尚未用完整官方 ZIP 对镜像做逐字节交叉校验，不把镜像文件本身称为官方原始文件。
- 适配器只读取 `imageId` 与 `semantic`，显式对象 ID 直接锚定真实节点；无 ID 对象仅形成精确名称候选集；关系只保留场景图真实有向边；不用答案注释选证据，不做整图回退。程序结果与证据参考链分离，属性过滤为空不会抹除后续关系需要的参考对象。
- 104 个操作中 89 个映射、15 个未解析；其中 5 个是根因、10 个是依赖级联。4 题含未解析：`19815807`、`0974902`、`08681695`、`05199603`，根因均为无显式 ID 的对象在图中没有精确名称候选。逐题节点、边和未解析原因见 `runs/gqa_diagnostic_dev_v1_smoke_n32/e6_oracle/coverage_audit.md`。
- 答案／完整答案／问题文本及答案注释毒性替换后输出逐字节不变；显式 ID 缺失、坏程序、空／重复对象 ID、无真实边和确定性均有测试。GQA 相关 102 项测试通过，`git diff --check` 通过。

`09270883`、`00754835`、`03680627` 三个 E7 回归案例均保留在证据产物中。下一步若要运行 E6，须另行确认真实模型对照范围，并复用 Fixed／E7 轨迹，保持最终 VQA、提示、预算和归一化一致。

## 14. E6 Oracle Full 真实重放结果（2026-11-01）

经确认后，已在同一 32 题上完成 `oracle_full` 对照，未扩样。基线为冻结 E7 的原始工具证据重放，候选只替换最终 VQA 上下文；两臂共享图像、题型接口、`max_new_tokens=16`、`num_beams=1`、归一化和每题一次重放预算。工具轨迹未重新执行，`09993428` 保持源超时。本轮没有 Detection-only／Caption-only 单项替换，不能将结果归因于某一个工具。

- 原始 EM：17／32（53.12%）→ 23／32（71.88%），观察差 +18.75 个百分点；2000 次 paired percentile bootstrap 的 95% CI 为 `[+3.12, +37.50]`。新增答对 7 题、回归 1 题，预测改变 11 题。
- 新增答对：`19457226`、`09427145`、`12802120`、`12227206`、`00754835`、`07570468`、`03680627`。E7 回归中的后两题被修复，`09270883` 仍错误。
- 新增回归：`06111367` 从 `yes` 变为 `no`，尽管证据明确包含目标 bread 的 `square` 属性。Oracle 臂仍有 9 个错误，格式合法率保持 31／32，源超时保持 1 个。
- 证据消费反例：`04250828` 在 `man --wearing--> coat` 下输出 `man`；`00352660` 在 `man --holding--> game controller` 下输出 `man`；`19815807` 在红色 train 节点下输出 `no`；`09270883` 在 bag 与 fruit 节点同时存在时输出 `no`。因此证据质量是重要瓶颈，但不是唯一瓶颈。
- 成本：31 次真实最终 VQA 前向、65 个实际生成 token、生成事件延迟合计 33.26 秒，31 次事件均无错误；峰值进程 RSS 采样为 1163362304 bytes。源超时无重放成本，这些不是完整 Pipeline 成本。

实现入口为 `scripts/run_gqa_oracle_replay.py`，哈希、图像、顺序、解码配置和断点证据一致性均有校验。GQA 相关 104 项测试通过。完整报告、配对比较和 11 题转移账本分别位于 `runs/gqa_diagnostic_dev_v1_smoke_n32/e6_oracle/e6_report.md`、`comparison/` 与 `transition_cases.json`。

本轮结果支持优先研究最终 VQA 的证据消费与目标选择，而不是继续盲目增加工具重试。保留所有回归和失败分母，不在同一开发集上继续调提示追逐分数；扩样或独立 holdout 必须另行确认。

## 15. E6 剩余 9 题证据消费专项审计（2026-11-01）

本轮只读取冻结证据、预测、实际提示与执行记录，没有新增模型调用。9 个剩余错误按主要机制互斥分派：

- 正向证据已存在但未正确消费 6 题：属性验证 `06111367`、合取存在 `09270883`、析取及未解析分支 `19815807`、查询终端目标选择 `0693888`／`04250828`／`00352660`。
- 否定关系表示缺口 1 题：`12985086` 的关系操作返回空节点与空边，但文本未显式表达检索范围内无匹配，不能将省略边直接等同于模型可消费的否定证据。
- 源场景标注缺失 1 题：`02827082` 的 `location` 与 `weather` 均为空，不能归为最终消费失败。
- 保留的源执行超时 1 题：`09993428` 没有 Oracle 模型输出，不纳入消费失败机制判断。

完整逐题证据、操作映射和分类位于 `runs/gqa_diagnostic_dev_v1_smoke_n32/e6_oracle/evidence_consumption_audit.json` 与 `.md`。

下一步最小对照预注册为 **E8 Target Order**：只按语义程序的终端查询依赖重排同一组节点与关系，使查询目标先出现，不增加 Target 答案或任何新事实，不改变 E7 接口、图像、生成参数、归一化和失败分母。主要诊断 `0693888`、`04250828`、`00352660`，仍须完整运行 32 题并保留 `06111367`、`09270883`、`00754835`、`03680627` 等回归案例。该对照不用于解决否定关系、析取、场景标注缺失或运行时超时，也不预设 EM 改善。实际执行结果见第 16 节。

## 16. E8 Target Order 真实重放结果（2026-11-01）

E8 已按上述冻结协议完成完整 32 题对照，未扩样，也未追加其他实验臂。实现位于 `florence_forge/evaluation/gqa_target_order.py`，证据入口为 `scripts/build_gqa_target_order.py`，重放复用 `scripts/run_gqa_oracle_replay.py --evidence-mode oracle_target_order`。基线为冻结 E6，候选只重排同一组证据；32 题中 14 题有非空终端查询目标，6 题文本实际改变，其中 5 题执行真实重放，另 1 题保留源超时。节点、边、操作的事实多重集及全部字段值均有测试与逐题哈希审计。

- 原始 EM：E6 为 23／32（71.88%），E8 为 22／32（68.75%），观察差 -3.12 个百分点；2000 次 paired percentile bootstrap、seed 42 的 95% CI 为 `[-9.38, +0.00]`。新增答对 0 题、回归 1 题、预测改变 1 题。小样本结果不支持简单目标优先重排带来收益，也不能推广为顺序普遍无效。
- 唯一回归：`12802120` 从 `end table` 变为 `couch`。既有观察案例保持不变：`06111367=no`、`09270883=no` 仍错误，`00754835=glove`、`03680627=yes` 仍正确。
- 主要案例：`04250828` 将 `man --wearing--> coat` 提前后仍输出 `man`；`00352660` 将 game controller 节点提前后仍输出 `man`；`0693888` 的 figure 原本已是首节点且只有一条关系，文本未改变，不构成有效顺序干预。
- 格式合法率保持 31／32，执行错误和保留的源超时均为 1。成本为 31 次真实最终 VQA 前向、64 个实际生成 token、生成事件延迟合计 60.96 秒，成本事件无错误；峰值进程 RSS 采样为 860160000 bytes。成本只覆盖最终 VQA 重放，不是完整 Pipeline 成本。

完整报告、配对比较、转移台账与重排审计分别位于 `runs/gqa_diagnostic_dev_v1_smoke_n32/e8_target_order/e8_report.md`、`comparison/`、`transition_cases.json` 和 `target_order_manifest.json`。E8 负结果完整保留；不在同一 32 题上继续调提示或顺序追逐分数。
