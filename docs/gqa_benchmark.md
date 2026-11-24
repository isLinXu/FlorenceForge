# GQA 统一实验入口

本入口把 GQA 数据、同骨干推理、固定工具链、Agentic 编排、原始轨迹和运行清单一并落盘。它用于执行实验协议，支持原样重试与启发式策略修正，但不代表当前系统已经具备语义验证能力。

## 数据格式

支持三种离线输入：

- 官方常见的 JSON 字典：顶层键为问题 ID；
- JSON 列表；
- JSONL，每行一个问题对象。

字段兼容 `questionId/question_id/id`、`imageId/image_id/image`、`answer/fullAnswer/full_answer`。同时存在时以官方短字段 `answer` 作为 EM 金标准，`fullAnswer` 仅作回退，原始字段仍保留在元数据中。相对图片路径必须通过 `--image-root` 显式解析；加载元数据不会下载图片。难度仅根据真实 `operations`、`semantic` 或 `program` 标注划分为 `1`、`2`、`3+`，缺少标注时为 `unknown`。

## 命令行

单次 VQA 基线（后端必须真实支持 VQA）：

```bash
.venv/bin/florence_forge_cli eval \
  --benchmark gqa \
  --model /path/to/model \
  --backend-name generic-hf \
  --data /path/to/questions.json \
  --image-root /path/to/images \
  --output runs/gqa_direct \
  --gqa-mode direct \
  --max-samples 100 \
  --seed 42
```

同一批样本、同一模型实例上比较固定链与 Agentic：

```bash
.venv/bin/florence_forge_cli eval \
  --benchmark gqa \
  --model /path/to/model \
  --backend-name generic-hf \
  --data /path/to/questions.json \
  --image-root /path/to/images \
  --output runs/gqa_comparison \
  --gqa-mode fixed_pipeline \
  --gqa-mode agentic \
  --max-model-calls 4 \
  --seed 42 \
  --bootstrap-samples 2000 \
  --confidence-level 0.95 \
  --bootstrap-seed 42
```

`generic-hf` 和 `paligemma` 已声明 VQA prompt；Florence 原生后端未声明 VQA，因此会在运行前报错，不会以 caption 替代答案。固定链使用检测与详细描述；Agentic 使用现有关键词规划器。后端还必须声明所选工具的能力，否则工具错误会保留在原始轨迹中。编排重试默认为 0，可通过 `--gqa-max-retries` 开启；固定链和 Agentic 的最大调用数均包含重试与最终 VQA 调用。

## 产物

每次运行生成：

- `predictions.jsonl`：原始/归一化答案、正确性、难度、错误、延迟、调用次数、完整编排结果与逐步轨迹；
- `metrics.json`：各模式总体及分层 EM、执行错误、空答案、P50/P95 延迟、平均模型调用数；
- `comparison.json`：配对 bootstrap 配置、各模式 EM 置信区间、两两 EM 差值区间、分歧样本数和成本差；
- `comparison.md`：可直接审阅的表格报告，小样本会显示醒目警告；
- `manifest.json`：配置、数据文件 SHA-256、样本 ID 列表 SHA-256、Git 版本与脏状态、时间、Python 和关键依赖版本。

归一化 EM 只做小写、标点、英文冠词和空白处理；执行异常仍计入主 EM 分母，并单独统计。空预测属于已完成但错误的回答。

## 配对统计协议

所有模式按 `question_id` 对齐，ID 缺失、重复、集合不一致或金标准不一致都会直接报错。每次 bootstrap 重采样在各模式间共享相同索引，因此 EM 差值是真正的按样本配对比较；抽样种子与数据统计种子分别由 `--seed` 和 `--bootstrap-seed` 控制。

报告中的差值统一为“候选模式减基线”，同时列出双方各自答对的分歧样本数、平均模型调用差和平均延迟差。置信区间不跨零只作为不确定性描述，不能单独替代预注册显著性检验、实际重要提升门槛或机制归因。已有 `predictions.jsonl` 也可通过 `write_gqa_comparison()` 独立重新统计，无需重跑模型。

## 工具故障注入与同预算恢复对照

以下示例对固定链和 Agentic 的非 VQA 工具注入首次尝试异常，在相同预算下比较原样重试与策略修正，并允许每个子任务额外尝试一次：

```bash
.venv/bin/florence_forge_cli eval \
  --benchmark gqa \
  --model /path/to/model \
  --backend-name generic-hf \
  --data /path/to/questions.json \
  --image-root /path/to/images \
  --output runs/gqa_faults \
  --gqa-mode fixed_pipeline \
  --gqa-mode agentic \
  --max-model-calls 5 \
  --gqa-max-retries 1 \
  --recovery-strategy retry \
  --recovery-strategy corrective \
  --fault-rate 1.0 \
  --fault-type error \
  --fault-seed 42
```

- `fault_type` 支持 `error`、`empty`、`malformed`；`--fault-tool OD` 可限定工具并重复使用，默认覆盖全部非 VQA 工具。
- 故障由 `fault_seed + question_id + sub_task_index + task_name + text_input + attempt` 的 SHA-256 确定，不包含模式或恢复策略，因此共享首次行动在不同配对臂中具有相同故障计划。编排器显式传入子任务和步内尝试序号，策略修正切换工具后不会被误当成新的首次尝试。
- 默认仅首次尝试可注入；`--fault-all-attempts` 允许后续尝试继续失败。direct 模式不注入工具故障，最终 VQA 也从不注入。
- `retry` 保持相同工具、输入和生成参数；`corrective` 根据失败类型切换检测/区域描述或定位/开放词表检测、重写计数查询，或调整 beam 数。每次尝试的工具、输入、有效参数、原始输出和验证结果均记录在 `action_history`。
- 同时选择两种策略时，比较臂命名为 `fixed_pipeline:retry`、`fixed_pipeline:corrective`、`agentic:retry` 和 `agentic:corrective`；每行另存基础 `mode` 与 `recovery_strategy`。单策略运行沿用原模式名，direct 始终只运行一次。
- `predictions.jsonl` 保存每次故障及恢复状态；`metrics.json` 和 `comparison.md` 汇总各比较臂的注入数、恢复数、未恢复数和恢复率，并自动生成 `retry → corrective` 的配对 EM 与成本差。
- “恢复”仅表示同一子任务在后续尝试后通过现有验证，**恢复不等于策略修正，也不等于语义正确**。非空文本等结构检查可能接受语义错误或畸形内容；策略修正是确定性启发式规则，不宣称语义自验证。
- 调用预算包含重试和最终 VQA。`max_steps = (max_model_calls - 1) // (max_retries + 1)`，因此提高重试预算可能减少可执行子任务数，这是预算公平性的一部分。

## Python 接口

```python
from florence_forge.evaluation import GQARunConfig, ModelTaskAdapter, run_gqa_benchmark

result = run_gqa_benchmark(
    ModelTaskAdapter(model),
    "questions.json",
    "runs/gqa",
    image_root="images",
    config=GQARunConfig(
        modes=("direct", "fixed_pipeline", "agentic"),
        recovery_strategies=("retry", "corrective"),
        max_samples=100,
        seed=42,
        max_model_calls=4,
    ),
)
```

测试或外部系统可注入 `vqa_predict_fn` 与 `orchestrator_factory`，生产 CLI 不依赖 mock。`agentic_no_state` 和语义验证等尚未实现的消融会 fail fast，不会仅更换名称生成伪对照。
