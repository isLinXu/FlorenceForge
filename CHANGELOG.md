# Changelog

本项目所有显著变更均记录于此文件。

格式遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/) ，
版本号遵循 [Semantic Versioning](https://semver.org/lang/zh-CN/) 。

## [Unreleased]

### Fixed
- 修正 LoRA、优化器、调度器与 Accelerate 的初始化顺序及包装后模型引用；恢复训练时同步恢复优化器、调度器、epoch 和 global step。
- 异步 checkpoint 改为在训练线程创建 CPU 快照，避免后台序列化读取实时变化的训练状态。
- 多任务训练与验证损失按实际样本数加权；无验证集训练可正常保存非最佳 checkpoint。
- 统一 Agentic 同步响应、命名 SSE 事件和前端类型；补齐 transcript、结构化工具调用与完整 done result。
- 前端流式请求支持取消、重试、分片/CRLF/多行 data 解析，并正确处理连接失败和异常关闭。
- Agentic API 增加模型调用并发限制、上传大小限制、输入校验和线程池卸载，避免阻塞事件循环。

### Added
- 新增 4 个定位 VLM 后端（`groundingpi`、`rex-omni`、`wevisone-vl`、`locateanything`）及 `BackendCapabilities` 能力声明与契约测试。
- 新增确定性有界自适应代理（`agentic/adaptive.py`）与双模型门控/选择性融合原语（`deployment/grounding_fusion.py`）。
- 新增 GQA 可控评测、故障注入、E1–E10 诊断重放与 R2 反事实证据忠实性评测（收敛至 `evaluation/gqa/` 子包，保留原路径兼容别名）。
- 新增 FastAPI 可选 API Key 鉴权（`--api-key` / `FLORENCE_FORGE_API_KEY`）与 Prometheus `/metrics` 端点。
- 新增前端 Agentic 轨迹回放工具与 UI 控件，以及 CLI 端到端与可选依赖回归测试。
- 新增 Agentic 前后端契约、训练生命周期与前端 SSE 解析回归测试。
- 新增前端 GitHub Actions 门禁，执行依赖安装、lint、测试和生产构建。

### Changed
- 将 `cli/main.py` 中 720+ 行子命令参数解析下沉至各 `commands_*.py` 的 `register_*_parser()`，精简主入口至 586 行并保持向后兼容。
- 扩大 CI 轻量 `mypy` 静态类型检查门禁，纳管 `deployment/grounding_fusion.py` 与 `evaluation/gqa/faithfulness.py`。
- 清理零引用历史冗余文件（`florence-forge-README.md`、`plan.md`、`florence_forge/experimental/`），并为旧 `training/reward_models.py` 兼容垫片补充 `DeprecationWarning`。
- Python 最低版本统一为 3.10；显式声明 `python-multipart` 与测试用 `httpx` 依赖。
- 前端构建与测试工具升级至 Vite 6、Vitest 5 和 typescript-eslint 8。

---

## [1.1.0] - 2026-08-25

质量里程碑版本：Phase 0/Phase 1 全部落地，CI 全量回归 1,192 项测试通过（覆盖率 56.62%）。
本段同时收录此前 Unreleased 中未发布的 P0/P1 条目。

### Added（Phase 1 新能力）
- **Agentic 子系统**：`florence_forge/agentic/` 编排器与工具注册表，CLI 新增 `agentic` 子命令，
  `deployment/agentic_api.py` 提供流式 API，公开 `run_stream()`；编排器支持超时控制、模型缓存与更安全的图像处理。
- **MoE Tier-2 训练栈**：`florence_forge/training/moe/`（expert_parallel、sparse_gate、MoECallback、
  验证器与 CIFAR-10 四配置 benchmark 脚本），MoE 从 experimental 正式收敛进训练栈。
- **Rewards 子包**：`training/rewards/`（accuracy / format / quality / agentic / factory），
  替代原 929 行单文件 `reward_models.py`。
- **task_metrics 注册表**：`evaluation/task_metrics/`（base / registry / calculators / vp），
  评估指标按任务可插拔。
- **WebUI 双路径**：Gradio 应用 `webui/gradio_app.py` 与 React 前端 `frontend/`（Vite + Tailwind +
  Agentic 流式面板）。
- **数据侧增强**：`DataProfiler`、数据增强接入 `MultiTaskDataset`、数据子集构造收敛至
  `MultiTaskDataset.from_existing`。
- **CI 强化**：unit / integration 分组 job、轻量 mypy 子集门禁、覆盖率门禁 56%、lint 工具版本 pin。
- **依赖分层**：拆分 `requirements.txt` 为 `requirements-core.txt` / `requirements-optional.txt` / `requirements-dev.txt`，
  并将旧 `requirements.txt` 改为聚合入口，安装时可按需选择最小核心或全量依赖。
- **CHANGELOG.md**：开始按 Keep a Changelog 规范跟踪发布历史。
- **pre-commit hooks**：新增 `.pre-commit-config.yaml`，集成 black / isort / ruff / mypy 检查。
- **CLI 模块化**：`cli/main.py`（1543 行）拆分为三个文件 —— `cli/_helpers.py`
  （共享常量 `TASK_CONFIG_MAPPING`/`TASK_DESCRIPTIONS` 与图像/统计纯函数）、
  `cli/commands.py`（`run_inference_task` / `run_serve_task` / `run_eval_task` /
  `run_data_conversion` / `run_training_task` 等重型 handler），`main.py` 精简至 798 行，
  仅保留 argparse 解析、调度、doctor 诊断与 list/validate/generate。
  所有 handler 在 `main.py` 中回导，保证 `from florence_forge.cli.main import ...`
  历史导入路径与测试 monkeypatch 行为完全兼容。
- **设备一致性加固**：`BaseVLMBackend.generate()` / `forward()` 新增
  `_move_tensors_to_device()`，递归地将 `**kwargs` 中任意张量（如 `decoder_input_ids`）
  同步到模型设备，消除 CPU tensor + CUDA model 组合下的潜在崩溃。
- **评估 padding 正确性**：`MultiTaskEvaluator` 抽取 `_resolve_pad_token_id()`，
  回退构造 `Florence2Collator` 时使用模型真实 pad token id，避免硬编码 0 在
  非零 pad token 模型上导致 padding 错位。
- **架构解析器合并**：`ArchitectureResolver` 改为 `VLMBackendRegistry` 之上的薄壳，
  自动从注册表派生路由表，消除两套机制并发偏差的风险；保留旧 API 以向后兼容。
- **GitHub Actions Lint**：新增 `.github/workflows/lint.yml`，
  对 PR 自动跑 `ruff check` + `black --check` + `isort --check`。
- **v1 → v2 迁移指南**：`docs/MIGRATION_v1_to_v2.md` 阐明双训练栈现状、并行期、对齐计划与用户迁移路径。

### Changed
- **callbacks 子包化**：`core/callbacks.py`（621 行）拆分为 `core/callbacks/`（base / builtin /
  factory / integrations），新增任务注册表与更丰富的异常类型。
- **GRPO 批量化**：rollout 与 log-probs 计算批处理化；统一 trainer 接口；修复 OPD teacher 回退。
- **量化入口统一**：`optimization/quantization.py` 收敛单一入口；`config_manager` 切换至 `cli_print`。
- **MoE 前向性能**：dense 路径单次 einsum 批处理 + capacity topk 向量化（CPU 微基准 1.69×）。
- **冷启动优化**：`import florence_forge` 的模块探测改为路径检查，import 开销 13.5s → ~1.5s。
- **.gitignore 强化**：忽略 `scripts/infer/results_*`、`scripts/infer/images_caption/`、
  `runs/`、`evaluation/`、`.benchmarks/` 以及 `*.onnx` 等推理/训练产物，避免大文件意外入库。
- **temp/ 中有价值素材**已提升到 `scripts/data-conversion/`（`convert_ocr_from_txt.py`、
  `example_ocr_data.txt`），原 `temp/` 仅作为本地草稿目录（已在 .gitignore 中）。

### Fixed
- **MoE aux/z-loss 梯度断连**：训练模式下保留门控权重 / logits 的计算图，aux loss 修复后
  CIFAR-10 sparse 配置 +7.61pp，专家负载 Gini 0.625 → 0.500。
- **doctor --json 输出**：Rich soft_wrap 修复，保证 JSON 可解析；新增 MoECallback 诊断。
- **评估正确性**：真实任务过滤、去重 evaluate 循环、后端无关的单样本评估；VP CLI 脚本
  重新导出 `load_vp_quality_summary`。
- **训练稳健性**：梯度累积与 checkpoint 加载加固。
- **部署安全**：默认 CORS 收紧，跳过冗余设备移动。

### Removed
- **`experimental/moe/`**：功能已收敛至 `training/moe/`，旧目录（含 README/WARNING）删除。

---

## [1.0.0] - 2026-05-21

首个稳定版本。FlorenceForge 提供 Florence-2 多任务微调一站式框架。

### 核心特性

- **VLM 后端抽象**：基于 `BaseVLMBackend` 抽象与 `VLMBackendRegistry` 注册表，
  内置 4 个后端：Florence-2、PaliGemma、YouTuVL、Generic HuggingFace VLM。
- **13 种 Florence-2 任务**：图像描述（含 detailed/more_detailed）、目标检测、
  开放词汇检测、区域提议/分类/描述、OCR（含 with-region）、引用表达分割等。
- **训练引擎 v1**（默认）：单文件 `MultiTaskTrainer` 提供 FSDP / DeepSpeed / DDP、
  激活重计算 4 档、异步 checkpoint、梯度验证、内存监控、任务调度、LoRA 管理、
  模型合并、三平台监控集成（WandB / SwanLab / TensorBoard）。
- **训练引擎 v2**（重构中）：`trainer_refactored.py` + `training_loop.py` +
  `checkpoint_manager.py` 模块化拆分，职责更清晰。
- **数据管线**：`MultiTaskDataset`（多任务采样 + LRU 图像缓存按字节预算）、
  `DataFormatConverter`（YOLO/COCO/CSV/VOC/OCR → Florence-2 五种格式转换）、
  `MultiDatasetManager`（多数据集权重分配/优先级调度）。
- **评估体系**：基础评估、基准评测、统计分析、HTML/PDF 报告、并行评测、缓存、
  以及高级指标层（语义、多模态、鲁棒性、效率、检测、字幕）。
- **部署服务**：`InferenceEngine`（AMP / 批量 / 编译）、`ModelServer`（FastAPI REST）、
  `ModelExporter`（ONNX / TorchScript / SafeTensors）、`ModelOptimizer`（图优化）、
  `ModelQuantizer`（bnb-4bit/8bit、GPTQ、AWQ、dynamic-int8）。
- **配置体系**：Pydantic v2，字段级约束 + 交叉字段校验，未知字段告警而不报错。
- **CLI**：`florence_forge_cli` / `florence-forge` 单入口，覆盖
  `train` / `evaluate` / `infer` / `serve` / `convert-data` / `list-tasks` /
  `validate` / `generate-config` / `benchmark` / `merge-and-benchmark`。
- **安全 / 稳健性**：`safe_torch_load()` 默认 `weights_only=True`；
  Flash-Attention 在 MPS/CPU 场景的兼容补丁；CPU 回退仅对设备/精度错误生效。

### 文档与脚本

- `configs/` 提供 quick_start / production / distributed_training /
  paligemma_caption 等多种模板，以及 13 种任务示例配置。
- `scripts/` 覆盖训练 / 推理 / 数据转换 / 性能分析 / 冒烟测试。
- `docs/` 含架构图与多份深度分析报告。

---

## 版本约定

- **MAJOR**（X.0.0）：包含破坏性 API 变更或不兼容的配置调整。
- **MINOR**（0.X.0）：向后兼容的新功能、显著优化、新后端 / 任务支持。
- **PATCH**（0.0.X）：向后兼容的 bug 修复、文档勘误、依赖范围更新。

## 链接约定

- 每个版本段尾的 `[Unreleased]` 与 `[X.Y.Z]` 标题建议在发布时挂上 GitHub 比较链接：
  `https://github.com/florenceforge/florence-forge/compare/vX.Y.Z...HEAD`
