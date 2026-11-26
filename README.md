# 🎨 FlorenceForge

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Documentation](https://img.shields.io/badge/docs-latest-brightgreen)](docs/)

**FlorenceForge** 是一个面向视觉语言模型的多任务微调、Agentic 推理、可控评估与部署框架。它以 Florence-2 为主路径，同时通过统一的 `VLMBackendRegistry` 支持 PaliGemma、YouTuVL、GroundingPI、Rex-Omni、WeVisOne-VL、LocateAnything 和通用 Hugging Face VLM 后端。

框架覆盖数据转换、JSONL 数据集、多任务调度、LoRA 微调、量化加载、评估指标、推理脚本和 FastAPI 服务，训练侧已收敛为单一模块化 `MultiTaskTrainer`。

## ✨ 核心特性

### 多任务 VLM 微调
- 支持 Florence-2 原生任务注册表中的图像描述、目标检测、短语定位、OCR、区域分析和分割任务。
- 支持单任务与多任务混合训练，任务权重可配置。
- 训练数据统一使用 JSONL：`image`、`prefix`、`suffix`。

### 后端与配置收敛
- `VLMBackendRegistry` 是 VLM 后端的单一事实源。
- `ArchitectureResolver` 保留为兼容门面，主要承接非 VLM 扩展和 builder 包装。
- `model_config.revision` 和部署侧 `--model-revision` 可 pin Hugging Face 模型/处理器版本。
- Pydantic v2 配置体系提供字段校验、兼容 alias 和 YAML/JSON 序列化。

### 训练与评估
- 单一模块化训练栈统一负责训练循环、设备配置与 checkpoint 生命周期。
- 支持 Accelerate、FSDP/DeepSpeed 配置、混合精度、梯度累积、梯度检查点和检查点管理。
- 评估模块包含多任务评估器、基础指标、高级指标、benchmark 缓存和可选 PDF 报告。

### 工具链
- CLI 覆盖 `doctor`、`train`、`eval`、`infer`、`serve`、`convert`、`validate`、`generate-config`。
- 数据转换支持 YOLO、COCO Detection、COCO Caption、CSV、VOC XML、OCR 目录和 OCR TXT。
- FastAPI 服务默认只监听本机，显式传入 `--host 0.0.0.0` 才对外暴露。

## 🚀 快速开始

### 环境要求

- Python 3.10+
- PyTorch 2.0+
- CUDA 11.8+ 可选；CPU/MPS 也可用于轻量验证

### 安装

```bash
git clone https://github.com/florenceforge/florence-forge.git
cd florence-forge

# 全功能入口：核心依赖 + 可选扩展
pip install -r requirements.txt

# 开发环境
pip install -r requirements-core.txt -r requirements-dev.txt
pip install -e .

# 验证 CLI
florence_forge_cli --help
florence_forge_cli doctor --device auto
```

按需安装也可以更轻：

```bash
# 最小核心
pip install -r requirements-core.txt

# 评估指标、监控、PDF 报告、增强等扩展
pip install -r requirements-optional.txt

# pyproject extras
pip install -e ".[evaluation]"
pip install -e ".[dev]"
```

核心依赖已经显式约束主要兼容边界，例如 `accelerate<2`、`datasets<5`、`numpy<3`、`rich<16`。

### CLI 最小训练流程

```bash
# 1. 生成配置文件
florence_forge_cli generate-config --task caption --output my_config.yaml

# 2. 准备一行 JSONL 样例
echo '{"image": "path/to/image.jpg", "prefix": "<CAPTION>", "suffix": "A beautiful sunset"}' > data.jsonl

# 3. 启动训练。也可以在配置里写 train_data_path
florence_forge_cli train \
  --config my_config.yaml \
  --train-data data.jsonl \
  --epochs 5
```

### Python API

```python
from florence_forge import TrainingConfig
from florence_forge.core.model import Florence2MultiTaskModel
from florence_forge.data.dataset import MultiTaskDataset
from florence_forge.training import MultiTaskTrainer

config = TrainingConfig.from_yaml("my_config.yaml")

model = Florence2MultiTaskModel(config.model_settings).load()

train_dataset = MultiTaskDataset(
    data_configs=[
        {
            "task_type": "CAPTION",
            "data_path": "data.jsonl",
            "weight": 1.0,
        }
    ],
    config=config.data_settings,
    processor=model.processor,
)

trainer = MultiTaskTrainer(
    model=model,
    train_dataset=train_dataset,
    config=config,
)

results = trainer.train()
print(results)
```

## 📖 数据与配置

### JSONL 数据格式

```json
{"image": "images/001.jpg", "prefix": "<CAPTION>", "suffix": "A small boat on the lake."}
{"image": "images/002.jpg", "prefix": "<OD>", "suffix": "<loc_10><loc_20><loc_100><loc_200>person"}
{"image": "images/003.jpg", "prefix": "<REGION_TO_DESCRIPTION><loc_50><loc_60><loc_150><loc_160>", "suffix": "a red sign"}
```

`image` 可以配合 `MultiTaskDataset(image_base_path=...)` 使用相对路径；额外字段会进入样本 metadata。

### 关键配置片段

```yaml
num_epochs: 5
max_steps: null
output_dir: "./outputs/florence2_caption"
gradient_accumulation_steps: 4
use_fp16: false
use_bf16: true

model_config:
  model_name: "microsoft/Florence-2-base"
  revision: null              # 生产环境建议写具体 commit hash
  backend_name: "florence-2"  # florence-2 / paligemma / youtuvl / generic-hf
  trust_remote_code: true
  torch_dtype: "auto"
  device: "auto"
  device_map: "auto"
  attn_implementation: "sdpa"
  use_lora: true
  lora_config:
    r: 32
    lora_alpha: 64
    target_modules:
      - "q_proj"
      - "k_proj"
      - "v_proj"
      - "o_proj"
      - "gate_proj"
      - "up_proj"
      - "down_proj"
    lora_dropout: 0.05
    bias: "none"
    task_type: "CAUSAL_LM"

data_config:
  batch_size: 1
  num_workers: 0
  pin_memory: false
  shuffle: false
  use_augmentation: true
  augmentation_prob: 0.3

optimization_config:
  learning_rate: 2.0e-5
  weight_decay: 0.01
  lr_scheduler_type: "cosine"
  warmup_ratio: 0.1

task_scheduling_config:
  strategy: "weighted"
  temperature: 1.0
```

`max_steps` 以实际优化器更新计数。梯度累积期间的微批共享一个更新步。续训旧检查点时优先从 AdamW 状态恢复实际更新数，缺少该状态时按原梯度累积数估算。

混合 JSONL 的每一行只载入一次。普通记录按 `prefix` 识别任务。共享前缀的任务（例如 OD 和 OD_VP）可显式写 `"task_type": "OD_VP"`。配置的 `task_weights` 决定任务采样概率。验证按原始顺序保留末批。学习率存放在 `optimization_config.learning_rate`，支持旧的顶层 `learning_rate`。同时给出时采用嵌套值，`--lr` 覆盖该值。

TVP SFT 仅对显式配置了 `val_path` 的数据源做验证。顺序和并行 benchmark 的结果缓存仅在 `config.model_revision` 和 `config.dataset_revisions[数据集名]` 都指定时复用，版本标识应随权重或数据内容更新。

OPD 按样本任务选择教师。开启 `allow_missing_teachers` 后，可用教师保留原来的编号。缺少对应专家的样本按剩余教师的归一化权重蒸馏，全部缺失时训练会在加载学生前报错。最后一个不足梯度累积步数的窗口按实际微批数更新。

使用 DDP 时，各进程分别验证完整批次，汇总样本数和损失后共同选择最佳轮次。检查点记录历史最佳模型、验证损失和早停计数，续训会追加已有 CSV 日志。旧检查点可从同一目录的 `BEST_MODEL` 标记找回最佳轮次，旧格式缺失的早停计数从零开始。

## 🧰 命令行工具

### 训练

```bash
# 任务模板训练
florence_forge_cli train --task caption --epochs 5

# 自定义配置训练
florence_forge_cli train --config config.yaml --train-data train.jsonl --val-data val.jsonl

# 从检查点恢复
florence_forge_cli train --config config.yaml --resume outputs/checkpoint-1000

# 分布式训练
accelerate launch --multi_gpu florence_forge_cli train --config config.yaml
```

### 评估

```bash
florence_forge_cli eval --model outputs/final_model --data test_data.jsonl
florence_forge_cli eval --model outputs/final_model --data test_data.jsonl --output results.json

# 在同一份留出集上比较基线和候选模型
florence_forge_cli eval --baseline-model models/base --model outputs/final_model \
  --data holdout.jsonl --batch-size 8 --max-samples-per-task 200 --output comparison.json
```

每项任务按 JSONL 顺序选取前 200 条。报告记录实际样本数、样本与图片的 SHA-256 指纹，以及候选模型减去基线的指标差值。准确率的正差值和编辑距离的负差值分别表示改善。查看 `comparison.task_comparisons` 可以逐任务核对基线值、候选值和变化方向。基线为零时，相对变化为 `null`，绝对差值仍可用。

在多任务检测报告中，`avg_precision` 和 `avg_mAP` 按各任务的样本数加权。`total_true_positives`、`total_false_positives` 和 `total_false_negatives` 是各检测任务的框数之和。`micro_precision`、`micro_recall` 和 `micro_f1` 由这三项总数计算。

[真实案例：COCO 街景交通灯定位](docs/cases/coco_traffic_lights/README.md) 给出了同一留出集上的基线与 LoRA 原始预测、失败样例和复算命令。

[交通灯与餐桌杯子的对照实验](docs/cases/grounding_followup/README.md) 比较了训练负样本、跨任务迁移，以及单任务与双任务 LoRA 在相同留出图上的召回和误报。

[PaliGemma 与 Youtu-VL 实测](docs/cases/cross_backend/README.md) 在同一批 COCO 图像上比较两种基座及其双任务 LoRA，附原始生成文本、坐标换算和分数复算命令。

[GroundingPI 定位与训练实验](docs/cases/groundingpi/README.md) 和 [Rex-Omni 定位与训练实验](docs/cases/rex_omni/README.md) 保存了同图微调前后的原始输出、格式失败统计和可回放指标。

[WeVisOne-VL 定位与训练实验](docs/cases/wevisone/README.md) 和 [LocateAnything 定位与训练实验](docs/cases/locateanything/README.md) 提供同一测试集上的原始结果与复现命令。

[召回与误报的对照实验](docs/cases/wevisone_recall/README.md) 展示了训练数据配比、学习率和双模型合并在两组 COCO 图像上的结果。

[双模型合并的新样本验证](docs/cases/wevisone_fusion_validation/README.md) 记录了固定规则在 256 张新 COCO 图像上的召回、误检和不确定区间。

[GroundAnything 扩散模型训练与评估](docs/cases/groundanything/README.md) 记录了原生扩散损失训练、自推测推理及逐图复算结果。

评估和推理的 `--model` 可以直接指向训练导出的 `final_model`。LoRA 导出会按 `adapter_config.json` 加载基座，再恢复适配器和保存的处理器。基座权重需能从记录的位置读取。如果导出目录包含多个具名适配器，可以指定子目录，例如 `outputs/final_model/lora_OCR`。

### 推理

```bash
# 单张图片
florence_forge_cli infer \
  --model outputs/final_model \
  --input image.jpg \
  --output results \
  --task-prompt "<CAPTION>"

# 目录批量推理
florence_forge_cli infer \
  --model outputs/final_model \
  --input images/ \
  --output results \
  --batch-size 4 \
  --use-amp
```

### 数据转换

```bash
# YOLO
florence_forge_cli convert yolo \
  --labels-dir labels \
  --images-dir images \
  --classes-file classes.txt \
  --output data.jsonl

# COCO Detection
florence_forge_cli convert coco \
  --json-file annotations.json \
  --images-dir images \
  --output data.jsonl

# COCO Caption
florence_forge_cli convert coco-caption \
  --json-file captions.json \
  --images-dir images \
  --output captions.jsonl

# CSV / VOC XML / OCR
florence_forge_cli convert csv --csv-file captions.csv --output data.jsonl
florence_forge_cli convert xml --xml-dir annotations --images-dir images --output data.jsonl
florence_forge_cli convert ocr --images-dir images --texts-dir texts --output data.jsonl
florence_forge_cli convert ocr-txt --txt-file ocr.tsv --images-dir images --output data.jsonl
```

### 推理服务

```bash
# 默认仅本机访问：127.0.0.1:8000
florence_forge_cli serve --model outputs/final_model --port 8000

# 对外暴露时必须显式指定 host，并自行配置鉴权和网络边界
florence_forge_cli serve --model outputs/final_model --host 0.0.0.0 --port 8000

# 生产环境建议 pin 模型/处理器 revision
florence_forge_cli serve \
  --model microsoft/Florence-2-base \
  --model-revision <commit-hash> \
  --port 8000

# 健康检查与 Prometheus 指标
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/metrics

# 可选 API Key 鉴权（设置后除 / 和 /health 外均需携带 X-API-Key 或 Authorization: Bearer）
FLORENCE_FORGE_API_KEY=your-secret florence_forge_cli serve --model outputs/final_model --port 8000
```

## 🏗️ 项目架构

```text
florence_forge/
├── cli/
│   ├── main.py                 # argparse 入口与子命令定义
│   ├── commands.py             # train / infer / serve / eval / convert handlers
│   ├── config_manager.py       # 配置管理
│   └── _helpers.py             # CLI 共享常量与工具
├── core/
│   ├── config.py               # Pydantic v2 配置体系
│   ├── model.py                # Florence2MultiTaskModel 与后端接入
│   ├── tasks.py                # Florence-2 任务注册表
│   ├── callbacks.py            # 回调管理
│   ├── yaml_config.py          # YAML 配置加载
│   ├── architecture_resolver.py # 兼容门面与非 VLM builder
│   └── backends/
│       ├── base_vlm.py         # BaseVLMBackend / BackendCapabilities / VLMBackendRegistry
│       ├── florence2_backend.py
│       ├── paligemma_backend.py
│       ├── youtuvl_backend.py
│       ├── groundingpi_backend.py
│       ├── rex_omni_backend.py
│       ├── wevisone_backend.py
│       ├── locateanything_backend.py
│       └── generic_hf_backend.py
├── agentic/
│   ├── agentic_orchestrator.py # <DECOMPOSE>/<NEXT_ACTION>/<VERIFY>/<REFLECT> 推理控制流
│   ├── adaptive.py             # 有界调用预算的确定性自适应路由
│   ├── model_router.py         # 多模型任务路由
│   └── tool_registry.py        # 原生任务工具注册表
├── data/
│   ├── dataset.py              # MultiTaskDataset
│   ├── converter.py            # YOLO / COCO / CSV / XML / OCR 转换
│   ├── collate.py              # Florence2Collator
│   ├── image_cache.py          # 图像 payload LRU 缓存
│   ├── validator.py            # 数据校验
│   ├── builder.py              # 数据集构建工具
│   └── augmentation/           # 图像 / 文本 / bbox 增强
├── training/
│   ├── trainer.py              # 模块化多任务训练器
│   ├── training_loop.py        # 训练与验证循环
│   ├── checkpoint_manager.py   # checkpoint 生命周期管理
│   ├── _checkpoint_io.py       # 共享安全序列化原语
│   ├── tvp_pipeline.py         # TVP 三阶段训练管线 (SFT -> OPD -> GRPO)
│   ├── rewards/                # 准确率 / 格式 / 质量 / Agentic 奖励模型
│   ├── lora_manager.py
│   ├── scheduler.py
│   ├── monitoring.py
│   ├── visualizer.py
│   ├── moe/                    # MoE Tier-2 训练组件
│   └── multi_dataset_trainer.py
├── evaluation/
│   ├── evaluator.py
│   ├── gqa/                    # GQA 可控评测、E10 干预、成本/重放审计与 R2 忠实性
│   ├── analyzer.py
│   ├── benchmark*.py
│   └── advanced_metrics/
├── deployment/
│   ├── inference.py
│   ├── server.py               # FastAPI 推理服务（含可选 API Key 鉴权与 /metrics）
│   ├── agentic_api.py          # Agentic 同步与 SSE 流式路由
│   ├── grounding_fusion.py     # 双模型门控融合与选择性证据获取
│   ├── groundanything.py       # GroundAnything 服务客户端
│   ├── backends.py
│   ├── exporter.py
│   └── optimizer.py
├── webui/ & frontend/          # Gradio WebUI 与 React 18 / Vite 6 Agentic 可视化前端
├── optimization/
│   └── quantization.py
└── utils/
```

## 📚 API 速览

### 配置与模型

```python
from florence_forge import TrainingConfig
from florence_forge.core.config import ModelConfig
from florence_forge.core.model import Florence2MultiTaskModel

config = TrainingConfig.from_yaml("config.yaml")
model = Florence2MultiTaskModel(config.model_settings).load()
```

### 后端注册表

```python
from florence_forge.core.backends import VLMBackendRegistry, create_backend

print(VLMBackendRegistry.list_backends())
print(VLMBackendRegistry.list_capabilities())
backend = create_backend("florence-2", config.model_settings)
```

当前内置 8 个规范后端：`florence-2`（别名 `florence2`）、`paligemma`（别名 `paligemma-3b`）、`youtuvl`（别名 `youtu-vl`/`tencent-youtuvl`）、`groundingpi`、`rex-omni`、`wevisone-vl`、`locateanything`、`generic-hf`（别名 `auto`/`hf`）。

### 训练器

```python
from florence_forge.training import MultiTaskTrainer

trainer = MultiTaskTrainer(model=model, train_dataset=train_dataset, config=config)
```

### 评估器

```python
from florence_forge.evaluation import MultiTaskEvaluator

evaluator = MultiTaskEvaluator(model)
results = evaluator.evaluate_dataset(eval_dataset)
```

### 量化加载

```python
from florence_forge.optimization.quantization import ModelQuantizer, QuantizationConfig

quantizer = ModelQuantizer(QuantizationConfig(method="bnb-4bit"))
model, processor = quantizer.load_quantized_model("microsoft/Florence-2-base")
```

## 🎯 支持的 Florence-2 任务

| 任务类型 | 描述 | 是否需要文本输入 |
|---------|------|------------------|
| `CAPTION` | 基础图像描述 | 否 |
| `DETAILED_CAPTION` | 详细图像描述 | 否 |
| `MORE_DETAILED_CAPTION` | 更详细图像描述 | 否 |
| `CAPTION_TO_PHRASE_GROUNDING` | 标题到短语定位 | 是 |
| `DENSE_REGION_CAPTION` | 密集区域描述 | 否 |
| `OD` | 通用目标检测 | 否 |
| `OPEN_VOCABULARY_DETECTION` | 开放词汇检测 | 是 |
| `REGION_PROPOSAL` | 区域提议 | 否 |
| `REGION_TO_CATEGORY` | 区域到类别 | 是 |
| `REGION_TO_DESCRIPTION` | 区域到描述 | 是 |
| `OCR` | 光学字符识别 | 否 |
| `OCR_WITH_REGION` | 带区域 OCR | 否 |
| `REGION_TO_SEGMENTATION` | 区域到分割 | 是 |
| `REFERRING_EXPRESSION_SEGMENTATION` | 指代表达式分割 | 是 |

## 🧪 开发与验证

```bash
# 安装开发依赖
pip install -r requirements-core.txt -r requirements-dev.txt
pip install -e .

# 单元测试
pytest -q

# 覆盖率门禁示例
pytest tests --cov=florence_forge --cov-report=term-missing --cov-fail-under=35

# 可选 PDF 报告测试需要 reportlab
pip install "reportlab>=4.0.0,<5.0.0"
pytest tests/test_benchmark_reports.py -q
```

CI 和本地测试中，缺失可选依赖的能力会通过 `pytest.importorskip` 或框架内的 optional dependency guard 优雅跳过。

## 🗺️ 路线图

- [x] Pydantic v2 配置体系
- [x] VLM 后端抽象与注册表
- [x] Florence-2 / PaliGemma / YouTuVL / Generic HF 后端
- [x] 数据转换、校验和缓存增强
- [x] FastAPI 推理服务安全默认 host
- [x] 收敛单一模块化训练栈与 checkpoint 生命周期
- [x] 统一 Agentic 前后端契约与流式交互
- [ ] 扩充每个 CLI 子命令的端到端集成冒烟
- [ ] 增强公开 API 文档与示例覆盖

## 🤝 贡献指南

欢迎提交 issue、测试样例、后端适配、数据转换器和训练/评估改进。开发前建议先运行：

```bash
florence_forge_cli doctor --device auto
pytest -q
```

## 📄 许可证

本项目采用 MIT 许可证，详情见 [LICENSE](LICENSE)。

## 🙏 致谢

- Microsoft Florence 团队提供的 Florence-2 基础模型
- Hugging Face Transformers、PEFT、Accelerate 与 Datasets 生态
- PyTorch、FastAPI、Pydantic 和开源社区

---

**FlorenceForge** - 面向多任务 VLM 微调的可扩展工具链。
