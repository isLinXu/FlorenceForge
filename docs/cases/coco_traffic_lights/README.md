# 街景交通灯定位：一次可复跑的模型选择

**决定：让短训 LoRA 候选进入下一轮验证。** 在同一份 64 张图的留出集上，候选比基线多匹配了 12 个交通灯，少报 33 个框。在 32 张没有交通灯标注的图像中，有误报的图像从 32 张降到 4 张。候选仍漏掉 93 个标注中的 53 个，本实验支持继续验证，距离道路实用性评估还有差距。

## 这次要解决什么

对有汽车的街景，给出英文查询 `traffic light`，返回所有交通灯的位置。查询对所有图像相同。开发集暴露出基线的一个问题：即使没有交通灯标注，12 张负样本也全部生成了框。我们用包含正、负样本的任务数据训练一个小适配器，让模型同时学习“在哪里”和“何时应输出空结果”。本次只比较这套完整训练方案，没有分别测量负样本、学习率和训练步数各自的贡献。

## 数据与判据

使用 COCO 2017 的实例标注。候选图像必须有非 crowd 的汽车标注；只要存在交通灯的 crowd 标注，就排除整张图。正样本至少有一个交通灯框，负样本指没有交通灯标注。每个官方划分先按图像 ID 排序，再按固定种子 314159 洗牌，在正负两组内依次取样。

| 用途 | 来源 | 有灯标注 | 无灯标注 |
|---|---|---:|---:|
| LoRA 训练 | train2017 | 96 | 96 |
| 开发诊断 | train2017 剩余图像 | 12 | 12 |
| 最终留出 | val2017 | 32 | 32 |

三个集合的图像 ID 和图像字节 SHA-256 均无重复。留出集与本次适配器训练分离；公开基座更早接触过哪些图像无法由本实验排除。50% 的正样本比例用于观察两类错误，线上告警率需要按实际场景的目标出现比例重新评估。[COCO 数据入口](https://cocodataset.org/#download) · [逐图清单与参考框](cohort.jsonl)

**看留出集分数前固定的判据**为：框级 F1 提高、召回率不降、负样本中出现误报的图像数不增。训练固定一轮，直接评估最后一步。所有框均由同一 FlorenceForge 计算器按标签和 IoU ≥ 0.5 一对一匹配。表中的 AP50 是项目的 11 点插值指标；生成模型没有逐框置信度，所有框同分，采用固定图像 ID 顺序。模型选择使用 F1、召回率和负图误报数。[实际计分代码](run.py)

## 改动与留出结果

基线为微软发布的 `Florence-2-base-ft`。候选从同一权重出发，在语言模型的 `q_proj`、`v_proj` 上训练 LoRA，rank 8、alpha 16、dropout 0，共 442,368 个可训练参数。AdamW 学习率 0.0002，batch 4，48 步。负样本训练目标为空字符串及分词器的序列边界；参考框只进入目标序列。两边使用相同查询、贪心解码和 128 个新 token 的上限。候选分数来自导出后重新加载的适配器。[公开模型说明](https://huggingface.co/microsoft/Florence-2-base-ft) · [训练记录](training.json)

| 64 张留出图 | 基线 | LoRA 候选 |
|---|---:|---:|
| 精确率 | 37.84% | 75.47% |
| 召回率 | 30.11% | 43.01% |
| F1 | 33.53% | 54.79% |
| AP50（11 点） | 14.35% | 37.06% |
| 匹配 / 误检 / 漏检框数 | 28 / 46 / 65 | 40 / 13 / 53 |
| 出现误报的负样本 | 32 / 32 | 4 / 32 |

F1 提高 **21.26 个百分点**。固定两组各 32 张图的规模，正负组内分别按图像配对重采样 10,000 次，候选减基线的 F1 差值 95% 百分位区间为 **+12.75 至 +31.28 个百分点**。该区间描述本次抽样带来的波动。开发集 F1 同时从 0.3333 升至 0.5000。[完整结果](metrics.json)

## 三张值得核对的图

| COCO 图像 | 基线表现 | 候选表现 |
|---|---|---|
| 000000000724，停车标志 | 把停车标志所在位置报成交通灯 | 输出空序列。首次训练的候选正确抑制了 28 张负图的误报，这 28 张均生成了空答案 |
| 000000254814，路口的三个小灯 | 生成一个框，未达到匹配阈值 | 正确匹配其中一个灯，仍漏两个 |
| 000000274272，车道上方两个指示灯 | 两个灯均命中，另多报两个框 | 命中一个，无额外框，但漏掉另一个灯 |

在 32 张正样本中，候选在 9 张上多检出至少一个标注，在 1 张上少检出。可以按图像 ID 核对未清理的原始生成文本、标注与计数。[基线原始预测](baseline.jsonl) · [候选原始预测](candidate.jsonl) · [逐图结果](cases.jsonl) · [停车标志原图](https://images.cocodataset.org/val2017/000000000724.jpg) · [路口原图](https://images.cocodataset.org/val2017/000000254814.jpg) · [车道原图](https://images.cocodataset.org/val2017/000000274272.jpg)

## 已实际做过的复现检查

- **固定权重重新推理。** 重新启动进程、加载第一次保存的适配器，对开发和留出共 88 张图重新生成。候选原始预测文件的 SHA-256 与第一次相同。
- **从头重训。** 在独立目录重新生成清单、评估基线、训练 48 步、导出和评估。清单和基线预测逐字节一致。第二次训练的适配器哈希和部分生成文本有差异；留出集得到 40 个匹配、12 个误检、53 个漏检，F1 为 55.17%，负图误报为 3/32，选择决定相同。正文报告第一次运行。[独立重训预测](candidate_retrained.jsonl) · [模型文件指纹、环境与复测结果](provenance.json)

## 只复算分数

在仓库根目录或复现压缩包解压后的根目录执行。这个步骤只读取清单和原始文本，无需 GPU、COCO 图片或模型下载。验证也核对独立重训的结果。

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
CASE=docs/cases/coco_traffic_lights
python "$CASE/run.py" score --out "$CASE" --verify
```

## 从权重重新训练和推理

本次环境为 Python 3.12.3、单张 RTX 4090 D、PyTorch 2.5.1+cu124、Transformers 4.49.0、PEFT 0.14.0、timm 1.0.15，计算使用 BF16。案例的运行环境记录在 `provenance.json`。在单独的案例环境中安装以下依赖；前一节的分数回放只需 NumPy 和 Pydantic 及其依赖。

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install transformers==4.49.0 peft==0.14.0 timm==1.0.15 einops==0.8.1 \
  accelerate==1.15.0 tokenizers==0.21.4 huggingface-hub==0.36.2 safetensors==0.8.0 \
  numpy==2.5.2 Pillow==12.3.0 pydantic==2.13.5
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
CASE=docs/cases/coco_traffic_lights
BASE=outputs/coco_traffic_light/base/Florence-2-base-ft
```

使用固定版本的模型文件。下列命令会复用校验通过的本地文件，下载缺失文件并核对 SHA-256。COCO 根目录需要提供 `train2017/`、`val2017/` 及 `annotations/instances_{train,val}2017.json`。

```bash
python - "$BASE" "$CASE/provenance.json" <<'PY'
import hashlib, json, shutil, sys, urllib.request
from pathlib import Path
root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
spec = json.loads(Path(sys.argv[2]).read_text())
url = "https://modelscope.cn/models/microsoft/Florence-2-base-ft/resolve/" + spec["modelscope_revision"]
def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
for name, expected in spec["model_files_sha256"].items():
    path = root / name
    if path.is_file() and digest(path) == expected:
        continue
    part = root / (name + ".part")
    with urllib.request.urlopen(url + "/" + name, timeout=180) as src, part.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    if digest(part) != expected:
        raise ValueError("SHA-256 mismatch for " + name)
    part.replace(path)
PY
```

设置真实的 COCO 路径并使用新的运行目录，保留归档的首轮结果。

```bash
COCO=/path/to/coco2017
RUN=outputs/coco_traffic_light/new_run
ADAPTER="$RUN/adapter"
python "$CASE/run.py" prepare   --coco "$COCO" --out "$RUN"
cmp "$CASE/cohort.jsonl" "$RUN/cohort.jsonl"
python "$CASE/run.py" baseline  --coco "$COCO" --out "$RUN" --model "$BASE"
python "$CASE/run.py" train     --coco "$COCO" --out "$RUN" --model "$BASE" --adapter "$ADAPTER"
python "$CASE/run.py" candidate --coco "$COCO" --out "$RUN" --adapter "$ADAPTER"
python "$CASE/run.py" score     --out "$RUN"
```

复现压缩包附带首次适配器。在解压根目录将基座准备到上文的 `$BASE` 后，可跳过训练，建立新运行目录、复制归档清单，再用 `candidate --adapter outputs/coco_traffic_light/adapter` 生成原始预测并与 `candidate.jsonl` 比对。公开数据按图像 ID 引用；压缩包中包含代码、适配器、清单和预测。
