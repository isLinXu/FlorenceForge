# WeVisOne-VL 召回与误报对照实验

在原有均衡适配器中，正图空输出增加。交通灯的 64 张正图从 3 张增加到 12 张，杯子从 0 张增加到 12 张。杯子多目标图上的漏检框从 43 个增加到 54 个。[逐图统计](diagnostics.json)

本轮固定每个任务 72 张正图、24 张负图，共 192 张训练图。每类保留旧训练集的 48 张正图，从剩余训练图中选 24 张困难正图。交通灯按最小框面积优先，杯子按标注框数量优先。旧的 48 张负图中固定抽取 24 张。每次训练 48 步，分别使用 314159、271828、161803 三个种子。训练与所有验证图片按 ID 和图像字节哈希去重。[训练清单](train.jsonl) · [原始协议](protocol.json)

比例与新增样本难度同时改变，各自贡献尚未单独测量。原留出集每项各有 64 张正图、64 张负图。额外固定的验证集此前没有用于这些案例，交通灯正负各 16 张，杯子正负各 64 张。它仍来自 COCO 2017；公开基座的历史训练数据可能与 COCO 有重叠。

## 训练配方结果

| 数据集与任务 | 基座召回 | 基座误报负图 | 学习率 0.0002 的三个种子召回 | 误报负图 |
|---|---:|---:|---:|---:|
| 原留出 · 交通灯 | 49.80% | 6 / 64 | 39.22%–45.49% | 0–1 / 64 |
| 原留出 · 杯子 | 71.34% | 23 / 64 | 43.29%–53.05% | 0 / 64 |
| 新验证 · 交通灯 | 53.97% | 0 / 16 | 38.10%–49.21% | 0 / 16 |
| 新验证 · 杯子 | 71.51% | 28 / 64 | 31.40%–51.74% | 0 / 64 |

相对基座，三个种子都未同时改善召回和误报。第一组结果出现后，固定同一批训练图和随机种子，将学习率降为 0.00002，补做三个种子。[低学习率协议](protocol_low_lr.json)

| 数据集与任务 | 基座召回 | 基座误报负图 | 低学习率三个种子召回 | 误报负图 |
|---|---:|---:|---:|---:|
| 原留出 · 交通灯 | 49.80% | 6 / 64 | 49.80%–51.76% | 5 / 64 |
| 原留出 · 杯子 | 71.34% | 23 / 64 | 70.12% | 23 / 64 |
| 新验证 · 交通灯 | 53.97% | 0 / 16 | 52.38%–53.97% | 0 / 16 |
| 新验证 · 杯子 | 71.51% | 28 / 64 | 69.77%–70.93% | 25–26 / 64 |

原交通灯留出集有两个低学习率种子同时达到召回上升和误报下降，但召回增量的配对 bootstrap 95% 区间均为 0 至 +4.33 个百分点，新验证集未复现召回提升。新交通灯验证集中基座负图误报为零，无法在该样本上观察进一步下降。低学习率对照在看到原留出集结果后提出，属于探索性实验。[原留出结果](low_lr_metrics.json) · [新验证结果](independent_low_lr_metrics.json)

## 固定合并规则

观察前述结果后，测试一条固定规则：旧适配器为空时输出空，旧适配器有框时保留其框，再补入基座中与已有同类别框 IoU 小于 0.5 的框。这个规则需要两次模型推理。两侧输入格式有误时，整张图记为无效，不生成合并结果。规则未在验证集上调整。[规则与指标](fusion_metrics.json) · [函数实现](../../../florence_forge/deployment/grounding_fusion.py)

| 数据集与任务 | 旧适配器召回 → 合并召回 | 旧适配器负图误报 → 合并 | 基座召回 |
|---|---:|---:|---:|
| 原留出 · 交通灯 | 49.02% → 50.20% | 1 → 1 / 64 | 49.80% |
| 原留出 · 杯子 | 62.20% → 63.41% | 1 → 1 / 64 | 71.34% |
| 新验证 · 交通灯 | 46.03% → 49.21% | 0 → 0 / 16 | 53.97% |
| 新验证 · 杯子 | 61.63% → 62.79% | 1 → 1 / 64 | 71.51% |

四项相对旧适配器的召回点估计均提高，负图误报张数持平，但对应的 95% 区间都包含零。合并也可能在有目标的图上增加误检，例如新杯子验证集的误检框从 54 个增至 61 个。实验没有测量两次推理的耗时。以上两份数据均已被用于多个探索性比较，不能作为选择方案后的独立确认。

## 复算与重训

所有比较保留了基座、旧适配器和新适配器的逐图文本、图像哈希、无效输出数以及按图像配对、正负分层的 10,000 次 bootstrap 区间。回放无需 GPU 或图像：

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python docs/cases/wevisone_recall/score.py --verify
python docs/cases/wevisone_recall/independent_score.py --verify
python docs/cases/wevisone_recall/score_low_lr.py --verify
python docs/cases/wevisone_recall/independent_score_low_lr.py --verify
python docs/cases/wevisone_recall/fusion_score.py --verify
```

训练和推理使用 RTX 4090 D、BF16、Transformers 5.7.0。以新的输出目录复训时，设置 `MODEL` 和 `COCO`，`LR` 可取 0.0002 或 0.00002。

```bash
RUN=outputs/wevisone_recall/repeat
python docs/cases/wevisone_recall/train.py --model "$MODEL" --coco "$COCO" \
  --seed 314159 --lr "$LR" --adapter "$RUN/adapter" --out "$RUN"
python docs/cases/wevisone/evaluate.py --model "$RUN/adapter" --adapter --coco "$COCO" --out "$RUN/previous"
python docs/cases/wevisone/evaluate.py --model "$RUN/adapter" --adapter --coco "$COCO" \
  --cohorts docs/cases/wevisone_recall/independent --out "$RUN/independent"
```

两种训练组共六份适配器保存在 `outputs/wevisone_recall/`。原始权重文件版本与 SHA-256 见上一轮模型记录。[模型指纹](../cross_backend/checkpoints.json)
