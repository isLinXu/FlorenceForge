# PaliGemma 与 Youtu-VL 在同一批 COCO 图上的表现

**两种模型均已完成真实权重加载、256 张零样本定位推理、48 步双任务 LoRA 训练、适配器导出重载和同图复测。** 本轮新增 1,024 条原始预测。PaliGemma 的基座很少在空场景出框，但漏检较多；Youtu-VL 的基座找回了更多目标，两类负图也都触发了误报。

## 可直接比较的结果

误报列为有误检框的负图张数，每个任务的分母都是 64；其余 64 张为正图。交通灯共 255 个参考框，杯子共 164 个。Florence 两行是前次在相同图片、同一训练种子上的已归档对照。

| 模型 | 交通灯 F1 | 交通灯召回 | 交通灯误报 | 杯子 F1 | 杯子召回 | 杯子误报 |
|---|---:|---:|---:|---:|---:|---:|
| Florence-2-base-ft | 28.78% | 22.75% | 64 | 41.18% | 38.41% | 64 |
| Florence-2 联合 LoRA | 56.80% | 46.67% | 15 | 65.91% | 53.05% | 4 |
| PaliGemma-3b-mix-224 | 19.81% | 16.47% | 0 | 31.00% | 18.90% | 1 |
| PaliGemma 联合 LoRA | 21.99% | 16.47% | 0 | 27.69% | 16.46% | 1 |
| Youtu-VL-4B-Instruct | 33.07% | 48.63% | 64 | 48.43% | 60.98% | 64 |
| Youtu-VL 联合 LoRA | 50.42% | 47.45% | 4 | 53.73% | 54.88% | 4 |

**PaliGemma。** 微调后交通灯匹配数保持 42 个，误检框从 127 个降到 85 个，前后 64 张负图都无误报。它改善的是有灯街景中的多余框。F1 提高 2.18 个百分点，配对 95% 区间为 −1.54 至 +5.42。杯子匹配数从 31 个降到 27 个，F1 下降 3.31 个百分点，区间为 −6.80 至 −0.70。相对本身基座，交通灯通过事先使用的三项判据，杯子未通过。

**Youtu-VL。** 两个任务中出现误报的负图都从 64 张减少到 4 张。交通灯少匹配了 3 个框，召回率下降 1.18 个百分点；杯子少匹配 10 个框，召回率下降 6.10 个百分点。两者 F1 分别提高 17.35 和 5.31 个百分点，配对 95% 区间分别为 +9.99 至 +24.55 和 −1.80 至 +13.79。如果替换要求召回不降，两项均未通过。如果误报警报代价高，减少 60 张误报负图则构成单独验证这项取舍的理由。

**同预算选模型。** 已测试的三个双任务适配器中，Florence 在两项任务上的框级 F1 点估计最高。交通灯任务上，Youtu-VL LoRA 找回 121 个目标，Florence LoRA 找回 119 个；前者误报负图少 11 张，但总误检框更多（104 对 45）。仅比较负图误报，会漏看有目标图像上的额外框。比较限于两个英文查询、一个公开语料和一个训练种子；50% 的负图占比也不代表线上流量。[指标、图像配对区间与预测指纹](metrics.json)

## 在项目中验证的接口

PaliGemma 通过项目注册的后端加载并生成原生位置 token。Youtu-VL 官方权重声明使用因果语言模型加载器，视觉输入还需要聊天模板和网格尺寸。实测中修正了项目的 Youtu-VL 加载器、解码器架构声明、视觉输入转发、回答 token 截取和原生多框解析。该版 Youtu-VL 权重在提供 labels 时仍只返回 logits；后端现在用移位后的回答标签计算交叉熵。实际训练后，两个模型分别更新了 921,600 和 5,242,880 个适配器参数。两份最终适配器均通过项目重载入口完成复测。[Youtu-VL 后端](../../../florence_forge/core/backends/youtuvl_backend.py) · [PaliGemma 训练记录](paligemma_training.json) · [Youtu-VL 训练记录](youtuvl_training.json)

## 复现

两个任务沿用同一份固定清单，每项 128 张、正负各半。交通灯的场景条件为画面中有汽车，杯子的场景条件为画面中有餐桌。负图指没有该目标的 COCO 实例标注。基座测试与重载后的适配器测试均逐图校验 SHA-256，采用 BF16、贪心解码、最多 128 个新 token。所有 F1 和召回率均按类别与 IoU ≥ 0.5 一对一匹配。主表沿用 Florence 的严格类别标签；指标文件另外给出大小写不敏感的分数、未输出结束符的条数和没有解析出框的非空答复数。没有可解析框的回复按空预测计分。[测试协议](protocol.json) · [交通灯清单](../grounding_followup/traffic/cohort.jsonl) · [杯子清单](../grounding_followup/cup/cohort.jsonl)

PaliGemma 使用 `detect traffic light` 或 `detect cup`。它输出 1024 档的 y1、x1、y2、x2 位置 token，计分前换算为共用的 0–999 坐标。Youtu-VL 使用带视觉占位符的官方聊天模板，要求输出目标的所有框，目标缺席时返回空结果。它在处理器缩放后的画面上输出 x、y 位置 token，每张图按保存的网格宽高与 16 像素 patch 尺寸换算。同一标签可对应多个框；只有省略标签的框才沿用查询类别。两个后端均先按输入 token 长度裁掉提示，再解码生成的续文。[PaliGemma 模型卡](https://huggingface.co/google/paligemma-3b-mix-224) · [Youtu-VL 模型卡](https://huggingface.co/tencent/Youtu-VL-4B-Instruct) · [腾讯检测示例](https://github.com/TencentCloudADP/youtu-vl/blob/main/demo/demo.py)

两种新模型各训练一次双任务 LoRA，使用同一随机种子 314159 和同一份 192 张图的清单。两个类别各取 48 张正图、48 张负图。训练一轮，微批大小 1，累积 4 张更新一次，共 48 步。AdamW 学习率 0.0002，rank 8、alpha 16、dropout 0。PaliGemma 监督语言侧查询与值投影的 LoRA，Youtu-VL 使用其 MLA 语言注意力的查询与键值 B 投影。视觉特征作为输入，监督只作用于回答 token（含结束符）。导出最后一步权重，重新加载后跑完原留出集。Florence 的对应基座和同种子双任务结果来自上轮归档。不同模型的参数量、分辨率、视觉编码器、原始训练数据和适配器参数量都不同，实验按样本和优化步数对齐，未按 FLOPs 对齐。[训练清单](../grounding_followup/joint/cohort.jsonl) · [训练实现](train.py)

本次使用单张 RTX 4090 D 和 PyTorch 2.5.1+cu124。PaliGemma 环境使用 Transformers 4.49.0，Youtu-VL 使用 4.57.1、tokenizers 0.22.2，以及提供 `pydensecrf` 导入的 `pydensecrf2==1.1`。两边均使用 PEFT 0.14.0。基座版本和每个下载文件的 SHA-256 均已归档。[权重清单](checkpoints.json)

从仓库根目录执行以下命令。分数回放在 CPU 上完成，只读取已有预测及同仓库中的历史清单。重新训练和生成时，按模型选择对应的 Transformers 环境，把 `BASE` 指向匹配权重清单的本地基座目录。

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
CASE=docs/cases/cross_backend
python "$CASE/score.py" --verify

# MODEL=paligemma 或 youtuvl，BASE 为对应基座，COCO 为 COCO 2017 根目录
RUN=outputs/cross_backend/repeat
ADAPTER="$RUN/adapters/$MODEL"
python "$CASE/run.py" "$MODEL" --checkpoint "$BASE" --coco "$COCO" --out "$RUN"
python "$CASE/train.py" "$MODEL" --checkpoint "$BASE" --adapter "$ADAPTER" --coco "$COCO" --out "$RUN"
python "$CASE/run.py" "$MODEL" --checkpoint "$ADAPTER" --adapter --coco "$COCO" --out "$RUN"
# 两个模型都生成完毕后
python "$CASE/score.py" --out "$RUN"
```
