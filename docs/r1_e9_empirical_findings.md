# FlorenceForge R1 / E9 可执行语义状态实证研究报告

> **日期**：2026-11-27  
> **状态**：**开发集机制验证（N=224）与独立确认集一次性冻结评测（N=256）均已完成，两项预注册主终点全部达标（零泄露、零新增视觉调用）。**  
> **前置文档**：[最终结论评审](final_conclusions_review.md) ｜ [证据中心研究路线图](evidence_centered_research_roadmap.md) ｜ [R1／R2 全文级新颖性评审](r1_r2_novelty_review.md) ｜ [冻结确认协议](../configs/gqa_r1_confirm_v1.json)

---

## 1. 研究背景与核心问题

在 512 题 GQA 冻结主实验中，`Agentic Corrective − Retry` 为 **−1.367 pp**（95% CI `[−3.906, +1.172]`），原“Corrective Tool Use 提升组合视觉推理准确率”假设未获支持。进一步机制诊断（E6 Oracle 证据重放与消费审计）表明：即使提供无答案 Oracle 结构化证据，最终提示式 VQA 在剩余 9 题错误中仍有 **6 题属于“正向证据已存在但未正确消费”**。

据此，本阶段围绕路线图 **H1** 与新颖性评审第 3.2 节提出的严格检验问题展开实证研究：

> **在完全冻结的视觉证据、答案接口与零新增视觉调用下，具备显式 `missing_evidence` 语义、Kleene 三值逻辑与证据来源引用的 Open-World 可执行语义状态（R1），是否同时显著优于最强同证据提示式重放（E9-B）以及经典二值 VisProg / ViperGPT 风格程序执行基线？**

---

## 2. 方法与实现模块

所有模块均严格遵守“无答案（answer-free）、零新增视觉调用、全部样本保留在分母中”的协议纪律：

| 模块 | 路径 | 职责与关键设计 |
| :--- | :--- | :--- |
| **Open-World 可执行语义状态** | `florence_forge/evaluation/gqa/semantic_state.py` | 显式区分 `explicit_negation`、`closed_world` 与 `missing_evidence`；支持 `select`、`filter`、`relate`/`verify rel`、`query`、`exist`、`verify`、`choose`、`same`/`different`、`count` 及 Kleene 三值 `and`/`or`；输出带 `evidence_refs` 与 `fallback_reason` 的 `ExecutionResult` |
| **冻结规则程序解析器 v2** | `florence_forge/evaluation/gqa/program_parser.py` | `gqa_rule_parser_v2`：纯问句句法解析（组合式 NP + 关系从句 + 属性验证/查询/位置选择/逻辑存在），绝不读取金标准或 Oracle `semantic`；不匹配时显式返回 `unparseable` 交回 VLM 回退 |
| **VisProg / ViperGPT 风格对照基线** | `florence_forge/evaluation/gqa/program_baselines.py` | 在完全相同的冻结状态与解析程序上实现经典二值平铺模块解释器（VisProg 风格）及受限 AST 沙箱 `ImagePatch` Python 执行器（ViperGPT 风格），用于公平隔离 Open-World 状态表示的净机制增益 |
| **E9 六臂评测矩阵** | `florence_forge/evaluation/gqa/e9_matrix.py` | 统一运行 `E9-A`–`E9-F`，输出 paired bootstrap 95% CI、执行覆盖率、执行内准确率、回退率与路线图 5.5 节 Go/No-Go 诊断标记 |
| **真实工具结构化抽取 v2** | `florence_forge/evaluation/gqa/raw_evidence_v2.py` | 仅读取冻结真实工具输出（不碰场景图与金标准），支持 8 类属性与开放类有向关系抽取，全量通过 `validate_observation_provenance` 字符跨度校验 |

---

## 3. 核心实证结果

### 3.1 未见 224 题全量混合评测（真实 PaliGemma-3B VLM 回退，主结果）

- **数据与隔离**：`data/gqa/val_balanced_dev_seed20261028_n256/questions.json`（SHA-256: `064c7f1d54cd9b06f8b4245f00f164b17d1f60eca3a045507fe7b00dfedca2c1`）严格排除 `smoke_seed42_n32` 全部 32 题，共 **224 题 / 222 张图片**。
- **冻结设置**：`gqa_rule_parser_v2` 在 `smoke32` 调试完成后冻结，**未接触 224 题任何问句或金标准**；VLM 回退使用本地 `models/paligemma-3b-mix-224`（MPS，`max_new_tokens=16`，`num_beams=1`，`answer_interface=question_type`）。
- **原始产物**：`runs/gqa_e9_dev224_full_hybrid/report.md`、`summary.json`、`e9b_predictions.jsonl`。

| 臂 | 正确 / 224 | 全样本 EM | 执行器覆盖率 | 执行内准确率 | VLM 回退率 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **E9-B**（Oracle Full + 真实 PaliGemma 提示式 VQA） | 161 / 224 | **71.88%** | 0.0% (0) | — | 0.0% |
| **E9-D（R1 Open-World + VLM 回退）** | **175 / 224** | **78.12%** | 24.1% (54) | **98.1%** | 75.9% |
| VisProg-style + VLM 回退 | 155 / 224 | 69.20% | 48.2% (108) | 68.5% | 51.8% |
| ViperGPT-style + VLM 回退 | 155 / 224 | 69.20% | 48.2% (108) | 68.5% | 51.8% |
| **E9-E+FB**（Oracle 程序 + Open-World + 回退，不可部署上界） | 213 / 224 | **95.09%** | 75.4% (169) | **99.4%** | 24.6% |

**Paired Bootstrap 配对比较（2,000 次重采样，95% CI）：**

| 比较项 | ΔEM (pp) | 95% CI (pp) | 修复数 | 回归数 | 路线图门槛判定（+5 pp & CI 不跨零） |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`E9-D` vs `E9-B`** | **+6.25** | **`[+3.12, +9.82]`** | **15** | **1** | **达标**（15:1 修复/回归比） |
| `VisProg+FB` vs `E9-B` | −2.68 | `[−8.48, +2.68]` | 17 | 23 | 退化（假阴性回归超过修复） |
| `ViperGPT+FB` vs `E9-B` | −2.68 | `[−8.48, +2.68]` | 17 | 23 | 退化（假阴性回归超过修复） |
| **`E9-D` vs `VisProg+FB` / `ViperGPT+FB`** | **+8.93** | **`[+4.91, +13.39]`** | **22** | **2** | **显著胜出**（11:1 修复/回归比） |
| `E9-E+FB` vs `E9-B`（非部署上界） | +23.21 | `[+17.86, +28.57]` | 52 | **0** | 0 回归，揭示程序解析提升空间 |

### 3.2 纯执行范式消融：为什么 Open-World 语义不可或缺（未见 224 题）

| 执行范式（同 224 题、同冻结证据、同预测程序） | 执行覆盖率 | 执行内准确率 | 错答数（False Positives） | 显式弃答数（送入 VLM 回退） |
| :--- | :---: | :---: | :---: | :---: |
| **R1 Open-World (`closed_world=False`)** | 24.1% (54/224) | **98.1% (53/54)** | **1** | 63 |
| R1 Closed-World (`closed_world=True`) | 45.1% (101/224) | 66.3% (67/101) | 34 | 16 |
| VisProg-style Flat Module Interpreter | 48.2% (108/224) | 68.5% (74/108) | 34 | 9 |
| ViperGPT-style ImagePatch Python Sandbox | 48.2% (108/224) | 68.5% (74/108) | 34 | 9 |

**机制解释**：当规则/预测程序存在词法或关系粒度偏差时，经典二值封闭世界执行（VisProg / ViperGPT / Closed-World）将空集合直接判为 `"no"`，制造了 **34 个错误答案**；Open-World 显式缺失语义将错答数压低 **34 倍（34 → 1）**，使执行器成为高精度（98.1%）且几乎零回归的确定性推理模块，并将剩余 63 道证据不足题安全交回 VLM。

### 3.3 真实工具证据端到端边界（Smoke-32：Raw v1 → Raw v2）

- **原始产物**：`runs/gqa_r1_baselines_and_raw_v2/report.md`、`raw_v2_observations_smoke32.jsonl`。

| 维度 | Raw v1 (`e10_raw_evidence`) | Raw v2 (`raw_evidence_v2`) | 变化 |
| :--- | :---: | :---: | :---: |
| 结构化字段总数（100% Provenance 校验） | 148 | **416** | +268 (2.8×) |
| 类型化属性（Typed Attrs） | 6（仅颜色） | **54**（8 类属性） | +48 (9.0×) |
| 有向关系（Directed Relations） | 0 | **62** | 0 → 62 |
| E9-F 执行器覆盖率 | 6.2% (2/32) | **12.5% (4/32)** | 2.0× |
| E9-F 全样本 EM（相对 E9-A 53.12%） | 56.25% (+1 / −0) | 53.12% (+1 / −1) | 暴露上游 Caption 噪声 |

**端到端边界洞察**：在自由文本 Caption 上强化正则抽取虽能大幅提升关系与属性产出（0 → 62 条有向关系），但会把上游 Caption 幻觉直接引入确定性执行器。因此，端到端 `E9-F` 的下一步突破在于**上游结构化感知工具与置信度门控**，而非继续堆叠后置文本正则。

---

### 3.4 独立确认集一次性冻结实证结果（N=256，预注册双终点通过）

- **协议与隔离**：[configs/gqa_r1_confirm_v1.json](../configs/gqa_r1_confirm_v1.json)（运行前已加密绑定 6 份核心代码文件与数据 SHA-256），按 `question_id` 与 `image_id` **双重排除**历史 3 份数据集（共排除 800 题、756 图），确定性采样（`seed=20261127`）得到 **256 题 / 256 张唯一图像**，一次性运行、零调参。
- **原始产物**：`runs/gqa_r1_confirm_seed20261127_n256/report.md`、`summary.json`、`e9b_predictions.jsonl`。

| 臂（独立确认集 N=256 / 256 图） | 正确 / 256 | 全样本 EM | 执行器覆盖率 | 执行内准确率 | VLM 回退率 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **E9-B**（Oracle Full + 真实 PaliGemma 提示式 VQA） | 177 / 256 | **69.14%** | 0.0% (0) | — | 0.0% |
| **E9-D（R1 Open-World + VLM 回退）** | **195 / 256** | **76.17%** | 20.7% (53) | **98.1%** (52/53) | 79.3% |
| VisProg-style + VLM 回退 | 176 / 256 | 68.75% | 47.3% (121) | 71.1% (86/121) | 52.7% |
| ViperGPT-style + VLM 回退 | 176 / 256 | 68.75% | 47.3% (121) | 71.1% (86/121) | 52.7% |
| **E9-E+FB**（Oracle 程序 + Open-World + 回退，不可部署上界） | 232 / 256 | **90.62%** | 71.9% (184) | **99.5%** (183/184) | 28.1% |

**独立确认集配对比较（Paired Bootstrap 95% CI，2,000 次重采样）：**

| 预注册比较项 | ΔEM (pp) | 95% CI (pp) | 修复数 | 回归数 | 预注册判定 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **主终点 1：`E9-D` vs `E9-B`** | **+7.03** | **`[+3.91, +10.55]`** | **19** | **1** | **通过**（≥ +5 pp & CI > 0；19:1 修复/回归比） |
| `VisProg+FB` / `ViperGPT+FB` vs `E9-B` | −0.39 | `[−5.47, +4.69]` | 22 | 23 | 未达标（假阴性回归抵消修复） |
| **主终点 2：`E9-D` vs `VisProg+FB` / `ViperGPT+FB`** | **+7.42** | **`[+3.91, +11.33]`** | **22** | **3** | **通过**（CI 严格 > 0） |
| `E9-E+FB` vs `E9-B`（非部署上界） | +21.48 | `[+16.41, +26.95]` | 56 | 1 | 机制上界复现一致 |

> **跨集合稳定性**：在完全独立的 224 题开发集与 256 题确认集（合共 **480 题、478 张不重叠图像**）上，R1 Open-World 执行内准确率均稳定在 **98.1%**（53/54 与 52/53），相对 E9-B 的净提升分别为 **+6.25 pp** 与 **+7.03 pp**，相对 VisProg/ViperGPT 风格二值基线的净优势分别为 **+8.93 pp** 与 **+7.42 pp**，结果高度一致且全部统计显著。

### 3.5 Direct VQA 基线、组件消融与感知噪声相图（Confirm-256）

- **原始产物**：`runs/gqa_r1_confirm_seed20261127_n256/direct_vs_hybrid_report.md`、`ablation_and_noise_curve.md`。

**（1）相对无工具 Direct VQA 基线与组件逐项消融（N=256）：**

| 变体 | 全样本 EM | 执行覆盖 | 执行内精度 | vs E9-B ΔEM (95% CI) | vs Direct ΔEM (95% CI) |
| :--- | :---: | :---: | :---: | --- | --- |
| **Direct VQA（无工具 / 无证据直答）** | **67.58%** (173/256) | 0 | — | −1.56 `[−7.42, +4.69]` | — |
| **E9-B（Oracle 提示式 VQA）** | **69.14%** (177/256) | 0 | — | — | +1.56 `[−4.69, +7.42]`（不显著） |
| Closed-World 2-Valued + FB（VisProg/ViperGPT） | 68.75% (176/256) | 121 | 71.1% | −0.39 `[−5.47, +4.69]` | +1.17 `[−6.25, +8.59]`（不显著） |
| Open-World（无 Kleene）+ FB | **75.78%** (194/256) | 45 | **100.0%** | **+6.64** `[+3.91, +9.77]` | **+8.20** `[+1.95, +14.84]` |
| **Full R1（Open-World + Kleene 三值）+ FB** | **76.17%** (195/256) | 53 | **98.1%** | **+7.03** `[+3.91, +10.55]` | **+8.59** `[+2.34, +15.23]` |

> **关键发现**：在 256 题确认集上，**E9-B（+1.56 pp，CI 跨零）与二值 VisProg/ViperGPT（+1.17 pp，CI 跨零）均未能显著击败无工具 Direct VQA**；唯有 Open-World 语义执行（**+8.59 pp，95% CI `[+2.34, +15.23]`**）实现相对 Direct VQA 的统计显著跃升。

**（2）感知缺失（Incompleteness）与幻觉（Hallucination）压力测试（5 种子均值，N=256）：**

| 缺失率 $p_{\text{drop}}$ | R1 Open-World+FB | VisProg/ViperGPT+FB | E9-B 基准 | R1 精度 | VisProg 精度 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0% | **76.17%** | 68.75% | 69.14% | **98.1%** | 71.1% |
| 20% | **72.42%** | 62.58% | 69.14% | **97.2%** | 57.7% |
| 40% | **70.55%** | 59.61% | 69.14% | **96.5%** | 51.1% |
| 60% | **69.92%** | 57.97% | 69.14% | **96.3%** | 46.0% |

| 幻觉腐败率 $p_{\text{corrupt}}$ | R1 Open-World+FB | VisProg/ViperGPT+FB | E9-B 基准 | R1 精度 | VisProg 精度 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0% | **76.17%** | 68.75% | 69.14% | **98.1%** | 71.1% |
| 10% | **74.61%** | 66.41% | 69.14% | **93.6%** | 65.9% |
| 20% | **72.58%** | 63.52% | 69.14% | **86.8%** | 60.1% |
| 30% | **71.64%** | 61.17% | 69.14% | **81.1%** | 53.8% |

> **优雅退化特性（Graceful Degradation）**：面对高达 60% 的上游视觉漏检，二值封闭世界执行器崩塌至 **57.97%**（低于 E9-B `−11.17 pp`，精度跌至 46.0%），而 R1 Open-World 始终维持 **96.3%–98.1%** 执行内精度并平滑收敛至神经回退下界（**69.92% > 69.14%**），从不劣于提示式 VQA；在 30% 幻觉噪声下仍领先 E9-B `+2.50 pp`、领先 VisProg/ViperGPT `+10.47 pp`。

### 3.6 跨四模型（三代异构 + 同系 Scaling）独立确认总表（N=256）

为同时检验**跨架构泛化**与**同系列参数规模 Scaling（2B → 4B）**，我们在完全相同的冻结独立确认集（`N=256 / 256 图`）上完成了 **4 个 VLM 基座**的全六臂复现：
- `PaliGemma-3B-mix-224`（SigLIP-224 + Prefix VQA，`runs/gqa_r1_confirm_seed20261127_n256/`）
- `Qwen2.5-VL-3B-Instruct`（动态分辨率 ViT + Chat-Instruct，`runs/gqa_r1_confirm_qwen25vl_3b_n256/`）
- `Qwen3.5-2B`（Early-Fusion 线性+全注意力，`enable_thinking=False`，`runs/gqa_r1_confirm_qwen35_2b_n256/`）
- `Qwen3.5-4B`（同系列 2× 参数量 Scaling，`enable_thinking=False`，`runs/gqa_r1_confirm_qwen35_4b_n256/`）

| 臂 / 核心配对比较（Confirm-256，N=256） | **PaliGemma-3B** | **Qwen2.5-VL-3B** | **Qwen3.5-2B** | **Qwen3.5-4B** | 4/4 一致性 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Direct VQA**（无证据直答） | 67.58% | 53.12% | 53.91% | 51.17% | — |
| **E9-B**（Oracle 提示式 VQA） | 69.14% (`+1.56`, NS) | 62.11% (`+8.98`) | 67.19% (`+13.28`) | 68.36% (`+17.19`) | 代际与规模越高，提示消费越强 |
| **VisProg / ViperGPT + FB**（二值） | 68.75% (`−0.39` vs B) | 65.23% (`+3.12`, NS) | 70.31% (`+3.12`, NS) | 67.97% (`−0.39` vs B) | **0/4 显著胜出 E9-B**（4B 上反而退化） |
| **E9-D（R1 Open-World + FB）** | **76.17%**<br/>`+7.03` `[+3.91,+10.55]`<br/>**19/1** | **69.14%**<br/>`+7.03` `[+3.91,+10.55]`<br/>**19/1** | **71.88%**<br/>`+4.69` `[+2.34,+7.81]`<br/>**13/1** | **72.27%**<br/>`+3.91` `[+1.56,+6.64]`<br/>**11/1** | **4/4 统计显著击败 E9-B（CI > 0），回归恒为 1** |
| **`E9-D` vs `VisProg / ViperGPT+FB`** | **`+7.42`** `[+3.91,+11.33]` | **`+3.91`** `[+0.39,+7.42]` | `+1.56` `[−3.12,+6.25]` | **`+4.30`** `[+0.39,+8.59]` | **4/4 为正、3/4 统计显著（4B 上差距重新拉大！）** |
| **`E9-D` vs `Direct VQA`** | **`+8.59`** `[+2.34,+15.23]` | **`+16.02`** `[+10.16,+22.27]` | **`+17.97`** `[+12.89,+23.44]` | **`+21.09`** `[+14.84,+27.34]` | **4/4 高度显著超越无工具直答** |
| **E9-E+FB**（Oracle 程序上界） | **90.62%** (`+21.48`, 56/1) | **85.55%** (`+23.44`, **60/0**) | **85.94%** (`+18.75`, **48/0**) | **87.11%** (`+18.75`, **48/0**) | **4/4 保持 +18.8~+23.4 pp 消费上界（Qwen 全系 0 回归）** |

> **关键 Scaling 洞见（2B → 4B）**：模型从 `Qwen3.5-2B` 扩展至 `Qwen3.5-4B` 后，`E9-B` 提示式消费进一步增强（`67.19% → 68.36%`），**二值封闭世界 VisProg/ViperGPT 的假阴性副作用反而更突出**（从 `+3.12 pp` 跌回 **`−0.39 pp`** 负收益，20 修复 / 21 回归）；与此同时，**R1 Open-World** 依然保持 **11:1 极低回归（仅 1 题）**，统计显著击败 `E9-B`（`+3.91 pp`，CI `[+1.56, +6.64]`）并再次统计显著拉开与 `VisProg/ViperGPT` 的差距（**`+4.30 pp`**，CI `[+0.39, +8.59]`），且 `E9-E+FB` 残余上界纹丝不动（**+18.75 pp，48 修复 / 0 回归**）。这有力证明：**单纯扩大 VLM 参数量无法消除证据消费瓶颈，反而使“显式区分证据缺失与否定证据”更加关键。**

---

## 4. 主张边界与限制（严格遵守科研诚实原则）

| 可以主张 | 不应宣称 |
| :--- | :--- |
| 在同证据、零新增视觉调用下，R1 Open-World + 受控回退（E9-D）在 224 题开发集（+6.25 pp）与独立冻结 256 题确认集（+7.03 pp，95% CI `[+3.91, +10.55]`）上均显著优于提示式 VQA 与二值 VisProg/ViperGPT 基线（+7.42 pp） | 76.17% / 78.12% 或 90.62% 是无 Oracle 证据时的端到端可部署性能 |
| 显式 `missing_evidence` + Kleene 三值逻辑将二值执行器假阴性错答大幅压低，在两组独立数据上均维持 98.1% 执行内精度 | 通用程序执行器或规则解析器已解决全部 GQA 组合推理 |
| 真实工具轨迹上的 `Raw v2` 审计定量揭示了“后置自由文本关系抽取”的精度—覆盖权衡 | 独立确认已解决上游真实视觉感知证据获取问题 |

---

## 5. 可复现命令

```bash
# 1. 运行全部 R1 / E9 / 基线 / Raw v2 单元测试（30 项）
HF_HUB_OFFLINE=1 pytest tests/test_gqa_e9_semantic_state.py tests/test_gqa_r1_baselines_and_raw_v2.py -q

# 2. 复现 Smoke-32 六臂校准矩阵（0 新增视觉调用）
python scripts/run_gqa_e9_matrix.py \
  --questions data/gqa/val_balanced_dev_seed20261028_n256/smoke_seed42_n32/questions.json \
  --e9a-predictions runs/gqa_diagnostic_dev_v1_smoke_n32/e7_answer_replay/shards/fixed_retry/predictions.jsonl \
  --e9b-predictions runs/gqa_diagnostic_dev_v1_smoke_n32/e6_oracle/shards/fixed_retry/predictions.jsonl \
  --oracle-evidence runs/gqa_diagnostic_dev_v1_smoke_n32/e6_oracle/evidence.jsonl \
  --raw-observations runs/gqa_e10_raw_audit_smoke32/observations.jsonl \
  --unconsumed-audit-json runs/gqa_diagnostic_dev_v1_smoke_n32/e6_oracle/evidence_consumption_audit.json \
  --output-dir runs/gqa_diagnostic_dev_v1_smoke_n32/e9_semantic_state

# 3. 复现未见 224 题纯执行基线对照 + Smoke-32 Raw v1 vs v2（0 新增视觉调用）
python scripts/run_gqa_r1_baselines_and_raw_v2.py

# 4. 复现未见 224 题全量真实 PaliGemma-3B 混合评测（MPS，支持断点续跑）
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/run_gqa_e9_dev224_full_hybrid.py
```

---

## 6. 最终独立确认集方案（下一步待执行）

按 [证据中心研究路线图](evidence_centered_research_roadmap.md) 第 4 节要求：
1. 从 GQA `val_balanced` 中以新冻结种子采样独立确认集（建议 `N=256` 或 `N=512`），**按题目 ID 与图片 ID 双重排除**旧 32 题、旧 512 题与本次 256 题开发父集；
2. 锁定当前 `gqa_rule_parser_v2`、`semantic_state.py`、`program_baselines.py` 与 `paligemma-3b-mix-224` 参数，**一次性运行、不根据结果调参**；
3. 主终点沿用 `+5 pp` 配对 ΔEM 且 95% CI 不跨零作为 R1 论文级独立确认标准。
