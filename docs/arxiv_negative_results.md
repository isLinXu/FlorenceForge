# Negative Results and Failure-Mechanism Analysis

> **Editorial note.** This arXiv-ready English section draft combines the completed frozen 512-question evaluation with a clearly separated sequence of diagnostics on the fixed 32-question development subset. The 512-question protocol was internally pre-specified and frozen before inference; it was not publicly preregistered. The development diagnostics are exploratory, reuse the same questions across stages, and provide no independent confirmatory evidence. All stratified analyses and case studies are descriptive and post hoc. Numerical sources are `runs/gqa_holdout_seed20261027_n512/final/comparison.json`, `audit.json`, `failure_analysis.json`, and `supplementary_analysis.json`, plus the frozen E7, E6, and E8 artifacts under `runs/gqa_diagnostic_dev_v1_smoke_n32/`.

## 1. Experimental Setup and Decision Rule

We evaluated whether corrective tool use improves budgeted visual reasoning when compared with an identical retry baseline under the same model, tools, injected faults, and maximum call budget. The evaluation used 512 questions and 489 images from GQA `val_balanced`. All 32 development question IDs were excluded before sampling, and the final audit confirmed zero overlap. The set contained 158 two-step and 354 three-or-more-step questions; no one-step questions were present.

All arms used the same local PaliGemma 3B Mix 224 model on Apple MPS. The maximum budget was five model calls per question, including the final VQA call, with at most one additional attempt per subtask. Direct VQA used exactly one call. Regular decoding used 16 maximum new tokens and greedy single-beam generation. For the corrective arms, only the second attempt of a faulted `DETAILED_CAPTION` step changed from one to two beams. An `error` fault was injected into the first attempt of each targeted caption step with fault rate 1.0 and seed 42. Neither direct VQA nor the final VQA step received injected faults.

The sole primary endpoint was the paired Exact Match (EM) difference between `agentic:corrective` and `agentic:retry`, after the pre-specified conservative answer normalization. We required (i) an observed improvement of at least five percentage points, (ii) a paired 95% bootstrap confidence interval excluding zero, and (iii) no increase in the maximum model-call budget. Confidence intervals used 2,000 paired percentile-bootstrap resamples with seed 42. Execution errors and empty answers remained in the denominator.

## 2. Main Result: Corrective Recovery Did Not Meet the Support Criterion

Table 1 reports the five paired arms. Corrective recovery reduced rather than increased EM in both orchestration settings, although both confidence intervals include zero. Most importantly, the Agentic comparison failed the pre-specified support criterion.

**Table 1. Frozen five-arm results on 512 held-out GQA questions.**

| Arm | Correct / N | EM (%) | 95% EM CI (%) | Mean model calls |
|:--|--:|--:|:--|--:|
| Direct VQA | 382 / 512 | 74.609 | [70.898, 78.320] | 1.000 |
| Fixed pipeline, retry | 215 / 512 | 41.992 | [37.695, 46.484] | 4.480 |
| Fixed pipeline, corrective | 208 / 512 | 40.625 | [36.523, 44.922] | 4.480 |
| Agentic, retry | 229 / 512 | 44.727 | [40.625, 49.219] | 4.254 |
| Agentic, corrective | 222 / 512 | 43.359 | [39.453, 47.656] | 4.254 |

For the primary comparison, `agentic:corrective - agentic:retry` was **−1.367 percentage points**, with a paired 95% CI of **[−3.906, +1.172]**. Retry alone answered 26 questions correctly, corrective alone answered 19, and the mean call difference was exactly zero. A post-hoc two-sided exact McNemar test gave p=0.371. Thus, the result neither demonstrates the required practical improvement nor establishes that corrective is significantly worse; it provides no support for the tested corrective strategy under the frozen decision rule. The interval upper bound is also well below the required +5-point improvement. A post-hoc sensitivity analysis resampling the 489 images as clusters produced a similar 95% interval of [−3.914, +1.165] points.

The corresponding fixed-pipeline difference was also −1.367 points (95% CI [−3.906, +1.367]), with 27 retry-only and 20 corrective-only correct answers (post-hoc exact McNemar p=0.382). Viewing the four pipeline arms as a 2×2 factorial design, the planning-by-recovery interaction point estimate was exactly zero; a post-hoc paired bootstrap 95% CI was [−0.781, +0.781] points. This estimates no aggregate modification of the corrective effect by planning mode in this sample, but does not establish sample-level independence of the mechanisms.

In secondary same-strategy comparisons, Agentic orchestration exceeded the fixed pipeline by 2.734 points for both retry and corrective (95% CI [+1.367, +4.297] for each), while using 0.227 fewer calls on average. Each comparison had 14 Agentic-only correct answers and zero fixed-only correct answers (post-hoc exact McNemar p=0.000122). All 14 retry-condition gains coincided with fewer detection steps and fewer model calls; six also had no targeted caption fault. These are associations rather than causal attributions, and the two comparisons reuse the same questions rather than constituting independent replications. The secondary observations do not rescue the failed primary endpoint.

Direct VQA outperformed the four pipeline arms by approximately 30–34 points. This comparison is confounded by reasoning path, prompt structure, tool outputs, compute, and fault condition: every pipeline arm received targeted first-attempt faults, whereas direct VQA received none. It is therefore a descriptive system-level gap, not a controlled estimate of the value of agentic reasoning or of fault recovery. A no-fault pipeline control is required to separate architecture effects from fault-and-retry effects.

## 3. Changed Actions Did Not Imply Improved Outcomes

The final audit covered all 2,560 predictions and their trajectories. It found no execution errors, call-budget violations, or `<image>`/`<eos>` token contamination. Each pipeline arm contained one empty prediction; these cases were retained and scored as incorrect.

The fixed-pipeline arms each received 512 targeted faults, while the Agentic arms each received 493. The 19-question difference in each Agentic arm arose because those plans did not contain a targeted caption step. Every injected fault was followed by a later attempt that passed the existing structural validator. Across the two corrective arms, all 1,005 faulted steps changed decoding parameters. The first attempt raised an injected exception before real model generation and was logged as `__ERROR__`; comparing that error string with the second output is therefore not evidence of a substantive decoding change. Comparing the second real generations across strategies, 817 of 1,005 outputs differed (416/512 fixed-pipeline and 401/493 Agentic), while 188 were identical.

Nevertheless, these action-level changes had limited and bidirectional effects on final answers. In the Agentic pair, corrective recovery changed 131 of 512 final predictions and left 381 unchanged. Among all questions, 19 changed from incorrect to correct, 26 changed from correct to incorrect, and 264 incorrect answers remained incorrect. The net change was therefore −7 correct answers. In the fixed-pipeline pair, 142 predictions changed, with 20 incorrect-to-correct and 27 correct-to-incorrect transitions, again yielding a net change of −7.

This dissociation is central to our negative result: **a recovery trace can be structurally valid and visibly different while remaining neutral or harmful for task accuracy.** Recovery rate and output-change rate measure intervention activity, not recovery utility.

### 3.1 Post-hoc Selection Ceilings and Complementarity

The two Agentic strategies were both correct on 203 questions, retry-only correct on 26, corrective-only correct on 19, and jointly incorrect on 264. An oracle that selects the better already-generated answer per question would therefore obtain 248/512 = **48.438% EM**, only **3.711 points** above the better single Agentic arm. This is a post-hoc selection ceiling for these two particular candidate sets, not a theoretical upper bound for future corrective methods. It indicates that improving the retry/corrective selector alone could not close the observed direct–pipeline gap.

Complementarity with direct VQA was also limited. Among the 130 direct errors, Agentic retry and corrective answered 13 and 15 correctly, respectively. Label-aware oracle selection would yield 77.148% EM for direct plus Agentic retry and 77.539% for direct plus Agentic corrective, gains of only 2.539 and 2.930 points over direct. Selecting from direct and either Agentic answer would yield 400/512 = 78.125% EM. These oracle numbers are not deployable performance estimates, but they bound the gains available from selection over the existing outputs and motivate evaluating genuinely new evidence acquisition rather than only reranking current candidates.

## 4. Failure Mechanism Analysis

### 4.1 Structural validation is not semantic verification

The current validator checks properties such as executability, non-emptiness, and output structure. It does not establish that a detected box localizes the requested object, that a caption supplies question-relevant evidence, or that the final answer follows from the visual state.

The observational strata make this limitation visible. For Agentic retry, questions with a verified non-empty detection had 35.885% EM (75/209), compared with 56.944% (123/216) when detection was empty or unverified and 35.632% (31/87) when detection was not executed. Similarly, trajectories marked as orchestrator-successful had 33.935% EM (94/277), versus 57.447% (135/235) for the remaining questions. Agentic corrective showed the same qualitative pattern: 30.686% EM (85/277) for orchestrator-successful trajectories and 58.298% (137/235) otherwise.

These comparisons are confounded by planning choices and question difficulty and must not be read as evidence that detection or structural success causes errors. They do, however, show that the existing success flag is not a reliable proxy for answer correctness. A validator can accept an entire trajectory without verifying the semantic link between the question, the detected evidence, and the answer.

### 4.2 Answer-contract failures dominate a substantial error subset

Across the four pipeline arms, every prediction longer than four words was incorrect: 74/74 for fixed retry, 75/75 for fixed corrective, 63/63 for Agentic retry, and 63/63 for Agentic corrective. The anomalous answer `via` was also always incorrect, occurring 21, 25, 8, and 13 times, respectively. Together, these two format categories account for 342 incorrect predictions across the four arms. Four additional empty predictions were also incorrect.

These are not merely cosmetic defects. They reveal a mismatch between the short-answer evaluation contract and the evidence-to-answer generation stage. Since corrective recovery targets caption decoding rather than final-answer normalization, it cannot systematically repair this failure class. More generally, improving intermediate traces is insufficient if the final interface does not reliably convert evidence into the required answer type.

### 4.3 Detection and evidence errors propagate downstream

Direct VQA answered 152 questions correctly for which all four pipeline arms were wrong. This shared failure set suggests that the current pipelines can discard or distort information available to the direct model. The aggregate detection strata and individual cases implicate several possible stages: heuristic query extraction, incorrect or uninformative localization, irrelevant caption evidence, and answer-type mismatch. The present experiment does not isolate their causal contributions, so we treat them as hypotheses for subsequent mechanism-specific ablations rather than established causes.

## 5. Qualitative Cases

**Answer-type mismatch despite valid structure.** For question `05365686`, “Is the striped cat on the chair made of wood?”, the gold answer is `yes`. Direct VQA answered correctly, whereas all four pipeline arms predicted `striped cat`. Each pipeline produced a verified non-empty detection for the query `striped cat` and was marked orchestrator-successful. The trajectory therefore satisfied structural checks while failing to answer a yes/no question.

**Uninformative localization and degenerate answers.** For question `16159737`, “Is the man to the left of the bag on the right?”, the gold answer is `yes`. Direct VQA succeeded, but all pipeline arms returned `via` despite a verified non-empty detection for `man`. This case illustrates that non-empty detection and successful orchestration do not guarantee relational reasoning or even a valid answer string.

**Evidence-to-answer truncation.** For question `011002088`, “Who is wearing the pants?”, the gold answer is `man`. Direct VQA answered correctly. Both retry arms instead produced the truncated 16-word sentence, “In this image we can see a group of people standing on the ground. We”; both corrective arms produced `via`. Changing the caption beam did not address the answer-generation failure.

**Surface-form sensitivity.** For question `15724905`, “What animal is on the bench in front of the rock?”, the gold answer is `dog`. Both retry arms answered `dog`, while both corrective arms answered `dogs` and were marked incorrect under the frozen conservative normalization. This example shows that some correct-to-incorrect transitions are surface-form changes, not necessarily changes in the underlying visual belief. It also cautions against interpreting all EM transitions as semantic recovery or semantic damage.

**Correction without structural success.** For question `03350860`, “What's the fence made of?”, the gold answer is `metal`. Both retry arms predicted `fence`, whereas both corrective arms predicted `metal`. Detection remained empty and orchestrator success remained false in every pipeline arm. This beneficial transition shows why final task outcomes and structural success must be measured separately: an answer can improve without the trajectory becoming structurally successful.

## 6. Development-Set Evidence-Consumption Diagnostics

We next conducted three sequential replay diagnostics on the same fixed 32-question development subset. These experiments used the frozen tool trajectories and changed only the final answer interface or its evidence context. They are mechanism probes, not independent replications of the 512-question result. Every stage retained all 32 questions and the same preserved source timeout; paired intervals used 2,000 percentile-bootstrap resamples with seed 42.

**Table 2. Sequential development-set diagnostics on the same 32 questions.**

| Stage | Controlled change | Baseline EM | Candidate EM | Δ (points) | Paired 95% CI (points) | Newly correct / regressed |
|:--|:--|--:|--:|--:|:--|--:|
| E7 | Raw fixed-pipeline answers → question-type answer interface | 16/32 (50.00%) | 17/32 (53.12%) | +3.12 | [−12.50, +18.75] | 4 / 3 |
| E6 | E7 raw tool context → answer-free Oracle Full context | 17/32 (53.12%) | 23/32 (71.88%) | +18.75 | [+3.12, +37.50] | 7 / 1 |
| E8 | Oracle Full → terminal-query target-first ordering | 23/32 (71.88%) | 22/32 (68.75%) | −3.12 | [−9.38, +0.00] | 0 / 1 |

E7 increased format validity from 23/32 to 31/32 but produced only a small, uncertain EM change. E6 showed a large development-set association with evidence replacement, but Oracle Evidence is an answer-free diagnostic upper-bound input, not a deployable predictor. Neither result establishes an independent holdout improvement.

E8 tested whether target salience alone could repair the remaining evidence-consumption failures. It preserved the multisets of nodes, edges, attributes, bounding boxes, scene fields, and semantic operations, and added no target answer or other fact. Fourteen questions had non-empty terminal-query targets; six evidence texts changed, of which five received a real replay and one retained the source timeout. E8 changed only one prediction: `12802120` regressed from `end table` to `couch`, with no newly correct answers.

The three motivating cases did not improve. For `04250828`, moving `man --wearing--> coat` earlier still yielded `man`; for `00352660`, moving the game-controller node first still yielded `man`. For `0693888`, the figure was already first and only one relation was present, so its text did not change and its unchanged error cannot estimate an ordering effect. The observation cases also remained unchanged: `06111367` and `09270883` stayed incorrect, while `00754835` and `03680627` stayed correct. Thus, this small diagnostic does not support simple target-first serialization as a sufficient repair, but it cannot establish that evidence order is generally irrelevant.

E8 retained 31/32 format-valid answers and one preserved source error. Its final-VQA-only replay cost was 31 real model forwards, 64 generated tokens, and 60.96 seconds of summed generation-event latency. Sampled peak process RSS was 860,160,000 bytes; this is neither device-memory usage nor an end-to-end pipeline cost.

## 7. Implications and Scope

The results support three bounded conclusions. First, the tested beam-changing corrective strategy did not meet the pre-specified improvement criterion. Second, structural recovery and output variation are inadequate proxies for task-level recovery. Third, the current system's largest observed gap is not repaired by caption-step retry alone; answer-contract compliance and semantic evidence validation require direct evaluation. The development diagnostics further motivate separating evidence availability from evidence consumption rather than treating serialization order as a semantic verifier.

These findings are restricted to PaliGemma 3B Mix 224, the present rule-based planner and structural validator, the current query extraction and answer prompts, the injected caption-step faults, and the evaluated GQA samples. They do not establish that all corrective strategies, all agentic orchestrators, or all visual tool-use systems are ineffective. The stratified, qualitative, and development-set analyses are post hoc and hypothesis-generating, and no multiplicity-adjusted confirmatory claims are made for them.

The injected `error` models an execution failure, not a fluent but semantically incorrect caption. Consequently, this is a controlled fault-injection evaluation of retry and decoding-parameter correction, not a general evaluation of semantic error correction or fault-tolerant visual reasoning. A no-fault pipeline control and semantic-fault conditions are necessary to isolate architecture, fault, and recovery effects.

Equal logical call counts also do not imply equal computation: two-beam decoding may consume more compute than one-beam decoding even when both count as one call. Future comparisons should separately report actual model forward calls, generated tokens, wall-clock latency, and peak memory.

A subsequent method should introduce semantic checks that test question–evidence–answer consistency, enforce and separately evaluate the final answer contract, and compare targeted interventions against retry under a newly frozen, independent holdout. Reusing the present 512 questions for iterative tuning would convert them into development data and preclude a fresh confirmatory claim. Likewise, the 32-question diagnostics must not be used for further prompt or ordering optimization and then presented as untouched evaluation data.

## 8. Reproducibility Artifacts

The frozen protocol, per-question predictions, complete tool trajectories, paired statistics, and audit outputs are retained under `runs/gqa_holdout_seed20261027_n512/`. The main human-readable report is `docs/gqa_holdout512.md`; machine-readable statistics are in `final/failure_analysis.json` and `final/supplementary_analysis.json`. Fragment-level resumable execution changed only infrastructure granularity, not the model, samples, fault schedule, decoding configuration, or call budget. The development replay artifacts are retained under `runs/gqa_diagnostic_dev_v1_smoke_n32/e7_answer_replay/`, `e6_oracle/`, and `e8_target_order/`; the E8 report, paired comparison, transition ledger, and target-order hash audit are in the last directory.
