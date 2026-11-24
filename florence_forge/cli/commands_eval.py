"""CLI 评估命令处理。

处理 ``eval`` 子命令：模型评估与 TVP benchmark 评估。
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing-only import
    from florence_forge.data.dataset import MultiTaskDataset

logger = logging.getLogger(__name__)


def _build_eval_dataset_from_jsonl(data_path: str, model, max_samples_per_task=None) -> "MultiTaskDataset":
    """从 Florence-2 JSONL 评估文件构建 ``MultiTaskDataset``。

    JSONL 每行形如 ``{"image": ..., "prefix": "<OD>", "suffix": ...}``，
    任务类型由 ``prefix`` 推断（匹配 ``FLORENCE2_TASKS`` 中的 prompt）。
    """
    from florence_forge.core.config import DataConfig
    from florence_forge.core.tasks import FLORENCE2_TASKS
    from florence_forge.data.dataset import MultiTaskDataset

    source = Path(data_path)
    if not source.exists():
        raise FileNotFoundError(f"评估数据文件不存在: {source}")

    from .commands_train import _resolve_image_base_path

    tasks = list(FLORENCE2_TASKS)
    dataset = MultiTaskDataset(
        [{"task_type": tasks[0], "record_tasks": tasks, "data_path": str(source)}],
        config=DataConfig(max_samples_per_task=max_samples_per_task),
        image_base_path=_resolve_image_base_path(None, str(source)),
        processor=model.processor, backend=getattr(model, "_backend", None),
    )
    if not len(dataset):
        raise ValueError(f"No supported evaluation records in {source}")
    return dataset


def _cohort_sha256(dataset):
    """Hash ordered annotations and source image contents before a paired run."""
    digest = hashlib.sha256()
    image_digests = {}
    for sample in dataset.samples:
        if sample.image_path not in image_digests:
            image_digest = hashlib.sha256()
            with open(sample.image_path, "rb") as image:
                for chunk in iter(lambda: image.read(1024 * 1024), b""):
                    image_digest.update(chunk)
            image_digests[sample.image_path] = image_digest.hexdigest()
        record = [sample.to_dict(), image_digests[sample.image_path]]
        digest.update(json.dumps(record, sort_keys=True).encode("utf-8") + b"\n")
    return digest.hexdigest()


def evaluate_jsonl_model(model_path, data_path, device, *, batch_size=8,
                         max_samples_per_task=None, device_map="auto", verify_cohort=False):
    from florence_forge.core.config import ModelConfig
    from florence_forge.core.model import Florence2MultiTaskModel
    from florence_forge.evaluation.evaluator import MultiTaskEvaluator

    if batch_size < 1 or (max_samples_per_task is not None and max_samples_per_task < 1):
        raise ValueError("batch_size and max_samples_per_task must be positive")
    if not Path(data_path).is_file():
        raise FileNotFoundError(f"评估数据文件不存在: {data_path}")
    model = Florence2MultiTaskModel(ModelConfig(
        model_name=model_path, device=device, device_map=device_map, use_lora=False,
    ))
    model.load()
    dataset = _build_eval_dataset_from_jsonl(data_path, model, max_samples_per_task)
    fingerprint = _cohort_sha256(dataset) if verify_cohort else None
    evaluator = MultiTaskEvaluator(model, device=device)
    results = evaluator.evaluate_dataset(dataset, batch_size=batch_size, num_workers=0)
    info = results["evaluation_info"]
    info.update(num_tasks=len(results["task_metrics"]), max_samples_per_task=max_samples_per_task)
    if verify_cohort:
        expected = {task: len(indices) for task, indices in dataset.task_indices.items() if indices}
        if info["task_sample_counts"] != expected or info["total_samples"] != len(dataset):
            raise ValueError("评估结果未覆盖全部选定样本，无法对比")
        info["cohort_sha256"] = fingerprint
    results.update(model_path=model_path, data_path=data_path, device=device, batch_size=batch_size)
    return results


def evaluate_jsonl_pair(baseline_model, candidate_model, data_path, device, **options):
    """Evaluate sequentially so a single device can hold either model."""
    baseline = evaluate_jsonl_model(baseline_model, data_path, device, verify_cohort=True, **options)
    # Accelerate hooks can retain the old model through reference cycles.
    gc.collect()
    candidate = evaluate_jsonl_model(candidate_model, data_path, device, verify_cohort=True, **options)
    info = baseline["evaluation_info"]
    from florence_forge.evaluation.evaluator_reporting import compare_evaluation_reports

    comparison = compare_evaluation_reports(candidate, baseline)
    base_metrics = baseline["overall_metrics"]
    candidate_metrics = candidate["overall_metrics"]
    summary = {
        "data": info["total_samples"],
        "cohort_sha256": info["cohort_sha256"],
        "task_sample_counts": info["task_sample_counts"],
        "base_overall_metrics": base_metrics,
        "finetuned_overall_metrics": candidate_metrics,
        "delta_finetuned_minus_base": {
            name: change["absolute"] for name, change in comparison["overall_changes"].items()
        },
        **comparison,
    }
    return {"baseline": baseline, "candidate": candidate, "comparison": summary}


def _run_tvp_eval_task(args) -> bool:
    """Run TVP benchmark evaluation over a JSONL dataset."""
    try:
        from florence_forge.core.model import Florence2MultiTaskModel
        from florence_forge.core.config import ModelConfig
        from florence_forge.evaluation.tvp_benchmark import run_tvp_benchmark
    except ImportError as exc:
        logger.error(f"❌ 无法导入 TVP 评估模块: {exc}")
        return False

    model_path = args.model
    data_path = args.data
    logger.info("📊 开始 TVP benchmark 评估")
    logger.info(f"   模型路径: {model_path}")
    logger.info(f"   评估数据: {data_path}")
    logger.info(f"   设备: {args.device}")

    try:
        model_config = ModelConfig(
            model_name=model_path,
            device=args.device,
            use_lora=False,
            enable_visual_primitives=True,
        )
        model = Florence2MultiTaskModel(model_config)
        model.load()

        results = run_tvp_benchmark(
            model,
            data_path,
            max_samples=getattr(args, "max_samples", None),
        )

        logger.info("📈 TVP benchmark 结果:")
        overall = results.get("overall_metrics", {})
        logger.info(
            f"   composite_mean: {overall.get('composite_mean', 0.0):.4f} "
            f"(n={overall.get('sample_count', 0)})"
        )
        for task_type, task_result in results.get("task_metrics", {}).items():
            logger.info(
                f"   {task_type}: composite_mean="
                f"{task_result.get('composite_mean', 0.0):.4f} "
                f"(n={task_result.get('sample_count', 0)})"
            )

        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as handle:
                json.dump(results, handle, indent=2, ensure_ascii=False, default=str)
            logger.info(f"   评估结果已保存: {output_path}")

        return True
    except Exception as exc:
        logger.error(f"❌ TVP 评估任务失败: {exc}")
        import traceback
        logger.error(f"详细错误信息: {traceback.format_exc()}")
        return False


def _run_gqa_eval_task(args) -> bool:
    """Run reproducible direct/fixed/agentic GQA experiments."""
    if not getattr(args, "image_root", None) or not args.output:
        logger.error("❌ GQA 评估必须显式提供 --image-root 和 --output 目录")
        return False
    try:
        from florence_forge.core.config import ModelConfig
        from florence_forge.core.model import Florence2MultiTaskModel
        from florence_forge.evaluation.agentic_gqa_benchmark import (
            GQARunConfig,
            ModelTaskAdapter,
            run_gqa_benchmark,
        )
    except ImportError as exc:
        logger.error(f"❌ 无法导入 GQA 评估模块: {exc}")
        return False

    logger.info("📊 开始 GQA 统一实验")
    logger.info(f"   模型路径: {args.model}")
    logger.info(f"   后端: {args.backend_name}")
    logger.info(f"   输出目录: {args.output}")
    try:
        model = Florence2MultiTaskModel(
            ModelConfig(
                model_name=args.model,
                backend_name=args.backend_name,
                device=args.device,
                use_lora=False,
            )
        )
        model.load()
        result = run_gqa_benchmark(
            ModelTaskAdapter(model),
            args.data,
            args.output,
            image_root=args.image_root,
            config=GQARunConfig(
                modes=tuple(args.gqa_mode or ["direct"]),
                max_samples=args.max_samples,
                seed=args.seed,
                max_model_calls=args.max_model_calls,
                max_new_tokens=args.max_new_tokens,
                num_beams=args.num_beams,
                bootstrap_samples=args.bootstrap_samples,
                confidence_level=args.confidence_level,
                bootstrap_seed=args.bootstrap_seed,
                max_retries=args.gqa_max_retries,
                recovery_strategies=tuple(args.recovery_strategy or ["retry"]),
                fault_rate=args.fault_rate,
                fault_type=args.fault_type,
                fault_seed=args.fault_seed,
                fault_tools=tuple(args.fault_tool or ()),
                fault_first_attempt_only=not args.fault_all_attempts,
            ),
        )
        for mode, mode_metrics in result["metrics"]["modes"].items():
            overall = mode_metrics["overall"]
            logger.info(
                f"   {mode}: EM={overall['exact_match']} "
                f"(n={overall['sample_count']}, errors={overall['execution_error_count']})"
            )
            recovery = overall["fault_recovery"]
            if recovery["fault_injection_count"]:
                logger.info(
                    f"   {mode}: recovered={recovery['recovered_fault_count']}/"
                    f"{recovery['fault_injection_count']} "
                    f"(rate={recovery['recovery_rate']:.4f})"
                )
        logger.info(f"   predictions: {result['predictions_path']}")
        logger.info(f"   metrics: {result['metrics_path']}")
        logger.info(f"   comparison: {result['comparison_markdown_path']}")
        logger.info(f"   manifest: {result['manifest_path']}")
        return True
    except Exception as exc:
        logger.error(f"❌ GQA 评估任务失败: {exc}")
        import traceback
        logger.error(f"详细错误信息: {traceback.format_exc()}")
        return False


def run_eval_task(args) -> bool:
    """运行模型评估"""
    benchmark = getattr(args, "benchmark", "default")
    if benchmark == "tvp":
        if any(getattr(args, name, None) is not None
               for name in ("baseline_model", "batch_size", "max_samples_per_task")):
            logger.error("基线对比、批次大小及每任务限量仅适用于标准评估")
            return False
        return _run_tvp_eval_task(args)
    if benchmark == "gqa":
        return _run_gqa_eval_task(args)

    model_path = args.model
    data_path = args.data

    logger.info("📊 开始模型评估")
    logger.info(f"   模型路径: {model_path}")
    logger.info(f"   评估数据: {data_path}")
    logger.info(f"   设备: {args.device}")

    try:
        batch_size = getattr(args, "batch_size", None)
        options = dict(batch_size=batch_size if batch_size is not None else 8,
                       max_samples_per_task=getattr(args, "max_samples_per_task", None))
        baseline = getattr(args, "baseline_model", None)
        if baseline:
            results = evaluate_jsonl_pair(baseline, model_path, data_path, args.device, **options)
            overall_metrics = results["comparison"]["delta_finetuned_minus_base"]
            logger.info("候选模型相对基线的指标差值")
        else:
            results = evaluate_jsonl_model(model_path, data_path, args.device, **options)
            overall_metrics = results["overall_metrics"]
        for metric_name, metric_value in overall_metrics.items():
            logger.info(
                f"   {metric_name}: {metric_value:.4f}"
                if isinstance(metric_value, float)
                else f"   {metric_name}: {metric_value}"
            )

        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False, default=str)
            logger.info(f"   评估结果已保存: {output_path}")

        return True
    except Exception as e:
        logger.error(f"❌ 评估任务失败: {e}")
        import traceback
        logger.error(f"详细错误信息: {traceback.format_exc()}")
        return False
