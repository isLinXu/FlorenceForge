"""多任务数据集 I/O：JSONL 加载/索引、HF 图像物化、持久化。"""

from __future__ import annotations

import json
import logging
import os
from collections import Counter
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from PIL import Image

from ..core.config import DataConfig
from ..core.tasks import FLORENCE2_TASKS
from .dataset_types import TaskSample

logger = logging.getLogger(__name__)


def extra_metadata_from_record(data: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in data.items() if k not in {"image", "prefix", "suffix"}}


def task_sample_from_jsonl_record(
    data: Dict[str, Any],
    *,
    task_type: str,
    image_base_path: Path,
    data_path: str,
    line_number: int,
    weight: float,
) -> TaskSample:
    image_path = image_base_path / data["image"]
    if not image_path.exists() and not Path(data["image"]).is_absolute():
        manifest_relative = Path(data_path).parent / data["image"]
        if manifest_relative.is_file():
            image_path = manifest_relative
    metadata = {"source_file": data_path, "line_number": line_number}
    metadata.update(extra_metadata_from_record(data))
    return TaskSample(
        task_type=task_type,
        image_path=str(image_path),
        prefix=data["prefix"],
        suffix=data["suffix"],
        weight=weight,
        metadata=metadata,
    )


def resolve_record_task(record: Mapping[str, Any], tasks: Sequence[str]) -> Optional[str]:
    """Prefer an explicit task ID. Shared task tokens use registry order."""
    explicit = str(record.get("task_type") or "").strip().upper()
    if explicit:
        return explicit if explicit in tasks else None
    prefix = (record.get("prefix") or "").strip()
    matches = (name for name in FLORENCE2_TASKS
               if name in tasks and prefix.startswith(FLORENCE2_TASKS[name].prompt))
    match = max(matches, key=lambda name: len(FLORENCE2_TASKS[name].prompt), default=None)
    if match is None and len(tasks) == 1:
        if not any(prefix.startswith(cfg.prompt) for cfg in FLORENCE2_TASKS.values()):
            return tasks[0]  # A single-task manifest may store just the query.
    return match


def _iter_task_records(
    data_path: str, task_type: str, weight: float, max_samples: Optional[int],
    record_tasks: Optional[Sequence[str]], weights: Optional[Mapping[str, float]],
) -> Iterator[Tuple[dict, int, int, str, float]]:
    counts = Counter()
    remaining_tasks = set(record_tasks or [task_type])
    with open(data_path, "rb") as handle:
        offset = 0
        for line_num, raw in enumerate(handle, 1):
            start = offset
            offset += len(raw)
            if not raw.strip():
                continue
            try:
                record = json.loads(raw)
                if not isinstance(record, dict) or not {"image", "prefix", "suffix"} <= record.keys():
                    raise ValueError("missing image, prefix or suffix")
            except (ValueError, UnicodeError) as exc:
                logger.warning("Invalid record %s:%d: %s", data_path, line_num, exc)
                continue
            name = resolve_record_task(record, record_tasks) if record_tasks else task_type
            if name is None:
                logger.warning("Unknown task in %s:%d", data_path, line_num)
                continue
            if max_samples and counts[name] >= max_samples:
                continue
            counts[name] += 1
            yield record, line_num, start, name, (weights or {}).get(name, weight)
            if max_samples and counts[name] == max_samples:
                remaining_tasks.discard(name)
                if not remaining_tasks:
                    break


def load_jsonl_task(
    samples: List[TaskSample], *, task_type: str, data_path: str, image_base_path: Path,
    weight: float, max_samples: Optional[int] = None,
    record_tasks: Optional[Sequence[str]] = None, weights: Optional[Mapping[str, float]] = None,
) -> int:
    before = len(samples)
    for record, line, _, name, w in _iter_task_records(
        data_path, task_type, weight, max_samples, record_tasks, weights
    ):
        samples.append(task_sample_from_jsonl_record(
            record, task_type=name, image_base_path=image_base_path,
            data_path=data_path, line_number=line, weight=w,
        ))
    return len(samples) - before


def scan_jsonl_task(
    sample_index: List[Tuple[str, int, str, float]], offset_cache: Dict[int, int],
    *, task_type: str, data_path: str, weight: float, max_samples: Optional[int] = None,
    record_tasks: Optional[Sequence[str]] = None, weights: Optional[Mapping[str, float]] = None,
) -> int:
    before = len(sample_index)
    for _, line, offset, name, w in _iter_task_records(
        data_path, task_type, weight, max_samples, record_tasks, weights
    ):
        offset_cache[len(sample_index)] = offset
        sample_index.append((data_path, line, name, w))
    return len(sample_index) - before


def load_jsonl_sample_by_index(
    sample_index: List[Tuple[str, int, str, float]],
    offset_cache: Dict[int, int],
    image_base_path: Path,
    idx: int,
) -> TaskSample:
    data_path, line_number, task_type, weight = sample_index[idx]
    offset = offset_cache.get(idx)
    if offset is not None:
        with open(data_path, "rb") as handle:
            handle.seek(offset)
            line_bytes = handle.readline()
            data = json.loads(line_bytes.strip().decode("utf-8"))
    else:
        logger.warning("_sample_offset_cache 未命中 idx=%s，降级为线性扫描", idx)
        with open(data_path, "r", encoding="utf-8") as handle:
            for current_line_num, line in enumerate(handle, 1):
                if current_line_num == line_number:
                    data = json.loads(line.strip())
                    break
            else:
                raise IndexError(f"行号 {line_number} 在 {data_path} 中不存在")
    return task_sample_from_jsonl_record(
        data,
        task_type=task_type,
        image_base_path=image_base_path,
        data_path=data_path,
        line_number=line_number,
        weight=weight,
    )


def metadata_safe_value(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [metadata_safe_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): metadata_safe_value(item) for key, item in value.items()}
    return str(value)


def save_hf_image(
    image: Image.Image,
    idx: int,
    config: DataConfig,
    image_base_path: Path,
) -> Path:
    cache_dir = getattr(config, "cache_dir", None)
    if cache_dir:
        image_dir = Path(cache_dir) / "hf_images"
    elif str(image_base_path):
        image_dir = image_base_path / "hf_images"
    else:
        image_dir = Path("hf_dataset_images")
    image_dir.mkdir(parents=True, exist_ok=True)
    image_path = image_dir / f"sample_{idx}.png"
    image.save(image_path)
    return image_path


def materialize_hf_image(
    image_value: Any,
    idx: int,
    config: DataConfig,
    image_base_path: Path,
) -> Path:
    if isinstance(image_value, (str, os.PathLike)):
        image_path = Path(image_value)
        return image_path if image_path.is_absolute() else image_base_path / image_path

    if isinstance(image_value, dict):
        path_value = image_value.get("path")
        if path_value:
            image_path = Path(path_value)
            return image_path if image_path.is_absolute() else image_base_path / image_path
        if image_value.get("bytes") is not None:
            image = Image.open(BytesIO(image_value["bytes"])).convert("RGB")
            return save_hf_image(image, idx, config, image_base_path)

    if isinstance(image_value, Image.Image):
        return save_hf_image(image_value.convert("RGB"), idx, config, image_base_path)

    raise TypeError(
        "HF image column must contain a path, PIL Image, or dict with 'path'/'bytes'"
    )


def persist_dataset_json(
    file_path: Path,
    *,
    data_configs: List[Dict[str, Any]],
    image_base_path: Path,
    config: DataConfig,
    samples_data: List[Dict[str, Any]],
    task_weights: Dict[str, float],
) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "data_configs": data_configs,
        "image_base_path": str(image_base_path),
        "config": getattr(config, "__dict__", {}),
        "samples": samples_data,
        "task_weights": task_weights,
    }
    with open(file_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    logger.info("数据集已保存到: %s", file_path)


def restore_dataset_json(file_path: Path) -> Dict[str, Any]:
    with open(file_path, "r", encoding="utf-8") as handle:
        return json.load(handle)
