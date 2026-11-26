"""CLI 数据转换命令处理。

处理 ``convert`` 子命令：YOLO / COCO / CSV / VOC / OCR / VP / TVP 数据格式转换。
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import argparse
    from argparse import Namespace

logger = logging.getLogger(__name__)


def _resolve_vp_box_format(box_format: str) -> str:
    normalized = str(box_format or "json").strip().lower()
    if normalized == "quad":
        return "json"
    if normalized in {"json", "loc_tokens", "loc"}:
        return "loc" if normalized == "loc" else normalized
    raise ValueError("box_format must be one of: json, loc_tokens, quad")


def _resolve_vp_marker_style(marker_style: str) -> str:
    from florence_forge.core.visual_primitives import resolve_marker_style
    return resolve_marker_style(marker_style)


def _run_vp_coco_conversion(args: "Namespace") -> None:
    from florence_forge.data.vp_converter import VisualPrimitiveConverter

    vp_task = getattr(args, "vp_task", "OD_VP")
    box_fmt = _resolve_vp_box_format(getattr(args, "box_format", "json"))
    marker = _resolve_vp_marker_style(getattr(args, "marker_style", "special"))

    if vp_task == "COUNT_VP_COT":
        from florence_forge.data.tvp_converter import TVPDataConverter
        TVPDataConverter.coco_to_tvp_counting(
            coco_json_path=args.json_file,
            output_path=args.output,
            image_dir=args.images_dir,
            task_type="COUNT_VP_COT",
            marker_style=marker,
            counting_mode=getattr(args, "counting_mode", "coarse"),
        )
        return

    converter_map = {
        "OD_VP": VisualPrimitiveConverter.coco_to_vp_od,
        "COUNT_VP": VisualPrimitiveConverter.coco_to_vp_counting,
        "PHRASE_GROUNDING_VP": VisualPrimitiveConverter.coco_to_vp_grounding,
    }
    converter = converter_map.get(vp_task)
    if converter is None:
        raise ValueError(f"Unsupported VP COCO task: {vp_task}")
    converter(
        coco_json_path=args.json_file,
        output_path=args.output,
        image_dir=args.images_dir,
        task_type=vp_task,
        box_format=box_fmt,
        marker_style=marker,
    )


def _run_vp_yolo_conversion(args: "Namespace") -> None:
    from florence_forge.data.vp_converter import VisualPrimitiveConverter

    vp_task = getattr(args, "vp_task", "OD_VP")
    box_fmt = _resolve_vp_box_format(getattr(args, "box_format", "json"))
    marker = _resolve_vp_marker_style(getattr(args, "marker_style", "special"))
    converter_map = {
        "OD_VP": VisualPrimitiveConverter.yolo_to_vp_od,
        "COUNT_VP": VisualPrimitiveConverter.yolo_to_vp_counting,
        "PHRASE_GROUNDING_VP": VisualPrimitiveConverter.yolo_to_vp_grounding,
    }
    converter = converter_map.get(vp_task)
    if converter is None:
        raise ValueError(f"Unsupported VP YOLO task: {vp_task}")
    converter(
        yolo_labels_dir=args.labels_dir,
        output_path=args.output,
        image_dir=args.images_dir,
        classes_file=args.classes_file,
        task_type=vp_task,
        box_format=box_fmt,
        marker_style=marker,
        image_ext=getattr(args, "image_ext", ".jpg"),
    )


def run_data_conversion(args: "Namespace") -> bool:
    """运行数据转换任务"""
    try:
        from florence_forge.data.converter import DataFormatConverter

        logger.info(f"开始数据转换: {args.convert_type}")
        ct = args.convert_type

        if ct == "yolo":
            DataFormatConverter.yolo_to_florence2_od(
                yolo_labels_dir=args.labels_dir,
                output_path=args.output,
                image_dir=args.images_dir,
                classes_file=args.classes_file,
                image_ext=args.image_ext,
                task_type=args.task_type,
            )
        elif ct == "coco":
            DataFormatConverter.coco_to_florence2_od(
                coco_json_path=args.json_file,
                output_path=args.output,
                image_dir=args.images_dir,
            )
        elif ct == "coco-caption":
            DataFormatConverter.coco_caption_to_florence2(
                coco_json_path=args.json_file,
                output_path=args.output,
                image_dir=args.images_dir,
            )
        elif ct == "csv":
            DataFormatConverter.csv_caption_to_florence2(
                csv_path=args.csv_file,
                output_path=args.output,
                image_column=args.image_column,
                caption_column=args.caption_column,
                task_type=args.task_type,
            )
        elif ct == "xml":
            DataFormatConverter.xml_to_florence2_od(
                xml_dir=args.xml_dir,
                output_path=args.output,
                image_dir=args.images_dir,
            )
        elif ct == "ocr":
            DataFormatConverter.txt_ocr_to_florence2(
                image_dir=args.images_dir,
                txt_dir=args.texts_dir,
                output_path=args.output,
                task_type=args.task_type,
            )
        elif ct == "ocr-txt":
            DataFormatConverter.txt_file_ocr_to_florence2(
                txt_file_path=args.txt_file,
                image_dir=args.images_dir,
                output_path=args.output,
                task_type=args.task_type,
            )
        elif ct in ("vp-coco", "vp-yolo"):
            if ct == "vp-coco":
                _run_vp_coco_conversion(args)
            else:
                _run_vp_yolo_conversion(args)
        elif ct == "vp-coco-od":
            from florence_forge.data.vp_converter import VisualPrimitiveConverter
            VisualPrimitiveConverter.coco_to_vp_od(
                coco_json_path=args.json_file,
                output_path=args.output,
                image_dir=args.images_dir,
                task_type=getattr(args, "task_type", "OD_VP"),
                box_format=getattr(args, "box_format", "json"),
                marker_style=getattr(args, "marker_style", "special"),
            )
        elif ct == "vp-yolo-count":
            from florence_forge.data.vp_converter import VisualPrimitiveConverter
            VisualPrimitiveConverter.yolo_to_vp_counting(
                yolo_labels_dir=args.labels_dir,
                output_path=args.output,
                image_dir=args.images_dir,
                classes_file=args.classes_file,
                image_ext=getattr(args, "image_ext", ".jpg"),
                task_type=getattr(args, "task_type", "COUNT_VP"),
                box_format=getattr(args, "box_format", "loc_tokens"),
                marker_style=getattr(args, "marker_style", "plain"),
            )
        elif ct == "vp-jsonl-grounding":
            from florence_forge.data.vp_converter import VisualPrimitiveConverter
            VisualPrimitiveConverter.vp_od_jsonl_to_query_grounding(
                input_path=args.input,
                output_path=args.output,
                task_type=getattr(args, "task_type", "PHRASE_GROUNDING_VP"),
                box_format=getattr(args, "box_format", "loc_tokens"),
                marker_style=getattr(args, "marker_style", "plain"),
            )
        elif ct == "tvp-count-cot":
            from florence_forge.data.tvp_converter import TVPDataConverter
            TVPDataConverter.coco_to_tvp_counting(
                coco_json_path=args.json_file,
                output_path=args.output,
                image_dir=args.images_dir,
                task_type="COUNT_VP_COT",
                marker_style=_resolve_vp_marker_style(getattr(args, "marker_style", "special")),
                counting_mode=getattr(args, "counting_mode", "coarse"),
            )
        elif ct == "tvp-maze":
            from florence_forge.data.tvp_converter import TVPDataConverter
            TVPDataConverter.maze_jsonl_to_vp(
                input_path=args.input,
                output_path=args.output,
                image_dir=args.images_dir,
                task_type="MAZE_VP",
                marker_style=_resolve_vp_marker_style(getattr(args, "marker_style", "special")),
            )
        elif ct == "tvp-path":
            from florence_forge.data.tvp_converter import TVPDataConverter
            TVPDataConverter.path_jsonl_to_vp(
                input_path=args.input,
                output_path=args.output,
                image_dir=args.images_dir,
                task_type="PATH_VP",
                marker_style=_resolve_vp_marker_style(getattr(args, "marker_style", "special")),
            )
        elif ct == "tvp-spatial":
            from florence_forge.data.tvp_converter import TVPDataConverter
            TVPDataConverter.spatial_reasoning_jsonl_to_vp(
                input_path=args.input,
                output_path=args.output,
                image_dir=args.images_dir,
                task_type="SPATIAL_VP",
                marker_style=_resolve_vp_marker_style(getattr(args, "marker_style", "special")),
            )
        elif ct == "generate-tvp-maze":
            from florence_forge.data.tvp_synthetic import write_maze_jsonl
            jsonl_path = write_maze_jsonl(
                args.output_dir,
                num_samples=getattr(args, "num_samples", 100),
                rows=getattr(args, "rows", 8),
                cols=getattr(args, "cols", 8),
                seed=getattr(args, "seed", 42),
            )
            logger.info(f"✅ 迷宫合成数据已写入: {jsonl_path}")
        elif ct == "generate-tvp-path":
            from florence_forge.data.tvp_synthetic import write_path_jsonl
            jsonl_path = write_path_jsonl(
                args.output_dir,
                num_samples=getattr(args, "num_samples", 100),
                seed=getattr(args, "seed", 42),
            )
            logger.info(f"✅ 路径追踪合成数据已写入: {jsonl_path}")
        elif ct == "generate-tvp-spatial":
            from florence_forge.data.tvp_synthetic import write_spatial_jsonl
            jsonl_path = write_spatial_jsonl(
                args.output_dir,
                num_samples=getattr(args, "num_samples", 100),
                seed=getattr(args, "seed", 42),
            )
            logger.info(f"✅ 空间推理合成数据已写入: {jsonl_path}")
        elif ct == "generate-tvp-all":
            from florence_forge.data.tvp_synthetic import write_all_tvp_synthetic
            outputs = write_all_tvp_synthetic(
                args.output_dir,
                num_samples=getattr(args, "num_samples", 8),
                seed=getattr(args, "seed", 42),
            )
            logger.info(f"✅ TVP 全量合成数据已写入: {outputs}")
        else:
            logger.error(f"❌ 不支持的转换类型: {args.convert_type}")
            return False

        if hasattr(args, "output") and getattr(args, "output", None):
            logger.info(f"✅ 数据转换完成: {args.output}")
        else:
            logger.info("✅ 数据转换完成")
        return True

    except ImportError as e:
        logger.error(f"❌ 导入数据转换器失败: {e}")
        logger.error("请确保已正确安装florence_forge或数据转换器模块")
        return False
    except Exception as e:
        logger.error(f"❌ 数据转换失败: {e}")
        return False


def register_convert_parser(
    subparsers: "argparse._SubParsersAction",
    *,
    default_func: Any = None,
) -> "argparse.ArgumentParser":
    """注册 convert 子命令及全部子格式解析器。"""
    handler = default_func if default_func is not None else run_data_conversion
    convert_parser = subparsers.add_parser("convert", help="数据格式转换")
    convert_subparsers = convert_parser.add_subparsers(dest="convert_type", help="转换类型")

    # YOLO转换
    yolo_parser = convert_subparsers.add_parser("yolo", help="YOLO格式转换为Florence-2格式")
    yolo_parser.add_argument("--labels-dir", required=True, help="YOLO标签文件目录")
    yolo_parser.add_argument("--images-dir", required=True, help="图像文件目录")
    yolo_parser.add_argument("--classes-file", required=True, help="类别文件路径")
    yolo_parser.add_argument("--output", "-o", required=True, help="输出文件路径")
    yolo_parser.add_argument("--image-ext", default=".jpg", help="图像文件扩展名")
    yolo_parser.add_argument("--task-type", default="OD", help="任务类型")

    # COCO转换
    coco_parser = convert_subparsers.add_parser("coco", help="COCO格式转换为Florence-2格式")
    coco_parser.add_argument("--json-file", required=True, help="COCO JSON文件路径")
    coco_parser.add_argument("--images-dir", required=True, help="图像文件目录")
    coco_parser.add_argument("--output", "-o", required=True, help="输出文件路径")

    # COCO Caption转换
    coco_caption_parser = convert_subparsers.add_parser(
        "coco-caption", help="COCO Caption格式转换为Florence-2格式"
    )
    coco_caption_parser.add_argument("--json-file", required=True, help="COCO JSON文件路径")
    coco_caption_parser.add_argument("--images-dir", required=True, help="图像文件目录")
    coco_caption_parser.add_argument("--output", "-o", required=True, help="输出文件路径")

    # CSV转换
    csv_parser = convert_subparsers.add_parser("csv", help="CSV格式转换为Florence-2格式")
    csv_parser.add_argument("--csv-file", required=True, help="CSV文件路径")
    csv_parser.add_argument("--output", "-o", required=True, help="输出文件路径")
    csv_parser.add_argument("--image-column", default="image", help="图像列名")
    csv_parser.add_argument("--caption-column", default="caption", help="标题列名")
    csv_parser.add_argument(
        "--task-type",
        default="CAPTION",
        choices=["CAPTION", "DETAILED_CAPTION", "MORE_DETAILED_CAPTION"],
        help="任务类型",
    )

    # VOC XML转换
    xml_parser = convert_subparsers.add_parser("xml", help="VOC XML格式转换为Florence-2格式")
    xml_parser.add_argument("--xml-dir", required=True, help="XML文件目录")
    xml_parser.add_argument("--images-dir", required=True, help="图像文件目录")
    xml_parser.add_argument("--output", "-o", required=True, help="输出文件路径")

    # OCR转换
    ocr_parser = convert_subparsers.add_parser("ocr", help="OCR数据转换为Florence-2格式")
    ocr_parser.add_argument("--images-dir", required=True, help="图像文件目录")
    ocr_parser.add_argument("--texts-dir", required=True, help="文本文件目录")
    ocr_parser.add_argument("--output", "-o", required=True, help="输出文件路径")
    ocr_parser.add_argument(
        "--task-type",
        default="OCR",
        choices=["OCR", "OCR_WITH_REGION"],
        help="任务类型",
    )

    # OCR TXT文件转换
    ocr_txt_parser = convert_subparsers.add_parser("ocr-txt", help="TXT文件OCR数据转换为Florence-2格式")
    ocr_txt_parser.add_argument("--txt-file", required=True, help="TXT文件路径（格式：图像文件名\tOCR内容）")
    ocr_txt_parser.add_argument("--images-dir", required=True, help="图像文件目录")
    ocr_txt_parser.add_argument("--output", "-o", required=True, help="输出文件路径")
    ocr_txt_parser.add_argument(
        "--task-type",
        default="OCR",
        choices=["OCR", "OCR_WITH_REGION"],
        help="任务类型",
    )

    # VP (Visual Primitive) 数据转换
    vp_coco_parser = convert_subparsers.add_parser("vp-coco", help="COCO标注转视觉原语(VP)格式")
    vp_coco_parser.add_argument("--json-file", required=True, help="COCO JSON文件路径")
    vp_coco_parser.add_argument("--images-dir", required=True, help="图像文件目录")
    vp_coco_parser.add_argument("--output", "-o", required=True, help="输出文件路径")
    vp_coco_parser.add_argument(
        "--vp-task",
        default="OD_VP",
        choices=["OD_VP", "COUNT_VP", "PHRASE_GROUNDING_VP", "COUNT_VP_COT"],
        help="VP/TVP任务类型 (默认: OD_VP)",
    )
    vp_coco_parser.add_argument(
        "--box-format",
        default="json",
        choices=["json", "loc_tokens", "quad"],
        help="VP bbox格式 (默认: json; quad 为 json 别名)",
    )
    vp_coco_parser.add_argument(
        "--counting-mode",
        default="coarse",
        choices=["coarse", "fine"],
        help="COUNT_VP_COT 计数思维链模式 (默认: coarse)",
    )
    vp_coco_parser.add_argument(
        "--marker-style",
        default="special",
        choices=["special", "angle_bracket"],
        help="VP标记风格 (默认: special)",
    )

    vp_yolo_parser = convert_subparsers.add_parser("vp-yolo", help="YOLO标注转视觉原语(VP)格式")
    vp_yolo_parser.add_argument("--labels-dir", required=True, help="YOLO标签文件目录")
    vp_yolo_parser.add_argument("--images-dir", required=True, help="图像文件目录")
    vp_yolo_parser.add_argument("--classes-file", required=True, help="类别文件路径")
    vp_yolo_parser.add_argument("--output", "-o", required=True, help="输出文件路径")
    vp_yolo_parser.add_argument(
        "--vp-task",
        default="OD_VP",
        choices=["OD_VP", "COUNT_VP", "PHRASE_GROUNDING_VP"],
        help="VP任务类型 (默认: OD_VP)",
    )
    vp_yolo_parser.add_argument(
        "--box-format",
        default="json",
        choices=["json", "loc_tokens", "quad"],
        help="VP bbox格式 (默认: json; quad 为 json 别名)",
    )
    vp_yolo_parser.add_argument(
        "--marker-style",
        default="special",
        choices=["special", "angle_bracket"],
        help="VP标记风格 (默认: special)",
    )
    vp_yolo_parser.add_argument("--image-ext", default=".jpg", help="图像文件扩展名")

    def _add_tvp_jsonl_parser(name: str, help_text: str) -> "argparse.ArgumentParser":
        parser = convert_subparsers.add_parser(name, help=help_text)
        parser.add_argument("--input", required=True, help="输入 JSONL 文件路径")
        parser.add_argument("--images-dir", required=True, help="图像文件目录")
        parser.add_argument("--output", "-o", required=True, help="输出 JSONL 文件路径")
        parser.add_argument(
            "--marker-style",
            default="special",
            choices=["special", "angle_bracket"],
            help="VP标记风格 (默认: special)",
        )
        return parser

    tvp_count_parser = convert_subparsers.add_parser("tvp-count-cot", help="COCO 标注转 TVP 计数思维链格式")
    tvp_count_parser.add_argument("--json-file", required=True, help="COCO JSON 文件路径")
    tvp_count_parser.add_argument("--images-dir", required=True, help="图像文件目录")
    tvp_count_parser.add_argument("--output", "-o", required=True, help="输出 JSONL 文件路径")
    tvp_count_parser.add_argument(
        "--counting-mode",
        default="coarse",
        choices=["coarse", "fine"],
        help="计数思维链模式 (默认: coarse)",
    )
    tvp_count_parser.add_argument(
        "--marker-style",
        default="special",
        choices=["special", "angle_bracket"],
        help="VP标记风格 (默认: special)",
    )

    tvp_maze_parser = _add_tvp_jsonl_parser("tvp-maze", "迷宫 JSONL 转 TVP point 思维链")
    tvp_path_parser = _add_tvp_jsonl_parser("tvp-path", "路径追踪 JSONL 转 TVP point 思维链")
    tvp_spatial_parser = _add_tvp_jsonl_parser("tvp-spatial", "空间推理 JSONL 转 TVP 思维链")

    generate_tvp_maze_parser = convert_subparsers.add_parser(
        "generate-tvp-maze", help="合成迷宫数据（PNG + 原始 JSONL）"
    )
    generate_tvp_maze_parser.add_argument("--output-dir", "-o", required=True, help="输出目录")
    generate_tvp_maze_parser.add_argument("--num-samples", type=int, default=100, help="样本数量")
    generate_tvp_maze_parser.add_argument("--rows", type=int, default=8, help="迷宫行数")
    generate_tvp_maze_parser.add_argument("--cols", type=int, default=8, help="迷宫列数")
    generate_tvp_maze_parser.add_argument("--seed", type=int, default=42, help="随机种子")

    generate_tvp_path_parser = convert_subparsers.add_parser(
        "generate-tvp-path", help="合成路径追踪数据（PNG + 原始 JSONL）"
    )
    generate_tvp_path_parser.add_argument("--output-dir", "-o", required=True, help="输出目录")
    generate_tvp_path_parser.add_argument("--num-samples", type=int, default=100, help="样本数量")
    generate_tvp_path_parser.add_argument("--seed", type=int, default=42, help="随机种子")

    generate_tvp_spatial_parser = convert_subparsers.add_parser(
        "generate-tvp-spatial", help="合成空间推理数据（PNG + 原始 JSONL）"
    )
    generate_tvp_spatial_parser.add_argument("--output-dir", "-o", required=True, help="输出目录")
    generate_tvp_spatial_parser.add_argument("--num-samples", type=int, default=100, help="样本数量")
    generate_tvp_spatial_parser.add_argument("--seed", type=int, default=42, help="随机种子")

    generate_tvp_all_parser = convert_subparsers.add_parser(
        "generate-tvp-all", help="一次性合成 maze/path/spatial 三类 TVP 原始数据"
    )
    generate_tvp_all_parser.add_argument("--output-dir", "-o", required=True, help="输出根目录")
    generate_tvp_all_parser.add_argument("--num-samples", type=int, default=8, help="每类样本数量")
    generate_tvp_all_parser.add_argument("--seed", type=int, default=42, help="随机种子")

    # VP sub-type convert commands (test-aligned)
    vp_coco_od_parser = convert_subparsers.add_parser("vp-coco-od", help="COCO OD to VP format (OD_VP task)")
    vp_coco_od_parser.add_argument("--json-file", required=True, help="COCO JSON file path")
    vp_coco_od_parser.add_argument("--images-dir", required=True, help="Image directory")
    vp_coco_od_parser.add_argument("--output", "-o", required=True, help="Output file path")
    vp_coco_od_parser.add_argument("--task-type", default="OD_VP", help="Task type (default: OD_VP)")
    vp_coco_od_parser.add_argument(
        "--box-format",
        default="json",
        choices=["json", "loc_tokens", "quad"],
        help="VP bbox format (default: json)",
    )
    vp_coco_od_parser.add_argument(
        "--marker-style",
        default="special",
        choices=["special", "angle_bracket", "plain"],
        help="VP marker style (default: special)",
    )
    vp_coco_od_parser.set_defaults(func=handler)

    vp_yolo_count_parser = convert_subparsers.add_parser(
        "vp-yolo-count", help="YOLO to VP counting format (COUNT_VP task)"
    )
    vp_yolo_count_parser.add_argument("--labels-dir", required=True, help="YOLO labels directory")
    vp_yolo_count_parser.add_argument("--images-dir", required=True, help="Image directory")
    vp_yolo_count_parser.add_argument("--classes-file", required=True, help="Classes file path")
    vp_yolo_count_parser.add_argument("--output", "-o", required=True, help="Output file path")
    vp_yolo_count_parser.add_argument("--task-type", default="COUNT_VP", help="Task type (default: COUNT_VP)")
    vp_yolo_count_parser.add_argument(
        "--box-format",
        default="json",
        choices=["json", "loc_tokens", "quad"],
        help="VP bbox format (default: json)",
    )
    vp_yolo_count_parser.add_argument(
        "--marker-style",
        default="special",
        choices=["special", "angle_bracket", "plain"],
        help="VP marker style (default: special)",
    )
    vp_yolo_count_parser.add_argument("--image-ext", default=".jpg", help="Image extension")
    vp_yolo_count_parser.set_defaults(func=handler)

    vp_jsonl_grounding_parser = convert_subparsers.add_parser(
        "vp-jsonl-grounding", help="VP OD JSONL to grounding VP JSONL"
    )
    vp_jsonl_grounding_parser.add_argument("--input", required=True, help="Input JSONL file path")
    vp_jsonl_grounding_parser.add_argument("--output", "-o", required=True, help="Output JSONL file path")
    vp_jsonl_grounding_parser.add_argument(
        "--task-type", default="PHRASE_GROUNDING_VP", help="Task type (default: PHRASE_GROUNDING_VP)"
    )
    vp_jsonl_grounding_parser.add_argument(
        "--box-format",
        default="loc_tokens",
        choices=["json", "loc_tokens", "quad"],
        help="VP bbox format (default: loc_tokens)",
    )
    vp_jsonl_grounding_parser.add_argument(
        "--marker-style",
        default="plain",
        choices=["special", "angle_bracket", "plain"],
        help="VP marker style (default: plain)",
    )
    vp_jsonl_grounding_parser.set_defaults(func=handler)

    for _parser in (
        vp_coco_parser,
        vp_yolo_parser,
        tvp_count_parser,
        tvp_maze_parser,
        tvp_path_parser,
        tvp_spatial_parser,
        generate_tvp_maze_parser,
        generate_tvp_path_parser,
        generate_tvp_spatial_parser,
        generate_tvp_all_parser,
    ):
        _parser.set_defaults(func=handler)

    return convert_parser
