"""CLI 服务命令处理。

处理 ``serve`` 子命令：启动 FastAPI 推理服务。
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import argparse
    from argparse import Namespace

logger = logging.getLogger(__name__)


def run_serve_task(args: "Namespace") -> bool:
    """运行模型推理服务器"""
    try:
        from florence_forge.deployment.server import create_server
    except ImportError as e:
        logger.error(f"❌ 无法导入服务模块: {e}")
        logger.error("请确保已安装 FastAPI: pip install fastapi uvicorn")
        return False

    model_path = args.model
    host = args.host
    port = args.port

    logger.info("🚀 启动模型推理服务器")
    logger.info(f"   模型路径: {model_path}")
    logger.info(f"   监听地址: {host}:{port}")
    logger.info(f"   设备: {args.device}")
    logger.info(f"   后端: {getattr(args, 'backend', 'native')}")
    model_revision = getattr(args, "model_revision", None)
    if model_revision:
        logger.info(f"   模型 revision: {model_revision}")

    server = create_server(
        model_path=model_path,
        host=host,
        port=port,
        device=args.device,
        backend=getattr(args, "backend", "native"),
        batch_size=getattr(args, "batch_size", 1),
        use_amp=getattr(args, "use_amp", False),
        model_revision=model_revision,
        api_key=getattr(args, "api_key", None),
    )
    server.run(host=host, port=port)
    return True


def register_serve_parser(subparsers: "argparse._SubParsersAction") -> "argparse.ArgumentParser":
    """注册 serve 子命令参数解析器。"""
    serve_parser = subparsers.add_parser("serve", help="启动模型推理服务")
    serve_parser.add_argument("--model", "-m", required=True, help="训练好的模型文件路径")
    serve_parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="服务器监听地址 (默认: 127.0.0.1，仅本机访问；"
        "如需对外暴露请显式指定 0.0.0.0 并自行配置鉴权与网络边界)",
    )
    serve_parser.add_argument("--port", "-p", type=int, default=8000, help="服务器监听端口 (默认: 8000)")
    serve_parser.add_argument(
        "--device",
        "-d",
        choices=["auto", "cpu", "cuda", "cuda:0", "cuda:1", "cuda:2", "cuda:3", "mps"],
        default="auto",
        help="推理设备 (默认: auto)",
    )
    serve_parser.add_argument(
        "--backend",
        choices=["native", "vllm"],
        default="native",
        help="推理后端 (默认: native)",
    )
    serve_parser.add_argument(
        "--model-revision",
        help="HuggingFace 模型/处理器 revision（建议生产环境使用具体 commit hash）",
    )
    serve_parser.add_argument("--batch-size", "-b", type=int, default=1, help="批处理大小 (默认: 1)")
    serve_parser.add_argument("--use-amp", action="store_true", help="使用自动混合精度加速推理")
    serve_parser.add_argument(
        "--api-key",
        default=None,
        help="可选 API Key 鉴权令牌（也可通过 FLORENCE_FORGE_API_KEY 环境变量设置）",
    )
    return serve_parser
