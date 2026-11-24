"""FastAPI routes for Agentic orchestration and visual reasoning.

The response models in this module are the canonical HTTP contract consumed by
``frontend/src/types/agentic.ts``. Synchronous and streaming endpoints share the
same ``OrchestratorResultResponse`` shape.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

try:
    from fastapi import APIRouter, FastAPI, Form, HTTPException, UploadFile, File
    from fastapi.responses import StreamingResponse
    from starlette.concurrency import iterate_in_threadpool, run_in_threadpool

    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False
    APIRouter = FastAPI = Form = HTTPException = UploadFile = File = None  # type: ignore
    StreamingResponse = None  # type: ignore
    iterate_in_threadpool = run_in_threadpool = None  # type: ignore


# ---------------------------------------------------------------------------
# Canonical API schema (keep the TypeScript declarations in sync)
# ---------------------------------------------------------------------------


class ToolCallResponse(BaseModel):
    intent: str
    task_name: str
    text_input: Optional[str] = None


class StepResponse(BaseModel):
    sub_task_index: int
    intent: str
    tool_call: ToolCallResponse
    raw_output: str
    parsed: Dict[str, Any] = Field(default_factory=dict)
    verified: bool
    issues: List[str] = Field(default_factory=list)
    attempts: int
    transcript: str = ""
    visualization: Optional[str] = None


class AgentStateResponse(BaseModel):
    detected_objects: List[Dict[str, Any]] = Field(default_factory=list)
    extracted_text: List[str] = Field(default_factory=list)
    located_regions: List[Dict[str, Any]] = Field(default_factory=list)
    counts: Dict[str, int] = Field(default_factory=dict)
    descriptions: List[str] = Field(default_factory=list)
    pending_issues: List[str] = Field(default_factory=list)


class SubTaskResponse(BaseModel):
    index: int
    goal: str
    intent: str
    text_input: Optional[str] = None


class OrchestratorResultResponse(BaseModel):
    goal: str
    plan: List[SubTaskResponse]
    steps: List[StepResponse]
    state: AgentStateResponse
    final_answer: str
    transcript: str
    success: bool


class ToolInfoResponse(BaseModel):
    intent: str
    task_name: str
    needs_text_input: bool
    output_kind: str
    description: str
    keywords: List[str]
    prompt: str


class ToolsResponse(BaseModel):
    tools: List[ToolInfoResponse]
    count: int


class AdaptiveResultResponse(BaseModel):
    goal: str
    status: str
    observations: Dict[str, Any] = Field(default_factory=dict)
    calls: List[Dict[str, Any]] = Field(default_factory=list)
    issues: List[str] = Field(default_factory=list)


def _require_fastapi() -> None:
    if not FASTAPI_AVAILABLE:
        raise ImportError(
            "FastAPI is required for agentic API routes. "
            "Install with: pip install fastapi uvicorn python-multipart"
        )
    try:
        import python_multipart  # noqa: F401
    except ImportError:
        try:
            import multipart  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "Agentic file uploads require python-multipart. "
                "Install with: pip install python-multipart"
            ) from exc


class _PredictTaskAdapter:
    """Wrap any inference engine/backend to expose ``predict_task``."""

    def __init__(self, engine: Any):
        self._engine = engine

    def predict_task(
        self,
        images: Any,
        task_name: str,
        text_input: Optional[str] = None,
        **kwargs: Any,
    ) -> str:
        from florence_forge.core.tasks import get_task_config_typed

        task_config = get_task_config_typed(task_name)
        result = self._engine.predict(
            images, task_prompt=task_config.prompt, text_input=text_input
        )
        if isinstance(result, str):
            return result
        return str(result)


def _sse(event_type: str, payload: Dict[str, Any]) -> str:
    """Serialize one named SSE frame; JSON remains on a single data line."""
    return (
        f"event: {event_type}\n"
        f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
    )


def register_agentic_routes(app: "FastAPI", inference_backend: Any, adaptive_backend: Any = None) -> None:
    """Add synchronous and SSE Agentic endpoints to a FastAPI application."""
    _require_fastapi()
    router = APIRouter(prefix="/agentic", tags=["agentic"])

    max_upload_bytes = max(
        1, int(os.environ.get("FLORENCE_AGENTIC_MAX_UPLOAD_BYTES", 10 * 1024 * 1024))
    )
    max_concurrency = max(
        1, int(os.environ.get("FLORENCE_AGENTIC_MAX_CONCURRENCY", "1"))
    )
    # A model instance is normally not safe for concurrent GPU inference. Keep
    # the default conservative and make the worker-local limit configurable.
    semaphore = asyncio.Semaphore(max_concurrency)

    async def read_image(image: "UploadFile"):
        from PIL import Image

        if image.content_type and not image.content_type.startswith("image/"):
            raise HTTPException(status_code=415, detail="Expected an image upload")
        contents = await image.read(max_upload_bytes + 1)
        if len(contents) > max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Image exceeds the {max_upload_bytes}-byte upload limit",
            )
        try:
            pil_img = Image.open(io.BytesIO(contents))
            pil_img.load()  # Validate the complete payload before inference.
            return pil_img.convert("RGB")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc

    def build_orchestrator(
        max_steps: int, max_retries: int, emit_transcript: bool, max_total_seconds: float
    ):
        from florence_forge.agentic import AgenticOrchestrator, OrchestratorConfig

        return AgenticOrchestrator(
            _PredictTaskAdapter(inference_backend),
            OrchestratorConfig(
                max_steps=max_steps,
                max_retries=max_retries,
                emit_transcript=emit_transcript,
                max_total_seconds=max_total_seconds,
            ),
        )

    @router.get("/tools", response_model=ToolsResponse)
    async def list_available_tools() -> Dict[str, Any]:
        from florence_forge.agentic import list_tools

        tools = [
            {
                "intent": tool.intent,
                "task_name": tool.task_name,
                "needs_text_input": tool.needs_text_input,
                "output_kind": tool.output_kind,
                "description": tool.description,
                "keywords": tool.keywords,
                "prompt": tool.prompt,
            }
            for tool in list_tools()
        ]
        return {"tools": tools, "count": len(tools)}

    @router.post("/adaptive", response_model=AdaptiveResultResponse)
    async def run_adaptive(
        image: UploadFile = File(...),  # type: ignore[arg-type]
        goal: str = Form(..., min_length=1, max_length=4000),  # type: ignore[arg-type]
        target: Optional[str] = Form(None, max_length=256),  # type: ignore[arg-type]
        max_calls: int = Form(4, ge=1, le=16),  # type: ignore[arg-type]
    ) -> Dict[str, Any]:
        """Run the explicitly configured adaptive model router."""
        if adaptive_backend is None:
            raise HTTPException(status_code=503, detail="Adaptive model router is not configured")
        if not goal.strip():
            raise HTTPException(status_code=422, detail="Goal must not be blank")
        from florence_forge.agentic import AdaptiveFlorenceAgent

        pil_img = await read_image(image)
        agent = AdaptiveFlorenceAgent(adaptive_backend, max_calls=max_calls)
        def execute():
            import torch
            with torch.inference_mode():
                return agent.run(image=pil_img, goal=goal, target=target)
        async with semaphore:
            result = await run_in_threadpool(execute)
        return result.to_dict()

    @router.post("/inspect", response_model=AdaptiveResultResponse)
    async def inspect_target(
        image: UploadFile = File(...),  # type: ignore[arg-type]
        target: str = Form(..., min_length=1, max_length=256),  # type: ignore[arg-type]
        max_calls: int = Form(4, ge=1, le=16),  # type: ignore[arg-type]
        crop_fallback: bool = Form(False),  # type: ignore[arg-type]
    ) -> Dict[str, Any]:
        """Locate an explicitly named target and describe its unique region."""
        if adaptive_backend is None:
            raise HTTPException(status_code=503, detail="Adaptive model router is not configured")
        if not target.strip():
            raise HTTPException(status_code=422, detail="Target must not be blank")
        from florence_forge.agentic import AdaptiveFlorenceAgent

        pil_img = await read_image(image)
        agent = AdaptiveFlorenceAgent(adaptive_backend, max_calls=max_calls)

        def execute():
            import torch
            with torch.inference_mode():
                return agent.inspect_target(image=pil_img, target=target, allow_crop_fallback=crop_fallback)

        async with semaphore:
            result = await run_in_threadpool(execute)
        return result.to_dict()

    @router.post("/inspect-region", response_model=AdaptiveResultResponse)
    async def inspect_region(
        image: UploadFile = File(...),  # type: ignore[arg-type]
        box: str = Form(..., max_length=64),  # type: ignore[arg-type]
        max_calls: int = Form(2, ge=1, le=16),  # type: ignore[arg-type]
        crop_fallback: bool = Form(False),  # type: ignore[arg-type]
    ) -> Dict[str, Any]:
        """Describe a caller-selected normalized xyxy region."""
        if adaptive_backend is None:
            raise HTTPException(status_code=503, detail="Adaptive model router is not configured")
        try:
            values = json.loads(box)
            from florence_forge.core.visual_primitives import validate_normalized_bbox
            if (not isinstance(values, list) or len(values) != 4
                    or any(isinstance(v, bool) or not isinstance(v, int) for v in values)
                    or not validate_normalized_bbox(values) or values[0] == values[2] or values[1] == values[3]):
                raise ValueError("invalid box")
        except (TypeError, ValueError):
            raise HTTPException(status_code=422, detail="Box must be a nondegenerate normalized xyxy integer array") from None
        from florence_forge.agentic import AdaptiveFlorenceAgent

        pil_img = await read_image(image)
        agent = AdaptiveFlorenceAgent(adaptive_backend, max_calls=max_calls)

        def execute():
            import torch
            with torch.inference_mode():
                return agent.inspect_region(image=pil_img, box=values, allow_crop_fallback=crop_fallback)

        async with semaphore:
            result = await run_in_threadpool(execute)
        return result.to_dict()

    @router.post("/run", response_model=OrchestratorResultResponse)
    async def run_agentic(
        image: UploadFile = File(...),  # type: ignore[arg-type]
        goal: str = Form(..., min_length=1, max_length=4000),  # type: ignore[arg-type]
        max_steps: int = Form(12, ge=1, le=100),  # type: ignore[arg-type]
        max_retries: int = Form(1, ge=0, le=10),  # type: ignore[arg-type]
        emit_transcript: bool = Form(True),  # type: ignore[arg-type]
        max_total_seconds: float = Form(60.0, gt=0, le=600),  # type: ignore[arg-type]
    ) -> Dict[str, Any]:
        from florence_forge.utils.visualization_export import generate_step_visualization

        pil_img = await read_image(image)
        orch = build_orchestrator(
            max_steps, max_retries, emit_transcript, max_total_seconds
        )
        async with semaphore:
            result = await run_in_threadpool(orch.run, image=pil_img, goal=goal)
        result_dict = result.to_dict()
        for step in result_dict.get("steps", []):
            visualization = generate_step_visualization(pil_img, step)
            if visualization:
                step["visualization"] = visualization
        return result_dict

    @router.post("/stream")
    async def stream_agentic(
        image: UploadFile = File(...),  # type: ignore[arg-type]
        goal: str = Form(..., min_length=1, max_length=4000),  # type: ignore[arg-type]
        max_steps: int = Form(12, ge=1, le=100),  # type: ignore[arg-type]
        max_retries: int = Form(1, ge=0, le=10),  # type: ignore[arg-type]
        emit_transcript: bool = Form(True),  # type: ignore[arg-type]
        max_total_seconds: float = Form(60.0, gt=0, le=600),  # type: ignore[arg-type]
    ) -> StreamingResponse:  # type: ignore[return-value]
        from florence_forge.utils.visualization_export import generate_step_visualization

        pil_img = await read_image(image)
        orch = build_orchestrator(
            max_steps, max_retries, emit_transcript, max_total_seconds
        )

        async def event_generator():
            async with semaphore:
                try:
                    stream = orch.run_stream(image=pil_img, goal=goal)
                    async for event in iterate_in_threadpool(stream):
                        event_type = event["type"]
                        if event_type == "step":
                            step_dict = event["step"]
                            if isinstance(step_dict.get("raw_output"), str):
                                step_dict["raw_output"] = step_dict["raw_output"][:500]
                            visualization = generate_step_visualization(
                                pil_img, step_dict
                            )
                            if visualization:
                                step_dict["visualization"] = visualization
                            payload = {"type": "step", "step": step_dict}
                        else:
                            # Remove the live dataclass used only for visualization.
                            payload = {
                                key: value
                                for key, value in event.items()
                                if key != "record"
                            }
                        yield _sse(event_type, payload)
                except Exception as exc:
                    logger.exception("Agentic stream failed")
                    yield _sse("error", {"message": str(exc), "code": "agentic_error"})

        return StreamingResponse(  # type: ignore[return-value]
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    app.include_router(router)
    logger.info(
        "Agentic routes registered at /agentic/* (max_concurrency=%d)",
        max_concurrency,
    )
