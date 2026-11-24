# 自适应模型路由 HTTP 接口

`POST /agentic/adaptive` 接收 multipart 表单：`image`、`goal`，以及可选的 `target` 和 `max_calls`（1–16，默认 4）。响应包含 `status`、`observations`、每次 `calls` 的任务与模型名称，以及 `issues`。模型没有配置时返回 503；不支持问题以 HTTP 200 返回 `status: incomplete` 和空调用列表。输出可解析不表示识别正确。

对组合请求，Agent 为后续各项任务各预留一次调用；OCR 区域识别失败时，仅在剩余预算足够时回退到纯文本 OCR，否则记录跳过原因并继续执行后续任务。定位或计数缺少目标时，也会继续执行其他可独立完成的任务。此时响应保留部分观察结果，状态仍为 `incomplete`；这是一项预算调度改进，不代表模型识别精度提高。

在 Python 中注入独立的预加载模型（安装 FastAPI、uvicorn 和 python-multipart）：

```python
from florence_forge.agentic import ModelRule, TaskModelRouter
from florence_forge.core.config import ModelConfig
from florence_forge.core.model import Florence2MultiTaskModel
from florence_forge.deployment.server import create_server

def load(path):
    config = ModelConfig(model_name=path, device="cuda:0", device_map="none",
                         torch_dtype="bfloat16", use_lora=False)
    return Florence2MultiTaskModel(config).load().eval()

base_path = "/path/to/Florence-2-base-ft"
adapter_path = "/path/to/traffic-light-adapter"
router = TaskModelRouter(
    {"base": load(base_path), "traffic": load(adapter_path)},
    [ModelRule("CAPTION_TO_PHRASE_GROUNDING", "traffic", "traffic light"),
     ModelRule("CAPTION_TO_PHRASE_GROUNDING", "traffic", "traffic lights")],
)
server = create_server(base_path, device="cuda:0", adaptive_backend=router)
server.run()
```

```bash
curl -F 'image=@/path/to/image.jpg' -F 'goal=locate the traffic light' \
  http://127.0.0.1:8000/agentic/adaptive
```

此示例的普通 `/predict` 服务另行加载一份基座，不共享 adaptive 路由器的两个实例，因此显存占用比仅启动路由器更高。服务拒绝明显与普通推理引擎共享的模型、后端或底层模型对象；调用方仍须保证不存在隐蔽的共享存储、外部并发调用或原位修改适配器。

还可通过 `POST /agentic/inspect` 提交 `image`、必填 `target` 和可选 `max_calls`，执行定位后区域描述。只有唯一有效框才继续区域任务；调用不足、多个框、空框或无效描述均返回 `incomplete`，仍保留已有定位证据。区域结果可能是带坐标的标签；只在坐标与输入框完全相同时提取标签并标明来源。可显式设置 `crop_fallback=true`，区域输出无效且预算允许时会裁剪预测框并追加一次描述调用，输出标明来源。实测及限制详见[区域检查记录](../agentic_region_inspection/README.md)。

```bash
curl -F 'image=@/path/to/image.jpg' -F 'target=traffic light' -F 'max_calls=2' \
  http://127.0.0.1:8000/agentic/inspect
```

定位返回多个框时，调用方可明确选择一个，并通过 `POST /agentic/inspect-region` 提交 `image` 和 `box`。`box` 为 `[x1,y1,x2,y2]` JSON 数组，整数坐标归一化至 0–999，必须有正宽高；可选 `max_calls` 与 `crop_fallback`。该接口直接检查指定框，不重新定位。

```bash
curl -F 'image=@/path/to/image.jpg' -F 'box=[170,366,199,445]' \
  http://127.0.0.1:8000/agentic/inspect-region
```

`FLORENCE_AGENTIC_MAX_CONCURRENCY` 控制进程内 Agentic 请求并发，默认 1；自适应路由器还通过自己的锁串行化模型调用。该锁只覆盖同一进程中的同一个路由器实例，不是跨进程锁；多 worker 会分别持有模型，需分别规划显存。普通预测端点与自适应模型实例独立，GPU 资源仍可能竞争。

沿用 Agentic 上传大小限制 `FLORENCE_AGENTIC_MAX_UPLOAD_BYTES`。该接口不修改现有 `/agentic/run` 或 `/agentic/stream` 契约。需要原有的 Agentic 多步骤编排时继续使用原接口；该新接口使用自适应路由策略。

真实 Florence-2 基座与 traffic LoRA 的进程内 HTTP 冒烟测试见 [原始结果](adaptive_http_smoke.json)：定位选择 traffic、描述选择 base、不支持问题未调用模型，并发请求与相同的串行请求输出一致。该测试使用 FastAPI TestClient 和一张图，不代表跨进程部署或线上负载；执行细节见 [脚本](adaptive_http_smoke.py)。
