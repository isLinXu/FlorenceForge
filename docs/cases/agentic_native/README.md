# Florence 原生能力的自适应调用

`AdaptiveFlorenceAgent` 是推理时的规则路由器，针对支持的问题选择 Florence-2 已有任务，不需要重新训练或外部大模型。它与现有 `AgenticOrchestrator` 并存，原有接口不变。

```python
from PIL import Image
from florence_forge.agentic import AdaptiveFlorenceAgent
from florence_forge.core.config import ModelConfig
from florence_forge.core.model import Florence2MultiTaskModel

model = Florence2MultiTaskModel(ModelConfig(
    model_name="/path/to/Florence-2-base-ft",
    device="cuda:0", device_map="none", torch_dtype="bfloat16",
)).load()
image = Image.open("/path/to/image.jpg").convert("RGB")
agent = AdaptiveFlorenceAgent(model, max_calls=4)
result = agent.run(image, "how many traffic lights in the image?")
print(result.to_dict())
```

当前支持描述、通用检测、文字识别、目标定位和基于定位框的计数，也可组合多个明确意图。可通过 `agent.run(image, goal, target="traffic light")` 明确指定目标；中文目标不会自动翻译，模型是否理解中文取决于权重。难以确定目标或不支持的问题返回 incomplete，不调用无关任务。OCR 区域输出为空或调用失败时，在预算允许的情况下切换到纯文本 OCR。调用记录包含任务、输入、原始输出和错误；预算限制的是模型调用次数，不是运行时间。

针对明确对象，可调用 `agent.inspect_target(image, "traffic light")`：先定位，只有恰好一个有效、非退化框时才将该框传给 `REGION_TO_DESCRIPTION`；空框或多框返回 `incomplete`，不会任意选择一个。结果保留定位框、区域描述和逐步调用记录；当区域任务返回“标签加坐标”时，只有输出坐标与请求框完全一致，才提取标签并标明结构化来源，否则视为无效。`max_calls` 至少需要 2；可显式传 `allow_crop_fallback=True`，在原生区域输出无效且预算允许时，裁出预测框并调用 `DETAILED_CAPTION`，需要第三次调用。结果记录描述来源和裁剪范围；模型描述未经过独立事实验证。该能力在当前 Florence 基座上的初步实测及限制见[区域检查记录](../agentic_region_inspection/README.md)。

如果调用方已经选择区域，可调用 `agent.inspect_region(image, [x1, y1, x2, y2])`，直接检查该框而不重新定位。四个坐标必须是 0–999 范围内的整数，采用左上、右下 xyxy 顺序且宽高均大于零。基于标注框的两类目标配对诊断见[区域能力评测](../region_capability/README.md)。

检测不到框时无法断言目标不存在，计数为 null。输出的非零数量是返回框数，可能受到漏检、重复框或误报影响；不代表经过人工确认的目标数量。`complete` 仅表示所选调用返回了可解析输出，不证明识别正确，也不能保证生成未截断。规则匹配范围有限，不能理解任意视觉问题；暂未实现开放式推理、模型置信度校准或训练闭环。

## 单图冒烟验证

使用 `microsoft/Florence-2-base-ft`、COCO 图像 26204、128 token 和贪心解码：描述、区域 OCR、交通灯定位均返回可解析结果，定位得到 1 个框，参考标注为 1 个框。[完整调用记录](smoke.json)保留了模型原文与图像哈希；这是链路验证，不能说明整体准确率、召回率或泛化性。模型权重信息可参考[原基座溯源](../coco_traffic_lights/provenance.json)。

```bash
PYTHONPATH=. python docs/cases/agentic_native/smoke.py \
  --model /path/to/Florence-2-base-ft --coco /path/to/coco2017
```
