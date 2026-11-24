# 按任务选择基座与专用适配器

`TaskModelRouter` 将已经加载的模型实例按明确规则分派给 `AdaptiveFlorenceAgent`。规则可以限定 Florence 任务和文本目标，未命中时使用基座；目标采用大小写折叠及空白规整后的**精确匹配**，不会把“traffic light pole”视为“traffic light”。可为单复数分别配置规则。Agent 的逐次调用记录包含所用 `model` 名称。

```python
from florence_forge.agentic import AdaptiveFlorenceAgent, ModelRule, TaskModelRouter

# base 和 traffic_adapter 都是独立加载、已设为 eval 的
# Florence2MultiTaskModel；加载方法与 checkpoint 信息见项目文档。
router = TaskModelRouter(
    {"base": base, "traffic": traffic_adapter},
    [
        ModelRule("CAPTION_TO_PHRASE_GROUNDING", "traffic", "traffic light"),
        ModelRule("CAPTION_TO_PHRASE_GROUNDING", "traffic", "traffic lights"),
    ],
)
agent = AdaptiveFlorenceAgent(router)
result = agent.run(image, "locate the traffic light and describe the image")
print(result.to_dict())  # 定位使用 traffic，描述使用 base
```

每个路由器实例对全部模型调用使用同一把锁；并发请求会排队，避免通过该实例同时进入模型。构造时拒绝直接复用模型实例、后端实例和可见的底层模型对象。**隔离范围只覆盖通过同一个路由器实例的调用**：调用方必须独占管理这些实例，不得通过其他路由器、进程或直接调用并发操作同一模型或切换其适配器。路由器不会加载或验证权重、自动释放显存、提供跨进程锁，也不能检测所有底层存储共享。模型应已加载、配置兼容、验证权重来源并处于 eval 模式。

这种方案同时保留多份模型权重，换取请求间无需改变共享模型的活动适配器；推理是串行的，不提供吞吐量提升。它不是 PEFT 原位切换，也没有测量加载多个不同适配器或多 GPU 行为。

对英文以 `where` 开头的模糊问题，默认要求显式提供目标；关系、比较、颜色和因果问题采用保守拒答。关键词路由仍不能保证识别所有不支持问题，调用成功也不代表结果正确。

## 验证

[真实模型基准](model_router_benchmark.json)使用 Florence-2-base-ft 和交通灯 LoRA，各自独立加载；16 次交替请求和 4 线程的 16 次并发请求均与相同模型的串行参考输出逐字一致。另有并发单元测试检验路由锁内最多一个模型调用、目标规则及异常释放锁。该样本不足以证明生产环境多进程、外部访问或所有模型的线程安全。

GQA 100 条不支持问题使用模拟后端，在增加保守拒答后 100/100 不调用模型（之前为 98/100）。此前已查看这 100 条结果并针对其中两类问题修改规则，属于开发集结果；[逐题输出](gqa_cases_router.jsonl)不是独立泛化证据。

`benchmark_model_router.py` 在单张图上衡量已加载模型交替调用和串行化并发；原始基准包含环境、模型哈希、加载耗时、GPU 分配量、路由查找及每次耗时。一次交错测量中，16 次直接调用平均 514.6 ms，经路由器调用平均 503.9 ms；简单路由查找约 1.05 微秒。测量波动大，不能将差值视为路由开销或加速。4 线程 16 次请求共耗时 8.32 秒，均与串行输出一致，调用被锁串行化。

该次模型加载中，基座及适配器分别耗时约 14.21 秒和 1.83 秒；PyTorch 进程记录的 GPU 已分配内存由约 453 MiB 增至约 907 MiB，不包含其他进程、缓存保留量或完整峰值。首次分批计时有明显顺序偏差，保留在 [分批测量记录](model_router_benchmark_blocked.json)。所有耗时均受系统、缓存、输出长度和锁等待影响，不是生产 SLA。
