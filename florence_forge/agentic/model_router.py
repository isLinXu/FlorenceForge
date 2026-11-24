"""Explicit task routing between preloaded, independently owned models."""
from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from types import MappingProxyType
from typing import Any, Mapping


@dataclass(frozen=True)
class ModelRule:
    task_name: str
    model_name: str
    target: str | None = None


class TaskModelRouter:
    """Select a preloaded model without changing any model's active adapter.

    All calls through this router are serialized, including calls to different
    models. The caller must not independently mutate or call the managed
    models concurrently. Models should be in eval mode, loaded onto a suitable
    device, and owned for the lifetime of this router.
    """

    def __init__(self, models: Mapping[str, Any], rules: list[ModelRule], *, default_model: str = "base"):
        self.models = MappingProxyType(dict(models))
        if default_model not in self.models:
            raise ValueError("default model is not registered")
        if any(not name or not callable(getattr(model, "predict_task", None)) for name, model in self.models.items()):
            raise ValueError("every named model must expose predict_task")
        if len({id(model) for model in self.models.values()}) != len(self.models):
            raise ValueError("models must be distinct instances")
        backends = [getattr(model, "_backend", None) for model in self.models.values()]
        backends = [backend for backend in backends if backend is not None]
        if len({id(backend) for backend in backends}) != len(backends):
            raise ValueError("models must not share a backend")
        weights = [getattr(backend, "_model", None) for backend in backends]
        weights = [weight for weight in weights if weight is not None]
        if len({id(weight) for weight in weights}) != len(weights):
            raise ValueError("models must not share a mutable model instance")
        self.default_model = default_model
        self._rules = {}
        for rule in rules:
            if not rule.task_name or rule.model_name not in self.models:
                raise ValueError("rule has empty task or unknown model")
            key = (rule.task_name, self._target(rule.target))
            if key in self._rules:
                raise ValueError("duplicate routing rule")
            self._rules[key] = rule.model_name
        self._lock = RLock()

    @staticmethod
    def _target(text: str | None) -> str | None:
        if text is None:
            return None
        if not isinstance(text, str) or not text.strip():
            raise ValueError("target must be a nonempty string or None")
        return " ".join(text.casefold().split())

    def route_for(self, task_name: str, text_input: str | None = None) -> str:
        target = self._target(text_input)
        return self._rules.get((task_name, target),
                               self._rules.get((task_name, None), self.default_model))

    def predict_task(self, images: Any, task_name: str, text_input: str | None = None, **kwargs):
        name = self.route_for(task_name, text_input)
        return self.predict_with_model(name, images, task_name, text_input, **kwargs)

    def predict_with_model(self, model_name: str, images: Any, task_name: str,
                           text_input: str | None = None, **kwargs):
        """Call a registered model while retaining the router's serialization."""
        if model_name not in self.models:
            raise ValueError("model is not registered")
        with self._lock:
            return self.models[model_name].predict_task(images=images, task_name=task_name,
                                                        text_input=text_input, **kwargs)
