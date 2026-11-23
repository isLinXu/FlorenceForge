"""WeVisOne-VL text-and-box model backend."""

from .base_vlm import VLMBackendRegistry
from .groundingpi_backend import GroundingPIBackend


class WeVisOneBackend(GroundingPIBackend):
    BACKEND_NAME = "wevisone-vl"

    def get_task_prompt(self, task_name):
        return {"OD": "Locate all the instances that match the following description: "}.get(task_name, task_name)


VLMBackendRegistry.register("wevisone-vl", WeVisOneBackend)
