"""Parameterized contract tests for all registered VLM backends."""

import pytest

from florence_forge.core.backends import (
    BackendCapabilities,
    BackendConfig,
    BaseVLMBackend,
    VLMBackendRegistry,
)

EXPECTED_CANONICAL_BACKENDS = (
    "florence-2",
    "generic-hf",
    "groundingpi",
    "locateanything",
    "paligemma",
    "rex-omni",
    "wevisone-vl",
    "youtuvl",
)

VALID_ARCHITECTURES = {"encoder_decoder", "decoder_only", "auto"}
VALID_COORDINATE_FORMATS = {
    "none",
    "florence_loc_1000",
    "normalized_1000",
    "paligemma_loc_1024",
    "pixel_xyxy",
}


@pytest.mark.unit
def test_registry_contains_all_expected_backends():
    registered = set(VLMBackendRegistry.list_backends())
    for name in EXPECTED_CANONICAL_BACKENDS:
        assert name in registered, f"Missing expected backend: {name}"


@pytest.mark.unit
def test_registry_list_capabilities_matches_list_backends():
    matrix = VLMBackendRegistry.list_capabilities()
    assert set(matrix.keys()) == set(VLMBackendRegistry.list_backends())
    for name, caps in matrix.items():
        assert isinstance(caps, dict), f"Capabilities for {name} must serialize to dict"
        assert caps["architecture_type"] in VALID_ARCHITECTURES
        assert caps["coordinate_format"] in VALID_COORDINATE_FORMATS
        assert isinstance(caps["default_lora_target_modules"], list)
        assert len(caps["default_lora_target_modules"]) > 0


@pytest.mark.unit
@pytest.mark.parametrize("backend_name", EXPECTED_CANONICAL_BACKENDS)
def test_backend_contract_and_capabilities(backend_name: str):
    caps = VLMBackendRegistry.get_capabilities(backend_name)
    assert isinstance(caps, BackendCapabilities)
    assert caps.architecture_type in VALID_ARCHITECTURES
    assert caps.coordinate_format in VALID_COORDINATE_FORMATS

    backend = VLMBackendRegistry.create(backend_name, BackendConfig(model_name="dummy/model"))
    assert isinstance(backend, BaseVLMBackend)
    assert backend.backend_name == backend_name
    assert backend.ARCHITECTURE_TYPE == caps.architecture_type

    for method_name in (
        "load_model",
        "load_processor",
        "get_task_prompt",
        "supports_task",
        "encode",
        "generate",
        "decode",
        "forward",
        "save_pretrained",
        "load_pretrained",
        "get_capabilities",
    ):
        assert callable(getattr(backend, method_name, None)), (
            f"{backend_name} missing callable {method_name}"
        )

    if caps.supports_grounding:
        assert backend.supports_task("OD") is True
        prompt = backend.get_task_prompt("OD")
        assert isinstance(prompt, str) and prompt.strip()
