"""Restore a local PEFT checkpoint and its saved processor onto the recorded base."""

from pathlib import Path

from peft import PeftConfig, PeftModel

from .backends import VLMBackendRegistry
from .config import ModelConfig


def check_full_model_destination(directory: str | Path) -> None:
    if (Path(directory) / "adapter_config.json").is_file():
        raise ValueError(f"{directory} contains an adapter checkpoint; use a separate directory for the full model")


def local_adapter_dir(checkpoint: Path) -> Path | None:
    if not checkpoint.is_dir():
        return None
    if (checkpoint / "adapter_config.json").is_file():
        return checkpoint
    if (checkpoint / "config.json").is_file():
        return None
    configs = sorted(checkpoint.glob("*/adapter_config.json"))
    if len(configs) > 1:
        names = ", ".join(config.parent.name for config in configs)
        raise ValueError(f"Multiple adapters in {checkpoint}: {names}. Select an adapter directory.")
    return configs[0].parent if configs else None


def processor_directory(checkpoint: Path, adapter: Path) -> Path | None:
    # A named adapter can be opened via its export root or its subdirectory.
    directories = [adapter]
    if adapter != checkpoint:
        directories.append(checkpoint)
    elif not (adapter.parent / "config.json").is_file():
        directories.append(adapter.parent)
    for directory in directories:
        if any((directory / name).is_file() for name in
               ("processor_config.json", "preprocessor_config.json", "tokenizer_config.json")):
            return directory
    return None


def load_checkpoint_processor(backend, directory: Path | None):
    """Restore the multimodal processor or overlay a saved tokenizer on the base processor."""
    base_config = backend.config
    full_processor = directory is not None and any(
        (directory / name).is_file() for name in ("processor_config.json", "preprocessor_config.json")
    )
    if full_processor:
        backend.config = base_config.model_copy(update={"model_name": str(directory), "revision": None})
    try:
        if full_processor or backend._processor is None:
            backend.load_processor()
    finally:
        backend.config = base_config
    processor = backend._processor
    tokenizer = getattr(processor, "tokenizer", getattr(backend, "_tokenizer", None))
    if directory is not None and not full_processor and tokenizer is not None:
        # Tokenizer-only PEFT exports still need the base model's image processor.
        tokenizer = type(tokenizer).from_pretrained(str(directory))
        if processor is not None:
            processor.tokenizer = tokenizer
        else:
            backend._tokenizer = tokenizer
    return tokenizer


def load_adapter_backend(config: ModelConfig, checkpoint: Path, adapter: Path, *, trainable: bool):
    metadata = PeftConfig.from_pretrained(str(adapter))
    base = metadata.base_model_name_or_path
    if not base:
        raise ValueError(f"Missing base_model_name_or_path in {adapter / 'adapter_config.json'}")
    base_config = config.model_copy(update={
        "model_name": base,
        "revision": config.revision or metadata.revision,
    })
    backend = VLMBackendRegistry.create(config.backend_name, base_config)
    backend.load_model()

    directory = processor_directory(checkpoint, adapter)
    tokenizer = load_checkpoint_processor(backend, directory)
    backend.load()
    if tokenizer is not None and directory is not None and getattr(backend, "resize_checkpoint_embeddings", True):
        embedding = backend.model.get_input_embeddings()
        if embedding is not None and len(tokenizer) > embedding.num_embeddings:
            backend.model.resize_token_embeddings(len(tokenizer))
    named = adapter != checkpoint or directory == adapter.parent
    adapter_name = adapter.name if named else "default"
    backend._model = PeftModel.from_pretrained(
        backend.model, str(adapter), adapter_name=adapter_name, is_trainable=trainable
    )
    backend.model.peft_config[adapter_name].revision = base_config.revision
    if not trainable:
        backend.model.requires_grad_(False)
    backend.is_peft_model = True
    return backend
