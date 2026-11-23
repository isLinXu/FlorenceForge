"""Run the official reference service with a trained DLM LoRA injected."""
import os
from pathlib import Path

from peft import LoraConfig, inject_adapter_in_model, set_peft_model_state_dict
from safetensors.torch import load_file
from infer.dlm import qwen3_openai_server as service


def main():
    adapter = Path(os.environ['GROUNDANYTHING_ADAPTER'])
    original = service.load_qwen3_model

    def load_with_adapter():
        original()
        model = service.server.backend._MODEL
        config = LoraConfig.from_pretrained(str(adapter))
        inject_adapter_in_model(config, model.base_model)
        state = load_file(str(adapter / 'adapter_model.safetensors'), device='cpu')
        result = set_peft_model_state_dict(model.base_model, state)
        if result.unexpected_keys:
            raise ValueError(f'Unexpected adapter keys: {result.unexpected_keys}')
        model.eval()

    service.load_qwen3_model = load_with_adapter
    service.main()


if __name__ == '__main__':
    main()
