"""Target tokenization for encoder-decoder vision-language models."""

import torch


def is_encoder_decoder(model) -> bool:
    config = getattr(model, "config", None)
    # Florence remote-code checkpoints can store the language architecture on text_config.
    return (getattr(config, "is_encoder_decoder", False) is True
            or getattr(getattr(config, "text_config", None), "is_encoder_decoder", False) is True)


def encode_sources(processor, images, text, return_tensors="pt", **kwargs):
    """Preserve conditions on tasks whose native Florence template only accepts a bare tag."""
    templates = getattr(processor, "task_prompts_without_inputs", {})
    prompts = [text] if isinstance(text, str) else text
    sources = []
    for prompt in prompts:
        tag, separator, condition = prompt.partition(">")
        tag += separator
        if condition and tag in templates:
            prompt = f"{templates[tag]} {condition.strip()}".strip()
        sources.append(prompt)
    return processor(images=images, text=sources, return_tensors=return_tensors, **kwargs)


def encode_target(tokenizer, answer: str) -> torch.Tensor:
    if not answer.strip():
        return torch.tensor([-100], dtype=torch.long)
    tokens = tokenizer(answer, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    eos = tokenizer.eos_token_id
    if eos is not None and (not tokens.numel() or tokens[-1].item() != eos):
        tokens = torch.cat((tokens, tokens.new_tensor([eos])))
    return tokens
