"""Experimental LoRA update using GroundAnything's native DLM objective."""
import argparse
import json
from pathlib import Path
import random
import torch
from PIL import Image
from peft import LoraConfig, inject_adapter_in_model, get_peft_model_state_dict
from safetensors.torch import save_file
from transformers import set_seed
from docs.cases.coco_traffic_lights.run import read_lines, sha

HERE = Path(__file__).resolve().parent
COHORT = HERE.parent / 'grounding_followup/joint/cohort.jsonl'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--coco', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    from infer.dlm.qwen3_openai_server import load_qwen3_model, server
    from infer.dlm.qwen3_inputs import prepare_qwen3_inputs

    load_qwen3_model()
    wrapper = server.backend._MODEL
    processor = server.backend._PROCESSOR
    config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0, target_modules=['q_proj', 'v_proj'])
    inject_adapter_in_model(config, wrapper.base_model)
    wrapper.gradient_checkpointing_enable()
    wrapper.train()
    params = [p for p in wrapper.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.01)
    rows = read_lines(COHORT)
    random.Random(314159).shuffle(rows)
    set_seed(314159)
    losses = []
    for i, row in enumerate(rows):
        image_path = args.coco / row['image']
        if sha(image_path) != row['image_sha256']:
            raise ValueError('Image hash mismatch')
        with Image.open(image_path) as image:
            image = image.convert('RGB')
        label = {'traffic': 'traffic light', 'cup': 'cup'}[row['task']]
        query = f'Locate the target referred to by the following description: {label}.'
        msgs = [{'role': 'user', 'content': [{'type': 'image', 'image': image},
                                            {'type': 'text', 'text': query}]}]
        inputs = prepare_qwen3_inputs(processor, msgs)
        inputs = {k: v.to('cuda:0') for k, v in inputs.items()}
        payload = ','.join(''.join(f'<{v}>' for v in box) for box in row['target_boxes']) or 'None'
        answer = f'<|object_ref_start|>{label}<|object_ref_end|><|box_start|>{payload}<|box_end|>'
        ids = processor.tokenizer(answer, add_special_tokens=False)['input_ids']
        ids.append(processor.tokenizer.eos_token_id)
        target = torch.tensor([ids], device='cuda:0')
        inputs['labels'] = torch.cat((torch.full_like(inputs['input_ids'], -100), target), dim=1)
        inputs['input_ids'] = torch.cat((inputs['input_ids'], target), dim=1)
        inputs['attention_mask'] = torch.ones_like(inputs['input_ids'])
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = wrapper(**inputs).loss
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite loss')
        (loss / 4).backward()
        losses.append(loss.item())
        if (i + 1) % 4 == 0:
            torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if (i + 1) % 32 == 0:
                print('step', (i + 1) // 4, 'loss', losses[-1], flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    state = get_peft_model_state_dict(wrapper.base_model)
    save_file({k: v.detach().cpu().contiguous() for k, v in state.items()}, str(args.out / 'adapter_model.safetensors'))
    config.save_pretrained(args.out)
    (HERE / 'training.json').write_text(json.dumps({'seed': 314159, 'losses': losses,
        'trainable_parameters': sum(p.numel() for p in params),
        'adapter_sha256': sha(args.out / 'adapter_model.safetensors')}, indent=2) + '\n')


if __name__ == '__main__':
    main()
