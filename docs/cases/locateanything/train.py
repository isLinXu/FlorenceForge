"""Train a LocateAnything joint LoRA on the archived COCO cohort."""
import argparse
import json
from pathlib import Path
import random
import torch
from PIL import Image
from transformers import set_seed
from florence_forge.core.config import ModelConfig
from peft import LoraConfig, get_peft_model
from florence_forge.core.model import Florence2MultiTaskModel
from docs.cases.coco_traffic_lights.run import read_lines, sha

HERE = Path(__file__).resolve().parent
COHORT = HERE.parent / 'grounding_followup/joint/cohort.jsonl'


def main():
    parser = argparse.ArgumentParser()
    for field in ['model', 'coco', 'adapter']:
        parser.add_argument('--' + field, type=Path, required=True)
    args = parser.parse_args()
    rows = read_lines(COHORT)
    random.Random(314159).shuffle(rows)
    set_seed(314159)
    config = ModelConfig(model_name=str(args.model), backend_name='locateanything',
        device='cuda:0', device_map='none', torch_dtype='bfloat16', use_lora=False)
    model = Florence2MultiTaskModel(config).load()
    adapter_config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0,
                                target_modules=['q_proj', 'v_proj'], task_type=None)
    model._backend._model = get_peft_model(model.model, adapter_config)
    model.is_peft_model = True
    model._backend.is_peft_model = True
    model.train()
    # The published language head expects labels whenever it is in training mode.
    # The outer model owns the loss, so keep the head in evaluation mode.
    model.model.get_base_model().language_model.eval()
    model.model.get_base_model().language_model.model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.01)
    losses = []
    for index, row in enumerate(rows):
        image_path = args.coco / row['image']
        if sha(image_path) != row['image_sha256']:
            raise ValueError('Image hash mismatch')
        with Image.open(image_path) as img:
            image = img.convert('RGB')
        label = {'traffic': 'traffic light', 'cup': 'cup'}[row['task']]
        prompt = f'Locate all the instances that matches the following description: {label}.'
        payload = ','.join(''.join(f'<{round(v * 1000 / 999)}>' for v in box) for box in row['target_boxes']) or 'none'
        answer = f'<ref>{label}</ref><box>{payload}</box>'
        inputs = model._backend.encode([image], prompt)
        suffix = model._backend._tokenizer(answer, add_special_tokens=False)['input_ids']
        suffix.append(model._backend._tokenizer.eos_token_id)
        ids = torch.tensor([suffix], device=inputs['input_ids'].device)
        inputs['labels'] = torch.cat((torch.full_like(inputs['input_ids'], -100), ids), dim=1)
        inputs['input_ids'] = torch.cat((inputs['input_ids'], ids), dim=1)
        inputs['pixel_values'] = inputs['pixel_values'].to(dtype=torch.bfloat16)
        inputs['image_grid_hws'] = torch.as_tensor(inputs['image_grid_hws'], device=inputs['input_ids'].device)
        inputs['attention_mask'] = torch.ones_like(inputs['input_ids'])
        if 'mm_token_type_ids' in inputs:
            inputs['mm_token_type_ids'] = torch.cat((inputs['mm_token_type_ids'], torch.zeros_like(ids)), dim=1)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = model(**inputs, use_cache=False).loss
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite loss')
        (loss / 4).backward()
        losses.append(loss.item())
        if (index + 1) % 4 == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if (index + 1) % 32 == 0:
                print('step', (index + 1) // 4, 'loss', losses[-1], flush=True)
    model.save_pretrained(str(args.adapter))
    (HERE / 'training.json').write_text(json.dumps({'seed': 314159, 'losses': losses,
        'trainable_parameters': sum(p.numel() for p in params),
        'adapter_sha256': sha(args.adapter / 'adapter_model.safetensors')}, indent=2) + '\n')


if __name__ == '__main__':
    main()
