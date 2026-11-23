"""Train a WeVisOne-VL joint LoRA on the archived COCO cohort."""
import argparse
import json
from pathlib import Path
import random
import torch
from PIL import Image
from transformers import set_seed
from florence_forge.core.config import ModelConfig, LoRAConfig
from florence_forge.core.model import Florence2MultiTaskModel
from docs.cases.coco_traffic_lights.run import read_lines, sha

HERE = Path(__file__).resolve().parent
COHORT = HERE / 'train.jsonl'


def main():
    parser = argparse.ArgumentParser()
    for field in ['model', 'coco', 'adapter']:
        parser.add_argument('--' + field, type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = read_lines(COHORT)
    random.Random(args.seed).shuffle(rows)
    set_seed(args.seed)
    config = ModelConfig(model_name=str(args.model), backend_name='wevisone-vl',
        device='cuda:0', device_map='cuda:0', torch_dtype='bfloat16', use_lora=True,
        lora_config=LoRAConfig(r=8, lora_alpha=16, lora_dropout=0,
            target_modules=['q_proj', 'v_proj'], modules_to_save=[]))
    model = Florence2MultiTaskModel(config).load().train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    losses = []
    for index, row in enumerate(rows):
        image_path = args.coco / row['image']
        if sha(image_path) != row['image_sha256']:
            raise ValueError('Image hash mismatch')
        with Image.open(image_path) as img:
            image = img.convert('RGB')
        label = {'traffic': 'traffic light', 'cup': 'cup'}[row['task']]
        prompt = f'Locate all the instances that match the following description: {label}.'
        payload = ','.join(''.join(f'<{round(v * 1000 / 999)}>' for v in box) for box in row['target_boxes']) or 'none'
        answer = f'<ref>{label}</ref><box>{payload}</box>'
        inputs = model._backend.encode([image], prompt)
        suffix = model.processor.tokenizer(answer, add_special_tokens=False)['input_ids']
        suffix.append(model.processor.tokenizer.eos_token_id)
        ids = torch.tensor([suffix], device=inputs['input_ids'].device)
        inputs['labels'] = torch.cat((torch.full_like(inputs['input_ids'], -100), ids), dim=1)
        inputs['input_ids'] = torch.cat((inputs['input_ids'], ids), dim=1)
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
    (args.out / 'training.json').write_text(json.dumps({'seed': args.seed, 'learning_rate': args.lr, 'losses': losses,
        'trainable_parameters': sum(p.numel() for p in params),
        'adapter_sha256': sha(args.adapter / 'adapter_model.safetensors')}, indent=2) + '\n')


if __name__ == '__main__':
    main()
