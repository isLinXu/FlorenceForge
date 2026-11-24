"""Freeze an explicit routing set, COCO subset, and synthetic OCR images."""
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from docs.cases.coco_traffic_lights.run import read_lines, sha, write_lines

HERE = Path(__file__).resolve().parent
COCO = Path('/comp_robot/home/xu.lin/public_data/coco2017')
traffic = [r for r in read_lines(HERE.parent/'coco_traffic_lights/cohort.jsonl') if r['split']=='holdout']
cohort = sorted([r for r in traffic if r['target_boxes']], key=lambda x:x['id'])[:16]
cohort += sorted([r for r in traffic if not r['target_boxes']], key=lambda x:x['id'])[:16]
for r in cohort:
    if sha(COCO/r['image']) != r['image_sha256']:
        raise ValueError('image hash mismatch')
write_lines(HERE/'coco.jsonl', sorted(cohort, key=lambda x:x['id']))
samples = ['STOP 25', 'EXIT 12', 'CAFE OPEN', 'ROOM 315', 'PARKING 8', 'BUS 42',
           'SALE 50', 'NORTH 7', 'GATE 4', 'HELLO WORLD', 'OPEN 9 TO 5', 'NO ENTRY',
           'ROAD 66', 'SPEED 30', 'HOTEL 123', 'PLATFORM 2']
font_path = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
font = ImageFont.truetype(str(font_path), 42)
dest=HERE/'ocr_images'
dest.mkdir(exist_ok=True)
ocr=[]
for i, text in enumerate(samples):
    im=Image.new('RGB',(512,120),'white')
    ImageDraw.Draw(im).text((20,30),text,font=font,fill='black')
    path=dest/f'{i:02d}.png'
    im.save(path)
    ocr.append({'id':i, 'image':str(path.relative_to(HERE)), 'image_sha256':sha(path), 'reference':text})
write_lines(HERE/'ocr.jsonl',ocr)
(HERE/'provenance.json').write_text(json.dumps({
    'model':'microsoft/Florence-2-base-ft',
    'model_provenance':'../coco_traffic_lights/provenance.json',
    'sampling':'COCO 2017 val existing project holdout: 16 positive and 16 negative traffic-light images, each sorted by ID; other COCO tasks use first 16 by ID. These samples have previously been evaluated.',
    'ocr':'16 generated clean English text images; DejaVu Sans 42, black on white; not representative of real-world OCR.',
    'ocr_font_sha256':sha(font_path),
    'coco_instance_sha256':sha(COCO/'annotations/instances_val2017.json'),
    'coco_caption_sha256':sha(COCO/'annotations/captions_val2017.json'),
    'coco_manifest_sha256':sha(HERE/'coco.jsonl'), 'ocr_manifest_sha256':sha(HERE/'ocr.jsonl'),
    'routes_sha256':sha(HERE/'routes.jsonl')},indent=2)+'\n')
print('cohort',len(cohort),'ocr',len(ocr))
