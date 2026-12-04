"""Build GroupSlider benchmark: object-centred 512 crops, SAM masks, group splits.

Selection rule (fixed before any generation): rigid/semi-rigid single-object concepts from
CustomConcept101 + DreamBooth; persons, pets and scenes are excluded (instructions target
object appearance). Views: first 3 images (sorted name) whose detection score >= 0.35 and whose
box covers 4%..90% of the image.
"""
import json, sys
import os
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, SamModel, SamProcessor

ROOT = Path(__file__).parent
CC = Path(os.environ.get("STATESLIDER_DATA", "data")) / 'customconcept101/extracted/benchmark_dataset'
DB = Path(os.environ.get("STATESLIDER_DATA", "data")) / 'dreambooth_official/dataset'
OUT = ROOT / 'data/bench'

# (source, folder, object noun used in prompts)
GROUPS = [
    # development (includes concepts seen in earlier project experiments)
    ('cc', 'things_headphone1', 'headphones', 'dev'), ('cc', 'wearable_jacket1', 'jacket', 'dev'),
    ('db', 'backpack', 'backpack', 'dev'), ('db', 'teapot', 'teapot', 'dev'),
    ('cc', 'furniture_chair1', 'chair', 'dev'), ('cc', 'transport_car1', 'car', 'dev'),
    # test
    ('cc', 'actionfigure_1', 'action figure', 'test'), ('cc', 'decoritems_lamp1', 'lamp', 'test'),
    ('cc', 'decoritems_vase2', 'vase', 'test'), ('cc', 'decoritems_woodenpot', 'pot', 'test'),
    ('cc', 'dish_1', 'dish', 'test'), ('cc', 'furniture_chair2', 'chair', 'test'),
    ('cc', 'furniture_sofa1', 'sofa', 'test'), ('cc', 'furniture_table1', 'table', 'test'),
    ('cc', 'instrument_music1', 'guitar', 'test'), ('cc', 'luggage_backpack1', 'backpack', 'test'),
    ('cc', 'luggage_purse1', 'purse', 'test'), ('cc', 'luggage_purse4', 'handbag', 'test'),
    ('cc', 'plushie_teddybear', 'teddy bear', 'test'), ('cc', 'things_bottle1', 'bottle', 'test'),
    ('cc', 'things_cup2', 'cup', 'test'), ('cc', 'things_helmet', 'helmet', 'test'),
    ('cc', 'things_headphone2', 'headphones', 'test'), ('cc', 'toy_gnome', 'garden gnome', 'test'),
    ('cc', 'transport_car3', 'car', 'test'), ('cc', 'transport_motorbike1', 'motorbike', 'test'),
    ('cc', 'wearable_jacket2', 'jacket', 'test'), ('cc', 'wearable_shoes1', 'shoe', 'test'),
    ('db', 'clock', 'clock', 'test'), ('db', 'can', 'can', 'test'), ('db', 'vase', 'vase', 'test'),
    ('db', 'fancy_boot', 'boot', 'test'), ('db', 'robot_toy', 'robot toy', 'test'),
    ('db', 'rc_car', 'toy car', 'test'), ('db', 'duck_toy', 'rubber duck toy', 'test'),
    ('db', 'colorful_sneaker', 'sneaker', 'test'),
]
EDITS = {
    'aged': 'Make the {o} look old, heavily worn and weathered.',
    'gold': 'Make the {o} look like it is made of polished gold.',
    'blue': 'Change the color of the {o} to bright blue.',
    'moss': 'Cover the {o} with green moss.',
}
NV = 3


def square_crop(im, box, margin=0.18):
    W, H = im.size
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(x1 - x0, y1 - y0) * (1 + 2 * margin)
    side = min(side, W, H)
    left = int(round(min(max(cx - side / 2, 0), W - side)))
    top = int(round(min(max(cy - side / 2, 0), H - side)))
    s = int(round(side))
    return im.crop((left, top, left + s, top + s)).resize((512, 512), Image.LANCZOS)


def main():
    dev = 'cuda'
    proc = AutoProcessor.from_pretrained('IDEA-Research/grounding-dino-base')
    det = AutoModelForZeroShotObjectDetection.from_pretrained('IDEA-Research/grounding-dino-base').to(dev).eval()
    sproc = SamProcessor.from_pretrained('facebook/sam-vit-base')
    sam = SamModel.from_pretrained('facebook/sam-vit-base').to(dev).eval()

    def detect(im, noun):
        inp = proc(images=im, text=f'a {noun}.', return_tensors='pt').to(dev)
        with torch.no_grad():
            o = det(**inp)
        r = proc.post_process_grounded_object_detection(o, inp.input_ids, threshold=0.3, text_threshold=0.25,
                                                        target_sizes=[im.size[::-1]])[0]
        if len(r['scores']) == 0: return None, 0.
        k = int(r['scores'].argmax())
        return r['boxes'][k].tolist(), float(r['scores'][k])

    def segment(im, box):
        inp = sproc(im, input_boxes=[[box]], return_tensors='pt').to(dev)
        with torch.no_grad():
            o = sam(**inp, multimask_output=True)
        m = sproc.image_processor.post_process_masks(o.pred_masks.cpu(), inp['original_sizes'].cpu(),
                                                     inp['reshaped_input_sizes'].cpu())[0][0]
        k = int(o.iou_scores[0, 0].argmax())
        return m[k].numpy()

    meta = []
    for src, folder, noun, split in GROUPS:
        d = (CC if src == 'cc' else DB) / folder
        files = sorted([p for p in d.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png')])
        views = []
        for p in files:
            im = ImageOps.exif_transpose(Image.open(p)).convert('RGB')
            if max(im.size) > 1600: im.thumbnail((1600, 1600))
            box, sc = detect(im, noun)
            if box is None or sc < 0.35: continue
            area = (box[2] - box[0]) * (box[3] - box[1]) / (im.size[0] * im.size[1])
            if not 0.04 <= area <= 0.9: continue
            crop = square_crop(im, box)
            box2, _ = detect(crop, noun)
            if box2 is None: continue
            mask = segment(crop, box2)
            if mask.mean() < 0.05: continue
            views.append((p, crop, mask, sc))
            if len(views) == NV: break
        if len(views) < NV:
            print('SKIP', folder, len(views), flush=True); continue
        gid = f'{src}_{folder}'
        g = OUT / gid; g.mkdir(parents=True, exist_ok=True)
        vs = []
        for i, (p, crop, mask, sc) in enumerate(views):
            crop.save(g / f'v{i}.png')
            Image.fromarray((mask * 255).astype(np.uint8)).save(g / f'm{i}.png')
            vs.append(dict(file=str(p), score=sc, mask_frac=float(mask.mean())))
        meta.append(dict(id=gid, noun=noun, split=split, views=vs,
                         edits={k: v.format(o=noun) for k, v in EDITS.items()}))
        print('OK', gid, [round(v['score'], 2) for v in vs], flush=True)
    (OUT / 'meta.json').write_text(json.dumps(meta, indent=1))
    print(len(meta), 'groups;', sum(m['split'] == 'test' for m in meta), 'test')


if __name__ == '__main__':
    main()
