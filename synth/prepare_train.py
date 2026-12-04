"""Training photo groups for the trained group slider (disjoint from data/bench: no benchmark concept is used).

Same preprocessing as prepare_data.py (Grounding-DINO box -> object-centred 512 crop -> SAM mask), but every valid view
of a concept is kept and split into disjoint groups of 3 (views 0-2, 3-5, ...). Persons, pets and scenes are excluded.
Output: data/train_groups/<gid>/v{0,1,2}.png, m{0,1,2}.png and data/train_groups/meta.json.
"""
import json, sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, SamModel, SamProcessor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prepare_data import square_crop, GROUPS as BENCH_GROUPS, CC, DB

OUT = ROOT / 'data/train_groups'
NV, MAXV = 3, 12
CONCEPTS = [  # (source, folder, noun)
    ('cc', 'actionfigure_2', 'action figure'), ('cc', 'actionfigure_3', 'action figure'),
    ('cc', 'decoritems_houseplant1', 'potted plant'), ('cc', 'decoritems_houseplant2', 'potted plant'),
    ('cc', 'decoritems_houseplant3', 'potted plant'), ('cc', 'dish_2', 'dish'), ('cc', 'flower_1', 'flower'),
    ('cc', 'flower_2', 'flower'), ('cc', 'furniture_chair3', 'chair'), ('cc', 'furniture_sofa2', 'sofa'),
    ('cc', 'instrument_1', 'musical instrument'), ('cc', 'instrument_music2', 'musical instrument'),
    ('cc', 'instrument_music3', 'musical instrument'), ('cc', 'jewelry_earring', 'earring'), ('cc', 'jewelry_ring', 'ring'),
    ('cc', 'luggage_purse2', 'purse'), ('cc', 'luggage_purse3', 'purse'), ('cc', 'plushie_2', 'plush toy'),
    ('cc', 'plushie_bunny', 'bunny plush toy'), ('cc', 'plushie_cow', 'cow plush toy'), ('cc', 'plushie_dice', 'plush dice'),
    ('cc', 'plushie_happysad', 'plush toy'), ('cc', 'plushie_lobster', 'lobster plush toy'),
    ('cc', 'plushie_panda', 'panda plush toy'), ('cc', 'plushie_penguin', 'penguin plush toy'), ('cc', 'plushie_pink', 'plush toy'),
    ('cc', 'plushie_sadangry', 'plush toy'), ('cc', 'plushie_tortoise', 'tortoise plush toy'),
    ('cc', 'plushie_unicorn', 'unicorn plush toy'), ('cc', 'things_book', 'book'), ('cc', 'things_book2', 'book'),
    ('cc', 'things_corkscrew', 'corkscrew'), ('cc', 'things_cup1', 'cup'), ('cc', 'things_cup3', 'cup'),
    ('cc', 'things_keychain1', 'keychain'), ('cc', 'toy_bear', 'toy bear'), ('cc', 'toy_pikachu1', 'toy figure'),
    ('cc', 'toy_tablechair', 'toy chair'), ('cc', 'toy_unicorn', 'unicorn toy'), ('cc', 'transport_bike', 'bicycle'),
    ('cc', 'transport_car2', 'car'), ('cc', 'transport_car4', 'car'), ('cc', 'transport_car5', 'car'),
    ('cc', 'transport_car6', 'car'), ('cc', 'transport_car7', 'car'), ('cc', 'transport_car8', 'car'),
    ('cc', 'transport_car9', 'car'), ('cc', 'transport_car10', 'car'), ('cc', 'transport_car11', 'car'),
    ('cc', 'transport_tank', 'tank'), ('cc', 'wearable_glasses', 'glasses'), ('cc', 'wearable_shoes2', 'shoe'),
    ('cc', 'wearable_sunglasses1', 'sunglasses'), ('cc', 'wearable_sunglasses2', 'sunglasses'),
    ('db', 'backpack_dog', 'backpack'), ('db', 'bear_plushie', 'teddy bear'), ('db', 'berry_bowl', 'bowl'),
    ('db', 'candle', 'candle'), ('db', 'grey_sloth_plushie', 'sloth plush toy'), ('db', 'monster_toy', 'monster toy'),
    ('db', 'pink_sunglasses', 'sunglasses'), ('db', 'poop_emoji', 'toy'), ('db', 'red_cartoon', 'cartoon figure'),
    ('db', 'shiny_sneaker', 'sneaker'), ('db', 'wolf_plushie', 'wolf plush toy'),
]
assert not {(s, f) for s, f, _ in CONCEPTS} & {(g[0], g[1]) for g in BENCH_GROUPS}, 'benchmark concept leaked into training'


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
        return m[int(o.iou_scores[0, 0].argmax())].numpy()

    meta = []
    for src, folder, noun in CONCEPTS:
        d = (CC if src == 'cc' else DB) / folder
        if not d.exists():
            print('MISSING', folder, flush=True); continue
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
            if len(views) == MAXV: break
        ng = len(views) // NV
        for k in range(ng):
            gid = f'{src}_{folder}_g{k}'
            g = OUT / gid; g.mkdir(parents=True, exist_ok=True)
            vs = []
            for i, (p, crop, mask, sc) in enumerate(views[k * NV:(k + 1) * NV]):
                crop.save(g / f'v{i}.png')
                Image.fromarray((mask * 255).astype(np.uint8)).save(g / f'm{i}.png')
                vs.append(dict(file=str(p), score=sc, mask_frac=float(mask.mean())))
            meta.append(dict(id=gid, concept=folder, noun=noun, views=vs))
        print('OK' if ng else 'SKIP', folder, len(views), 'views ->', ng, 'groups', flush=True)
    (OUT / 'meta.json').write_text(json.dumps(meta, indent=1))
    print(len(meta), 'training groups from', len({m['concept'] for m in meta}), 'concepts', flush=True)


if __name__ == '__main__':
    main()
