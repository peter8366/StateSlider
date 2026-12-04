"""Convert GroupSlide-3D renders (synth/render, exact per-pixel edit-state maps) into student training cases.

For every finished (object, edit) of <renders>/<obj>/<edit>/v{k}_s{SSS}_{rgb,state,mask}.png:
  src  (3,N,C)   latents of the s=0 renders, tgt (3,5,N,C) latents at s = 0,.25,.5,.75,1 (fp16)
  smap (3,5,N)   exact edit state averaged over each 16x16-pixel token (0 off the object), tmask (3,N)
  prompt / text  instruction for the edit family (noun 'object'); embeddings cached in <out>/_text/<sha1>.pt
Re-run safely: finished cases are skipped; files are written atomically. Loops when --loop is given.
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'pylib'))
from gs.klein import VAE, encode_texts, pack

EDITS = {'gold': 'Make the object look like it is made of polished gold.', 'blue': 'Change the color of the object to bright blue.',
         'aged': 'Make the object look old, heavily worn and weathered.', 'moss': 'Cover the object with green moss.',
         'burn': 'Make the object look burnt and charred.', 'frost': 'Cover the object with frost.'}   # multi-stage (train renders)
EDITS_V2 = {  # GroupSlide-3D v2 training families (11-11; every v1 family is a test family of v2)
    'red': 'Change the color of the object to bright red.', 'chrome': 'Make the object look like it is made of polished chrome.',
    'dust': 'Cover the object with a thick layer of dust.', 'mud': 'Cover the object with mud that dries and cracks.',
    'ivy': 'Cover the object with climbing ivy.', 'mold': 'Make the object rot and grow mold.',
    'heat': 'Heat the object until it glows red-hot.', 'choco': 'Pour melted chocolate over the object.',
    'polka': 'Cover the object with red polka dots.', 'salt': 'Cover the object with white salt crystals.'}
S = [0, 25, 50, 75, 100]


def h(s): return hashlib.sha1(s.encode()).hexdigest()[:16]


def save_atomic(obj, path):
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp'); torch.save(obj, tmp); os.replace(tmp, path)


def tokens16(path):
    a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535.
    if a.ndim == 3: a = a[..., 0]
    return F.avg_pool2d(torch.from_numpy(a)[None, None], 16)[0, 0].flatten()          # (1024,)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--renders', default=str(Path(os.environ.get("STATESLIDER_DATA", "data")) / 'groupslide3d/train'))
    ap.add_argument('--out', default=str(Path(os.environ.get("STATESLIDER_DATA", "data")) / 'gs_render_cases')); ap.add_argument('--loop', action='store_true')
    ap.add_argument('--memfrac', type=float, default=0.4)
    ap.add_argument('--v2', action='store_true', help='the GroupSlide-3D v2 training families (EDITS_V2) instead of v1')
    ap.add_argument('--shard', default='0/1', help='i/n: only objects with index %% n == i (several GPU workers)')
    ap.add_argument('--sleep', type=int, default=1800); ap.add_argument('--text_device', default='cuda', help="cuda | cpu | skip")
    a = ap.parse_args()
    global EDITS
    if a.v2: EDITS = EDITS_V2
    si, sn = map(int, a.shard.split('/'))
    torch.cuda.set_per_process_memory_fraction(a.memfrac)
    out = Path(a.out); (out / '_text').mkdir(parents=True, exist_ok=True)
    missing = [p for p in EDITS.values() if not (out / '_text' / f'{h(p)}.pt').exists()]
    if missing and a.text_device != 'skip':         # skip: latents only (the text cache is written by a later run)
        for p, t in encode_texts(missing, device=a.text_device).items(): save_atomic(dict(prompt=p, **t), out / '_text' / f'{h(p)}.pt')
    vae = VAE()
    while True:
        n = 0
        for i, od in enumerate(sorted(Path(a.renders).glob('*'))):
            if i % sn != si: continue
            if not (od / 'meta.json').exists(): continue                        # object not finished yet
            if a.v2:                                                            # v2: the whole object must be rendered
                try:
                    if 'total_time_s' not in json.load(open(od / 'meta.json')): continue
                except Exception: continue
            for e, prompt in EDITS.items():
                cdir = out / f'{od.name}__{e}'
                if (cdir / 'case.pt').exists(): continue
                ed = od / e
                files = [ed / f'v{k}_s{s:03d}_{t}.png' for k in range(3) for s in S for t in ('rgb', 'state', 'mask')]
                if not all(f.exists() for f in files): continue
                src = pack(vae.encode([Image.open(ed / f'v{k}_s000_rgb.png').convert('RGB') for k in range(3)]))
                tgt = torch.stack([pack(vae.encode([Image.open(ed / f'v{k}_s{s:03d}_rgb.png').convert('RGB') for s in S])) for k in range(3)])
                smap = torch.stack([torch.stack([tokens16(ed / f'v{k}_s{s:03d}_state.png') for s in S]) for k in range(3)])
                tmask = torch.stack([tokens16(ed / f'v{k}_s000_mask.png') > .5 for k in range(3)])
                cdir.mkdir(parents=True, exist_ok=True)
                save_atomic(dict(case=cdir.name, obj=od.name, edit=e, prompt=prompt, text=h(prompt), src=src.half().cpu(),
                                 tgt=tgt.half().cpu(), smap=smap.half(), tmask=tmask, s=[x / 100 for x in S]), cdir / 'case.pt')
                n += 1
        print(time.strftime('%H:%M'), 'new render cases', n, 'total', len(list(out.glob('*/case.pt'))), flush=True)
        if not a.loop: break
        time.sleep(a.sleep)


if __name__ == '__main__':
    main()
