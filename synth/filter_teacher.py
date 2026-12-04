"""Score every teacher case so that bad ones can be excluded from student training.
Per case (endpoints decoded from the stored latents):
  clip_dir  mean over views of the CLIP-direction similarity of (endpoint - source) object crops to (target text - source text)
  dE        cross-view spread of the object's mean Lab colour at u=1 (lower = consistent endpoints)
  matchsim  DINOv2 similarity of the endpoints at mutual source correspondences (higher = consistent)
  mono      fraction of views whose measured progress is non-decreasing over the 9 levels
Writes <data>/scores.json; keep = clip_dir >= q20 of all cases AND dE <= q80 AND mono == 1 (recomputed by the trainer).
"""
import glob, json, os, sys
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image
from skimage.color import rgb2lab
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'pylib'))
from evaluate import Evaluator
from gs.klein import VAE, unpack
from gs.corr import token_mask, mutual_matches

data = Path(sys.argv[1] if len(sys.argv) > 1 else Path(os.environ.get("STATESLIDER_DATA", "data")) / "gs_teacher")
TG = ROOT / 'data/train_groups'
out = data / 'scores.json'
S = json.load(open(out)) if out.exists() else {}
E = Evaluator(); vae = VAE()


def crop(im, m):
    a = np.asarray(m.convert('L').resize(im.size)) > 127; ys, xs = np.nonzero(a)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max(); p = 12
    return im.crop((max(0, x0 - p), max(0, y0 - p), min(im.size[0], x1 + p), min(im.size[1], y1 + p))).resize((224, 224))


for f in sorted(glob.glob(f'{data}/*/case.pt')):
    cid = Path(f).parent.name
    if cid in S and 'dE_src' in S[cid]: continue
    c = torch.load(f, map_location='cpu', weights_only=False)
    g = TG / c['group']
    src = [Image.open(g / f'v{i}.png').convert('RGB') for i in range(3)]
    ms = [Image.open(g / f'm{i}.png') for i in range(3)]
    end = vae.decode(unpack(c['end'].float().cuda()))
    t, s = E.ctxt([c['prompt'], f"a photo of a {c['noun']}"])
    tdir = F.normalize(t - s, dim=0)
    ce = E.cimg([crop(end[i], ms[i]) for i in range(3)]); cs = E.cimg([crop(src[i], ms[i]) for i in range(3)])
    clip_dir = float((F.normalize(ce - cs, dim=-1) @ tdir).mean())
    def spread(ims):
        lab = np.array([rgb2lab(np.asarray(ims[i].resize((512, 512)), dtype=np.float64) / 255.)[np.asarray(ms[i].convert('L').resize((512, 512))) > 127].mean(0) for i in range(3)])
        return float(np.linalg.norm(lab - lab.mean(0), axis=-1).mean())
    dE = spread(end); dE_src = spread(src)                                 # lighting differs across photos: compare to source
    tm = torch.stack([token_mask(m) for m in ms]).cuda()
    idx, _ = mutual_matches(E.dino(src), tm, 0.45)
    Fd = E.dino(end).reshape(3, 1024, -1); vals = []
    for i in range(3):
        for j in range(3):
            if i == j: continue
            ok = idx[i, j] >= 0
            if ok.sum() >= 5: vals.append(float((Fd[i][ok.cuda()] * Fd[j][idx[i, j][ok].cuda()]).sum(-1).mean()))
    p = c['p'].numpy()
    S[cid] = dict(prompt=c['prompt'], clip_dir=clip_dir, dE=dE, dE_src=dE_src, matchsim=float(np.mean(vals)) if vals else None,
                  mono=float(np.mean([(np.diff(p[i]) >= -0.02).all() for i in range(3)])))
    out.write_text(json.dumps(S, indent=1))
print(len(S), 'scored')
