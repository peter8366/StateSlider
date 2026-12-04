"""Endpoint-only evaluation (u=1) so that group-editing methods without a strength control (Edicho, Match-and-Fuse,
GroupEditing) can be compared with slider methods on the same cases. Same backbones as evaluate.py.

  CLIP-T(1), CLIP-dir(1) : edit alignment of Y_i(1)                                   (higher=better)
  BG-LPIPS(1)            : LPIPS outside the dilated object mask vs source             (lower=better)
  MatchSim(1)            : DINOv2 feature similarity of Y_i(1), Y_j(1) on source correspondences (group consistency)
  dE(1)                  : endpoint colour spread, mean_i ||Lab_i - mean_j Lab_j|| of the object region (CIELAB dE, lower=better)
  MUSIQ(1), CLIPIQA(1)   : no-reference image quality                                   (higher=better)

usage: eval_endpoint.py --runs pr=runs/c2_gpp2,gpp2=runs/c2_gpp2,edicho=runs/ext_group --out runs/endpoint.json
"""
import argparse, json
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from skimage.color import rgb2lab
import torchvision.transforms.functional as TF
from evaluate import Evaluator, bg_mask, BENCH, TARGET, ROOT
from gs.corr import token_mask, mutual_matches

KEYS = ['CLIP-T(1)', 'CLIP-dir(1)', 'BG-LPIPS(1)', 'MatchSim(1)', 'dE(1)', 'MUSIQ(1)', 'CLIPIQA(1)']


@torch.no_grad()
def case(E, gdir, noun, edit, Y, src, idx):
    V = 3
    tgt, srct = E.ctxt([TARGET[edit].format(o=noun), f'a photo of a {noun}'])
    tdir = F.normalize(tgt - srct, dim=0)
    ce, cs = E.cimg(Y), E.cimg(src)
    r = {'CLIP-T(1)': float((ce @ tgt).mean()), 'CLIP-dir(1)': float((F.normalize(ce - cs, dim=-1) @ tdir).mean())}
    r['BG-LPIPS(1)'] = float(np.mean([E.lpips(src[i], Y[i], bg_mask(gdir, i)) for i in range(V)]))
    Fd = E.dino(Y).reshape(V, 1024, -1)
    vals = []
    for i in range(V):
        for j in range(V):
            if i == j: continue
            ok = idx[i, j] >= 0
            if ok.sum() < 5: continue
            vals.append(float((Fd[i][ok] * Fd[j][idx[i, j][ok]]).sum(-1).mean()))
    r['MatchSim(1)'] = float(np.mean(vals)) if vals else np.nan
    lab = []
    for i in range(V):
        om = np.asarray(Image.open(gdir / f'm{i}.png').convert('L').resize(Y[i].size)) > 127
        lab.append(rgb2lab(np.asarray(Y[i], dtype=np.float64) / 255.)[om].mean(0))
    lab = np.array(lab)
    r['dE(1)'] = float(np.linalg.norm(lab - lab.mean(0), axis=-1).mean())
    for n, m in E.iqa.items():
        r[n.upper() + '(1)'] = float(np.mean([float(m(TF.to_tensor(y)[None].cuda())) for y in Y]))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True); ap.add_argument('--out', required=True); ap.add_argument('--split', default='dev')
    a = ap.parse_args()
    runs = [kv.split('=') for kv in a.runs.split(',')]
    meta = {m['id']: m for m in json.load(open(BENCH / 'meta.json')) if m['split'] == a.split}
    E = Evaluator(); rows = []
    for gid, m in sorted(meta.items()):
        gdir = BENCH / gid
        src = [Image.open(gdir / f'v{i}.png').convert('RGB').resize((512, 512)) for i in range(3)]
        tm = torch.stack([token_mask(Image.open(gdir / f'm{i}.png')) for i in range(3)]).cuda()
        idx, _ = mutual_matches(E.dino(src), tm, 0.45); idx = idx.cuda()
        for e in ['aged', 'gold', 'blue', 'moss']:
            for meth, d in runs:
                cdir = ROOT / d / gid / e
                fs = [cdir / f'{meth}_v{i}_u4.png' for i in range(3)]
                if not all(f.exists() for f in fs): continue
                Y = [Image.open(f).convert('RGB').resize((512, 512)) for f in fs]
                rows.append(dict(group=gid, edit=e, method=meth, **case(E, gdir, m['noun'], e, Y, src, idx)))
        print(gid, flush=True)
    (ROOT / a.out).write_text(json.dumps(rows, indent=1))
    print('method       n  ' + ' '.join(f'{k:>11}' for k in KEYS))
    for meth, _ in runs:
        rr = [r for r in rows if r['method'] == meth]
        if rr: print(f'{meth:12s}{len(rr):3d} ' + ' '.join(f'{np.nanmean([r[k] for r in rr]):11.4f}' for k in KEYS))


if __name__ == '__main__':
    main()
