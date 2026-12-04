"""Generate all methods for benchmark cases on one GPU.

Methods (same backbone/seed/steps/guidance; output strengths u = 0, .25, .5, .75, 1):
  indep     : identity-origin slider, uniform s=u, independent per view (no preservation)
  pr        : colleague-style per-view perceptual reparam + object-region latent preservation
  ours_nogsc: preservation + shared group arc-length reparam (no consensus)
  ours      : preservation + Group-Strength Consensus + shared group arc-length reparam
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
import os
if os.environ.get("GS_MEMFRAC"): torch.cuda.set_per_process_memory_fraction(float(os.environ["GS_MEMFRAC"]))
import torch.nn.functional as F
from PIL import Image
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'pylib'))
from gs.klein import Klein, VAE, encode_texts, pack, unpack
from gs.corr import Features, token_mask, mutual_matches
from gs.sampler import SyncSampler

BENCH = ROOT / 'data/bench'
IDENT = 'Keep the image exactly the same without any changes.'
U = [0., .25, .5, .75, 1.]
P = [0., .15, .3, .55, 1.]  # pilot grid for perceptual calibration (dense at low s)
CFG = dict(steps=20, g=1.5, seed=0, dilate=0.04, min_sim=0.45, mutual_frac=0.5)
TRANSFER = ('Image 1 shows an object that also appears in images 2 and 3 from other viewpoints. Make the object in '
            'image 1 have exactly the same colors, material, texture and degree of change as in images 2 and 3, while keeping '
            'the viewpoint, shape, pose and background of image 1 unchanged.')
MUT = (' Image 1 is the photo to edit. Images 2 and 3 show the same object from other viewpoints at the same stage '
       'of this edit; keep the viewpoint, pose and composition of image 1, and make the edited appearance of the object '
       'consistent with images 2 and 3.')


def load_masks(gdir, V, dilate):
    ms = []
    for i in range(V):
        m = torch.from_numpy(np.asarray(Image.open(gdir / f'm{i}.png').convert('L'), dtype=np.float32) / 255.)[None, None]
        r = max(1, int(dilate * 512))
        m = F.max_pool2d(m, 2 * r + 1, 1, r)                     # dilate
        m = F.avg_pool2d(m, 2 * r + 1, 1, r)                     # soften
        m = F.interpolate(m, (32, 32), mode='area')[0, 0]
        ms.append(m.flatten()[:, None])
    return torch.stack(ms)  # (V,N,1)


def reparam(dist_steps, U_in, targets):
    """dist_steps: (K-1,) consecutive distances along U_in. Return s for target fractions."""
    L = np.concatenate([[0], np.cumsum(np.maximum(dist_steps, 1e-6))])
    L = L / L[-1]
    f = PchipInterpolator(L, np.array(U_in))
    return [float(np.clip(f(t), 0, 1)) for t in targets]


class DS:
    def __init__(self):
        from dreamsim import dreamsim
        self.m, self.pre = dreamsim(pretrained=True, device='cuda', cache_dir=str(ROOT / 'pylib/dreamsim_cache'))

    @torch.no_grad()
    def __call__(self, a, b):
        return float(self.m(self.pre(a).cuda(), self.pre(b).cuda()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='dev'); ap.add_argument('--groups', default='')
    ap.add_argument('--edits', default='aged,gold,blue,moss'); ap.add_argument('--out', default='runs/r1'); ap.add_argument('--ablation', action='store_true')
    a = ap.parse_args()
    meta = json.load(open(BENCH / 'meta.json'))
    meta = [m for m in meta if m['split'] == a.split and (not a.groups or m['id'] in a.groups.split(','))]
    edits = a.edits.split(',')
    out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps(dict(CFG, U=U, P=P, ident=IDENT), indent=1))
    prompts = sorted({m['edits'][e] for m in meta for e in edits} | {m['edits'][e] + MUT for m in meta for e in edits} | {IDENT})
    texts = encode_texts(prompts)
    vae = VAE(); feat = Features('dinov3'); ds = DS()
    km = Klein(); smp = SyncSampler(km, texts, CFG['steps'], CFG['g'])
    G = {}
    for m in meta:
        gdir = BENCH / m['id']
        ims = [Image.open(gdir / f'v{i}.png').convert('RGB') for i in range(3)]
        V = len(ims)
        src = pack(vae.encode(ims)).cuda()
        mask = load_masks(gdir, V, CFG['dilate']).cuda()
        tm = torch.stack([token_mask(Image.open(gdir / f'm{i}.png')) for i in range(V)])
        idx, w = mutual_matches(feat(ims), tm.cuda(), CFG['min_sim'])
        G[m['id']] = (src, mask, (idx.cuda(), w.cuda()), idx)
    for e, m in [(e, m) for e in edits for m in meta]:
        if True:
            src, mask, corr, idx = G[m['id']]; V = src.shape[0]
            cdir = out / m['id'] / e
            if (cdir / 'done.json').exists(): continue
            cdir.mkdir(parents=True, exist_ok=True)
            edit = m['edits'][e]; t0 = time.time(); log = {}
            Uc = torch.tensor(U)[None].expand(V, -1)

            def dec(z):
                return vae.decode(unpack(z.reshape(-1, *z.shape[2:])))

            def save(name, imgs, svals):
                for i in range(V):
                    for k in range(len(U)):
                        imgs[i * len(U) + k].save(cdir / f'{name}_v{i}_u{k}.png')
                log[name] = dict(s=[[float(x) for x in row] for row in svals])

            KP = len(P); Pc = torch.tensor(P)[None].expand(V, -1)

            def steps_dist(imgs):  # (V,KP-1) consecutive DreamSim along the pilot grid
                return np.array([[ds(imgs[i * KP + k], imgs[i * KP + k + 1]) for k in range(KP - 1)]
                                 for i in range(V)])

            def assemble(imA, imB):
                o = []
                for i in range(V):
                    o += [imA[i * KP]] + imB[i * 3:(i + 1) * 3] + [imA[i * KP + KP - 1]]
                return o

            # indep
            z, _ = smp.run(src, Uc, edit, IDENT, CFG['seed'])
            save('indep', dec(z), Uc.tolist())
            # pass A with preservation (shared by pr and ours_nogsc)
            zA, _ = smp.run(src, Pc, edit, IDENT, CFG['seed'], mask=mask)
            imA = dec(zA); dA = steps_dist(imA)
            # pr: per-view reparam (colleague-style, independent per image)
            Spr = torch.tensor([[0.] + reparam(dA[i], P, U[1:-1]) + [1.] for i in range(V)])
            zB, _ = smp.run(src, Spr[:, 1:-1], edit, IDENT, CFG['seed'], mask=mask)
            save('pr', assemble(imA, dec(zB)), Spr.tolist())
            if a.ablation:  # ours_nomutual: shared group reparam without mutual referencing
                sg = [0.] + reparam(dA.sum(0), P, U[1:-1]) + [1.]
                Sg = torch.tensor(sg)[None].expand(V, -1)
                zB, _ = smp.run(src, Sg[:, 1:-1], edit, IDENT, CFG['seed'], mask=mask)
                save('ours_nomutual', assemble(imA, dec(zB)), Sg.tolist())
            so = [0.]
            if not os.environ.get('GS_SKIP_OURS'):
              # ours: pass A with GSC (records full-strength fields), group reparam, pass B with GSC + ray prior
              kw = dict(mask=mask, mutual=edit + MUT, mutual_frac=CFG['mutual_frac'])
              zA2, _ = smp.run(src, Pc, edit, IDENT, CFG['seed'], **kw)
              imA2 = dec(zA2); dA2 = steps_dist(imA2)
              so = [0.] + reparam(dA2.sum(0), P, U[1:-1]) + [1.]
              So = torch.tensor(so)[None].expand(V, -1)
              zB2, _ = smp.run(src, So[:, 1:-1], edit, IDENT, CFG['seed'], **kw)
              save('ours', assemble(imA2, dec(zB2)), So.tolist())
              log['passA_dreamsim_steps'] = dict(pres=dA.tolist(), ours=dA2.tolist())
            log['seconds'] = time.time() - t0
            log['n_corr'] = int((idx >= 0).sum())
            (cdir / 'done.json').write_text(json.dumps(log, indent=1))
            print(m['id'], e, f'{log["seconds"]:.0f}s', 's_group', [round(x, 3) for x in so], flush=True)


if __name__ == '__main__':
    main()
