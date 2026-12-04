"""Metrics of the baseline papers (user 11-13: every metric family used by two or more of them), for any layout
<layout>/<group>/<edit>/<tag>_v{k}_u{K}.png with u_K in {0, .25, .5, .75, 1} and the source photos <bench>/<group>/v{k}.png,
m{k}.png. CLIP ViT-B/32 everywhere (ViT-L/14 could not be downloaded here), DreamSim (ensemble), DINOv3 / DINOv2, LPIPS.
  CLIP-T(1)        CLIP image-text similarity of Y_i(1) with the target text           Edicho TA, GroupEditing, Match-and-Fuse, FlowSlider
  Extrap           max over u > 0 of the same similarity                                SliderEdit, LOCI
  CLIP-dir(u)      cos(f(Y_i(u)) - f(X_i), f(target) - f(source)); reported at u = 1,   Kontinuous Kontext, FlowSlider
                   the mean over u > 0, and KK's strength-normalised mean of dir(u)/u
  EC(u)            mean pairwise CLIP image-image cosine of the three Y_i(u)            Edicho EC, GroupEditing (Custom Diffusion's
                   (u = 1 = Edicho's EC; u = .25 .5 .75 = EC@u; u = 0 = the sources)    image alignment, the only definition cited)
  MatchSim(u)      Match-and-Fuse DINO-MatchSim: nearest-neighbour DINOv3 patch matches between the background-removed sources,
                   cosine of the outputs' DINOv3 features at the matched locations, mean over pairs S, exp((S - 1) / 0.6)
  dsmooth          KK triangle deficit: (d01 + d12 - d02) / d02 on [X, Y(.25), ..., Y(1)], DreamSim distance, max over triplets
  Smooth           FlowSlider: the same on the edited images only, LPIPS distance
  Mono             FlowSlider: fraction of consecutive edited steps where CLIP-T and DreamSim(X, Y) both do not decrease
  DreamSim         FlowSlider: DreamSim distance between the source and the output, mean over u > 0 (and at u = 1)
  Dis-*            SliderEdit / LOCI disentanglement: LPIPS (alex, vgg) and DINOv2 distance between source and output, mean over
                   u > 0; full image (as defined) and background only (outside the dilated object mask)
Per case one JSON row; aggregation in report scripts. Usage:
  extra_metrics.py --layout runs/gso_gs2 --bench data/gs2_test --tags edxf,... --edits aged,... --groups_file <txt> --shard i/n --out <json>"""
import argparse, json, sys, os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'pylib'))
from gs.corr import Features, token_mask

TARGET = {'aged': 'a photo of an old, heavily worn and weathered {o}', 'patina': 'a photo of a {o} covered with green copper patina',
          'peel': 'a photo of a {o} with cracked and peeling paint', 'wet': 'a photo of a soaking wet {o}',
          'stone': 'a photo of a {o} made of stone', 'gold': 'a photo of a {o} made of polished gold',
          'blue': 'a photo of a bright blue {o}', 'moss': 'a photo of a {o} covered with green moss',
          'burn': 'a photo of a burnt and charred {o}', 'frost': 'a photo of a {o} covered with frost',
          'snow': 'a photo of a {o} covered with fresh snow', 'soot': 'a photo of a {o} covered with black soot',
          'flowers': 'a photo of a {o} covered with blooming flowers', 'sunbleach': 'a photo of a sun-bleached and faded {o}',
          'wood': 'a photo of a {o} made of carved wood', 'copper': 'a photo of a {o} made of copper',
          'graffiti': 'a photo of a {o} covered with colorful graffiti', 'honey': 'a photo of a {o} covered with golden honey',
          'neon': 'a photo of a {o} glowing bright neon pink', 'marble': 'a photo of a {o} made of white marble',
          # 11-14 user prompts (data/gs2/prompts_user.json)
          'choco_tl': 'a photo of a {o} covered in melted dark chocolate', 'ivy_up': 'a photo of a {o} covered with climbing ivy',
          'heat_up': 'a photo of a red-hot glowing {o}'}
U = [0.0, 0.25, 0.5, 0.75, 1.0]


class Models:
    def __init__(self, vgg=True):
        import clip, lpips
        from dreamsim import dreamsim
        self.clip, self.cpre = clip.load('ViT-B/32', device='cuda'); self.tok = clip.tokenize
        self.ds, self.dpre = dreamsim(pretrained=True, device='cuda', cache_dir=str(ROOT / 'pylib/dreamsim_cache'))
        self.lpa = lpips.LPIPS(net='alex', spatial=True, verbose=False).cuda()
        self.lpv = lpips.LPIPS(net='vgg', spatial=True, verbose=False).cuda() if vgg else None
        self.d3 = Features('dinov3'); self.d2 = Features('dinov2')

    @torch.no_grad()
    def cimg(self, ims):
        return F.normalize(self.clip.encode_image(torch.stack([self.cpre(im) for im in ims]).cuda()).float(), dim=-1)

    @torch.no_grad()
    def ctxt(self, ts):
        return F.normalize(self.clip.encode_text(self.tok(ts).cuda()).float(), dim=-1)

    @torch.no_grad()
    def dsem(self, ims):
        return F.normalize(torch.cat([self.ds.embed(self.dpre(im).cuda()) for im in ims]).float(), dim=-1)

    @torch.no_grad()
    def lpmaps(self, net, A, B):
        """batched spatial LPIPS maps (n, H, W) between image lists A and B"""
        t = lambda L: torch.stack([torch.from_numpy(np.asarray(x, dtype=np.float32) / 127.5 - 1).permute(2, 0, 1) for x in L]).cuda()
        return net(t(A), t(B))[:, 0]


def bg_mask(gdir, i, size, dilate=0.06):
    m = torch.from_numpy(np.asarray(Image.open(gdir / f'm{i}.png').convert('L').resize(size), dtype=np.float32) / 255.)[None, None]
    r = int(dilate * size[0]); m = F.max_pool2d(m, 2 * r + 1, 1, r)
    return (1 - m[0, 0]).numpy()


def deficit(d, seq):
    """max over consecutive triplets of (d(a,b) + d(b,c) - d(a,c)) / d(a,c)"""
    out = []
    for t in range(len(seq) - 2):
        a, b, c = seq[t], seq[t + 1], seq[t + 2]
        dac = d(a, c)
        out.append((d(a, b) + d(b, c) - dac) / max(dac, 1e-4))
    return float(max(out))


def nn_matches(fs, ms):
    """Match-and-Fuse: nearest-neighbour matches (object tokens of the background-removed sources) i -> j"""
    V = len(fs); M = {}
    for i in range(V):
        for j in range(V):
            if i == j: continue
            ii, jj = ms[i].nonzero().flatten(), ms[j].nonzero().flatten()
            if len(ii) < 5 or len(jj) < 5: continue
            sim = fs[i][ii] @ fs[j][jj].T
            M[(i, j)] = (ii, jj[sim.argmax(1)])
    return M


@torch.no_grad()
def case(E, gdir, noun, edit, cdir, tag, src, txt, M, bgm):
    V = 3
    Y = [[Image.open(cdir / f'{tag}_v{i}_u{k}.png').convert('RGB').resize(src[i].size) for k in range(5)] for i in range(V)]
    tgt, srt = txt
    tdir = F.normalize(tgt - srt, dim=0)
    ce = E.cimg([y for row in Y for y in row]).reshape(V, 5, -1); cs = E.cimg(src)
    r = {}
    ct = ce @ tgt                                                                 # (V, 5) CLIP-T(u)
    r['CLIP-T(1)'] = float(ct[:, 4].mean()); r['Extrap'] = float(ct[:, 1:].max(1)[0].mean())
    cd = F.normalize(ce - cs[:, None], dim=-1) @ tdir                             # (V, 5) CLIP-dir(u)
    r['CLIP-dir(1)'] = float(cd[:, 4].mean()); r['CLIP-dir(avg)'] = float(cd[:, 1:].mean())
    r['CLIP-dir(KK)'] = float((cd[:, 1:] / torch.tensor(U[1:], device=cd.device)).mean())
    for k, u in enumerate(U):
        sims = [float(ce[i, k] @ ce[j, k]) for i in range(V) for j in range(i + 1, V)]
        r[f'EC({u:g})'] = float(np.mean(sims))
    r['EC(src)'] = float(np.mean([float(cs[i] @ cs[j]) for i in range(V) for j in range(i + 1, V)]))
    # Match-and-Fuse DINO-MatchSim at every u
    f3 = E.d3([y for row in Y for y in row]).reshape(V, 5, 1024, -1)
    for k, u in enumerate(U):
        S = [float((f3[i, k][p] * f3[j, k][q]).sum(-1).mean()) for (i, j), (p, q) in M.items()]
        r[f'MatchSim({u:g})'] = float(np.exp((np.mean(S) - 1) / 0.6)) if S else np.nan
    # DreamSim embeddings: KK deficit, FlowSlider DreamSim / Mono
    de = E.dsem([y for row in Y for y in row]).reshape(V, 5, -1); dx = E.dsem(src)
    dsx = 1 - (de * dx[:, None]).sum(-1)                                          # (V, 5) DreamSim(X, Y(u))
    r['DreamSim'] = float(dsx[:, 1:].mean()); r['DreamSim(1)'] = float(dsx[:, 4].mean())
    dsm, sm, mono = [], [], []
    for i in range(V):
        seq = [dx[i]] + [de[i, k] for k in range(1, 5)]
        dsm.append(deficit(lambda a, b: float(1 - (a * b).sum()), seq))
        pr = [(1, 2), (2, 3), (1, 3), (3, 4), (2, 4)]                             # the pairs of FlowSlider's two triplets
        lm = E.lpmaps(E.lpa, [Y[i][a] for a, _ in pr], [Y[i][b] for _, b in pr]).mean((1, 2)).tolist()
        dd = dict(zip(pr, lm))
        sm.append(deficit(lambda a, b: dd[(a, b)], [1, 2, 3, 4]))
        mono += [float(ct[i, k + 1] >= ct[i, k] - 1e-6 and dsx[i, k + 1] >= dsx[i, k] - 1e-6) for k in range(1, 4)]
    r['dsmooth'] = float(np.mean(dsm)); r['Smooth'] = float(np.mean(sm)); r['Mono'] = float(np.mean(mono))
    # SliderEdit / LOCI disentanglement (full image and background only)
    g2 = E.d2([y for row in Y for y in row]).reshape(V, 5, 1024, -1); g2x = E.d2(src)
    la, lv, dn, la_b, lv_b, dn_b = [], [], [], [], [], []
    for i in range(V):
        bt = torch.from_numpy(np.asarray(Image.open(gdir / f'm{i}.png').convert('L').resize((32, 32), 2), dtype=np.float32) < 32).flatten().cuda()
        gx, gxb = F.normalize(g2x[i].mean(0), dim=-1), F.normalize(g2x[i][bt].mean(0), dim=-1) if bt.sum() > 5 else None
        mm = torch.from_numpy(bgm[i]).cuda()
        for net, full, bg in ((E.lpa, la, la_b), (E.lpv, lv, lv_b)):
            if net is None: continue
            m4 = E.lpmaps(net, [src[i]] * 4, Y[i][1:])                            # (4, H, W)
            full += m4.mean((1, 2)).tolist(); bg += ((m4 * mm).sum((1, 2)) / mm.sum().clamp(min=1)).tolist()
        for k in range(1, 5):
            dn.append(float(1 - F.normalize(g2[i, k].mean(0), dim=-1) @ gx))
            if gxb is not None: dn_b.append(float(1 - F.normalize(g2[i, k][bt].mean(0), dim=-1) @ gxb))
    r['Dis-LPIPS-alex'] = float(np.mean(la)); r['Dis-LPIPS-alex-BG'] = float(np.mean(la_b))
    if lv: r['Dis-LPIPS-vgg'] = float(np.mean(lv)); r['Dis-LPIPS-vgg-BG'] = float(np.mean(lv_b))
    r['Dis-DINOv2'] = float(np.mean(dn)); r['Dis-DINOv2-BG'] = float(np.mean(dn_b)) if dn_b else np.nan
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--layout', required=True); ap.add_argument('--bench', required=True)
    ap.add_argument('--tags', required=True); ap.add_argument('--edits', required=True); ap.add_argument('--groups_file', required=True)
    ap.add_argument('--shard', default='0/1'); ap.add_argument('--out', required=True); ap.add_argument('--memfrac', type=float, default=0.12)
    ap.add_argument('--noun', default='', help='override every group noun (GSO: object)'); ap.add_argument('--no_vgg', action='store_true')
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(a.memfrac)
    si, sn = map(int, a.shard.split('/'))
    groups = [g for n, g in enumerate(Path(a.groups_file).read_text().strip().split(',')) if n % sn == si]
    meta = {m['id']: m for m in json.load(open(Path(a.bench) / 'meta.json'))}
    E = Models(vgg=not a.no_vgg); rows = []
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    for g in groups:
        gdir = Path(a.bench) / g; noun = a.noun or meta[g].get('noun', 'object')
        src = [Image.open(gdir / f'v{i}.png').convert('RGB').resize((512, 512)) for i in range(3)]
        tm = [token_mask(Image.open(gdir / f'm{i}.png')) for i in range(3)]
        bgs = []                                                                  # background-removed sources for the matches
        for i in range(3):
            m = np.asarray(Image.open(gdir / f'm{i}.png').convert('L').resize((512, 512)), dtype=np.float32)[..., None] / 255.
            bgs.append(Image.fromarray((np.asarray(src[i], dtype=np.float32) * m + 255 * (1 - m)).astype(np.uint8)))
        f3s = E.d3(bgs); M = nn_matches([f3s[i] for i in range(3)], [t.cuda() for t in tm])
        bgm = [bg_mask(gdir, i, (512, 512)) for i in range(3)]
        for e in a.edits.split(','):
            txt = E.ctxt([TARGET[e].format(o=noun), f'a photo of a {noun}'])
            for tag in a.tags.split(','):
                cdir = Path(a.layout) / g / e
                if not (cdir / f'{tag}_v2_u4.png').exists(): continue
                try:
                    rows.append(dict(group=g, edit=e, method=tag, **case(E, gdir, noun, e, cdir, tag, src, txt, M, bgm)))
                except Exception as ex:
                    print('FAILED', g, e, tag, repr(ex), flush=True)
        print(g, len(rows), flush=True)
        tmp = out.with_suffix('.tmp'); tmp.write_text(json.dumps(rows, indent=1)); os.replace(tmp, out)
    print('EXTRA_DONE', len(rows), flush=True)


if __name__ == '__main__':
    main()
