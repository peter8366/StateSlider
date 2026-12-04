"""COVERAGE-type partial states for surface (growth / pattern) instructions of the real-photo teacher.

Uniform CaT levels realise a fractional state as a cross-dissolve, which contradicts the coverage semantics of the
GroupSlide-3D renders (moss / rust / paint: every point is either covered or not; a fractional token state = partial
coverage inside the token). For every teacher case whose instruction is a surface edit, n BINARY token maps W (covered
fraction c ~ U(.15,.85), blobby noise or noisy fronts, inside the object) are realised with CaT's transport
z = refine(src + W (end - src)) (last steps from sigma ~.545, per-token strength W). Stored in the case as
bwmap (V,n,N) {0,1} and bwlat (V,n,N,C); the trainer uses them with state = W (synth/train_student.py --p_bw).
"""
import argparse, glob, hashlib, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'pylib')); sys.path.insert(0, str(ROOT / 'synth'))
from gs.klein import Klein, encode_texts
from gs.sampler import SyncSampler
from run_bench import IDENT, CFG, load_masks

SURFACE = ['Make the {o} look rusty and corroded.', 'Cover the {o} with snow.', 'Make the {o} look frozen and covered in ice.',
           'Make the {o} look burnt and charred.', 'Cover the {o} with thick dust.', 'Make the {o} look cracked.',
           'Cover the {o} with colorful graffiti.', 'Cover the {o} with red polka dots.', 'Cover the {o} with ivy leaves.',
           'Make the {o} look wet and covered in water droplets.', 'Paint the {o} with rainbow stripes.']   # = gen_teacher.SURFACE
TG = ROOT / 'data/train_groups'
G = 32


def binary_maps(tm, n, rng):
    """tm (V,N) bool object tokens -> (V,n,N) {0,1}: thresholded smooth noise (blobs) or noisy fronts, coverage c."""
    V = tm.shape[0]; out = torch.zeros(V, n, G * G)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, G), torch.linspace(-1, 1, G), indexing='ij')
    for i in range(V):
        for k in range(n):
            c = rng.uniform(.15, .85)
            r = int(rng.integers(3, 9))
            f = F.interpolate(torch.from_numpy(rng.random((1, 1, r, r))).float(), (G, G), mode='bicubic', align_corners=True)[0, 0]
            f = f + .25 * F.interpolate(torch.from_numpy(rng.random((1, 1, 16, 16))).float(), (G, G), mode='bilinear', align_corners=True)[0, 0]
            if rng.random() < .3:                                           # growth front from one side
                a = rng.random() * 2 * np.pi; f = (np.cos(a) * xx + np.sin(a) * yy) + .35 * f
            f = f.flatten(); m = tm[i]
            if m.sum() < 4: continue
            thr = torch.quantile(f[m], c)
            out[i, k] = ((f <= thr) & m).float()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=",".join(str(Path(os.environ.get("STATESLIDER_DATA", "data")) / name)
                                     for name in ("gs_teacher2", "gs_teacher")))
    ap.add_argument('--n', type=int, default=4); ap.add_argument('--memfrac', type=float, default=0.44)
    ap.add_argument('--sig0', type=float, default=0.55); ap.add_argument('--chunk', type=int, default=2)
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(a.memfrac)
    files = sorted(f for d in a.data.split(',') for f in glob.glob(f'{d}/*/case.pt'))
    todo = []
    for f in files:
        try: c = torch.load(f, map_location='cpu', weights_only=False)
        except Exception: continue
        if 'bwlat' in c or 'group' not in c or 'end' not in c: continue
        if any(h in c['prompt'] for h in ('rusty', 'polka')): continue           # held-out families, never trained on
        if c['prompt'] in {t.format(o=c['noun']) for t in SURFACE}: todo.append((f, c['prompt']))
    print('surface-edit cases to process', len(todo), 'of', len(files), flush=True)
    texts = encode_texts(sorted({p for _, p in todo} | {IDENT}))
    km = Klein(); smp = SyncSampler(km, texts, CFG['steps'], CFG['g'])
    sig = smp.sig.cpu().numpy(); k0 = int(np.argmin(np.abs(sig[:-1] - a.sig0)))
    for f, prompt in todo:
        t0 = time.time()
        c = torch.load(f, map_location='cpu', weights_only=False)
        if 'bwlat' in c: continue
        seed = int(c['seed']) if 'seed' in c else int(hashlib.sha1(c['case'].encode()).hexdigest()[:8], 16) % 2 ** 31   # v1 cases
        src, end = c['src'].float().cuda(), c['end'].float().cuda()
        mask = load_masks(TG / c['group'], 3, CFG['dilate']).cuda()
        W = binary_maps(c['tmask'].bool(), a.n, np.random.default_rng(seed + 7)).cuda()
        zs = []
        for c0 in range(0, a.n, a.chunk):
            w = W[:, c0:c0 + a.chunk]
            zq = src[:, None] + w[..., None] * (end - src)[:, None]
            z, _ = smp.run(src, w.mean(-1).clamp(min=1e-3).cpu(), prompt, IDENT, seed, mask=mask,
                           z0_init=zq, k_start=k0, s_sched=lambda k, w=w: w)
            zs.append(z)
        c['bwmap'] = W.half().cpu(); c['bwlat'] = torch.cat(zs, 1).half().cpu()
        tmp = Path(str(f) + '.tmp'); torch.save(c, tmp); tmp.replace(f)
        print(Path(f).parent.name, prompt, 'coverage', np.round(W.mean(-1).cpu().numpy() / c['tmask'].float().mean(-1).numpy()[:, None], 2).tolist(),
              f'{time.time() - t0:.0f}s peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f}GB', flush=True)
    print('REGEN_DONE', flush=True)


if __name__ == '__main__':
    main()
