"""Teacher data (v2) for the trained group slider: training-free Commit-then-Transport (CaT) on real photo groups
(data/train_groups, disjoint from the benchmark) with a free-form instruction pool that EXCLUDES the four benchmark
instructions (aged / polished gold / bright blue / green moss), so benchmark edits stay unseen.

Commit: --commit collage (default) edits the 3 views jointly as one wide collage with the base model (identity-origin
guidance g=1.5, independent per-view noise) -> group-consistent endpoints; --commit view = per-view commit (cycle-5 cat).
Transport: blend source/endpoint latents per view, re-denoise the last 3 of 20 steps (sigma ~0.545), per-view monotone
inversion so the measured chord progress equals u for u in {1/8, ..., 1} (u = 1 included, so an overshooting endpoint
is pulled back to progress 1).

Per (group, instruction) case, <out>/<gid>__<iid>/ :
  case.pt   src / end latents (3,N,C), targets tgt (3,9,N,C) for U9 = 0,1/8,...,1 (fp16), q (3,9), p (3,9) measured
            progress, calib (per-view (q,p) points), tmask (3,N), change (3,) relative latent change of each endpoint,
            W-map samples wmap (3,NW,N) / wlat (3,NW,N,C) for the progress field, seed.
  strip.jpg 9-level sweep of the 3 views.
Text embeddings cached in <out>/_text/<sha1>.pt. Any number of workers share one queue through claim files; files are
written atomically; a worker stops cleanly when <out>/STOP_<gpu> exists.
"""
import argparse, hashlib, json, os, socket, sys, time, traceback
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'pylib')); sys.path.insert(0, str(ROOT / 'synth'))
from gs.klein import Klein, VAE, encode_texts, pack, unpack
from gs.sampler import SyncSampler
from gs.percep import AppEmbed, crop_box, chord, progress
from run_bench import IDENT, CFG, load_masks, DS
from run_cat import invert

TG = ROOT / 'data/train_groups'
U9 = [i / 8 for i in range(9)]
QP = [.15, .3, .45, .6, .8]
COLORS = ['red', 'bright green', 'purple', 'pink', 'orange', 'yellow', 'white', 'black', 'teal', 'magenta']
MATERIALS = ['shiny silver', 'copper', 'bronze', 'white marble', 'carved wood', 'clear glass', 'white porcelain',
             'brown leather', 'chrome', 'crystal', 'concrete', 'jade']
SURFACE = ['Make the {o} look rusty and corroded.', 'Cover the {o} with snow.', 'Make the {o} look frozen and covered in ice.',
           'Make the {o} look burnt and charred.', 'Cover the {o} with thick dust.', 'Make the {o} look cracked.',
           'Cover the {o} with colorful graffiti.', 'Cover the {o} with red polka dots.', 'Cover the {o} with ivy leaves.',
           'Make the {o} look wet and covered in water droplets.', 'Paint the {o} with rainbow stripes.']
POOL = ([f'Change the color of the {{o}} to {c}.' for c in COLORS] +
        [f'Make the {{o}} look like it is made of {m}.' for m in MATERIALS] + SURFACE)
BENCH_TEMPLATES = {'Make the {o} look old, heavily worn and weathered.', 'Make the {o} look like it is made of polished gold.',
                   'Change the color of the {o} to bright blue.', 'Cover the {o} with green moss.'}
assert not BENCH_TEMPLATES & set(POOL), 'benchmark instruction leaked into the training pool'


def h(s): return hashlib.sha1(s.encode()).hexdigest()[:16]


def wmaps(V, n, G, rng):
    """n smooth random per-token weight fields per view in [0,1] (low-frequency noise or soft fronts)."""
    out = torch.zeros(V, n, G * G)
    for i in range(V):
        for k in range(n):
            if rng.random() < .5:
                r = int(rng.integers(2, 6))
                w = F.interpolate(torch.from_numpy(rng.random((1, 1, r, r))).float(), (G, G), mode='bicubic', align_corners=True)[0, 0]
            else:
                a = rng.random() * 2 * np.pi; yy, xx = torch.meshgrid(torch.linspace(-1, 1, G), torch.linspace(-1, 1, G), indexing='ij')
                w = torch.sigmoid((np.cos(a) * xx + np.sin(a) * yy - (rng.random() * 1.2 - .6)) / (.08 + .3 * rng.random()))
            lo, hi = sorted(rng.random(2)); lo, hi = lo * .5, .5 + hi * .5
            w = (w - w.min()) / (w.max() - w.min() + 1e-6)
            out[i, k] = (lo + (hi - lo) * w).flatten()
    return out


def acquire(cdir):
    """Exclusive claim of a case directory; stale claims (> 20 min) are taken over atomically."""
    claim = cdir / 'claim'
    try:
        fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f'{socket.gethostname()} {os.getpid()}'.encode()); os.close(fd); return claim
    except FileExistsError:
        try:
            if time.time() - claim.stat().st_mtime < 20 * 60: return None
            os.rename(claim, cdir / f'claim.stale.{os.getpid()}')          # only one taker can win the rename
        except FileNotFoundError:
            return None
        return acquire(cdir)


def save_atomic(obj, path):
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp'); torch.save(obj, tmp); os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(Path(os.environ.get("STATESLIDER_DATA", "data")) / 'gs_teacher2'))
    ap.add_argument('--rounds', type=int, default=6); ap.add_argument('--commit', default='collage', choices=['collage', 'view'])
    ap.add_argument('--nw', type=int, default=3); ap.add_argument('--sig0', type=float, default=0.55)
    ap.add_argument('--memfrac', type=float, default=0.5); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(a.memfrac)
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '0')
    out = Path(a.out); (out / '_text').mkdir(parents=True, exist_ok=True)
    meta = json.load(open(TG / 'meta.json'))
    rng0 = np.random.default_rng(0)
    order = {m['id']: rng0.permutation(len(POOL)) for m in meta}          # fixed instruction order per group
    cases = [(m, int(order[m['id']][r])) for r in range(a.rounds) for m in meta]
    if a.limit: cases = cases[:a.limit]
    done = lambda m, i: (out / f"{m['id']}__{i:02d}" / 'case.pt').exists()
    todo = [(m, i) for m, i in cases if not done(m, i)]
    print(len(cases), 'cases,', len(todo), 'to do,', a.commit, 'commit', flush=True)
    if not todo: return
    prompts = sorted({POOL[i].format(o=m['noun']) for m, i in todo} | {IDENT})
    texts = encode_texts(prompts)
    for p, t in texts.items():
        f = out / '_text' / f'{h(p)}.pt'
        if not f.exists(): save_atomic(dict(prompt=p, **t), f)
    vae = VAE(); ds = DS(); km = Klein(); smp = SyncSampler(km, texts, CFG['steps'], CFG['g'])
    sig = smp.sig.cpu().numpy(); k0 = int(np.argmin(np.abs(sig[:-1] - a.sig0)))
    st = None
    if a.commit == 'collage':
        from student import Student
        st = Student(km.model, V=3)                                       # strength embedding is zero-init: base model
    dec = lambda z: vae.decode(unpack(z.reshape(-1, *z.shape[2:])))

    def commit_collage(src, mask, te, ti, seed):
        gen = torch.Generator('cpu').manual_seed(seed)
        z = torch.randn(1, 3, src.shape[1], src.shape[2], generator=gen).cuda(); s = src[None].float(); mm = mask[None]
        with torch.no_grad():
            for k in range(CFG['steps']):
                sg, sn = float(sig[k]), float(sig[k + 1])
                vi = st.velocity(z, s, torch.tensor([sg]), torch.tensor([0.]), ti)
                ve = st.velocity(z, s, torch.tensor([sg]), torch.tensor([0.]), te)
                x_id = z - sg * vi; x0 = x_id + CFG['g'] * ((z - sg * ve) - x_id)
                eh = (z - (1 - sg) * x0) / sg
                x0 = mm * x0 + (1 - mm) * s
                z = (1 - sn) * x0 + sn * eh
        return z[0]

    while True:
        left = [(m, i) for m, i in todo if not done(m, i)]
        if not left or (out / f'STOP_{gpu}').exists(): break
        progressed = False
        for m, ii in left:
            if (out / f'STOP_{gpu}').exists(): break
            cid = f"{m['id']}__{ii:02d}"; cdir = out / cid; cdir.mkdir(exist_ok=True)
            claim = acquire(cdir)
            if claim is None or (cdir / 'case.pt').exists():
                if claim is not None: claim.unlink(missing_ok=True)
                continue
            progressed = True
            try:
                run_case(a, m, ii, cid, cdir, claim, vae, ds, smp, k0, dec, commit_collage, texts)
            except Exception:
                traceback.print_exc(); torch.cuda.empty_cache()
            finally:
                claim.unlink(missing_ok=True)
        if not progressed: time.sleep(120)                                 # remaining cases are claimed by others
    print('TEACHER_QUEUE_EMPTY', flush=True)


def run_case(a, m, ii, cid, cdir, claim, vae, ds, smp, k0, dec, commit_collage, texts):
    t0 = time.time(); V = 3; gdir = TG / m['id']; edit = POOL[ii].format(o=m['noun'])
    seed = int(h(cid), 16) % 2 ** 31
    ims = [Image.open(gdir / f'v{i}.png').convert('RGB') for i in range(V)]
    mims = [Image.open(gdir / f'm{i}.png') for i in range(V)]
    src = pack(vae.encode(ims)).cuda(); mask = load_masks(gdir, V, CFG['dilate']).cuda()
    if a.commit == 'collage':
        zE = commit_collage(src, mask, texts[edit], texts[IDENT], seed)
    else:
        zE, _ = smp.run(src, torch.ones(V, 1), edit, IDENT, seed, mask=mask); zE = zE[:, 0]
    claim.touch()

    def transport(W, chunk=3):
        """W (V,K) uniform or (V,K,N) per-token transport weights -> latents (V,K,N,C)."""
        W = W.cuda().float(); K = W.shape[1]; outz = []
        for c0 in range(0, K, chunk):
            w = W[:, c0:c0 + chunk]
            wt = w[..., None, None] if w.dim() == 2 else w[..., None]
            zq = src[:, None] + wt * (zE - src)[:, None]
            S = (w if w.dim() == 2 else w.mean(-1)).clamp(min=1e-3).cpu()
            sch = None if w.dim() == 2 else (lambda k, w=w: w)
            z, _ = smp.run(src, S, edit, IDENT, seed, mask=mask, z0_init=zq, k_start=k0, s_sched=sch)
            outz.append(z)
        return torch.cat(outz, 1)

    mpx = [torch.from_numpy(np.asarray(mi.convert('L').resize((512, 512)), dtype=np.float32) / 255.).cuda() for mi in mims]
    ae = AppEmbed(ds.m, vae, mpx, 1.0); boxes = [crop_box(mi) for mi in mims]
    e0 = ae.app_pil(ims, range(V), boxes); e1 = ae.app_pil(dec(zE[:, None]), range(V), boxes)
    T = chord(e0, e1, 0.5)

    def prog(z):
        K = z.shape[1]; im = dec(z)
        E = ae.app_pil(im, [i for i in range(V) for _ in range(K)], [boxes[i] for i in range(V) for _ in range(K)]).reshape(V, K, -1)
        return progress(E, e0[:, None], T[:, None])[0].cpu().numpy()

    p1 = progress(e1, e0, T)[0].cpu().numpy()
    zP = transport(torch.tensor(QP)[None].expand(V, -1)); pP = prog(zP); claim.touch()
    tg = np.array(U9[1:])                                                   # u = 1/8 ... 1 (1 included)
    pts = [([0.] + QP + [1.], [0.] + pP[i].tolist() + [float(p1[i])]) for i in range(V)]
    q1 = torch.tensor([invert(*pts[i], tg) for i in range(V)]).float(); z1 = transport(q1); pa = prog(z1); claim.touch()
    q2 = torch.tensor([invert(pts[i][0] + q1[i].tolist(), pts[i][1] + pa[i].tolist(), tg) for i in range(V)]).float()
    z2 = transport(q2); pb = prog(z2); claim.touch()
    pick = torch.from_numpy(np.abs(pb - tg) < np.abs(pa - tg))
    zmid = torch.where(pick[..., None, None].cuda(), z2, z1); qmid = torch.where(pick, q2, q1)
    pmid = np.where(pick.numpy(), pb, pa)
    z0 = transport(torch.zeros(V, 1))
    tgt = torch.cat([z0, zmid], 1)                                          # (V,9,N,C)
    qall = torch.cat([torch.zeros(V, 1), qmid], 1)
    pall = np.concatenate([np.zeros((V, 1)), pmid], 1)
    calib = [dict(q=pts[i][0] + q1[i].tolist() + q2[i].tolist(), p=pts[i][1] + pa[i].tolist() + pb[i].tolist()) for i in range(V)]
    change = ((zE - src).norm(dim=(1, 2)) / src.norm(dim=(1, 2))).cpu()
    wm = wmaps(V, a.nw, 32, np.random.default_rng(seed))
    wl = transport(wm)
    save_atomic(dict(case=cid, group=m['id'], concept=m['concept'], noun=m['noun'], prompt=edit, text=h(edit), seed=seed,
                     commit=a.commit, src=src.half().cpu(), end=zE.half().cpu(), tgt=tgt.half().cpu(), q=qall,
                     p=torch.from_numpy(pall).float(), endpoint_p=torch.from_numpy(p1).float(), calib=calib,
                     tmask=(mask[..., 0] > .5).cpu(), change=change, wmap=wm.half(), wlat=wl.half().cpu(), u=U9), cdir / 'case.pt')
    im = dec(tgt); t = 128
    S = Image.new('RGB', (9 * t, V * t))
    for i in range(V):
        for k in range(9): S.paste(im[i * 9 + k].resize((t, t)), (k * t, i * t))
    S.save(cdir / 'strip.jpg', quality=85)
    print(cid, f'{time.time() - t0:.0f}s', 'p', np.round(pall, 2).tolist(), 'endp', np.round(p1, 2).tolist(),
          f'peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f}GB', flush=True)


if __name__ == '__main__':
    main()
