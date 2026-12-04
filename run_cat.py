"""Cycle 5: Commit-then-Transport (CaT) group slider.

Diagnosis (cycles/c5/diag_onset.py): the edit is committed in the first 2-4 of 20 steps, so strength-by-amplitude has a
dead zone and a jump. CaT commits the full edit once per view (u=1, the only pass through the commitment window) and
realises every intermediate u after the window:
    z_i(q) = refine_{k>=k0}( z_src,i + W_i(q) * (z_end,i - z_src,i) )
refine = the last steps of the same sampler, re-noised to sigma(k0), edit branch at strength q (mask-preserved).
The appearance progress p_i(q) on the group chord (AppEmbed, gamma) is then continuous and monotone in q, so the per-view
q_i(u) with p_i(q_i(u)) = u always exists; it is found from a pilot grid + one secant correction.

  cat  : W_i(q) = q (uniform transport)
  cats : group-shared spatio-temporal edit schedule. Each object token gets an onset tau in [0,1] from the edit saliency
         |z_end - z_src| averaged over the corresponding tokens of all views (DINOv3 mutual matches), smoothed and
         ranked inside the object mask; W_i(q)(x) = clip((q (1+w) - tau_i(x)) / w, 0, 1). The same part therefore starts
         changing at the same slider value in every photo.
  cato : (cycle 6) model-derived, group-shared per-token TIME WARP. A uniform pilot transport measures, per object token, the
         slider value tau_raw at which its refined latent is half-way to the endpoint (the model's own progression order);
         tau_raw is averaged over corresponding tokens of all views (shared order) and smoothed. Each token then follows
         W(q, x) = q ** gamma(x), gamma = exp(a * (tau - mean) / std) clipped to [1/3, 3]: monotone, W(0)=0, W(1)=1, no
         hard fronts (no halos), and it reduces to the uniform transport when the model changes all parts together.
  --share: group-coupled refinement - the refine steps use correspondence-local cross-view attention (same strength
         column), so fine texture of intermediate states is formed jointly by the group.
  --gcommit: (cycle 7) GROUP-COUPLED COMMIT - only the commitment pass (full edit, s=1) runs with correspondence-local
         cross-view attention in the step window --gwin (the window where the edit is decided), so the three views commit to
         the same edited appearance; transport/refine/inversion stay per view. Targets the endpoint-mismatch term of Prop. 3.
  --econs L: (cycle 8) POST-COMMIT ENDPOINT CONSENSUS - after the per-view commit, each view's edit residual
         d_i = z_end_i - z_src_i is pulled toward the average of the other views' residuals warped through dense
         correspondences (matched object tokens only, 3x3-smoothed), z_end_i += L * (avg_j W_ji d_j - d_i), and the result is
         re-noised to the refine level and denoised at s=1 (post-commitment regime: local, no geometry transfer).
Outputs <out>/<g>/<e>/<name>_v{i}_u{k}.png and done.json[name] (q per view/u, pilot/final progress).
"""
import argparse, json, sys, time, os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'pylib'))
from gs.klein import Klein, VAE, encode_texts, pack, unpack
from gs.sampler import SyncSampler
from gs.corr import Features, token_mask, mutual_matches
from gs import shared_attn as SA
from gs.percep import AppEmbed, crop_box, chord, progress
from run_bench import BENCH, IDENT, U, CFG, load_masks, DS
from scipy.interpolate import PchipInterpolator

BASE = ['indep', 'pr', 'ours_nomutual']
QP = [.15, .3, .45, .6, .8]            # pilot grid of the transport coordinate


def invert(qs, ps, targets):
    """monotone inverse of the measured (q, p) points, (0,0) included."""
    o = np.argsort(qs, kind='stable'); q, p = np.asarray(qs)[o], np.maximum.accumulate(np.asarray(ps)[o])
    p = p + np.arange(len(p)) * 1e-4
    f = PchipInterpolator(p, q)
    return [float(np.clip(f(t), 0, 1)) if p[0] <= t <= p[-1] else float(np.clip(np.interp(t, p, q), 0, 1)) for t in targets]


def schedule(sal, idx, mask_tok, w, V):
    """group-shared onset tau (V,N): saliency averaged over corresponding tokens, smoothed, ranked in the mask."""
    G = int(round(sal.shape[1] ** .5))
    shared = torch.zeros_like(sal)
    for i in range(V):
        acc, cnt = sal[i].clone(), torch.ones_like(sal[i])
        for j in range(V):
            if j == i: continue
            ok = idx[i, j] >= 0
            acc[ok] += sal[j][idx[i, j][ok]]; cnt[ok] += 1
        shared[i] = acc / cnt
    shared = F.avg_pool2d(shared.reshape(V, 1, G, G), 5, 1, 2, count_include_pad=False).reshape(V, -1)
    tau = torch.ones_like(shared)
    for i in range(V):
        ii = mask_tok[i].nonzero().flatten(); o = shared[i, ii].argsort(descending=True)
        tau[i, ii[o]] = torch.arange(len(ii), device=sal.device).float() / max(len(ii) - 1, 1)
    return tau


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='dev'); ap.add_argument('--edits', default='aged,gold,blue,moss')
    ap.add_argument('--out', required=True); ap.add_argument('--base', default='runs/r1_dev')
    ap.add_argument('--name', required=True); ap.add_argument('--method', required=True, choices=['cat', 'cats', 'cato'])
    ap.add_argument('--sig0', type=float, default=0.55, help='refine starts at the step whose sigma is closest')
    ap.add_argument('--gamma', type=float, default=0.5); ap.add_argument('--wc', type=float, default=1.0)
    ap.add_argument('--w', type=float, default=0.5, help='cats: width of the onset front')
    ap.add_argument('--chunk', type=int, default=3, help='columns per sampler call (memory)')
    ap.add_argument('--memfrac', type=float, default=0.0, help='cap this process to a fraction of GPU memory')
    ap.add_argument('--a', type=float, default=1.0, help='cato: strength of the time warp')
    ap.add_argument('--econs', type=float, default=0.0)
    ap.add_argument('--gcommit', action='store_true'); ap.add_argument('--gwin', default='0.0,0.3')
    ap.add_argument('--share', action='store_true', help='group-coupled refinement (cross-view local attention)')
    ap.add_argument('--bias', type=float, default=2.0); ap.add_argument('--radius', type=int, default=1)
    ap.add_argument('--noinv', action='store_true', help='ablation: q = u (no per-view inversion)')
    ap.add_argument('--norefine', action='store_true', help='ablation: decode the latent blend directly (no re-denoising)')
    ap.add_argument('--cases', default='')
    ap.add_argument('--bench', default='', help='alternative benchmark root (same layout as data/bench)')
    a = ap.parse_args()
    if a.memfrac > 0: torch.cuda.set_per_process_memory_fraction(a.memfrac)
    global BENCH
    if a.bench: BENCH = Path(a.bench)
    meta = [m for m in json.load(open(BENCH / 'meta.json')) if m['split'] == a.split]
    edits = a.edits.split(',')
    out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    (out / f'config_{a.name}.json').write_text(json.dumps(dict(CFG, **vars(a), U=U, QP=QP, ident=IDENT), indent=1))
    texts = encode_texts(sorted({m['edits'][e] for m in meta for e in edits} | {IDENT}))
    vae = VAE(); ds = DS(); km = Klein(); smp = SyncSampler(km, texts, CFG['steps'], CFG['g'])
    feat = Features('dinov3') if (a.method in ('cats', 'cato') or a.share or a.gcommit or a.econs > 0) else None
    sig = smp.sig.cpu().numpy(); k0 = int(np.argmin(np.abs(sig[:-1] - a.sig0)))
    print('refine from step', k0, 'sigma', round(float(sig[k0]), 3), flush=True)
    cases = [c.split(':') for c in a.cases.split(',')] if a.cases else [(m['id'], e) for e in edits for m in meta]
    mm = {m['id']: m for m in meta}
    for gid, e in cases:
        m = mm[gid]; gdir = BENCH / gid; cdir = out / gid / e; bdir = ROOT / a.base / gid / e
        tag = cdir / f'done_{a.name}.json'
        if tag.exists(): continue
        cdir.mkdir(parents=True, exist_ok=True)
        if bdir.exists():
            for f in bdir.glob('*.png'):
                if f.name.split('_v')[0] in BASE and not (cdir / f.name).exists(): os.symlink(f.resolve(), cdir / f.name)
            if not (cdir / 'done.json').exists() and (bdir / 'done.json').exists():
                b = json.load(open(bdir / 'done.json')); (cdir / 'done.json').write_text(json.dumps({k: b[k] for k in BASE if k in b}))
        V = 3; t0 = time.time()
        ims = [Image.open(gdir / f'v{i}.png').convert('RGB') for i in range(V)]
        mims = [Image.open(gdir / f'm{i}.png') for i in range(V)]
        src = pack(vae.encode(ims)).cuda(); mask = load_masks(gdir, V, CFG['dilate']).cuda()
        edit = m['edits'][e]
        dec = lambda z: vae.decode(unpack(z.reshape(-1, *z.shape[2:])))
        # 1) commit: the full edit, the only pass through the commitment window
        tau = gam = None; kw = {}
        if feat is not None:
            tm = torch.stack([token_mask(mi) for mi in mims]).cuda()
            idx, _ = mutual_matches(feat(ims), tm, CFG['min_sim']); idx = idx.cuda()
        ckw = {}
        if a.gcommit:
            g0, g1 = [float(x) for x in a.gwin.split(',')]
            ckw = dict(share=dict(tmask=tm, allow=SA.local_allow(idx, tm, a.radius), bias=a.bias), mutual_start=g0, mutual_frac=g1)
        zE, _ = smp.run(src, torch.ones(V, 1), edit, IDENT, CFG['seed'], mask=mask, **ckw)
        zE = zE[:, 0]
        if a.econs > 0:
            dR = zE - src; G = int(round(dR.shape[1] ** .5)); tgt = dR.clone(); om = mask[..., 0] > .5
            for i in range(V):
                acc = torch.zeros_like(dR[i]); cnt = torch.zeros(dR.shape[1], 1, device=dR.device)
                for j in range(V):
                    if j == i: continue
                    ok = (idx[i, j] >= 0) & om[i]
                    acc[ok] += dR[j][idx[i, j][ok]]; cnt[ok] += 1
                has = cnt[:, 0] > 0
                tgt[i][has] = acc[has] / cnt[has]
            delta = (tgt - dR) * om[..., None]
            delta = F.avg_pool2d(delta.permute(0, 2, 1).reshape(V, -1, G, G), 3, 1, 1).reshape(V, -1, G * G).permute(0, 2, 1)
            zc = zE + a.econs * delta
            zE, _ = smp.run(src, torch.ones(V, 1), edit, IDENT, CFG['seed'], mask=mask, z0_init=zc[:, None], k_start=k0)
            zE = zE[:, 0]
        imE = dec(zE[:, None])
        if a.method == 'cats':
            tau = schedule((zE - src).abs().mean(-1), idx, mask[..., 0] > .5, a.w, V)
        if a.share:
            kw = dict(share=dict(tmask=tm, allow=SA.local_allow(idx, tm, a.radius), bias=a.bias), mutual_start=0., mutual_frac=1.)

        def transport(Q):
            """Q (V,K) transport coordinates -> list over views of K PIL images."""
            K = Q.shape[1]; res = [[None] * K for _ in range(V)]
            for c0 in range(0, K, a.chunk):
                q = Q[:, c0:c0 + a.chunk].cuda().float(); kk = q.shape[1]
                if gam is not None:
                    Wt = q[..., None].clamp(min=0) ** gam[:, None]
                    Wt = Wt[..., None]
                elif tau is None:
                    Wt = q[..., None, None].expand(V, kk, 1, 1)
                else:
                    Wt = ((q[..., None] * (1 + a.w) - tau[:, None]) / a.w).clamp(0, 1)[..., None]
                zq = src[:, None] + Wt * (zE - src)[:, None]
                if a.norefine:
                    z = zq
                else:
                    z, _ = smp.run(src, q.cpu(), edit, IDENT, CFG['seed'], mask=mask, z0_init=zq, k_start=k0, **kw)
                im = dec(z); lat.append(z)
                for i in range(V):
                    for j in range(kk): res[i][c0 + j] = im[i * kk + j]
            return res

        lat = []
        if a.method == 'cato':
            # model-derived onset: uniform pilot, per-token half-change slider value, shared across views
            transport(torch.tensor(QP)[None].expand(V, -1))
            Z = torch.cat(lat, 1)                                         # (V,len(QP),N,C)
            dE = (zE - src).abs().mean(-1)                                # (V,N)
            fr = ((Z - src[:, None]).abs().mean(-1) / dE[:, None].clamp(min=1e-3)).clamp(0, 1.5)
            qg = torch.tensor([0.] + QP + [1.], device=fr.device)
            fr = torch.cat([torch.zeros_like(fr[:, :1]), fr, torch.ones_like(fr[:, :1])], 1)
            fr = torch.cummax(fr, 1).values
            hit = (fr >= .5).float().argmax(1)                            # first grid index at/over half
            lo = (hit - 1).clamp(min=0)
            f0 = fr.gather(1, lo[:, None]).squeeze(1); f1 = fr.gather(1, hit[:, None]).squeeze(1)
            t = ((.5 - f0) / (f1 - f0).clamp(min=1e-4)).clamp(0, 1)
            traw = qg[lo] + t * (qg[hit] - qg[lo])                        # (V,N)
            om = (mask[..., 0] > .5) & (dE > dE.mean(1, keepdim=True) * .25)
            G = int(round(traw.shape[1] ** .5)); sh = traw.clone()
            for i in range(V):
                acc, cnt = traw[i] * om[i], om[i].float()
                for j in range(V):
                    if j == i: continue
                    ok = (idx[i, j] >= 0) & om[i]
                    jj = idx[i, j][ok]; good = om[j][jj]
                    sel = ok.nonzero().flatten()[good]
                    acc[sel] += traw[j][jj[good]]; cnt[sel] += 1
                sh[i] = torch.where(cnt > 0, acc / cnt.clamp(min=1), traw[i])
            sh = F.avg_pool2d(sh.reshape(V, 1, G, G), 5, 1, 2, count_include_pad=False).reshape(V, -1)
            mu = torch.stack([sh[i][om[i]].mean() for i in range(V)]).mean(); sd = torch.stack([sh[i][om[i]].std() for i in range(V)]).mean().clamp(min=1e-3)
            gam = torch.exp(a.a * (sh - mu) / sd).clamp(1 / 3, 3)
            gam = torch.where(om, gam, torch.ones_like(gam))
            onset_info = dict(tau_mean=float(mu), tau_std=float(sd), gamma_q=[float(x) for x in torch.quantile(gam[om], torch.tensor([.1, .5, .9], device=gam.device))])
            print('onset', onset_info, flush=True)
        lat = []

        mpx = [torch.from_numpy(np.asarray(mi.convert('L').resize((512, 512)), dtype=np.float32) / 255.).cuda() for mi in mims]
        ae = AppEmbed(ds.m, vae, mpx, a.wc); boxes = [crop_box(mi) for mi in mims]
        emb = lambda rows: ae.app_pil([x for r in rows for x in r], [i for i in range(V) for _ in rows[0]],
                                      [boxes[i] for i in range(V) for _ in rows[0]]).reshape(V, len(rows[0]), -1)
        e0 = ae.app_pil(ims, range(V), boxes); e1 = ae.app_pil(imE, range(V), boxes)
        T = chord(e0, e1, a.gamma)
        p1 = progress(e1, e0, T)[0].cpu().numpy()                     # endpoint progress on the group chord
        # 2) pilot grid of the transport coordinate
        Qp = torch.tensor(QP)[None].expand(V, -1)
        imP = transport(Qp)
        pP, _ = progress(emb(imP), e0[:, None], T[:, None]); pP = pP.cpu().numpy()
        tg = np.array(U[1:-1])
        pts = [([0.] + QP + [1.], [0.] + pP[i].tolist() + [float(p1[i])]) for i in range(V)]
        q1 = torch.tensor([invert(*pts[i], tg) for i in range(V)]) if not a.noinv else torch.tensor(tg)[None].expand(V, -1).float()
        im1 = transport(q1)
        pa, da = progress(emb(im1), e0[:, None], T[:, None]); pa, da = pa.cpu().numpy(), da.cpu().numpy()
        # 3) one correction with the new points (continuity makes the re-inversion converge)
        q2 = torch.tensor([invert(pts[i][0] + q1[i].tolist(), pts[i][1] + pa[i].tolist(), tg) for i in range(V)]) if not a.noinv else q1
        im2 = transport(q2)
        pb, db = progress(emb(im2), e0[:, None], T[:, None]); pb, db = pb.cpu().numpy(), db.cpu().numpy()
        pick = np.abs(pb - tg) < np.abs(pa - tg)
        im0 = transport(torch.zeros(V, 1))
        rows, Qf, Pf = [], [], []
        for i in range(V):
            r = [im0[i][0]]
            for k in range(3):
                r.append(im2[i][k] if pick[i, k] else im1[i][k])
            r.append(imE[i]); rows.append(r)
            Qf.append([0.] + [float(q2[i, k] if pick[i, k] else q1[i, k]) for k in range(3)] + [1.])
            Pf.append([float(pb[i, k] if pick[i, k] else pa[i, k]) for k in range(3)] + [float(p1[i])])
        for i in range(V):
            for k, im in enumerate(rows[i]): im.save(cdir / f'{a.name}_v{i}_u{k}.png')
        log = json.load(open(cdir / 'done.json')) if (cdir / 'done.json').exists() else {}
        log[a.name] = dict(s=Qf, seconds=time.time() - t0, k0=k0, pilot_q=QP, pilot_progress=pP.tolist(),
                           progress_pass1=pa.tolist(), progress_pass2=pb.tolist(), pick_pass2=pick.tolist(),
                           final_progress=Pf, onset=onset_info if a.method == 'cato' else None, peak_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
        (cdir / 'done.json').write_text(json.dumps(log, indent=1)); tag.write_text('1')
        print(gid, e, a.name, f'{time.time() - t0:.0f}s', 'q', np.round(np.array(Qf), 2).tolist(),
              'p', np.round(np.array(Pf), 2).tolist(), f'peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f}GB', flush=True)


if __name__ == '__main__':
    main()
