"""Non-linearity of the edit trajectory: is the s = .5 appearance a blend of the s = 0 and s = 1 appearances?

usage: python check_nonlinear.py <root> [--config cfg.json --first N] [--edits gold,blue,aged,moss,paint,burn,frost,patina]
                                 [--out <root>/nonlinear.json] [--sheet burn --sheet_objs A,B,C --sheet_out x.jpg]

For every group / edit / view: object pixels (mask > .999) whose TRUE state at s = .5 is t in [.4, .6]; the linear-mix
prediction is  blend = (1 - t) rgb(s=0) + t rgb(s=1)  (8-bit sRGB values in [0, 1], per pixel, with the pixel's own t),
and the deviation is dE = |Lab(rgb(s=.5)) - Lab(blend)| (CIE76; also CIEDE2000). Extra columns:
  dE_lin   the same with the mix done in linear light (sRGB decoded), i.e. without the display-encoding non-linearity;
  dE_best  min over alpha in [0,1] of dE(rgb(s=.5), (1-alpha) rgb0 + alpha rgb1) (61-step grid): the residual of the BEST
           per-pixel blend weight = how far the mid-stage look is OFF the line between the endpoint looks (a mis-timed
           but on-line trajectory has dE > 0 and dE_best ~ 0);
  dE_s0    |rgb(s=0) - rgb(s=.5)| in Lab on the same pixels (scale of the change itself).
gold / blue have state = s (all object pixels at s = .5); aged / moss / paint are coverage edits (t in [.4,.6] only at the
anti-aliased / dithered frontier); burn / frost / patina have a continuous state. Pooled numbers are pixel-weighted over
all groups and views; per-group means are also reported (median / mean over groups).
--sheet <edit>: overview contact sheet for that edit (per object: RGB row v0 at every s, the blend at s = .5, v1 / v2 at
s = .5; state row: state maps, dE map (0-30 dE76, magma), v1 / v2 state).
"""
import argparse, json, os, sys
import cv2
import numpy as np
from skimage.color import rgb2lab, deltaE_ciede2000

EDITS = 'gold,blue,aged,moss,paint,burn,frost,patina'


def rd(p):
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(p)
    im = im.astype(np.float64) / (65535.0 if im.dtype == np.uint16 else 255.0)
    return im[..., ::-1] if im.ndim == 3 else im


def srgb_to_lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def lab(x):
    return rgb2lab(np.clip(x, 0, 1)[None])[0]


def view_stats(gdir, e, k, lo=0.4, hi=0.6, interior=0.999):
    f = lambda s, t: os.path.join(gdir, e, f'v{k}_s{s:03d}_{t}.png')
    if not all(os.path.exists(f(s, 'rgb')) for s in (0, 50, 100)):
        return None
    t, m = rd(f(50, 'state')), rd(f(50, 'mask'))
    sel = (m > interior) & (t >= lo) & (t <= hi)
    rec = dict(n_obj=int((m > interior).sum()), n=int(sel.sum()))
    if rec['n'] == 0:
        return rec
    r0, r5, r1 = (rd(f(s, 'rgb'))[sel] for s in (0, 50, 100))
    tt = t[sel][:, None]
    L5 = lab(r5)
    blend = (1 - tt) * r0 + tt * r1
    blend_lin = lin_to_srgb((1 - tt) * srgb_to_lin(r0) + tt * srgb_to_lin(r1))
    d76 = np.linalg.norm(L5 - lab(blend), axis=1)
    rec.update(dE=d76.tolist(), dE2000=deltaE_ciede2000(L5, lab(blend)).tolist(),
               dE_lin=np.linalg.norm(L5 - lab(blend_lin), axis=1).tolist(),
               dE_s0=np.linalg.norm(L5 - lab(r0), axis=1).tolist())
    best = np.full(len(r5), np.inf)
    L0, L1 = lab(r0), lab(r1)
    for a in np.linspace(0, 1, 61):   # a blend in sRGB is not a straight line in Lab: evaluate the mixed colour
        best = np.minimum(best, np.linalg.norm(L5 - lab((1 - a) * r0 + a * r1), axis=1))
    rec['dE_best'] = best.tolist()
    rec['frac_mid_of_object'] = rec['n'] / max(rec['n_obj'], 1)
    return rec


KEYS = ('dE', 'dE2000', 'dE_lin', 'dE_best', 'dE_s0')


def summarise(recs):
    """pixel-pooled means + per-group means (median / mean over groups) for one edit."""
    out = dict(n_groups=len(recs), n_px=int(sum(sum(v['n'] for v in r['views'].values() if v) for r in recs)))
    for key in KEYS:
        pooled = np.concatenate([np.array(v[key]) for r in recs for v in r['views'].values() if v and v.get(key)] or
                                [np.zeros(0)])
        per_g = [np.mean(np.concatenate([np.array(v[key]) for v in r['views'].values() if v and v.get(key)]))
                 for r in recs if any(v and v.get(key) for v in r['views'].values())]
        out[key] = dict(pooled_mean=float(pooled.mean()) if pooled.size else None,
                        pooled_median=float(np.median(pooled)) if pooled.size else None,
                        group_median=float(np.median(per_g)) if per_g else None,
                        group_mean=float(np.mean(per_g)) if per_g else None,
                        group_p10=float(np.percentile(per_g, 10)) if per_g else None,
                        group_p90=float(np.percentile(per_g, 90)) if per_g else None)
    return out


def sheet(root, e, objs, out, T=200):
    from matplotlib import cm
    from PIL import Image, ImageDraw, ImageFont

    def font(sz):
        for fp in ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', '/usr/share/fonts/dejavu/DejaVuSans.ttf'):
            if os.path.exists(fp):
                return ImageFont.truetype(fp, sz)
        return ImageFont.load_default()

    def tile(a):
        return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((T, T), Image.LANCZOS)

    def stile(stem):
        st, mk = rd(stem + '_state.png'), rd(stem + '_mask.png')
        return tile(cm.viridis(np.clip(st, 0, 1))[..., :3] * mk[..., None] + 0.18 * (1 - mk[..., None])), \
            float(st[mk > 0.5].mean())
    ss = (0, 25, 50, 75, 100)
    PAD, TOP, ROWH = 4, 46, 2 * (T + 4) + 22
    W = 8 * (T + PAD) + 8
    canvas = Image.new('RGB', (W, TOP + len(objs) * ROWH), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    f1, f2 = font(15), font(12)
    d.text((8, 4), f'GroupSlide-3D multi-stage edit "{e}": RGB row (v0 at s = 0 ... 1 | pixel blend (1-t) rgb(0) + t rgb(1) '
                   f'at s = .5 | v1, v2 at s = .5) and state row (state maps | dE76 render vs blend, 0-30 | v1, v2 state)',
           fill=(0, 0, 0), font=f2)
    heads = [f'v0 s={s / 100:.2f}' for s in ss] + ['blend(t), s=.5', 'v1 s=.50', 'v2 s=.50']
    for j, h in enumerate(heads):
        d.text((8 + j * (T + PAD) + 4, 26), h, fill=(0, 0, 0), font=f1)
    for i, obj in enumerate(objs):
        y0 = TOP + i * ROWH
        g = os.path.join(root, obj, e)
        d.text((8, y0), obj, fill=(0, 0, 0), font=f2)
        y0 += 18
        for j, s in enumerate(ss):
            stem = os.path.join(g, f'v0_s{s:03d}')
            canvas.paste(tile(rd(stem + '_rgb.png')), (8 + j * (T + PAD), y0))
            st, mean = stile(stem)
            canvas.paste(st, (8 + j * (T + PAD), y0 + T + PAD))
            d.text((8 + j * (T + PAD) + 4, y0 + T + PAD + 4), f'mean {mean:.2f}', fill=(255, 255, 255), font=f2)
        r0, r5, r1 = (rd(os.path.join(g, f'v0_s{s:03d}_rgb.png')) for s in (0, 50, 100))
        t, m = rd(os.path.join(g, 'v0_s050_state.png')), rd(os.path.join(g, 'v0_s050_mask.png'))
        blend = (1 - t[..., None]) * r0 + t[..., None] * r1
        dE = np.linalg.norm(rgb2lab(r5) - rgb2lab(blend), axis=-1)
        x = 8 + 5 * (T + PAD)
        canvas.paste(tile(blend), (x, y0))
        canvas.paste(tile(cm.magma(np.clip(dE / 30, 0, 1))[..., :3] * (m[..., None] > 0.5)), (x, y0 + T + PAD))
        sel = (m > 0.999) & (t >= .4) & (t <= .6)
        d.text((x + 4, y0 + T + PAD + 4), f'dE[t .4-.6] {dE[sel].mean():.1f}' if sel.any() else '',
               fill=(255, 255, 255), font=f2)
        for j, k in enumerate((1, 2)):
            stem = os.path.join(g, f'v{k}_s050')
            canvas.paste(tile(rd(stem + '_rgb.png')), (8 + (6 + j) * (T + PAD), y0))
            st, mean = stile(stem)
            canvas.paste(st, (8 + (6 + j) * (T + PAD), y0 + T + PAD))
            d.text((8 + (6 + j) * (T + PAD) + 4, y0 + T + PAD + 4), f'mean {mean:.2f}', fill=(255, 255, 255), font=f2)
    canvas.save(out, quality=90)
    print(out, canvas.size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    ap.add_argument('--config', default='')
    ap.add_argument('--first', type=int, default=0)
    ap.add_argument('--objs', default='', help='comma list of group names (instead of --config)')
    ap.add_argument('--edits', default=EDITS)
    ap.add_argument('--views', default='0,1,2')
    ap.add_argument('--out', default='')
    ap.add_argument('--sheet', default='')
    ap.add_argument('--sheet_objs', default='')
    ap.add_argument('--sheet_out', default='')
    a = ap.parse_args()
    if a.sheet:
        sheet(a.root, a.sheet, a.sheet_objs.split(','), a.sheet_out or
              os.path.join(a.root, 'contact', f'{a.sheet}_overview.jpg'))
        return
    if a.objs:
        objs = a.objs.split(',')
    elif a.config:
        gs = json.load(open(a.config))['groups']
        objs = [g['obj'] for g in (gs[:a.first] if a.first > 0 else gs)]
    else:
        objs = sorted(o for o in os.listdir(a.root) if os.path.isdir(os.path.join(a.root, o, 'views')))
    res = {}
    for e in a.edits.split(','):
        recs = []
        for o in objs:
            if not os.path.isdir(os.path.join(a.root, o, e)):
                continue
            views = {k: view_stats(os.path.join(a.root, o), e, int(k)) for k in a.views.split(',')}
            if any(v is not None for v in views.values()):
                recs.append(dict(obj=o, views=views))
        if not recs:
            continue
        res[e] = dict(summary=summarise(recs),
                      per_group={r['obj']: {key: float(np.mean(np.concatenate(
                          [np.array(v[key]) for v in r['views'].values() if v and v.get(key)] or [np.full(1, np.nan)])))
                          for key in KEYS} | dict(n=int(sum(v['n'] for v in r['views'].values() if v)),
                                                  frac_mid=float(np.mean([v['frac_mid_of_object']
                                                                          for v in r['views'].values()
                                                                          if v and 'frac_mid_of_object' in v] or [0])))
                          for r in recs})
    print(f'{"edit":8s} {"groups":>6s} {"px":>9s} | dE76 pooled (group median) | dE2000 | dE_lin | dE_best | dE(s.5 vs s0)')
    for e, r in res.items():
        s = r['summary']
        f = lambda k: f"{s[k]['pooled_mean']:6.2f} ({s[k]['group_median']:5.2f})" if s[k]['pooled_mean'] is not None else '   n/a'
        print(f'{e:8s} {s["n_groups"]:6d} {s["n_px"]:9d} | {f("dE")} | {f("dE2000")} | {f("dE_lin")} | {f("dE_best")} | '
              f'{f("dE_s0")}')
    out = a.out or os.path.join(a.root, 'nonlinear.json')
    json.dump(dict(objs=objs, interval=[0.4, 0.6], results=res), open(out, 'w'), indent=1)
    print('->', out)


if __name__ == '__main__':
    main()
