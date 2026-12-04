"""Sanity / consistency checks for rendered groups.

usage: python check_pilot.py <pilot_dir>   -> writes <pilot_dir>/checks.json and prints a summary
       python check_pilot.py <bench_dir> --edits gold,paint --metas meta.json,meta_paint.json \
           --config bench_config.json --first 30 --mon_suffix _paint --out <bench_dir>/checks_paint.json
       (an edit ADDED to already rendered groups, checked against the existing gold renders / masks / pos maps)

Per group:
  * mask stability: max |mask - mask_ref| over all renders of a view (geometry/camera/seed identical)
  * s=0: max state (must be 0) and max |rgb_edit - rgb_gold| (all edits reduce to the same base image)
  * gold/blue: max |state - s| on object pixels (state is s everywhere on the object)
  * aged/moss/paint/burn/frost/patina monotonicity: fraction of object pixels whose state decreases between consecutive
    strengths
  * cross-view consistency (aged/moss/paint/burn/frost/patina): pixels of view i and view j are matched in OBJECT space through the position
    AOV (nearest neighbour < tau, interior pixels only); report MAE of state between matched pixels vs. a shuffled
    baseline with the same marginals (what you would get if state maps were inconsistent).
  * timing (from meta.json) and CPU / GPU monitor logs.
  * added edits (--metas meta.json,meta_<tag>.json): scene_match = seed / HDRI / rotation / exposure / roughness /
    normalisation / cameras / DOF / field offsets of meta_<tag>.json identical to meta.json; pos_check_maxabs =
    re-rendered pos maps vs the existing views/ (render_group.py --keep_views 1); timing of the added renders only.
"""
import argparse, glob, json, os, sys
import cv2
import numpy as np
from scipy.spatial import cKDTree

EDIT_ORDER = ['gold', 'blue', 'aged', 'moss', 'paint', 'burn', 'frost', 'patina']
# edits with a spatially varying state (monotonicity + cross-view checks); burn / frost / patina: continuous state
GROWTH = ('aged', 'moss', 'paint', 'burn', 'frost', 'patina', 'peel', 'wet', 'stone')
CONT = ('burn', 'frost', 'patina', 'peel', 'wet', 'stone')   # continuous state: cross-view also on mid-state pixels (.05 < state < .95)
SCENE_KEYS = ('seed', 'hdri', 'hdri_rot_z', 'exposure', 'look', 'samples', 'res', 'base_roughness', 'normalisation',
              'lum_mean', 'views', 'dof')


def rd(p):
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(p)
    im = im.astype(np.float64) / (65535.0 if im.dtype == np.uint16 else 255.0)
    return im[..., ::-1] if im.ndim == 3 else im


def flat(x, r=2, tol=0.02):
    k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    x32 = x.astype(np.float32)
    return (cv2.dilate(x32, k) - cv2.erode(x32, k)) < tol


def check_group(gdir, tau=0.004, interior=0.999, metas=('meta.json',), only=None, mon_suffix=''):
    ms = [json.load(open(os.path.join(gdir, m))) for m in metas if os.path.exists(os.path.join(gdir, m))]
    meta, tmeta = ms[0], ms[-1]   # tmeta: the added edit's meta (timing); = meta.json in the default mode
    renders = [r for m in ms for r in m['renders'] if only is None or r['edit'] in only]
    trenders = [r for r in tmeta['renders'] if only is None or r['edit'] in only]
    edits = sorted({r['edit'] for r in renders},
                   key=lambda e: EDIT_ORDER.index(e) if e in EDIT_ORDER else len(EDIT_ORDER))
    ss = sorted({r['s'] for r in renders})
    views = sorted({r['view'] for r in renders})
    f = lambda k, e, s, t: os.path.join(gdir, e, f'v{k}_s{int(round(s * 100)):03d}_{t}.png')
    out = dict(obj=meta['obj'], n_renders=len(renders))
    t = np.array([r['time_s'] for r in trenders])
    out['time'] = dict(per_render_mean=float(t.mean()), per_render_median=float(np.median(t)),
                       per_render_min=float(t.min()), per_render_max=float(t.max()), render_sum=float(t.sum()),
                       group_total=tmeta.get('total_time_s'), setup=tmeta.get('setup_time_s'))
    if len(ms) > 1:
        out['time']['n'] = len(trenders)
        out['scene_match'] = {k: meta.get(k) == tmeta.get(k) for k in SCENE_KEYS}
        out['scene_match']['field_offsets'] = all(tmeta.get('field_offsets', {}).get(k) == v
                                                  for k, v in meta.get('field_offsets', {}).items())
        out['pos_check_maxabs'] = tmeta.get('pos_check_maxabs')
    mask_dev, s0_state, s0_rgb, uni_err, mono = 0.0, 0.0, 0.0, {}, {}
    cover = {}
    st, mk = {}, {}
    for k in views:
        mref = rd(f(k, edits[0], ss[0], 'mask'))
        rgb0 = rd(f(k, 'gold', 0.0, 'rgb')) if 'gold' in edits and 0.0 in ss else None
        for e in edits:
            for s in ss:
                m = rd(f(k, e, s, 'mask'))
                x = rd(f(k, e, s, 'state'))
                st[(k, e, s)], mk[k] = x, mref
                mask_dev = max(mask_dev, float(np.abs(m - mref).max()))
                on = mref > interior
                cover[f'v{k}/{e}/{s:g}'] = dict(mean_state=float(x[on].mean()), frac_gt_half=float((x[on] > .5).mean()))
                if s == 0.0:
                    s0_state = max(s0_state, float(x.max()))
                    if rgb0 is not None:
                        s0_rgb = max(s0_rgb, float(np.abs(rd(f(k, e, s, 'rgb')) - rgb0).max() * 255))
                if e in ('gold', 'blue'):
                    uni_err[e] = max(uni_err.get(e, 0.0), float(np.abs(x[on] - s).max()))
            if e in GROWTH:
                on = mref > interior
                for s_a, s_b in zip(ss[:-1], ss[1:]):
                    d = st[(k, e, s_b)][on] - st[(k, e, s_a)][on]
                    key = f'{e}'
                    v = mono.setdefault(key, dict(frac_decrease=0.0, max_decrease=0.0, n_px=0))
                    v['frac_decrease'] = max(v['frac_decrease'], float((d < -1e-3).mean()))
                    v['max_decrease'] = max(v['max_decrease'], float(-d.min()) if d.size else 0.0)
                    v['n_px'] += int(on.sum())
    out.update(mask_max_dev=mask_dev, s0_state_max=s0_state, s0_rgb_maxdiff_vs_gold_8bit=s0_rgb,
               uniform_state_max_err=uni_err, monotonicity=mono, coverage=cover,
               predicted_surface_state=meta.get('predicted_surface_state'))
    # cross-view consistency through object-space position
    pos = {k: rd(os.path.join(gdir, 'views', f'v{k}_pos.png')) * 2 - 1 for k in views}
    xv = {}
    rng = np.random.default_rng(0)
    for i in views:
        for j in views:
            if i >= j:
                continue
            oi, oj = mk[i] > interior, mk[j] > interior
            Pi, Pj = pos[i][oi], pos[j][oj]
            tree = cKDTree(Pj)
            dist, idx = tree.query(Pi, distance_upper_bound=tau)
            ok = np.isfinite(dist)
            rec = dict(n_i=int(oi.sum()), n_matched=int(ok.sum()), median_dist=float(np.median(dist[ok])) if ok.any() else None)
            if ok.sum() < 20:
                xv[f'v{i}-v{j}'] = rec
                continue
            for e in [e for e in edits if e in GROWTH]:
                for s in ss:
                    if s in (0.0, 1.0):
                        continue
                    a, b = st[(i, e, s)][oi][ok], st[(j, e, s)][oj][idx[ok]]
                    # 'stable' = state constant (within .02) over a 5x5 neighbourhood in BOTH views (patch interiors);
                    # the rest is the growth frontier, where different pixel footprints / DOF resample a sharp edge
                    stab_i = flat(st[(i, e, s)])[oi][ok]
                    stab_j = flat(st[(j, e, s)])[oj][idx[ok]]
                    sb = stab_i & stab_j
                    shuf = rng.permutation(b)
                    d = np.abs(a - b)
                    rec[f'{e}/{s:g}'] = dict(mae=float(d.mean()), frac_absdiff_gt_0p5=float((d > .5).mean()),
                                            mae_shuffled=float(np.abs(a - shuf).mean()), mean_state=float(a.mean()),
                                            frac_stable=float(sb.mean()),
                                            mae_stable=float(d[sb].mean()) if sb.any() else None,
                                            frac_gt_0p5_stable=float((d[sb] > .5).mean()) if sb.any() else None,
                                            mae_frontier=float(d[~sb].mean()) if (~sb).any() else None)
                    if e in CONT:
                        mid = (a > .05) & (a < .95)
                        rec[f'{e}/{s:g}'].update(frac_mid=float(mid.mean()),
                                                 mae_mid=float(d[mid].mean()) if mid.any() else None,
                                                 mae_mid_shuffled=float(np.abs(a - shuf)[mid].mean()) if mid.any() else None)
            xv[f'v{i}-v{j}'] = rec
    out['cross_view'] = xv
    # monitors
    mon = os.path.join(os.path.dirname(gdir.rstrip('/')), 'logs', f'{meta["obj"]}{mon_suffix}_cpumon.json')
    if os.path.exists(mon):
        m = json.load(open(mon))
        out['cpumon'] = {k: m[k] for k in ('n', 'cpu_pct_max', 'cpu_pct_p99', 'cpu_pct_mean', 'threads_max', 'gpu_checks', 'gpu_hits')}
    return out


def aggregate(res):
    """Print a cross-group summary (stdout only)."""
    agg = dict(mask_max_dev=max(r['mask_max_dev'] for r in res), s0_state_max=max(r['s0_state_max'] for r in res),
               s0_rgb_maxdiff_8bit=max(r['s0_rgb_maxdiff_vs_gold_8bit'] for r in res))
    print(f"== ALL {len(res)} groups: mask_max_dev={agg['mask_max_dev']:.2e}  s0_state_max={agg['s0_state_max']:.2e}  "
          f"s0_rgb_maxdiff_vs_gold={agg['s0_rgb_maxdiff_8bit']:.0f}/255")
    for e in GROWTH:
        mono = [r['monotonicity'][e] for r in res if e in r['monotonicity']]
        if not mono:
            continue
        print(f"   {e}: monotonicity max frac_decrease={max(m['frac_decrease'] for m in mono):.2e}, max decrease="
              f"{max(m['max_decrease'] for m in mono):.2e} over {sum(m['n_px'] for m in mono)} object-pixel steps")
        cov = {}
        for r in res:
            for key, v in r['coverage'].items():
                _, ee, s = key.split('/')
                if ee == e:
                    cov.setdefault(s, []).append(v['mean_state'])
        print(f"   {e}: mean visible state per s (all views): " +
              ', '.join(f"{s}: {np.mean(v):.3f}" for s, v in sorted(cov.items(), key=lambda x: float(x[0]))))
        xs = {}
        for r in res:
            for pair, rec in r['cross_view'].items():
                for key, v in rec.items():
                    if isinstance(v, dict) and key.startswith(e + '/'):
                        xs.setdefault(key.split('/')[1], []).append(v)
        for s, vs in sorted(xs.items(), key=lambda x: float(x[0])):
            m = lambda k: np.mean([v[k] for v in vs if v[k] is not None])
            print(f"   {e} s={s}: cross-view MAE {m('mae'):.4f} (stable px {m('mae_stable'):.4f} on "
                  f"{m('frac_stable'):.0%}, frontier {m('mae_frontier'):.3f}) vs shuffled {m('mae_shuffled'):.3f}  "
                  f"[{len(vs)} view pairs]")
            if e in CONT:
                print(f"   {e} s={s}: mid-state px (.05 < state < .95, {m('frac_mid'):.0%} of matched): cross-view MAE "
                      f"{m('mae_mid'):.4f} vs shuffled {m('mae_mid_shuffled'):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    ap.add_argument('--edits', default='', help='only these edits (e.g. gold,paint); default: all in the metas')
    ap.add_argument('--metas', default='meta.json', help='per-group meta files to merge, e.g. meta.json,meta_paint.json')
    ap.add_argument('--config', default='', help='only the groups of this config (with --first)')
    ap.add_argument('--first', type=int, default=0)
    ap.add_argument('--mon_suffix', default='', help='cpumon log suffix, e.g. _paint')
    ap.add_argument('--out', default='', help='output json (default <root>/checks.json)')
    a = ap.parse_args()
    root = a.root
    metas = a.metas.split(',')
    only = set(a.edits.split(',')) if a.edits else None
    if a.config:
        gs = json.load(open(a.config))['groups']
        gdirs = [os.path.join(root, g['obj']) for g in (gs[:a.first] if a.first > 0 else gs)]
        gdirs = [g for g in gdirs if all(os.path.exists(os.path.join(g, m)) for m in metas)]
    else:
        gdirs = [os.path.dirname(mp) for mp in sorted(glob.glob(os.path.join(root, '*', metas[-1])))]
    res = []
    for gd in gdirs:
        res.append(check_group(gd, metas=metas, only=only, mon_suffix=a.mon_suffix))
    json.dump(res, open(a.out or os.path.join(root, 'checks.json'), 'w'), indent=1)
    for r in res:
        print(f"== {r['obj']}  renders={r['n_renders']}  time/render mean {r['time']['per_render_mean']:.2f}s "
              f"(min {r['time']['per_render_min']:.2f}, max {r['time']['per_render_max']:.2f}), group total "
              f"{(r['time']['group_total'] or 0):.0f}s")
        print(f"   mask_max_dev={r['mask_max_dev']:.2e}  s0_state_max={r['s0_state_max']:.2e}  "
              f"s0_rgb_maxdiff={r['s0_rgb_maxdiff_vs_gold_8bit']:.0f}/255  uniform_err={r['uniform_state_max_err']}")
        print(f"   monotonicity={r['monotonicity']}")
        for pair, rec in r['cross_view'].items():
            items = [f"{k}: mae {v['mae']:.3f} [stable {v['mae_stable'] if v['mae_stable'] is None else round(v['mae_stable'], 4)} "
                     f"on {v['frac_stable']:.0%}, frontier {v['mae_frontier'] if v['mae_frontier'] is None else round(v['mae_frontier'], 3)}] "
                     f"(shuffled {v['mae_shuffled']:.3f})" for k, v in rec.items() if isinstance(v, dict)]
            print(f"   {pair}: matched {rec['n_matched']}/{rec['n_i']} px; " + '; '.join(items))
        if 'scene_match' in r:
            bad = [k for k, v in r['scene_match'].items() if not v]
            print(f"   added edit: scene identical to meta.json: {'yes' if not bad else 'NO ' + str(bad)}; "
                  f"pos maps max|diff| {r['pos_check_maxabs']}")
        if 'cpumon' in r:
            c = r['cpumon']
            print(f"   cpu% max {c['cpu_pct_max']:.0f} p99 {c['cpu_pct_p99']:.0f} mean {c['cpu_pct_mean']:.0f}; threads max "
                  f"{c['threads_max']}; gpu checks {c['gpu_checks']}, hits {len(c['gpu_hits'])}")
    if res:
        aggregate(res)


if __name__ == '__main__':
    main()
