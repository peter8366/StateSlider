"""Evaluate the saved GroupSlide-3D trajectories with the real-photo metrics.

No image generation or editing is performed. Definitions and pretrained models
are those in ../evaluate.py; unused diagnostic metrics are omitted and LPIPS /
MUSIQ inference is batched. --calibrate checks this against that evaluator.

Example (one process per free GPU):
  CUDA_VISIBLE_DEVICES=0 python compute_common_metrics_v2.py --shard 0 --shards 2
  CUDA_VISIBLE_DEVICES=1 python compute_common_metrics_v2.py --shard 1 --shards 2
  python compute_common_metrics_v2.py --spread
  python compute_common_metrics_v2.py --aggregate
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

P = Path(__file__).resolve().parent
ROOT = P.parent
sys.path.insert(0, str(ROOT))
OUT = P / 'results_v2'
METHODS = ('kk', 'fsl', 'sle', 'edxf', 'gexf', 'mafxf', 'ours')
EDITS = ('moss', 'aged', 'burn', 'frost')
KEYS = ('PSE', 'EC-x', 'Smooth-CV-LPIPS', 'CLIP-dir', 'BG-LPIPS', 'MatchSim(1)', 'MUSIQ')
HELD = (ROOT / 'data/gso_bench/heldout32.txt').read_text().strip().split(',')


def paths(group, edit, method):
    cov = edit in ('moss', 'aged')
    gdir = ROOT / ('data/gso_bench' if cov else 'data/gso_bench_ms') / group
    if method == 'ours':
        run = 'runs/gso_v6_3000' if cov else 'runs/gso_v6_3000ms'
        prefix = dict(moss='onset_cib', aged='onset', burn='oracle', frost='oracle_cib')[edit]
    elif method in ('kk', 'fsl'):
        run = 'runs/gso_ext' if cov else 'runs/gso_ext_ms'
        prefix = method
    else:
        run, prefix = 'runs/gso_b9', method
    return gdir, ROOT / run / group / edit, prefix


def jobs():
    return [(g, e, m) for g in HELD for e in EDITS for m in METHODS]


def preflight():
    missing = []
    for g, e, m in jobs():
        gd, cd, pre = paths(g, e, m)
        files = [gd / f'{tag}{i}.png' for tag in ('v', 'm') for i in range(3)]
        files += [cd / f'{pre}_v{i}_u{k}.png' for i in range(3) for k in range(5)]
        missing += [str(p) for p in files if not p.is_file()]
    if missing:
        raise RuntimeError(f'Missing {len(missing)} inputs: {missing[:10]}')
    print(f'Preflight: {len(jobs())} complete method/case trajectories.', flush=True)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance():
    return {'dataset': 'GroupSlide-3D heldout32', 'edits': list(EDITS),
            'objects': HELD, 'slider': [0, .25, .5, .75, 1],
            'protocol': 'Coverage: inferred maps. Burn/frost: GT maps for ours, native controls for baselines.',
            'evaluation_sha256': digest(ROOT / 'evaluate.py'),
            'script_sha256': digest(Path(__file__)),
            'spread_evaluation_sha256': digest(ROOT / 'eval/real_spread.py')}


def make_context(E, gdir):
    import torch
    from evaluate import bg_mask
    from gs.corr import token_mask, mutual_matches
    src = [Image.open(gdir / f'v{i}.png').convert('RGB') for i in range(3)]
    tm = torch.stack([token_mask(Image.open(gdir / f'm{i}.png')) for i in range(3)]).cuda()
    idx, w = mutual_matches(E.dino(src), tm, .45)
    return dict(src=src, tmask=tm, idx=idx.cuda(), w=w, cs=E.cimg(src),
                bg=torch.from_numpy(np.stack([bg_mask(gdir, i) for i in range(3)])).cuda())


def evaluate_selected(E, context, noun, edit, cdir, prefix):
    import torch
    import torch.nn.functional as F
    from evaluate import TARGET, pearson
    Y = [[Image.open(cdir / f'{prefix}_v{i}_u{k}.png').convert('RGB') for k in range(5)] for i in range(3)]
    all_y = [y for view in Y for y in view]
    with torch.no_grad():
        tgt, srct = E.ctxt([TARGET[edit].format(o=noun), f'a photo of a {noun}'])
        tdir = F.normalize(tgt - srct, dim=0)
        ce = E.cimg(all_y).reshape(3, 5, -1)
        cs = context['cs']
        prog = (ce - cs[:, None]) @ tdir
        r = {'CLIP-dir': float((F.normalize(ce[:, -1] - cs, dim=-1) @ tdir).mean()),
             'PSE': float(prog[:, 1:].std(0, unbiased=False).mean() / prog[:, -1].mean().clamp(min=1e-4))}
        # Convert exactly as Evaluator.lpips; retain per-view population CV.
        x = torch.from_numpy(np.stack([np.asarray(im, np.float32) / 127.5 - 1 for im in all_y])).permute(0, 3, 1, 2).cuda().reshape(3, 5, 3, 512, 512)
        src = torch.from_numpy(np.stack([np.asarray(im, np.float32) / 127.5 - 1 for im in context['src']])).permute(0, 3, 1, 2).cuda()
        a = src[:, None].expand(-1, 4, -1, -1, -1).reshape(12, 3, 512, 512)
        b = x[:, 1:].reshape(12, 3, 512, 512)
        d = E.lps(a, b).reshape(3, 4, 512, 512)
        mask = context['bg'][:, None]
        bg = (d * mask).sum((-2, -1)) / mask.sum((-2, -1)).clamp(min=1)
        st = E.lp(x[:, :-1].reshape(12, 3, 512, 512), b).reshape(3, 4).cpu().numpy().astype(np.float64)
        r['BG-LPIPS'] = float(bg.double().mean())
        r['Smooth-CV-LPIPS'] = float((st.std(1) / np.maximum(st.mean(1), 1e-6)).mean())
        fd = E.dino(all_y).reshape(3, 5, 1024, -1)
        idx = context['idx']
        ms, ec = [], []
        change = 1 - (fd * fd[:, :1]).sum(-1)
        for i in range(3):
            for j in range(3):
                if i == j:
                    continue
                ok = idx[i, j] >= 0
                q = idx[i, j][ok]
                if ok.sum() >= 5:
                    ms.append(float((fd[i, -1][ok] * fd[j, -1][q]).sum(-1).mean()))
        # Keep the original accumulation order for EC.
        for k in (1, 2, 3):
            for i in range(3):
                for j in range(3):
                    if i == j:
                        continue
                    ok = idx[i, j] >= 0
                    if ok.sum() >= 10:
                        ec.append(pearson(change[i, k][ok], change[j, k][idx[i, j][ok]]))
        r['MatchSim(1)'] = float(np.mean(ms)) if ms else float('nan')
        r['EC-x'] = float(np.mean(ec)) if ec else float('nan')
        # to_tensor's uint8 -> float32 / 255 conversion, in batches of four.
        qi = torch.from_numpy(np.stack([np.asarray(Y[i][k]) for i in range(3) for k in range(1, 5)])).permute(0, 3, 1, 2).float().div(255).cuda()
        quality = torch.cat([E.iqa['musiq'](b).flatten() for b in qi.split(4)]).double()
        r['MUSIQ'] = float(quality.mean())
    return r


def calibrate(E):
    from evaluate import eval_case
    specs = [('db_duck_toy', 'moss', 'edxf', ROOT / 'data/bench/db_duck_toy',
              ROOT / 'runs/real_b9/db_duck_toy/moss', 'edxf', 'rubber duck toy')]
    specs += [('HAMMER_BALL', e, m, *paths('HAMMER_BALL', e, m), 'object')
              for e, m in [('burn', 'ours'), ('moss', 'kk'), ('frost', 'sle')]]
    checks = []
    for g, e, m, gd, cd, prefix, noun in specs:
        c = make_context(E, gd)
        t = time.time()
        original = eval_case(E, gd, noun, e, prefix, cd, c['src'], c['idx'], c['w'], c['tmask'])
        old_seconds = time.time() - t
        t = time.time()
        new = evaluate_selected(E, c, noun, e, cd, prefix)
        elapsed = time.time() - t
        for key in KEYS:
            # Much tighter than table rounding; batch kernels can change float32 rounding.
            assert abs(new[key] - original[key]) <= (1e-4 if key == 'MUSIQ' else 1e-5), (g, e, m, key, original[key], new[key])
        check = {'group': g, 'edit': e, 'method': m, 'original_seconds': old_seconds, 'batched_seconds': elapsed,
                 'metrics': {k: {'original': original[k], 'batched': new[k], 'delta': new[k] - original[k]} for k in KEYS}}
        checks.append(check)
        print(f'Calibration {g}/{e}/{m}: original {old_seconds:.2f}s, batched {elapsed:.2f}s; passed.', flush=True)
    (OUT / 'common_metric_batch_calibration.json').write_text(json.dumps({'checks': checks, **provenance()}, indent=2))


def compute(shard, shards):
    import torch
    from evaluate import Evaluator
    torch.set_num_threads(4)
    E = Evaluator()
    E.iqa.pop('clipiqa')
    output = OUT / f'gso_common_shard_{shard:02d}.json'
    rows = json.loads(output.read_text())['rows'] if output.exists() else []
    done = {(r['group'], r['edit'], r['method']) for r in rows}
    subset = [j for j in jobs() if HELD.index(j[0]) % shards == shard]
    start = time.time()
    cached_gdir, context = None, None
    for group, edit, method in subset:
        if (group, edit, method) in done:
            continue
        gd, cd, prefix = paths(group, edit, method)
        if gd != cached_gdir:
            context = make_context(E, gd)
            cached_gdir = gd
        r = evaluate_selected(E, context, 'object', edit, cd, prefix)
        assert all(np.isfinite(v) for v in r.values()), (group, edit, method, r)
        rows.append(dict(group=group, edit=edit, method=method, source=str(cd), prefix=prefix, **r))
        output.write_text(json.dumps({'shard': shard, 'shards': shards, 'rows': rows, **provenance()}, indent=2))
        if len(rows) % 7 == 0:
            print(f'{len(rows)}/{len(subset)} {group}/{edit} elapsed {time.time()-start:.1f}s', flush=True)
    print(f'Completed shard {shard}: {len(rows)} cases.', flush=True)


def spread():
    from eval.real_spread import case
    todo = [j for j in jobs() if j[1] in ('moss', 'aged')]
    def one(job):
        g, e, m = job
        gd, cd, pre = paths(g, e, m)
        val = case(gd, cd, pre)
        assert val is None or np.isfinite(val), job
        return dict(group=g, edit=e, method=m, Spread=val)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = []
        for r in pool.map(one, todo):
            rows.append(r)
            if len(rows) % 56 == 0:
                print(f'Spread {len(rows)}/{len(todo)}', flush=True)
    (OUT / 'gso_common_spread.json').write_text(json.dumps({'rows': rows, **provenance()}, indent=2))


def aggregate():
    rows = []
    for file in sorted(OUT.glob('gso_common_shard_*.json')):
        rows += json.loads(file.read_text())['rows']
    assert len(rows) == len(jobs()) == len({(r['group'], r['edit'], r['method']) for r in rows})
    sp = json.loads((OUT / 'gso_common_spread.json').read_text())['rows']
    spread_lookup = {(r['group'], r['edit'], r['method']): r['Spread'] for r in sp}
    spread_common = [(g, e) for g in HELD for e in ('moss', 'aged')
                     if all(spread_lookup[g, e, m] is not None for m in METHODS)]
    summary, family = {}, {}
    for m in METHODS:
        rr = [r for r in rows if r['method'] == m]
        ss = [spread_lookup[g, e, m] for g, e in spread_common]
        assert len(rr) == 128 and ss
        summary[m] = {'n': len(rr), 'n_spread': len(ss), 'Spread': float(np.mean(ss))}
        for k in KEYS:
            summary[m]['PSEmed' if k == 'PSE' else k] = float((np.median if k == 'PSE' else np.mean)([r[k] for r in rr]))
        family[m] = {}
        for e in EDITS:
            er = [r for r in rr if r['edit'] == e]
            family[m][e] = {'n': len(er), **{('PSEmed' if k == 'PSE' else k): float((np.median if k == 'PSE' else np.mean)([r[k] for r in er])) for k in KEYS}}
    result = {'summary': summary, 'by_family': family, 'rows': rows, 'spread_rows': sp,
              'spread_common_cases': spread_common,
              'spread_invalid': [r for r in sp if r['Spread'] is None], **provenance()}
    (OUT / 'gso_common_metrics.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--shards', type=int, default=2)
    ap.add_argument('--calibrate', action='store_true')
    ap.add_argument('--spread', action='store_true')
    ap.add_argument('--aggregate', action='store_true')
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    preflight()
    if a.calibrate:
        import torch
        from evaluate import Evaluator
        torch.set_num_threads(4)
        ev = Evaluator()
        ev.iqa.pop('clipiqa')
        calibrate(ev)
    elif a.spread:
        spread()
    elif a.aggregate:
        aggregate()
    else:
        compute(a.shard, a.shards)
