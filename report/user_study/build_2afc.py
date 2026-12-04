"""Build the 2AFC user-study page (self-contained HTML) for the group-slider paper.

Trials: one real test case, one instruction, two methods (A/B, order randomized per rater). Each method is shown as a grid
of the three photos (rows) at the input and u = 0.25, 0.5, 0.75 (columns). Two questions per trial:
  Q1 synchronization: which result changes the three photos together (same parts, same amount, at each step)?
  Q2 partial-state realism: which result shows more natural intermediate states for the instruction?
Comparisons (cases sampled once with a fixed seed, stratified by edit):
  v1: ours vs Kontinuous Kontext (18), ours vs FlowSlider (18), ours vs Edicho + crossfade (12, growth edits only).
  v2 (after the external review): fewer KK/FlowSlider trials (8 + 8) and the strongest controls added: Edicho + crossfade
      (10), the calibrated strength slider on our backbone (12; same editor, strength instead of state) and the wipe
      composite of our own full edit through our maps (12, growth edits; isolates the learned renderer).
Usage: build_2afc.py [v1|v2]  (default v1; v2 writes *_v2 files and prefixes its trial/strip ids, so both keys can coexist)
Ours = the paper's protocol: gravity-onset state maps (w = 0.2) for growth edits (aged, moss), uniform map for tints.
Outputs: report/user_study_2afc.html (strips embedded, method names hidden behind opaque ids) and
report/user_study/key_2afc.json (opaque id -> case, method; never shared with raters).
"""
import base64, io, json, random, sys
import os
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
X = Path(os.environ.get("STATESLIDER_BASELINE_RUNS", "runs"))
SRC = {'ours': lambda g, e: (ROOT / 'runs/real_test_v4_2500' / g / e, 'uniform' if e in ('gold', 'blue') else 'onset'),
       'kk': lambda g, e: (X / 'test_ext' / g / e, 'kk'),
       'fsl': lambda g, e: (X / 'test_ext' / g / e, 'fsl'),
       'edxf': lambda g, e: (X / 'test_group' / g / e, 'edichoxf'),
       'tf': lambda g, e: (X / 'test_cat' / g / e, 'cat'),
       'wipe': lambda g, e: (X / 'test_wipe' / g / e, 'wipe'),
       'ours3d': lambda g, e: (ROOT / 'runs/real_test_v4_2500_3dr' / g / e, 'onset'),        # v3: default 3D onsets
       'ourscib': lambda g, e: (ROOT / 'runs/real_test_v4_2500_3dr' / g / e, 'onset_cib'),   # v3: composite-then-refine (3D onsets)
       'wipe3d': lambda g, e: (X / 'test_wipe3dr' / g / e, 'wipe3dr'),                       # our endpoint through the same 3D maps
       'oursms': lambda g, e: (ROOT / 'runs/real_ms_v5_2500' / g / e, 'onset'),              # multi-stage model, real burn/frost
       'mscomp': lambda g, e: (X / 'test_ms_comp' / g / e, 'mscomp'),                         # its endpoint through the same maps
       # v4 study (11-06): the process-aware model v6 (programs + composite-then-refine for programs with a front)
       # sampling rule of the paper: composite-then-refine only for programs with a sharp front (moss); wide fronts (aged)
       # and uniform programs (tints) are rendered from noise
       'v6cib': lambda g, e: (ROOT / 'runs/real_test_v6_3000' / g / e, 'onset_cib' if e == 'moss' else 'onset'),
       'wipev6': lambda g, e: (X / 'test_wipe_v6' / g / e, 'wipev6'),                         # v6's endpoint through the same maps
       # multi-stage, real burn / frost, with the sampling rule of the paper: composite-then-refine only for stages that are
       # partial versions of the end state (stage kind: frost partial, fire distinct -> from noise; data/process_stagekind.json)
       'v6ms': lambda g, e: (ROOT / 'runs/real_ms_v6_3000' / g / e, 'onset' if e == 'burn' else 'onset_cib'),
       'mscompv6': lambda g, e: (X / 'test_ms_comp_v6' / g / e, 'mscompv6')}
MS_PROMPT = {'burn': 'Make the {} look burnt and charred.', 'frost': 'Cover the {} with frost.'}
PLANS = {'v1': [('kk', {'aged': 5, 'gold': 4, 'blue': 4, 'moss': 5}),
                ('fsl', {'aged': 5, 'gold': 4, 'blue': 4, 'moss': 5}),
                ('edxf', {'aged': 6, 'moss': 6})],
         'v2': [('kk', {'aged': 2, 'gold': 2, 'blue': 2, 'moss': 2}),
                ('fsl', {'aged': 2, 'gold': 2, 'blue': 2, 'moss': 2}),
                ('edxf', {'aged': 5, 'moss': 5}),
                ('tf', {'aged': 4, 'gold': 2, 'blue': 2, 'moss': 4}),
                ('wipe', {'aged': 6, 'moss': 6})],
         # v3 (after review #3): the decisive tests -- our renderer vs a composite through the SAME maps (coverage and
         # multi-stage), plus the strongest group editor and a single-image slider
         # rev 2 (11-04): composite-then-refine is better synchronized than plain rendering on GroupSlide-3D, so it is the
         # coverage variant against the baselines; both variants are tested against the same-map composite
         'v3': [(('ourscib', 'wipe3d'), {'aged': 6, 'moss': 6}), (('ours3d', 'wipe3d'), {'aged': 4, 'moss': 4}),
                (('ourscib', 'edxf'), {'aged': 3, 'moss': 3}), (('ourscib', 'kk'), {'aged': 2, 'moss': 2}),
                (('oursms', 'mscomp'), {'burn': 8, 'frost': 6})],
         # v4 (11-06): the new model; decisive = renderer vs a composite through the SAME process maps (coverage and
         # multi-stage), plus the strongest group editor, a single-image slider and tints
         'v4': [(('v6cib', 'wipev6'), {'aged': 6, 'moss': 6}), (('v6cib', 'edxf'), {'aged': 3, 'moss': 3}),
                (('v6cib', 'kk'), {'aged': 2, 'moss': 2, 'gold': 2, 'blue': 2}), (('v6ms', 'mscompv6'), {'burn': 7, 'frost': 7})]}
REV = {'v3': 'v3r2', 'v4': 'v4r3'}                    # page/storage tag: a rebuilt page never reads answers stored by an older build
CELL = 156


def ok(m, g, e):
    d, pre = SRC[m](g, e)
    return all((d / f'{pre}_v{k}_u{u}.png').exists() for k in range(3) for u in range(5))


def strip(m, g, e):
    d, pre = SRC[m](g, e)
    S = Image.new('RGB', (4 * CELL + 3 * 4, 3 * CELL + 2 * 4), (255, 255, 255))
    for k in range(3):
        cols = [ROOT / 'data/bench' / g / f'v{k}.png'] + [d / f'{pre}_v{k}_u{u}.png' for u in (1, 2, 3)]
        for c, f in enumerate(cols):
            S.paste(Image.open(f).convert('RGB').resize((CELL, CELL), Image.LANCZOS), (c * (CELL + 4), k * (CELL + 4)))
    buf = io.BytesIO(); S.save(buf, 'JPEG', quality=84)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()


def main():
    ver = sys.argv[1] if len(sys.argv) > 1 else 'v1'; PLAN = PLANS[ver]
    pid, sfx = ('', '') if ver == 'v1' else (ver, '_' + ver)
    meta = {m['id']: m for m in json.load(open(ROOT / 'data/bench/meta.json')) if m['split'] == 'test'}
    rng = random.Random(2027)
    trials, key, used = [], {}, {}
    sid = 0
    for spec, per_edit in PLAN:
        ours, base = spec if isinstance(spec, tuple) else ('ours', spec)
        for e, n in per_edit.items():
            cands = [g for g in sorted(meta) if ok(ours, g, e) and ok(base, g, e)]
            fresh = [g for g in cands if g not in used.get(e, set())]          # spread cases over comparisons
            pick = rng.sample(fresh, n) if len(fresh) >= n else fresh + rng.sample([g for g in cands if g not in fresh], n - len(fresh))
            for g in pick:
                used.setdefault(e, set()).add(g)
                ids = []
                for m in (ours, base):
                    s = f'{pid}s{sid:03d}'; sid += 1
                    key[s] = dict(group=g, edit=e, method='ours' if m == ours else m, variant=m); ids.append((s, strip(m, g, e)))
                rng.shuffle(ids)
                instr = meta[g]['edits'][e] if e in meta[g]['edits'] else MS_PROMPT[e].format(meta[g]['noun'])
                trials.append(dict(id=f'{pid}t{len(trials):02d}', instr=instr, comp=base,
                                   a=ids[0][0], b=ids[1][0]))
                key[ids[0][0]]['img'] = ids[0][1]; key[ids[1][0]]['img'] = ids[1][1]
    imgs = {s: v.pop('img') for s, v in key.items()}
    for t in trials: t.pop('comp')
    (ROOT / f'report/user_study/key_2afc{sfx}.json').write_text(json.dumps(dict(key=key, trials=trials), indent=1))
    html = (ROOT / 'report/user_study/template_2afc.html').read_text()
    html = html.replace('/*TRIALS*/[]', json.dumps(trials)).replace('/*IMGS*/{}', json.dumps(imgs)).replace("/*STUDY*/'v1'", json.dumps(REV.get(ver, ver)))
    out = ROOT / f'report/user_study_2afc{sfx}.html'; out.write_text(html)
    print('trials', len(trials), 'strips', len(imgs), 'html MB', round(out.stat().st_size / 2 ** 20, 1))


if __name__ == '__main__':
    main()
