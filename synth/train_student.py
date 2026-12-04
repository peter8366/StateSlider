"""Stage-1 training of the group slider student (LoRA + strength embedding on FLUX.2-klein-base-9B).

Data: teacher cases from gen_teacher.py (training-free CaT on real photo groups disjoint from the benchmark).
One sample = one group (3 views) at one shared strength u in {0, 1/8, ..., 1}; targets = the teacher latents of all views
at that u, laid out as a collage (see student.py). Loss = rectified-flow velocity regression on the target tokens
(object tokens weighted x2), independent noise per view, view order randomly permuted.
Stage 2 (progress-field synchronisation loss) is added on top of this script later.
"""
import argparse, glob, json, math, os, random, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'pylib')); sys.path.insert(0, str(ROOT / 'synth'))
from diffusers import Flux2Transformer2DModel, FlowMatchEulerDiscreteScheduler
from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu
from peft import LoraConfig, get_peft_model_state_dict
from student import Student, LORA_RE, GRID
from gs.klein import MODEL, VAE, pack, unpack, encode_texts
from run_bench import BENCH, CFG, load_masks


def time_shift(t, mu):
    return math.exp(mu) / (math.exp(mu) + (1 / t - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=str(Path(os.environ.get("STATESLIDER_DATA", "data")) / 'gs_teacher2')); ap.add_argument('--out', required=True)
    ap.add_argument('--steps', type=int, default=3000); ap.add_argument('--accum', type=int, default=4)
    ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--rank', type=int, default=32)
    ap.add_argument('--memfrac', type=float, default=0.75); ap.add_argument('--val_every', type=int, default=500)
    ap.add_argument('--save_every', type=int, default=500); ap.add_argument('--min_cases', type=int, default=20)
    ap.add_argument('--min_render_cases', type=int, default=0, help='wait until this many render cases exist (v2: renders still running)')
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--resume', default='')
    ap.add_argument('--last_every', type=int, default=0, help='11-14: also refresh last.pt (with the optimizer) every N steps, '
                    'without a ckpt_N file, so that a stopped run loses at most N steps')
    ap.add_argument('--stop_worker', default='', help='gpu id of the teacher worker to stop (STOP file) once enough cases exist')
    ap.add_argument('--max_dE', type=float, default=4.0, help='max cross-view colour spread added by the edit (endpoint minus source)'); ap.add_argument('--min_clipdir', type=float, default=0.08)
    ap.add_argument('--min_match', type=float, default=0.45)
    ap.add_argument('--render_data', default=str(Path(os.environ.get("STATESLIDER_DATA", "data")) / 'gs_render_cases'), help='synthetic cases with exact state maps')
    ap.add_argument('--p_render', type=float, default=0.3); ap.add_argument('--p_wmap', type=float, default=0.25)
    ap.add_argument('--p_ident', type=float, default=0.1, help='extra identity examples: state 0 -> exact source, any instruction')
    ap.add_argument('--render_edits', default='', help='render edit families used for training (default: all); the rest are held out')
    ap.add_argument('--holdout', default='', help='comma list of substrings: teacher cases whose instruction contains one are held out')
    ap.add_argument('--paraphrase', action='store_true', help='render cases: random paraphrase of the family instruction (never the benchmark wording)')
    ap.add_argument('--p_bw', type=float, default=0.0,
                    help='surface-edit teacher cases with binary coverage maps (synth/regen_binary.py): probability of a coverage sample')
    ap.add_argument('--coverage_growth', action='store_true',
                    help='surface-edit teacher cases: no fractional UNIFORM levels and no smooth W-maps (dissolves); only u=0/1 + coverage maps')
    ap.add_argument('--lam_sync', type=float, default=0.0,
                    help='cross-view state synchronisation: per-token progress must agree at DINOv3 mutual matches of the source views '
                         '(teacher uniform-level and identity samples; data/train_groups/<g>/matches.pt from synth/prep_matches.py)')
    ap.add_argument('--scalar_only', action='store_true',
                    help='ablation "strength, not state": the model only sees the mean state of each sample (a uniform map over '
                         'the object tokens) instead of the per-token state map; targets and losses are unchanged')
    ap.add_argument('--no_semb', action='store_true',
                    help='ablation (11-09): no mean-state MLP; its last layer is zero-initialised, so keeping it out of the optimizer '
                         'keeps its output exactly 0 (the timestep embedding gets no global progress); only the per-token map remains')
    ap.add_argument('--lam_state', type=float, default=0.0,
                    help='edit-direction projection loss: per-token progress of x0_hat along (endpoint - source) must match the target')
    ap.add_argument('--state_tangent', action='store_true',
                    help='first-order state error along the PROCESS CURVE: rendered groups (targets at 5 states) use the local '
                         'tangent dz/ds of the target trajectory instead of the chord (endpoint - source); identical for straight paths')
    ap.add_argument('--sync_all', action='store_true',
                    help='synchronisation loss on every sample with correspondences: rendered groups (exact object-space matches, '
                         '<render cases>/_matches) and all real samples (uniform, W-map, coverage, identity; DINOv3 matches)')
    ap.add_argument('--sync_residual', action='store_true',
                    help='commutator form: corresponding tokens must deviate equally from their COMMANDED state, '
                         '(pi_i - s_i) - (pi_j - s_j) -> 0; identical to the plain form for uniform maps')
    ap.add_argument('--specs', default=str(ROOT / 'data/process_specs.json'), help='process programs (synth/process_parser.py)')
    ap.add_argument('--p_stage', type=float, default=0.0,
                    help='probability of appending the parsed appearance stages to the instruction (process-aware conditioning)')
    a = ap.parse_args()
    dirs = [Path(d) for d in a.data.split(',')]
    torch.cuda.set_per_process_memory_fraction(a.memfrac)
    random.seed(a.seed); torch.manual_seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); (out / 'val').mkdir(exist_ok=True)
    (out / 'config.json').write_text(json.dumps(vars(a), indent=1))
    tcache = {}

    def text(hh, d):
        if hh not in tcache:
            t = torch.load(Path(d) / '_text' / f'{hh}.pt', map_location='cpu')
            tcache[hh] = dict(embeds=t['embeds'], ids=t['ids'])
        return tcache[hh]

    verdict, bad = {}, set()
    BENCH_T = ('look old, heavily worn and weathered', 'made of polished gold', 'to bright blue', 'with green moss')
    HOLD = tuple(t for t in a.holdout.split(',') if t)
    REDITS = set(e for e in a.render_edits.split(',') if e)
    PARA = {'gold': ['Turn the object into shiny gold.', 'Make the object golden and metallic.', 'Gild the whole object.',
                     'Make the object look like solid gold.'],
            'blue': ['Paint the object blue.', 'Recolor the object in vivid blue.', 'Make the object a strong blue color.',
                     'Turn the object blue.'],
            'moss': ['Make moss grow over the object.', 'Let green moss overgrow the object.', 'Make the object mossy.',
                     'Cover the surface of the object in moss.'],
            'aged': ['Make the object rusty and weathered.', 'Let the object rust and age.', 'Make the object look corroded and old.',
                     'Weather the object with rust.'],
            'burn': ['Make the object look burnt and charred.', 'Scorch the object until it is charred.', 'Burn the object.',
                     'Let fire char the surface of the object.'],
            'frost': ['Cover the object with frost.', 'Let frost form on the object.', 'Make the object frosted over.',
                      'Cover the surface of the object in ice crystals.'],
            # GroupSlide-3D v2 training families (11-11): the instruction itself + four rewordings
            'red': ['Change the color of the object to bright red.', 'Paint the object red.', 'Recolor the object in vivid red.',
                    'Make the object a strong red color.', 'Turn the object red.'],
            'chrome': ['Make the object look like it is made of polished chrome.', 'Turn the object into shiny chrome.',
                       'Chrome-plate the whole object.', 'Give the object a mirror-like chrome finish.',
                       'Make the object look like solid chrome metal.'],
            'dust': ['Cover the object with a thick layer of dust.', 'Let dust settle on the object.', 'Make the object dusty.',
                     'Cover the surface of the object in grey dust.', 'Let a thick coat of dust build up on the object.'],
            'mud': ['Cover the object with mud that dries and cracks.', 'Splash mud over the object and let it dry until it cracks.',
                    'Make the object muddy, with the mud drying into a cracked crust.', 'Coat the object in wet mud that dries and cracks.',
                    'Let mud cover the object and dry into cracks.'],
            'ivy': ['Cover the object with climbing ivy.', 'Let ivy climb up the object.', 'Make ivy grow over the object.',
                    'Overgrow the object with green ivy leaves.', 'Let climbing ivy cover the surface of the object.'],
            'mold': ['Make the object rot and grow mold.', 'Let the object decay and become moldy.', 'Make mold grow on the rotting object.',
                     'Make the object look rotten and covered in mold.', 'Let the object rot until mold appears.'],
            'heat': ['Heat the object until it glows red-hot.', 'Make the object glow red-hot from heat.',
                     'Heat the object until it is glowing hot.', 'Make the object look red-hot, like heated metal.',
                     'Let the object become incandescent with heat.'],
            'choco': ['Pour melted chocolate over the object.', 'Cover the object in melted chocolate.',
                      'Drip melted chocolate over the object.', 'Coat the object with glossy liquid chocolate.',
                      'Let melted chocolate run down over the object.'],
            'polka': ['Cover the object with red polka dots.', 'Decorate the object with red polka dots.',
                      'Add red polka dots all over the object.', 'Paint red dots over the object.', 'Give the object a red polka-dot pattern.'],
            'salt': ['Cover the object with white salt crystals.', 'Let white salt crystals form on the object.', 'Crust the object with salt.',
                     'Make salt crystals grow over the object.', 'Cover the surface of the object in a white salt crust.']}

    scores = {}

    def ok(f):
        """teacher-quality filter (audit): views synchronised, all views change, endpoints consistent across views
        (filter_teacher.py scores: colour spread dE, DINO match similarity) and the edit actually happened (CLIP dir)."""
        sc = scores.get(Path(f).parent.name)
        if sc is None: return False                                        # not scored yet
        dE_excess = sc['dE'] - sc['dE_src'] if 'dE_src' in sc else sc['dE'] - 4.0   # colour spread added by the edit
        if dE_excess > a.max_dE or sc['clip_dir'] < a.min_clipdir or (sc['matchsim'] or 0) < a.min_match: return False
        if f not in verdict:
            try:
                c = torch.load(f, map_location='cpu', weights_only=False)
            except Exception:
                return False                                               # still being written; retry later
            p = c['p'].numpy(); u = np.array(c['u'])
            chg = c['change'].numpy() if 'change' in c else np.ones(3)
            verdict[f] = bool((np.abs(p[:, 1:8] - u[1:8]) <= .1).all() and (np.abs(p[:, 8] - 1) <= .15).all()
                              and chg.min() >= chg.max() / 3 and not any(t in c['prompt'] for t in BENCH_T + HOLD))
        return verdict[f]

    def live_thresholds():
        """filter thresholds can be changed while training via <out>/filter.json (no restart needed)"""
        fj = out / 'filter.json'
        if fj.exists():
            try:
                t = json.load(open(fj))
                for k in ('max_dE', 'min_clipdir', 'min_match'):
                    if k in t and t[k] != getattr(a, k):
                        print(f'filter {k}: {getattr(a, k)} -> {t[k]}', flush=True); setattr(a, k, t[k])
            except Exception: pass

    def cases():
        live_thresholds()
        for d in dirs:
            sf = d / 'scores.json'
            if sf.exists():
                try: scores.update(json.load(open(sf)))
                except Exception: pass
        fs = sorted(f for d in dirs for f in glob.glob(f'{d}/*/case.pt'))
        return [f for f in fs if f not in bad and ok(f)]

    while len(cases()) < a.min_cases:                                      # wait BEFORE loading any model
        print('waiting for teacher data', len(cases()), flush=True); time.sleep(300)
    def n_render():
        return sum(1 for d in a.render_data.split(',') for f in glob.glob(f'{d}/*/case.pt')
                   if not REDITS or Path(f).parent.name.rsplit('__', 1)[-1] in REDITS)
    while n_render() < a.min_render_cases:
        print('waiting for render cases', n_render(), flush=True); time.sleep(300)
    if a.stop_worker:
        for d in dirs: (d / f'STOP_{a.stop_worker}').touch()
        while torch.cuda.mem_get_info()[0] < 30 * 2 ** 30:                   # the worker finishes its case and exits
            print('waiting for GPU memory', round(torch.cuda.mem_get_info()[0] / 2 ** 30, 1), 'GB free', flush=True); time.sleep(60)
    dev = 'cuda'
    # validation prompts are encoded before the 9B transformer is loaded (Qwen3-8B is freed right after)
    vmeta = [m for m in json.load(open(BENCH / 'meta.json')) if m['split'] == 'dev'][:2]
    vprompts = [vmeta[0]['edits']['aged'], vmeta[1]['edits']['gold']]      # benchmark instructions: held out from training
    ptexts = sorted({p for e in (REDITS or PARA) for p in PARA.get(e, [])}) if a.paraphrase else []
    aug = {}                                                               # instruction -> instruction + appearance stages
    if a.p_stage > 0:
        from process_parser import stage_sentence
        specs = json.load(open(a.specs))
        tprompts = set(ptexts)
        for d in [*dirs, *[Path(x) for x in a.render_data.split(',')]]:
            for f in glob.glob(f'{d}/_text/*.pt'):
                try: tprompts.add(torch.load(f, map_location='cpu', weights_only=False)['prompt'])
                except Exception: pass
        aug = {q: q + ' ' + stage_sentence(specs[q]) for q in tprompts if q in specs and stage_sentence(specs[q])}
        aug = {q: v for q, v in aug.items() if not any(t in v for t in BENCH_T + HOLD)}   # never benchmark / held-out wording
        print('stage-augmented instructions', len(aug), flush=True)
    enc = encode_texts((vprompts if a.val_every else []) + ptexts + sorted(aug.values())) if (a.val_every or ptexts or aug) else {}
    vtext = {p: enc[p] for p in vprompts} if a.val_every else {}
    ptext = {p: dict(embeds=enc[p]['embeds'].cpu(), ids=enc[p]['ids'].cpu()) for p in ptexts}
    atext = {q: dict(embeds=enc[v]['embeds'].cpu(), ids=enc[v]['ids'].cpu()) for q, v in aug.items()}

    def staged(prompt, tx):
        return atext[prompt] if prompt in atext and random.random() < a.p_stage else tx
    assert not any(t in p for p in ptexts for t in BENCH_T), 'benchmark wording in the paraphrases'
    tr = Flux2Transformer2DModel.from_pretrained(MODEL / 'transformer', local_files_only=True, torch_dtype=torch.bfloat16).to(dev)
    tr.requires_grad_(False)
    tr.add_adapter(LoraConfig(r=a.rank, lora_alpha=a.rank, init_lora_weights='gaussian', target_modules=LORA_RE))
    for n, p in tr.named_parameters():
        if 'lora_' in n: p.data = p.data.float()
    tr.enable_gradient_checkpointing(); tr.train()
    st = Student(tr, V=3, device=dev)
    if a.no_semb:
        for p_ in st.semb.parameters(): p_.requires_grad_(False)
    params = [p for n, p in tr.named_parameters() if p.requires_grad] + ([] if a.no_semb else list(st.semb.parameters())) + list(st.tokemb.parameters())
    print('trainable params', sum(p.numel() for p in params) / 1e6, 'M', flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    step0 = 0
    if a.resume:
        ck = torch.load(a.resume, map_location='cpu')
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(tr, ck['lora']); st.semb.load_state_dict(ck['semb']); step0 = ck['step']
        if 'tokemb' in ck: st.tokemb.load_state_dict(ck['tokemb'])
        if 'opt' in ck: opt.load_state_dict(ck['opt'])
        random.seed(a.seed + step0); torch.manual_seed(a.seed + step0)   # 11-14: fresh samples after a resume, not a replay of steps 0..
    mu = compute_empirical_mu(GRID * GRID, 20)

    rbad = set(); mcache = {}

    def matches(c, perm):
        g = c.get('group')
        if a.lam_sync <= 0 or g is None: return None
        if g not in mcache:
            f = ROOT / 'data/train_groups' / g / 'matches.pt'
            mcache[g] = torch.load(f, map_location='cpu')['idx'] if f.exists() else None
        idx = mcache[g]
        return None if idx is None else idx[perm][:, perm].to(dev)       # views permuted like the example

    def rmatches(obj, perm):
        if a.lam_sync <= 0 or not a.sync_all: return None
        key = 'R:' + obj
        if key not in mcache:
            f = Path(a.render_data.split(',')[0]) / '_matches' / f'{obj}.pt'
            if not f.exists(): return None                                 # not computed yet (v2: renders still running)
            mcache[key] = torch.load(f, map_location='cpu')['idx']
        idx = mcache[key]
        return None if idx is None else idx[perm][:, perm].to(dev)

    rc_cache = dict(t=0.0, fs=[])

    def render_cases():
        """render cases, re-listed at most every 2 min (11-11: the glob over ~10k case folders costs ~1 s on the throttled CPU)"""
        if time.time() - rc_cache['t'] > 120:
            rc_cache['fs'] = [f for d in a.render_data.split(',') for f in sorted(glob.glob(f'{d}/*/case.pt'))
                              if not REDITS or Path(f).parent.name.rsplit('__', 1)[-1] in REDITS]
            rc_cache['t'] = time.time()
        return [f for f in rc_cache['fs'] if f not in rbad] if rbad else rc_cache['fs']

    def phi(cal, W):
        """per-view map from transport weight (latent blend fraction) to measured perceptual progress"""
        q = np.asarray(cal['q'], dtype=np.float64); p = np.asarray(cal['p'], dtype=np.float64)
        o = np.argsort(q, kind='stable'); q, p = q[o], np.maximum.accumulate(p[o])
        return torch.from_numpy(np.interp(W.numpy().astype(np.float64), q, p)).float().clamp(0, 1.2)

    def sample_example():
        """one training example (src, target, per-token state map, global strength, loss weights, text):
        synthetic render with exact state (p_render) | teacher W-map sample (p_wmap) | teacher uniform level"""
        perm = torch.randperm(3); r = random.random(); rc = render_cases()
        if random.random() < a.p_ident:                                   # u = 0 must reproduce the source exactly
            cs = cases()
            if not cs: return None
            f = random.choice(cs)
            try: c = torch.load(f, map_location='cpu', weights_only=False)
            except Exception: bad.add(f); return None
            tm = c['tmask']; src = c['src'].float(); x0 = src.clone(); sm = torch.zeros_like(tm, dtype=torch.float)
            tx = text(c['text'], Path(f).parent.parent)
            w = (1 + tm.float())[perm][None, :, :, None].to(dev)
            return src[perm][None].to(dev), x0[perm][None].to(dev), sm[perm][None], 0.0, w, tx, c['end'].float()[perm][None].to(dev), tm[perm][None].to(dev), matches(c, perm), None, 'ident'
        if rc and r < a.p_render:
            f = random.choice(rc)
            try: c = torch.load(f, map_location='cpu', weights_only=False)
            except Exception: rbad.add(f); return None
            k = random.randrange(len(c['s']))
            src, x0, sm, tm = c['src'].float(), c['tgt'][:, k].float(), c['smap'][:, k].float(), c['tmask']
            endl = c['tgt'][:, -1].float(); sidx = rmatches(c['obj'], perm); kind = 'render'; tang = None
            if a.state_tangent:                      # local process tangent dz/ds per token from the neighbouring states
                km, kp = max(k - 1, 0), min(k + 1, len(c['s']) - 1)
                ds = (c['smap'][:, kp] - c['smap'][:, km]).float(); dz = (c['tgt'][:, kp] - c['tgt'][:, km]).float()
                tg = dz / ds.clamp(min=1e-3)[..., None]; ch = endl - src
                nch, ntg = (ch * ch).sum(-1), (tg * tg).sum(-1)
                okt = (ds >= .1) & (ntg > .25 * nch) & (ntg < 4 * nch)       # well-conditioned; else the chord
                tang = torch.where(okt[..., None], tg, ch)[perm][None].to(dev)
            if a.paraphrase and c['edit'] in PARA:
                q = random.choice(PARA[c['edit']]); tx = staged(q, ptext[q])
            else:
                tx = staged(c['prompt'], text(c['text'], Path(f).parent.parent))
        else:
            cs = cases()
            if not cs: return None
            f = random.choice(cs)
            try: c = torch.load(f, map_location='cpu', weights_only=False)
            except Exception: bad.add(f); return None
            tm = c['tmask']; src = c['src'].float(); tx = staged(c['prompt'], text(c['text'], Path(f).parent.parent)); endl = c['end'].float()
            sidx = matches(c, perm) if a.sync_all else None; kind = 'teacher'; tang = None
            surf = 'bwlat' in c and a.p_bw > 0
            if surf and random.random() < a.p_bw:                              # coverage state: every token covered or not
                j = random.randrange(c['bwlat'].shape[1])
                x0 = c['bwlat'][:, j].float(); sm = c['bwmap'][:, j].float() * tm.float()
            elif r < a.p_render + a.p_wmap and 'wmap' in c and 'calib' in c and not (surf and a.coverage_growth):
                j = random.randrange(c['wmap'].shape[1])
                x0 = c['wlat'][:, j].float()
                sm = torch.stack([phi(c['calib'][i], c['wmap'][i, j].float()) for i in range(3)]) * tm.float()
            else:
                k = random.choice([0, 8]) if (surf and a.coverage_growth) else random.randrange(9)
                x0 = c['tgt'][:, k].float(); sm = c['u'][k] * tm.float(); sidx = matches(c, perm)
        om = tm.float()
        u = float((sm * om).sum() / om.sum().clamp(min=1))
        w = (1 + om)[perm][None, :, :, None].to(dev)
        return src[perm][None].to(dev), x0[perm][None].to(dev), sm[perm][None], u, w, tx, endl[perm][None].to(dev), tm[perm][None].to(dev), sidx, tang, kind

    # validation: two benchmark dev groups (dev split is for model selection; test split untouched)
    vae = VAE() if a.val_every else None
    t0 = time.time(); hist = []; comp = {'fm': [], 'state': [], 'sync': []}   # loss terms, logged every 20 steps
    for step in range(step0, a.steps):
        opt.zero_grad(set_to_none=True)
        lsum = 0.
        for _ in range(a.accum):
            ex = sample_example()
            if ex is None: continue
            src, x0, smap, u, w, tx, endl, tmk, sidx, tang, kind = ex
            if a.scalar_only and smap is not None:                      # same data and targets, scalar control only
                om_ = tmk.float().to(smap.device) if tmk.any() else torch.ones_like(smap)
                smap = (smap * om_).sum() / om_.sum().clamp(min=1) * om_
            tt = random.random() if random.random() < .5 else time_shift(max(random.random(), 1e-3), mu)
            sg = min(max(tt, 1e-3), 1.0)
            eps = torch.randn_like(x0)
            zt = (1 - sg) * x0 + sg * eps
            with torch.autocast('cuda', dtype=torch.bfloat16):
                v = st.velocity(zt, src, torch.tensor([sg]), torch.tensor([float(u)]), tx, smap)
            loss = ((v - (eps - x0)) ** 2 * w).mean() / w.mean(); comp['fm'].append(float(loss))
            if a.lam_state > 0:
                # first-order state error along the process curve: e = <x0_hat - x0, T> / |T|^2 with T the local tangent
                # (rendered groups, --state_tangent) or the chord d = endpoint - source (then e = pi(x0_hat) - pi(x0))
                x0h = zt - sg * v; d = endl - src; dn = (d * d).sum(-1)                       # (1,3,N)
                obj = tmk.bool() & (dn > 0.3 * dn[tmk.bool()].median().clamp(min=1e-6)) if tmk.any() else dn > 0
                if obj.any():
                    T = tang if tang is not None else d
                    e = ((x0h - x0) * T).sum(-1) / (T * T).sum(-1).clamp(min=1e-6)
                    ls_ = (1 - sg) * (e[obj] ** 2).mean(); comp['state'].append(float(ls_)); loss = loss + a.lam_state * ls_
            if a.lam_sync > 0 and sidx is not None:
                x0h = zt - sg * v; d = endl - src; dn = (d * d).sum(-1)                       # (1,3,N)
                good = tmk.bool() & (dn > 0.3 * dn[tmk.bool()].median().clamp(min=1e-6)) if tmk.any() else dn > 0
                ph = (((x0h - src) * d).sum(-1) / dn.clamp(min=1e-6)).clamp(-.5, 1.5)[0]        # (3,N) rendered state
                if a.sync_residual:                                 # residual w.r.t. the commanded state (commutator form)
                    if kind == 'render' and tang is not None:       # exact targets: the first-order state error
                        ph = (((x0h - x0) * tang).sum(-1) / (tang * tang).sum(-1).clamp(min=1e-6)).clamp(-1, 1)[0]
                    else:
                        ph = ph - smap.to(ph.device)[0]
                terms = []
                for i in range(3):
                    for j in range(3):
                        if i == j: continue
                        q = sidx[i, j]; mm = (q >= 0) & good[0, i]                 # (never rebind ok: the filter)
                        mm = mm & good[0, j][q.clamp(min=0)]
                        if mm.any(): terms.append((ph[i][mm] - ph[j][q[mm]]) ** 2)
                if terms:
                    ly_ = (1 - sg) * torch.cat(terms).mean(); comp['sync'].append(float(ly_)); loss = loss + a.lam_sync * ly_
            if not torch.isfinite(loss):
                print('non-finite loss, micro-step skipped', flush=True); continue
            (loss / a.accum).backward(); lsum += float(loss) / a.accum
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not torch.isfinite(gn):
            print('non-finite grad, step skipped', flush=True); opt.zero_grad(set_to_none=True); continue
        opt.step(); hist.append(lsum)
        if (step + 1) % 20 == 0:
            parts = ' '.join(f'{k} {np.mean(v[-80:]):.4f}' for k, v in comp.items() if v)
            print(f'step {step + 1} loss {np.mean(hist[-20:]):.4f} [{parts}] cases {len(cases())} {(time.time() - t0) / (step + 1 - step0):.1f}s/step '
                  f'mem {torch.cuda.max_memory_allocated() / 2 ** 30:.1f}GB', flush=True)
        full = a.save_every and (step + 1) % a.save_every == 0
        if full or (a.last_every and (step + 1) % a.last_every == 0):
            base_ck = dict(lora=get_peft_model_state_dict(tr), semb=st.semb.state_dict(), tokemb=st.tokemb.state_dict(), step=step + 1)
            for obj, path in ((dict(base_ck, opt=opt.state_dict()), out / 'last.pt'),) + (((base_ck, out / f'ckpt_{step + 1}.pt'),) if full else ()):
                tmp = path.with_name(path.name + '.tmp'); torch.save(obj, tmp); os.replace(tmp, path)
            (out / 'cases_used.json').write_text(json.dumps(cases()))
        if a.val_every and (step + 1) % a.val_every == 0:
            tr.eval()
            for m, vp in zip(vmeta, vprompts):
                gdir = BENCH / m['id']
                ims = [Image.open(gdir / f'v{i}.png').convert('RGB') for i in range(3)]
                srcv = pack(vae.encode(ims)).to(dev); mk = load_masks(gdir, 3, CFG['dilate']).to(dev)
                rows = []
                for u in [0., .3, .5, .6, .9, 1.]:                      # .3/.6/.9 are not training levels
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        z = st.sample(srcv, vtext[vp], u, steps=20, seed=0, mask=mk)
                    rows.append(vae.decode(unpack(z)))
                # spatial state map: growth from the bottom of each view (state = row position), mean ~0.5
                yy = torch.arange(GRID).float().repeat_interleave(GRID) / (GRID - 1)
                sm = yy[None].expand(3, -1) * (mk[..., 0] > .5).float().cpu()
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    z = st.sample(srcv, vtext[vp], 0.5, steps=20, seed=0, mask=mk, smap=sm)
                rows.append(vae.decode(unpack(z)))
                t = 160; S = Image.new('RGB', ((len(rows) + 1) * t, 3 * t))
                for i in range(3):
                    S.paste(ims[i].resize((t, t)), (0, i * t))
                    for kk in range(len(rows)): S.paste(rows[kk][i].resize((t, t)), ((kk + 1) * t, i * t))
                S.save(out / 'val' / f'{m["id"]}_step{step + 1}.jpg', quality=85)
            tr.train()
            print('val saved', step + 1, flush=True)
    (out / 'loss.json').write_text(json.dumps(hist))
    print('TRAIN_DONE', flush=True)


if __name__ == '__main__':
    main()
