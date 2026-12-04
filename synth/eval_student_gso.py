"""Evaluate a student checkpoint on the GroupSlide-3D benchmark (exact per-pixel state maps).
Modes per (object, edit), u in {0, .25, .5, .75, 1}:
  oracle   : condition on the ground-truth state maps of the renders at that u (state control: does it render the
             physical partial state?)
  uniform  : condition on u * object mask (the plain scalar slider; for growth edits this asks for a uniform thin layer)
  onset    : scalar slider through an ONSET FIELD (no ground truth): the student's own full edit gives a per-token change
             saliency, averaged over DINOv3 mutual matches of the source views (shared order), smoothed and rank-equalised
             inside the mask -> tau(x) in [0,1]; state map s(x,u) = clip((u(1+w) - tau(x))/w, 0, 1), w = --front.
             Covered fraction ~ u, onset order identical at corresponding points by construction.
  oracle_ci / onset_ci : composite-then-refine - the token composite src + S (z1 - src) with the student's own endpoint
             z1 is re-noised to sigma ~ --ci_sigma and refined by the student conditioned on the same map S.
  oracle_cib / onset_cib : the same with a BINARISED composite init (tokens with S >= .5 start from the endpoint), so no
             ghosted half-blended tokens enter the refinement; the conditioning map stays fractional.
Writes <out>/<obj>/<edit>/<mode>_v{k}_u{K}.png for eval/sync_metrics.py (--prefix oracle | uniform).
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np, torch, cv2
import torch.nn.functional as F
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'pylib')); sys.path.insert(0, str(ROOT / 'synth'))
from diffusers import Flux2Transformer2DModel
from peft import LoraConfig, set_peft_model_state_dict
from student import Student, LORA_RE
from gs.klein import MODEL, VAE, pack, unpack, encode_texts
from run_bench import CFG, load_masks
from run_cat import schedule
from gs.corr import Features, token_mask, mutual_matches

EDITS = {'gold': 'Make the object look like it is made of polished gold.', 'blue': 'Change the color of the object to bright blue.',
         'aged': 'Make the object look old, heavily worn and weathered.', 'moss': 'Cover the object with green moss.',
         'paint': 'Cover the object in glossy white paint.',                 # paint: held-out family (renders by synth/render)
         'burn': 'Make the object look burnt and charred.', 'frost': 'Cover the object with frost.',   # multi-stage (train families)
         'patina': 'Cover the object with green copper patina.',            # multi-stage held-out family
         'peel': 'Make the paint on the object crack and peel.', 'wet': 'Make the object soaking wet.',   # held-out (11-10)
         'stone': 'Turn the object into stone.'}
S = [0, 25, 50, 75, 100]


def tokens16(path):
    a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535.
    if a.ndim == 3: a = a[..., 0]
    return F.avg_pool2d(torch.from_numpy(a)[None, None], 16)[0, 0].flatten()


def process_tau(gdir, om, spec):
    """onset field of a parsed process program (synth/process_parser.py) from VGGT points and normals in the common frame of
    photo 1: front = position along the start direction, radial = distance to the starting point (or to the centre, 'edges'
    = outer parts first), facing = normal . direction (+ a small positional tie-break); ranked within each photo, cells of
    the dilated mask off the object take the value of the nearest object cell (as '3dr'). None for uniform processes."""
    from scipy.ndimage import distance_transform_edt
    if spec['spread'] == 'uniform': return None
    z = np.load(gdir / 'vggt3d_pts.npz'); P, N = z['points_tok'], z['normals_tok']; up = z['up'] / np.linalg.norm(z['up'])
    x = np.array([1., 0., 0.]); right = x - (x @ up) * up; right /= np.linalg.norm(right)
    fr = np.array([0., 0., -1.]); fr = fr - (fr @ up) * up - (fr @ right) * right; fr /= np.linalg.norm(fr)   # towards camera 1
    D = {'up': up, 'down': -up, 'right': right, 'left': -right, 'front': fr, 'back': -fr}
    dname = spec['direction']
    dv = sum(D[t] for t in dname.split('-')) if all(t in D for t in dname.split('-')) else up
    dv = dv / np.linalg.norm(dv)
    inner = [token_mask(Image.open(gdir / f'm{k}.png')).numpy().astype(bool) for k in range(3)]
    allp = np.concatenate([P[k][inner[k]] for k in range(3)])
    if spec['spread'] == 'front':
        phi = [P[k] @ dv for k in range(3)]
    elif spec['spread'] == 'facing':                     # token normals are noisy: 5x5 object-masked average, renormalised
        from scipy.ndimage import uniform_filter
        span = np.ptp(allp @ dv) + 1e-6; phi = []
        for k in range(3):
            m = inner[k].reshape(32, 32).astype(float); n = N[k].reshape(32, 32, 3) * m[..., None]
            ns = np.stack([uniform_filter(n[..., c], 5) for c in range(3)], -1) / np.maximum(uniform_filter(m, 5), 1e-6)[..., None]
            ns /= np.maximum(np.linalg.norm(ns, axis=-1, keepdims=True), 1e-6)
            phi.append(ns.reshape(-1, 3) @ dv + 0.3 * (P[k] @ dv) / span)
    else:
        cen = allp.mean(0)
        if dname == 'edges':
            phi = [np.linalg.norm(P[k] - cen, axis=-1) for k in range(3)]
        else:
            c = cen if dname not in D and '-' not in dname else allp[np.argsort(allp @ dv)[-max(3, len(allp) // 50):]].mean(0)
            phi = [-np.linalg.norm(P[k] - c, axis=-1) for k in range(3)]
    tau = torch.ones(3, 32 * 32)
    for k in range(3):
        h = phi[k].reshape(32, 32).copy(); ik = inner[k].reshape(32, 32)
        if ik.any():
            _, (iy, ix) = distance_transform_edt(~ik, return_indices=True); h = h[iy, ix]
        h = torch.from_numpy(h.flatten()).float(); ii = (om[k] > .5).nonzero().flatten()
        o = (-h[ii] + 1e-6 * torch.rand(len(ii), generator=torch.Generator().manual_seed(k))).argsort()
        tau[k, ii[o]] = torch.arange(len(ii)).float() / max(len(ii) - 1, 1)
    return tau


def process_tau_2d(gdir, om, spec):
    """ablation of the common 3D reference (11-15): the same parsed program, but scores from each photo's own 2D token coordinates
    (x right, y up in the image) instead of VGGT points in the common frame: front = position along the image direction (up = top of
    the image), radial = 2D distance to the photo's own anchor (centroid of its object mask for center / edges, else the mean of the
    2% of mask cells furthest along the direction); ranked within each photo as process_tau. None for uniform processes."""
    from scipy.ndimage import distance_transform_edt
    if spec['spread'] == 'uniform': return None
    yy, xx = np.meshgrid(np.arange(32.), np.arange(32.), indexing='ij'); C = np.stack([xx.ravel(), -yy.ravel()], -1)
    D = {'up': np.array([0., 1.]), 'down': np.array([0., -1.]), 'right': np.array([1., 0.]), 'left': np.array([-1., 0.])}
    dname = spec['direction']; parts = dname.split('-'); dv = None
    if all(t in D for t in parts): dv = sum(D[t] for t in parts); dv = dv / np.linalg.norm(dv)
    if spec['spread'] == 'facing' or (spec['spread'] == 'front' and dv is None):
        raise NotImplementedError(f"process2d: no 2D form of {spec['spread']} / {dname}")
    inner = [token_mask(Image.open(gdir / f'm{k}.png')).numpy().astype(bool) for k in range(3)]
    tau = torch.ones(3, 32 * 32)
    for k in range(3):
        pk = C[inner[k]] if inner[k].any() else C
        if spec['spread'] == 'front': phi = C @ dv
        elif dname == 'edges': phi = np.linalg.norm(C - pk.mean(0), axis=-1)
        else:
            c = pk.mean(0) if dv is None else pk[np.argsort(pk @ dv)[-max(3, len(pk) // 50):]].mean(0)
            phi = -np.linalg.norm(C - c, axis=-1)
        h = phi.reshape(32, 32).copy(); ik = inner[k].reshape(32, 32)
        if ik.any():
            _, (iy, ix) = distance_transform_edt(~ik, return_indices=True); h = h[iy, ix]
        h = torch.from_numpy(h.flatten()).float(); ii = (om[k] > .5).nonzero().flatten()
        o = (-h[ii] + 1e-6 * torch.rand(len(ii), generator=torch.Generator().manual_seed(k))).argsort()
        tau[k, ii[o]] = torch.arange(len(ii)).float() / max(len(ii) - 1, 1)
    return tau


def process_tau_rot(gdir, om, spec):
    """control of the dense 3D reference (11-17, review of main_v10): rotation only. Each photo's own 2D token coordinates, with the
    direction of the parsed program rotated into that photo's camera by the estimated relative rotation (VGGT extrinsics; photo 1 is
    the reference frame); no depth and no points. Front processes along a named direction only; ranked within each photo as
    process_tau. None for uniform processes."""
    from scipy.ndimage import distance_transform_edt
    if spec['spread'] == 'uniform': return None
    z = np.load(gdir / 'vggt3d_pts.npz'); up = z['up'] / np.linalg.norm(z['up'])
    x = np.array([1., 0., 0.]); right = x - (x @ up) * up; right /= np.linalg.norm(right)
    fr = np.array([0., 0., -1.]); fr = fr - (fr @ up) * up - (fr @ right) * right; fr /= np.linalg.norm(fr)
    D = {'up': up, 'down': -up, 'right': right, 'left': -right, 'front': fr, 'back': -fr}
    parts = spec['direction'].split('-')
    if spec['spread'] != 'front' or not all(t in D for t in parts):
        raise NotImplementedError(f"process_rot: no rotation-only form of {spec['spread']} / {spec['direction']}")
    dv = sum(D[t] for t in parts); dv = dv / np.linalg.norm(dv)
    yy, xx = np.meshgrid(np.arange(32.), np.arange(32.), indexing='ij'); C = np.stack([xx.ravel(), -yy.ravel()], -1)
    inner = [token_mask(Image.open(gdir / f'm{k}.png')).numpy().astype(bool) for k in range(3)]
    tau = torch.ones(3, 32 * 32)
    for k in range(3):
        dk = z['extri'][k][:, :3] @ dv; d2 = np.array([dk[0], -dk[1]]); n = np.linalg.norm(d2)
        if n < 0.2: raise NotImplementedError(f'process_rot: the direction lies along the optical axis of photo {k + 1}')
        h = (C @ (d2 / n)).reshape(32, 32).copy(); ik = inner[k].reshape(32, 32)
        if ik.any():
            _, (iy, ix) = distance_transform_edt(~ik, return_indices=True); h = h[iy, ix]
        h = torch.from_numpy(h.flatten()).float(); ii = (om[k] > .5).nonzero().flatten()
        o = (-h[ii] + 1e-6 * torch.rand(len(ii), generator=torch.Generator().manual_seed(k))).argsort()
        tau[k, ii[o]] = torch.arange(len(ii)).float() / max(len(ii) - 1, 1)
    return tau


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--renders', default=str(Path(os.environ.get("STATESLIDER_DATA", "data")) / 'groupslide3d/bench')); ap.add_argument('--gbench', default=str(ROOT / 'data/gso_bench'))
    ap.add_argument('--n', type=int, default=12); ap.add_argument('--modes', default='oracle,uniform,onset'); ap.add_argument('--rank', type=int, default=32)
    ap.add_argument('--front', type=float, default=0.2, help='onset mode: width of the onset front'); ap.add_argument('--edits', default='gold,blue,aged,moss')
    ap.add_argument('--ci_sigma', type=float, default=0.7)
    ap.add_argument('--levels', default='0,25,50,75,100', help='slider values in percent (fine sweeps: onset modes only; oracle '
                    'modes need the rendered state maps, which exist at 0/25/50/75/100)')
    ap.add_argument('--split', default='', help='real photos: keep only groups of this split (e.g. test) of --gbench/meta.json')
    ap.add_argument('--meta_prompts', action='store_true', help='real photos: use each group\'s own instruction m["edits"][e]')
    ap.add_argument('--reverse', action='store_true', help='process groups in reverse order (a second worker meets the first one halfway)')
    ap.add_argument('--onset_field', default='saliency', choices=['saliency', 'height', '3d', '3d_view', '3dr', 'dir', 'process', 'process2d', 'process_rand', 'process_rot'],
                    help='height: tau = image row inside the object (gravity-aligned for upright cameras; top first); '
                         '3d: tau = VGGT world height (eval/vggt_points.py -> <group>/vggt3d.npz) ranked JOINTLY over the object '
                         'tokens of all views, so the same 3D point gets the same onset in every photo (top first)')
    ap.add_argument('--onset_flip', action='store_true', help='height/3d onset: bottom first (fire) instead of top first')
    ap.add_argument('--groups', default='', help='comma list: keep only these group ids')
    ap.add_argument('--onset_dir', default='0,-1,0', help="onset_field dir: propagation direction in the camera frame of photo 1 "
                    "(+x right, +y down, +z away from the camera); '1,0,0' = from the right, '0,1,0' = from the bottom, '1,-1,0' = top right")
    ap.add_argument('--per_photo', action='store_true', help='ablation: render every photo on its own canvas (no group canvas), '
                    'same maps, same per-view noise as the group run')
    ap.add_argument('--memfrac', type=float, default=0.5)
    ap.add_argument('--skip_u0', action='store_true', help='11-14: do not sample u = 0; the input photo is written as u0 instead '
                    '(saves one of five samples per case). Output names follow the standard grid 0,25,50,75,100 -> u0..u4')
    ap.add_argument('--claim', action='store_true', help='several workers share the case list: claim each (group, edit, mode) '
                    'with an exclusive file first (stale after 1 h), 11-12')
    ap.add_argument('--specs', default=str(ROOT / 'data/process_specs.json'),
                    help="onset_field process: parsed process programs; spread/direction -> onset field, width -> front w")
    ap.add_argument('--stage_text', action='store_true', help='append the parsed appearance stages to the instruction')
    ap.add_argument('--instruction', default='', help='use this instruction for every case (direction benchmark); its program '
                    'comes from --specs; the edit family (--edits) still selects the ground-truth renders and output folder')
    ap.add_argument('--program', default='', help='onset_field process: override the parsed spread/direction/w for every case, '
                    'e.g. \'{"spread": "front", "direction": "left", "w": 0.2}\' (controlled direction experiments)')
    ap.add_argument('--offload', action='store_true', help='small-GPU worker (GPU0 < 18 GB): text encoding on CPU and block-level '
                    'group offloading of the transformer (same weights and numerics, slower)')
    ap.add_argument('--sparse', action='store_true', help='11-17, with --meta_prompts: run only the (group, edit) pairs listed in the '
                    "group's own meta 'edits' (prompt sets where every group has a different subset of the --edits keys)")
    ap.add_argument('--deadline', type=float, default=0, help='11-17: unix time after which no new case is started')
    a = ap.parse_args()
    LEVELS = [int(x) for x in a.levels.split(',')]
    torch.cuda.set_per_process_memory_fraction(a.memfrac)
    meta_all = [m for m in json.load(open(Path(a.gbench) / 'meta.json')) if not a.split or m.get('split') == a.split][:a.n]
    if a.groups: meta_all = [m for m in meta_all if m['id'] in a.groups.split(',')]
    if a.reverse: meta_all = meta_all[::-1]
    # real photos without an instruction for this edit (e.g. burn, frost): the generic one with the group's noun
    prompt_of = (lambda m, e: m['edits'][e] if e in m['edits'] else EDITS[e].replace('the object', 'the ' + m['noun'])) if a.meta_prompts \
        else (lambda m, e: EDITS[e])
    if a.instruction: prompt_of = lambda m, e: a.instruction
    pairs = [(m, e) for m in meta_all for e in a.edits.split(',') if not a.sparse or e in m['edits']]   # --sparse: listed pairs only
    SPECS = json.load(open(a.specs)) if (a.onset_field in ('process', 'process2d', 'process_rand', 'process_rot') or a.stage_text) else {}
    if SPECS:
        miss = sorted({prompt_of(m, e) for m, e in pairs} - set(SPECS))
        assert not miss, f'run synth/process_parser.py first; unparsed: {miss[:3]}'
    from process_parser import stage_sentence

    def full_prompt(q):
        return (q + ' ' + stage_sentence(SPECS[q])).strip() if a.stage_text and stage_sentence(SPECS[q]) else q
    texts = encode_texts(sorted({full_prompt(prompt_of(m, e)) for m, e in pairs}), device='cpu' if a.offload else 'cuda')
    tr = Flux2Transformer2DModel.from_pretrained(MODEL / 'transformer', local_files_only=True, torch_dtype=torch.bfloat16)
    if not a.offload: tr = tr.cuda()
    tr.add_adapter(LoraConfig(r=a.rank, lora_alpha=a.rank, init_lora_weights='gaussian', target_modules=LORA_RE))
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    set_peft_model_state_dict(tr, ck['lora']); tr.eval()
    if a.offload:
        tr.enable_group_offload(onload_device=torch.device('cuda'), offload_device=torch.device('cpu'), offload_type='block_level',
                                num_blocks_per_group=2, use_stream=True)
    st = Student(tr); st.semb.load_state_dict(ck['semb']); st.tokemb.load_state_dict(ck['tokemb'])
    vae = VAE(); feat = Features('dinov3') if 'onset' in a.modes and a.onset_field == 'saliency' else None
    sig = torch.from_numpy(np.linspace(1., 1 / 20, 20)).float()             # same shifted schedule as Student.sample
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu, retrieve_timesteps
    sch = FlowMatchEulerDiscreteScheduler.from_pretrained(MODEL / 'scheduler', local_files_only=True)
    retrieve_timesteps(sch, 20, 'cpu', sigmas=np.linspace(1., 1 / 20, 20), mu=compute_empirical_mu(32 * 32, 20))
    k_ci = int(np.argmin(np.abs(sch.sigmas.float().numpy()[:-1] - a.ci_sigma)))
    print('composite-then-refine from step', k_ci, 'sigma', round(float(sch.sigmas[k_ci]), 3), flush=True)
    if a.per_photo:                                                         # one canvas per photo, noise of view k as in the group run
        _sample = st.sample

        def per_photo_sample(src, text, u, steps=20, seed=0, mask=None, smap=None, z0_init=None, k_start=0):
            outs = []
            for k in range(src.shape[0]):
                nz = torch.randn(1, src.shape[0], *src.shape[1:], generator=torch.Generator('cpu').manual_seed(seed))[:, k:k + 1]
                outs.append(_sample(src[k:k + 1], text, u, steps=steps, seed=seed, mask=None if mask is None else mask[k:k + 1],
                                    smap=None if smap is None else smap[k:k + 1], noise=nz,
                                    z0_init=None if z0_init is None else z0_init[k:k + 1], k_start=k_start))
            return torch.cat(outs)
        st.sample = per_photo_sample
    for mrec in meta_all:
        if a.deadline and time.time() > a.deadline: break                 # 11-17: no new group after the deadline
        gid = mrec['id']
        gdir = Path(a.gbench) / gid
        ims = [Image.open(gdir / f'v{k}.png').convert('RGB') for k in range(3)]
        src = pack(vae.encode(ims)).cuda(); mk = load_masks(gdir, 3, CFG['dilate']).cuda()
        om = (mk[..., 0] > .5).float().cpu()
        if feat is not None:
            tm = torch.stack([token_mask(Image.open(gdir / f'm{k}.png')) for k in range(3)]).cuda()
            idx, _ = mutual_matches(feat(ims), tm, CFG['min_sim']); idx = idx.cuda()
        for e in a.edits.split(','):
            if a.sparse and e not in mrec['edits']: continue
            if a.deadline and time.time() > a.deadline: break
            prompt = prompt_of(mrec, e); fp = full_prompt(prompt); fw = a.front
            od = Path(a.out) / gid / e; od.mkdir(parents=True, exist_ok=True)
            # --modes auto (11-17): the sampling rule of the main results from the parsed program: composite-then-refine (onset_cib)
            # for a non-uniform process with a sharp front, from noise (onset) otherwise
            auto = 'onset_cib' if SPECS and SPECS[prompt]['spread'] != 'uniform' and SPECS[prompt].get('width') == 'sharp' else 'onset'
            for mode in ([auto] if a.modes == 'auto' else a.modes.split(',')):
                if (od / f'{mode}_v2_u{len(LEVELS) - 1}.png').exists(): continue   # last level written (u4; u0 with --levels 0)
                if a.claim:
                    cl = od / f'claim_{mode}'
                    try: os.close(os.open(cl, os.O_CREAT | os.O_EXCL))
                    except FileExistsError:
                        if time.time() - cl.stat().st_mtime < 3600: continue
                        cl.touch()                                          # stale claim of a dead worker
                if mode.endswith(('_ci', '_cib')) or mode == 'onset':
                    need_z1 = mode.endswith(('_ci', '_cib')) or a.onset_field == 'saliency'   # geometric fields do not use it
                    if need_z1:
                        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                            z1 = st.sample(src, texts[fp], 1.0, steps=20, seed=0, mask=mk, smap=om)
                    tau = schedule((z1.float() - src.float()).abs().mean(-1), idx, tm, 0, 3).cpu() if feat is not None and need_z1 else None
                    if a.onset_field == '3d':                                       # joint rank of the 3D height over all views
                        hv = torch.from_numpy(np.load(gdir / 'vggt3d.npz')['height_tok']).float()   # (3, N), larger = higher
                        mk3 = om > .5; allh = torch.sort(hv[mk3])[0]
                        tau = torch.ones(3, 32 * 32)
                        for k in range(3):
                            ii = mk3[k].nonzero().flatten()
                            r = torch.searchsorted(allh, hv[k, ii].contiguous()).float() / max(len(allh) - 1, 1)
                            tau[k, ii] = 1 - r                                      # top first
                    if a.onset_field == '3d_view':                                  # VGGT height ranked within each photo (robust to
                        hv = torch.from_numpy(np.load(gdir / 'vggt3d.npz')['height_tok']).float()   # per-view scale/offset errors)
                        tau = torch.ones(3, 32 * 32)
                        for k in range(3):
                            ii = (om[k] > .5).nonzero().flatten(); o = (-hv[k, ii]).argsort()
                            tau[k, ii[o]] = torch.arange(len(ii)).float() / max(len(ii) - 1, 1)
                    if a.onset_field == '3dr':                                      # 3d_view + ring fix (default): cells of the
                        from scipy.ndimage import distance_transform_edt            # dilated mask off the object take the height of
                        hv = np.load(gdir / 'vggt3d.npz')['height_tok']             # the nearest object cell, so the object spans the
                        tau = torch.ones(3, 32 * 32)                                # whole rank range (D4) and order is 3D (D3)
                        for k in range(3):
                            inner = token_mask(Image.open(gdir / f'm{k}.png')).numpy().astype(bool).reshape(32, 32)
                            h = hv[k].reshape(32, 32).copy()
                            if inner.any():
                                _, (iy, ix) = distance_transform_edt(~inner, return_indices=True); h = h[iy, ix]
                            h = torch.from_numpy(h.flatten()).float(); ii = (om[k] > .5).nonzero().flatten()
                            o = (-h[ii] + 1e-6 * torch.rand(len(ii), generator=torch.Generator().manual_seed(k))).argsort()
                            tau[k, ii[o]] = torch.arange(len(ii)).float() / max(len(ii) - 1, 1)
                    if a.onset_field == 'dir':                                      # 3D directional front (any direction, shared
                        from scipy.ndimage import distance_transform_edt            # across photos through VGGT's common frame):
                        pts = np.load(gdir / 'vggt3d_pts.npz')['points_tok']        # points with the largest p.d start first,
                        dvec = np.array([float(x) for x in a.onset_dir.split(',')]); dvec /= np.linalg.norm(dvec)   # ranked per photo,
                        tau = torch.ones(3, 32 * 32)                                # ring cells take the nearest object cell
                        for k in range(3):
                            inner = token_mask(Image.open(gdir / f'm{k}.png')).numpy().astype(bool).reshape(32, 32)
                            h = (pts[k] @ dvec).reshape(32, 32)
                            if inner.any():
                                _, (iy, ix) = distance_transform_edt(~inner, return_indices=True); h = h[iy, ix]
                            h = torch.from_numpy(h.flatten()).float(); ii = (om[k] > .5).nonzero().flatten()
                            o = (-h[ii] + 1e-6 * torch.rand(len(ii), generator=torch.Generator().manual_seed(k))).argsort()
                            tau[k, ii[o]] = torch.arange(len(ii)).float() / max(len(ii) - 1, 1)
                    if a.onset_field == 'height':                                   # rank of the image row inside each object mask
                        yy = torch.arange(32).float()[:, None].expand(32, 32).flatten()
                        tau = torch.ones(3, 32 * 32)
                        for k in range(3):
                            ii = (om[k] > .5).nonzero().flatten(); o = (yy[ii] + 1e-3 * torch.rand(len(ii))).argsort()
                            tau[k, ii[o]] = torch.arange(len(ii)).float() / max(len(ii) - 1, 1)
                    if a.onset_field in ('process', 'process2d', 'process_rot'):    # instruction -> process program -> onset, w
                        prog = dict(SPECS[prompt], **(json.loads(a.program) if a.program else {}))   # (process2d: 2D ablation)
                        tau = {'process': process_tau, 'process2d': process_tau_2d, 'process_rot': process_tau_rot}[a.onset_field](gdir, om, prog)   # (process2d, process_rot: controls)
                        fw = prog['w']
                    if a.onset_field == 'process_rand':                              # control (11-16): the parsed width, but a random
                        prog = SPECS[prompt]; fw = prog['w']                         # onset order per photo (no spatial structure,
                        tau = None                                                   # no cross-view agreement); uniform stays uniform
                        if prog['spread'] != 'uniform':
                            tau = torch.ones(3, 32 * 32)
                            for k in range(3):
                                ii = (om[k] > .5).nonzero().flatten()
                                o = torch.randperm(len(ii), generator=torch.Generator().manual_seed(sum(map(ord, gid)) * 3 + k))
                                tau[k, ii[o]] = torch.arange(len(ii)).float() / max(len(ii) - 1, 1)
                    if a.onset_flip and a.onset_field in ('height', '3d', '3d_view', '3dr'): tau = torch.where(om > .5, 1 - tau, tau)
                if a.skip_u0:                                               # u0 = the input photo itself
                    for k in range(3): ims[k].resize((512, 512)).save(od / f'{mode}_v{k}_u0.png')
                STD = [0, 25, 50, 75, 100]
                for ui, s in enumerate(LEVELS):
                    if a.skip_u0 and s == 0: continue
                    if a.skip_u0: ui = STD.index(s)                          # standard file names u0..u4
                    if mode in ('onset', 'onset_ci', 'onset_cib'):
                        sm = ((s / 100 * (1 + fw) - tau) / fw).clamp(0, 1) * om if 0 < s < 100 and tau is not None else s / 100 * om
                    elif mode in ('oracle', 'oracle_ci', 'oracle_cib'):
                        sm = torch.stack([tokens16(Path(a.renders) / gid / e / f'v{k}_s{s:03d}_state.png') for k in range(3)])
                    else:
                        sm = s / 100 * om
                    u = float((sm * om).sum() / om.sum().clamp(min=1))
                    si = (sm >= .5).float() if mode.endswith('_cib') else sm
                    ci = dict(z0_init=src + si.cuda()[..., None] * (z1 - src), k_start=k_ci) if mode.endswith(('_ci', '_cib')) and 0 < s < 100 else {}
                    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                        z = st.sample(src, texts[fp], u, steps=20, seed=0, mask=mk, smap=sm, **ci)
                    for k, im in enumerate(vae.decode(unpack(z))): im.save(od / f'{mode}_v{k}_u{ui}.png')
                if a.claim: (od / f'claim_{mode}').unlink(missing_ok=True)
            print(gid, e, flush=True)
    print('EVAL_DONE', flush=True)


if __name__ == '__main__':
    main()
