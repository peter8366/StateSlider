"""Edicho (Bai et al., CVPR 2025; ant-research/edicho @0c0fe20) on the GroupSlider benchmark, full edit only.

Official algorithm, unchanged: upstream infer.py `process()` (BrushNet segmentation-mask inpainting on RealisticVision V2,
DIFT-SD1.5 correspondence, Edicho attention control + correspondence-synchronised CFG, Gaussian-feathered paste-back)
with the upstream CLI defaults: 50 UniPC steps, seed 42, attn-ctrl steps 4..40 from layer 8, sync-latent on,
steps 4..39, sync guidance 0.6, prompt = prompt_main + ", high quality" (CLI default prompt_add).

Only glue differs from upstream (same as the 2026-10-19 baseline wrapper):
  * infer.py builds a global DIFT extractor at import time that downloads runwayml/stable-diffusion-v1-5; that one
    assignment is removed by AST and replaced by the SAME class pointed at the local pinned SD1.5 copy and a cache dir
    under <out>/_cache_edicho.
  * each DIFT feature extraction runs inside a forked RNG seeded 17 so cache hits/misses do not shift the global RNG
    stream (makes results independent of resume order; DIFT algorithm untouched).
  * non-finite VAE decodes raise instead of silently becoming black PNGs.

3-view adaptation ("pairwise star", Edicho is natively 2-image): pair (v0 -> v1) and pair (v0 -> v2) are each run
with the official 2-image process(); v0 acts as source/anchor in both. Output v0 = anchor from pair (0,1); v1, v2 = the
targets of their pairs. The anchor of pair (0,2) is kept in _aux_edicho/ (never averaged or cherry-picked).
Edicho needs an edit-region mask: the benchmark object mask m{i}.png is used as-is (no dilation).
Prompt: the target description used across the project, e.g. 'a photo of a bright blue backpack, high quality'.

"""
from __future__ import annotations

import ast
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

METHOD = 'edicho'
REPO = (Path(os.environ.get("STATESLIDER_BASELINES", "third_party")) / 'edicho').resolve()
WEIGHTS = (Path(os.environ.get("STATESLIDER_EDICHO_WEIGHTS", "models/edicho"))).resolve()
BASE_MODEL = WEIGHTS / 'realisticvision'      # emilianJR/RealisticVision_V2 @07daf21
BRUSHNET = WEIGHTS / 'brushnet'               # Sanster/brushnet_segmentation_mask @b860307
DIFT_SD = WEIGHTS / 'sd15_dift'               # stable-diffusion-v1-5 (DIFT featurizer)
OFFICIAL = dict(num_inference_steps=50, seed=42, attnctrl_start_step=4, attnctrl_end_step=40, attnctrl_start_layer=8,
                sync_latent=True, sync_latent_start_step=4, sync_latent_end_step=39, sync_latent_guidance_scale=0.6,
                prompt_add=', high quality', replace_token_rate=1.0, dtype='float16', scheduler='UniPCMultistep',
                dift_ensemble_size=8, dift_sd_version='15', cpu_offload='enable_model_cpu_offload (upstream setup_pipeline)')


def settings(args):
    return dict(OFFICIAL, seed=args.seed, prompt_add=args.prompt_add, method='Edicho (official 2-image) pairwise-star 3-view',
                repo=str(REPO), repo_commit='0c0fe20053cf17c5a80d66a8f984414f30dcc6ea', base_model=str(BASE_MODEL),
                brushnet=str(BRUSHNET), dift_sd=str(DIFT_SD),
                three_view_adaptation='pairs (0,1),(0,2); v0 output = anchor of pair (0,1); pair (0,2) anchor kept in _aux',
                mask='benchmark object mask m{i}.png, undilated', prompt_template='DESC[edit] + prompt_add',
                dift_rng='per-image forked RNG seed 17 (resume-order invariance)')


def load_official(cache):
    import torch
    sys.path[:0] = [str(REPO / 'src'), str(REPO)]
    from dift.dift_corr_extractor import DIFT_Corr_Extractor
    from dift.dift_sd import SDFeaturizer

    class LocalDIFT(DIFT_Corr_Extractor):
        def __init__(self):
            # identical field values to upstream defaults; only the SD path and cache dirs differ
            self.img_size, self.category, self.use_null_prompt = 512, 'dancing', True
            self.prompt, self.save_feats, self.save_corr_matrix = '', True, True
            self.sd_version, self.dift_init_res, self.ensemble_size = '15', 32, 8
            self.feats_save_dir, self.corr_save_dir = str(cache / 'features'), str(cache / 'corrs')
            os.makedirs(self.feats_save_dir, exist_ok=True)
            os.makedirs(self.corr_save_dir, exist_ok=True)
            self.dift_extractor = SDFeaturizer(str(DIFT_SD))

        def extract_dift(self, imgs, resize=False):
            feats = []
            for img in imgs:
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    torch.manual_seed(17)
                    torch.cuda.manual_seed(17)
                    feats.append(super().extract_dift([img], resize=resize))
            return torch.cat(feats, dim=0)

    src = (REPO / 'infer.py').read_text()
    tree = ast.parse(src)
    n0 = len(tree.body)
    tree.body = [n for n in tree.body if not (isinstance(n, ast.Assign) and any(
        isinstance(t, ast.Name) and t.id == 'dift_corr_extractor' for t in n.targets))]
    if len(tree.body) != n0 - 1:
        raise RuntimeError('upstream infer.py changed: expected exactly one global dift_corr_extractor assignment')
    ns = {'__name__': 'edicho_infer_official', '__file__': str(REPO / 'infer.py')}
    exec(compile(ast.fix_missing_locations(tree), str(REPO / 'infer.py'), 'exec'), ns)
    ns['dift_corr_extractor'] = LocalDIFT()
    pipe = ns['setup_pipeline'](str(BASE_MODEL), str(BRUSHNET), torch_dtype=torch.float16)
    dec = pipe.vae.decode

    def checked_decode(*a, **k):
        out = dec(*a, **k)
        t = out[0] if isinstance(out, tuple) else out.sample
        if not bool(torch.isfinite(t).all()):
            raise FloatingPointError('Edicho VAE decode produced non-finite values')
        return out
    pipe.vae.decode = checked_decode
    return ns['process'], pipe


def read_pair_inputs(c, i):
    import numpy as np
    from PIL import Image
    img = np.asarray(Image.open(c['views'][i]).convert('RGB'))
    msk = np.asarray(Image.open(c['masks'][i]).convert('RGB'))   # upstream expects 3-channel 0/255 mask
    return {'image': img, 'mask': msk}


def main():
    p = C.base_parser(METHOD, __doc__)
    p.add_argument('--seed', type=int, default=OFFICIAL['seed'])
    p.add_argument('--prompt-add', default=OFFICIAL['prompt_add'])
    args = p.parse_args()
    out = C.out_root(args)
    method = args.method_name
    cases = C.load_cases(args)
    for c in cases:
        C.check_inputs(c)
    C.require_files([REPO / 'infer.py', BASE_MODEL / 'model_index.json', BRUSHNET / 'diffusion_pytorch_model.safetensors',
                     DIFT_SD / 'unet'])
    pending = C.report_pending(cases, out, method)
    if args.limit is not None:
        pending = pending[:args.limit]
    st = settings(args)
    if args.dry_run:
        for c in pending:
            prompt = C.target_desc(c['edit'], c['noun']) + args.prompt_add
            print(f"  {c['gid']}/{c['edit']}: prompt={prompt!r} -> {C.case_dir(out, c)}/{method}_v[0-2]_u4.png")
        # CPU import check of the official modules (no CUDA initialisation)
        sys.path[:0] = [str(REPO / 'src'), str(REPO)]
        import importlib
        for m in ('diffusers', 'pipelines.pipeline_brushnet', 'attnctrl.edicho_attnctrl', 'attnctrl.attn_utils',
                  'dift.dift_corr_extractor', 'utils'):
            importlib.import_module(m)
        tree = ast.parse((REPO / 'infer.py').read_text())
        assert sum(isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'dift_corr_extractor'
                   for t in n.targets) for n in tree.body) == 1
        print('[edicho] dry-run OK: official modules import on CPU, infer.py AST patch point found.')
        return
    if not pending:
        return
    gpu = C.gpu_guard()
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import numpy as np
    import torch
    from PIL import Image
    st['physical_gpu'] = gpu
    t_load = time.time()
    process, pipe = load_official(out / '_cache_edicho' / 'dift')
    print(f'[edicho] loaded in {time.time() - t_load:.1f}s', flush=True)
    for n, c in enumerate(pending):
        prompt = C.target_desc(c['edit'], c['noun']) + args.prompt_add
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        try:
            anchor = read_pair_inputs(c, 0)
            pair_out, pair_sec = {}, {}
            for j in (1, 2):
                torch.manual_seed(args.seed)
                torch.cuda.manual_seed(args.seed)
                np.random.seed(args.seed)
                tp = time.time()
                res = process(pipe, anchor, read_pair_inputs(c, j), prompt, args.seed,
                              OFFICIAL['attnctrl_start_step'], OFFICIAL['attnctrl_end_step'],
                              OFFICIAL['attnctrl_start_layer'], OFFICIAL['sync_latent'],
                              OFFICIAL['sync_latent_start_step'], OFFICIAL['sync_latent_end_step'],
                              OFFICIAL['sync_latent_guidance_scale'],
                              num_inference_steps=OFFICIAL['num_inference_steps'])
                torch.cuda.synchronize()
                pair_sec[j] = time.time() - tp
                if len(res) != 2 or any(r.shape != (512, 512, 3) or r.dtype != np.uint8 for r in res):
                    raise ValueError(f'unexpected Edicho outputs: {[(r.shape, r.dtype) for r in res]}')
                pair_out[j] = res
            aux = C.aux_dir(out, c, method)
            Image.fromarray(pair_out[2][0]).save(aux / 'anchor_v0_from_pair02.png')
            mae = float(np.abs(pair_out[1][0].astype(np.float32) - pair_out[2][0].astype(np.float32)).mean() / 255.)
            edited = [Image.fromarray(pair_out[1][0]), Image.fromarray(pair_out[1][1]), Image.fromarray(pair_out[2][1])]
            for im in edited:
                a = np.asarray(im, np.float32) / 255.
                if a.mean() < 0.01 and np.percentile(a, 99) < 0.02:
                    raise FloatingPointError('near-black Edicho output')
            pk = C.peak_gib()
            C.write_case(out, c, method, edited, time.time() - t0, st,
                         extra={'model_prompt': prompt, 'pair_seconds': pair_sec, 'peak_alloc_gib': pk[0],
                                'peak_reserved_gib': pk[1], 'anchor_mae_pair01_vs_pair02': mae})
            print(f'[edicho] {n + 1}/{len(pending)} {c["gid"]}/{c["edit"]} {time.time() - t0:.1f}s peak={pk}GiB', flush=True)
        except Exception:
            (C.case_dir(out, c)).mkdir(parents=True, exist_ok=True)
            (C.case_dir(out, c) / f'FAILED_{method}.txt').write_text(traceback.format_exc())
            raise


if __name__ == '__main__':
    main()
