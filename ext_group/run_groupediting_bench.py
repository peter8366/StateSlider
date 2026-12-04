"""GroupEditing (Ma et al., CVPR 2026; mayuelala/GroupEditing @f38f8d1) on the GroupSlider benchmark, full edit only.

Official 5-stage pipeline re-expressed for still images (same operations, PNG instead of mp4):
  1) masks: the benchmark object masks m{i}.png (replaces GroundingDINO+SAM stage 1).
  2) input conversion (utils/process-mask2input.py, expand_pixels=5): mask dilated by an 11x11 ellipse; masked
     region of the source filled with gray 127 -> vace_video; dilated mask -> vace_video_mask.
  3) VGGT-1B aggregator tokens (vggt/infer-out-from-video-4frame.py): source with everything outside the dilated
     mask set to white, load_and_preprocess_images_from_array(mode='pad'), bf16 autocast, last aggregated tokens.
  4) flow (utils/2delta-batch-gpu-multi-frame.py): compute_correspondence(mask_t, mask_t+1) for consecutive frames.
  5) Wan2.1-VACE-14B + GroupEditing epoch-9 LoRA (infer-test.py): prompt 'same {object} in four scenes.', the
     upstream Chinese negative prompt, num_frames=4, 512x512, tiled=True, seed 0 (infer-test loops seed in range(1)),
     pipeline defaults 50 steps, cfg 5.0, sigma_shift 5.0, bf16.

3-view adaptation: the released model/scripts are hard-wired to 4-frame pseudo-videos ("four scenes",
infer-out-from-video-4frame, frame_num=4).  Frames are [v0, v1, v2, v0]: view 0 is repeated as the 4th frame (cyclic
close of the pseudo-video); the output of frame 3 is saved to _aux_groupedit/ and not used.
Prompt object = target description without 'a photo of'/article, e.g. 'same bright blue backpack in four scenes.'
No paste-back: the generated frames are used as-is (as upstream), so pixels outside the mask are re-synthesised too.

Glue / environment deviations:
  * models loaded with offload_device='cpu' + enable_vram_management(vram_limit) (upstream: all on cuda +
    enable_vram_management() with limit = total VRAM, which does not fit a shared 48 GB card); local umt5 tokenizer.
  * the checkout carries an uncommitted local fix in diffsynth/models/wan_video_vae.py (tile size was re-multiplied per
    frame in tiled encode) and a NaN guard in diffsynth/utils/__init__.py; we use the checkout as it is.

"""
from __future__ import annotations

import ast
import gc
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

METHOD = 'groupedit'
REPO = (Path(os.environ.get("STATESLIDER_BASELINES", "third_party")) / 'GroupEditing').resolve()
M = REPO / 'models'
WAN = [M / f'Wan-AI/Wan2.1-VACE-14B/diffusion_pytorch_model-{i:05d}-of-00007.safetensors' for i in range(1, 8)]
T5 = M / 'DiffSynth-Studio/Wan-Series-Converted-Safetensors/models_t5_umt5-xxl-enc-bf16.safetensors'
VAE = M / 'DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.1_VAE.safetensors'
TOKENIZER = M / 'Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl'
LORA = M / 'epoch-9.safetensors'
VGGT = M / 'facebook/models--facebook--VGGT-1B'
FRAME_ORDER = [0, 1, 2, 0]
EXPAND_PIXELS = 5


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def upstream_infer_constants():
    """auto_fix_vace_keys + negative prompt, taken verbatim from infer-test.py (AST, not executed as a script)."""
    tree = ast.parse((REPO / 'infer-test.py').read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'auto_fix_vace_keys')
    scope = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(REPO / 'infer-test.py'), 'exec'), scope)
    neg = [ast.literal_eval(k.value) for n in ast.walk(tree) if isinstance(n, ast.Call)
           for k in n.keywords if k.arg == 'negative_prompt']
    if len(neg) != 1:
        raise RuntimeError('could not find a unique negative_prompt in infer-test.py')
    return scope['auto_fix_vace_keys'], neg[0]


def prompt_for(c):
    return f"same {C.target_noun_phrase(c['edit'], c['noun'])} in four scenes."


def prepare_inputs(c, gdir, device, vggt_model, vg, flowmod, size=512):
    """Stages 2-4 for one group at `size`. Writes <gdir>/{k}-input.png, {k}-mask.png, vggt.npy, flow.npy."""
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    gdir.mkdir(parents=True, exist_ok=True)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (EXPAND_PIXELS * 2 + 1, EXPAND_PIXELS * 2 + 1))
    vggt_imgs, masks = [], []
    for k, i in enumerate(FRAME_ORDER):
        src = np.asarray(Image.open(c['views'][i]).convert('RGB').resize((size, size), Image.BICUBIC))
        m = (np.asarray(Image.open(c['masks'][i]).convert('L').resize((size, size), Image.NEAREST)) > 127).astype(np.uint8)
        m = cv2.dilate(m, kernel, iterations=1)
        Image.fromarray(np.where(m[..., None] == 1, 127, src).astype(np.uint8)).save(gdir / f'{k}-input.png')
        Image.fromarray(m * 255).save(gdir / f'{k}-mask.png')
        vggt_imgs.append(np.where(m[..., None] == 1, src, 255).astype(np.uint8))      # apply_mask(): outside -> white
        masks.append(m.astype(np.float32))
    imgs = vg.load_and_preprocess_images_from_array(vggt_imgs, mode='pad').to(device)
    dtype = torch.bfloat16 if (device != 'cpu' and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
    with torch.no_grad(), torch.autocast(device_type='cuda' if device != 'cpu' else 'cpu', dtype=dtype,
                                         enabled=device != 'cpu'):
        tokens, _ = vggt_model.aggregator(imgs[None])
    tok = tokens[-1].float().cpu().numpy()
    if not np.isfinite(tok).all():
        raise FloatingPointError('non-finite VGGT tokens')
    np.save(gdir / 'vggt.npy', tok)
    mt = [torch.from_numpy(m).to(device) for m in masks]
    flows = np.stack([flowmod.compute_correspondence(mt[t], mt[t + 1], device=device) for t in range(len(mt) - 1)])
    if not np.isfinite(flows).all():
        raise FloatingPointError('non-finite flow')
    np.save(gdir / 'flow.npy', flows)
    (gdir / 'ready.json').write_text(json.dumps({'frame_order': FRAME_ORDER, 'vggt_shape': list(tok.shape),
                                                 'flow_shape': list(flows.shape), 'device': device,
                                                 'expand_pixels': EXPAND_PIXELS, 'size': size}))


def load_geometry_models(device):
    sys.path[:0] = [str(REPO), str(REPO / 'vggt')]
    vg = module('ge_vggt_stage', REPO / 'vggt/infer-out-from-video-4frame.py')
    flowmod = module('ge_flow_stage', REPO / 'utils/2delta-batch-gpu-multi-frame.py')
    model = vg.load_vggt_model(str(VGGT), device).eval()
    return model, vg, flowmod


def fast_stage_switch(pipe, prompts, negative):
    """11-10: on the throttled server CPU, DiffSynth's per-stage model moves (text encoder on, DiT / VACE off and back: ~80 GB of
    pageable CPU<->GPU copies per case) took ~6.5 of the 13 min per case. Every prompt is known in advance, so encode them
    once, put the text encoder back on the CPU and leave every other layer where it was placed (no per-stage moves). Same
    weights and computations; the text-encoder outputs are cached instead of recomputed for every case."""
    import torch
    orig, cache = pipe.prompter.encode_prompt, {}

    def cached(prompt, positive=True, device='cuda'):
        k = (prompt, bool(positive))
        if k not in cache:
            cache[k] = orig(prompt, positive=positive, device=device)
        return cache[k].clone()
    pipe.load_models_to_device(['text_encoder'])
    with torch.no_grad():
        for q in list(prompts) + [negative]:
            for pos in (True, False):
                cached(q, positive=pos, device=pipe.device)
    pipe.load_models_to_device([n for n, _ in pipe.named_children() if n != 'text_encoder'])   # text encoder off; VAE on the GPU
    pipe.prompter.encode_prompt = cached
    pipe.load_models_to_device = lambda *args, **kwargs: None
    print(f'[groupedit] {len(cache)} prompt encodings cached; per-stage model moves disabled', flush=True)


def load_pipeline(vram_limit_gb):
    import torch
    if str(REPO) not in sys.path:
        sys.path[:0] = [str(REPO), str(REPO / 'vggt')]
    os.chdir(REPO)
    from diffsynth import load_state_dict
    from diffsynth.pipelines.wan_video_new import WanVideoPipeline, ModelConfig
    fix_keys, negative = upstream_infer_constants()
    configs = [ModelConfig(path=[str(p) for p in WAN], offload_device='cpu'),
               ModelConfig(path=str(T5), offload_device='cpu'), ModelConfig(path=str(VAE), offload_device='cpu')]
    pipe = WanVideoPipeline.from_pretrained(torch_dtype=torch.bfloat16, device='cuda', model_configs=configs,
                                            tokenizer_config=ModelConfig(path=str(TOKENIZER)))
    state = load_state_dict(str(LORA))
    fixed = fix_keys(pipe.vace, state)
    if not fixed:
        raise RuntimeError('no vace.* keys in the GroupEditing checkpoint')
    inc = pipe.vace.load_state_dict(fixed, strict=False)
    if inc.missing_keys or inc.unexpected_keys:
        raise RuntimeError(f'VACE key mismatch: missing={inc.missing_keys[:5]} unexpected={inc.unexpected_keys[:5]}')
    del state, fixed
    # 11-10: the LoRA product B @ A is computed on the GPU (bf16 matmul on the throttled server CPU took > 1.5 h); the merged
    # weight is copied back into the offloaded CPU weights by module.load_state_dict, as before (upstream merges on cuda too)
    pipe.device = 'cuda'
    pipe.load_lora(pipe, str(LORA), alpha=1.0)
    torch.cuda.empty_cache()
    pipe.enable_vram_management(vram_limit=vram_limit_gb)
    return pipe, negative


def main():
    p = C.base_parser(METHOD, __doc__)
    p.add_argument('--seed', type=int, default=0, help='infer-test.py uses seed 0')
    p.add_argument('--vram-limit-gb', type=float, default=None,
                   help='DiffSynth vram_limit for persistent weights (default: min(40, free VRAM - 8 GB) at start)')
    p.add_argument('--size', type=int, default=512, choices=(512, 1024),
                   help='generation resolution (official sample video is 1024^2; outputs are resized to 512 for the benchmark)')
    p.add_argument('--geometry-only', action='store_true', help='run stages 2-4 only (VGGT ~5 GB GPU)')
    p.add_argument('--geometry-device', default='cuda', help="'cpu' for a CPU test of stages 2-4 (fp32, not bf16)")
    args = p.parse_args()
    out = C.out_root(args)
    method = args.method_name
    cases = C.load_cases(args)
    for c in cases:
        C.check_inputs(c)
    C.require_files(WAN + [T5, VAE, LORA, TOKENIZER / 'spiece.model', VGGT / 'model.safetensors', REPO / 'infer-test.py'])
    pending = C.report_pending(cases, out, method)
    if args.limit is not None:
        pending = pending[:args.limit]
    geo = out / '_cache_groupedit' / f'geometry_s{args.size}'
    if args.dry_run:
        _, neg = upstream_infer_constants()
        for c in pending:
            print(f"  {c['gid']}/{c['edit']}: prompt={prompt_for(c)!r} frames={FRAME_ORDER} geometry={geo / c['gid']}")
        print(f'[groupedit] dry-run OK; negative prompt ({len(neg)} chars) extracted from infer-test.py')
        return
    if not pending:
        return

    if args.geometry_device == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        gpu = None
    else:
        gpu = C.gpu_guard()
    import numpy as np
    import torch
    from PIL import Image

    # stages 2-4, once per group
    todo = [g for g in dict.fromkeys(c['gid'] for c in pending) if not (geo / g / 'ready.json').exists()]
    if todo:
        dev = 'cpu' if args.geometry_device == 'cpu' else 'cuda'
        model, vg, flowmod = load_geometry_models(dev)
        for g in todo:
            t = time.time()
            prepare_inputs(next(c for c in pending if c['gid'] == g), geo / g, dev, model, vg, flowmod, args.size)
            print(f'[groupedit] geometry {g} {time.time() - t:.1f}s', flush=True)
        del model
        gc.collect()
        if dev != 'cpu':
            torch.cuda.empty_cache()
    if args.geometry_only:
        return
    if gpu is None:
        raise SystemExit('generation needs a GPU; rerun without --geometry-device cpu')

    free_gb = torch.cuda.mem_get_info()[0] / 2 ** 30
    vram_limit = args.vram_limit_gb if args.vram_limit_gb is not None else max(8.0, min(40.0, free_gb - 8.0))
    st = {'method': 'GroupEditing (Wan2.1-VACE-14B + epoch-9 LoRA, VGGT + flow), 3 views padded to 4 frames',
          'repo': str(REPO), 'repo_commit': 'f38f8d1', 'frame_order': FRAME_ORDER, 'seed': args.seed,
          'num_frames': 4, 'height': args.size, 'width': args.size, 'output_resized_to': 512, 'num_inference_steps': 50, 'cfg_scale': 5.0,
          'sigma_shift': 5.0, 'tiled': True, 'dtype': 'bfloat16', 'expand_pixels': EXPAND_PIXELS,
          'prompt_template': 'same {target noun phrase} in four scenes.', 'negative_prompt': 'infer-test.py (verbatim)',
          'vram_limit_gb': vram_limit, 'offload_device': 'cpu', 'physical_gpu': gpu, 'paste_back': False,
          'local_uncommitted_changes': ['diffsynth/models/wan_video_vae.py tiled-encode tile-size fix',
                                        'diffsynth/utils/__init__.py NaN guard']}
    t_load = time.time()
    pipe, negative = load_pipeline(vram_limit)
    print(f'[groupedit] pipeline loaded in {time.time() - t_load:.1f}s (vram_limit={vram_limit:.1f} GB)', flush=True)
    fast_stage_switch(pipe, sorted({prompt_for(c) for c in pending}), negative)
    for n, c in enumerate(pending):
        if C.is_done(out, c, method): continue          # 11-10: several workers share the case list (claim files)
        claim = C.case_dir(out, c) / f'claim_{method}'; claim.parent.mkdir(parents=True, exist_ok=True)
        try: os.close(os.open(claim, os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            if time.time() - claim.stat().st_mtime < 3 * 3600: continue
            claim.touch()                                   # stale claim of a dead worker
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        try:
            gdir = geo / c['gid']
            frames = [Image.open(gdir / f'{k}-input.png').convert('RGB') for k in range(4)]
            masks = [Image.open(gdir / f'{k}-mask.png').convert('RGB') for k in range(4)]
            vg_t = torch.from_numpy(np.load(gdir / 'vggt.npy')).to(torch.bfloat16).to('cuda')
            fl_t = torch.from_numpy(np.load(gdir / 'flow.npy')).to(torch.float32).to('cuda')
            video = pipe(prompt=prompt_for(c), negative_prompt=negative, vace_video=frames, vace_video_mask=masks,
                         num_frames=4, height=args.size, width=args.size, seed=args.seed, tiled=True,
                         vggt_tensor=vg_t, flow_tensor=fl_t)
            torch.cuda.synchronize()
            if len(video) != 4:
                raise ValueError(f'expected 4 frames, got {len(video)}')
            for im in video:
                x = np.asarray(im, np.float32) / 255.
                if x.mean() < 0.01 and np.percentile(x, 99) < 0.02:
                    raise FloatingPointError('near-black GroupEditing output')
            aux = C.aux_dir(out, c, method)
            video[3].save(aux / 'frame3_dup_v0.png')
            pk = C.peak_gib()
            C.write_case(out, c, method, [video[0], video[1], video[2]], time.time() - t0, st,
                         extra={'model_prompt': prompt_for(c), 'peak_alloc_gib': pk[0], 'peak_reserved_gib': pk[1]})
            claim.unlink(missing_ok=True)
            print(f'[groupedit] {n + 1}/{len(pending)} {c["gid"]}/{c["edit"]} {time.time() - t0:.1f}s peak={pk}GiB', flush=True)
        except Exception:
            C.case_dir(out, c).mkdir(parents=True, exist_ok=True)
            (C.case_dir(out, c) / f'FAILED_{method}.txt').write_text(traceback.format_exc())
            raise


if __name__ == '__main__':
    main()
