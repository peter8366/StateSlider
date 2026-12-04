"""Match-and-Fuse (Feingold et al., CVPR 2026; kate-feingold/match-and-fuse @ab5e396) on the GroupSlider benchmark.

Natively N-view, so the 3 views are processed jointly as ONE image set (complete pair graph (0,1),(0,2),(1,2)) --
no 3-view adaptation is needed.  Mode: official `--flowedit` (inversion-free editing of the given images; the
non-flowedit mode regenerates the set from noise under depth/HED control and does not preserve identity).

Upstream objects are called unchanged: MatchAndFusePipeline (FLUX.1-dev + XLabs depth-v3 & HED-v3 ControlNets,
pairwise-canvas graph, MFF), main._resolve_matches / main._build_prompts, compute_matches (RoMa-indoor,
occurrence matching, conf 0.05, patch 16).  Hyper-parameters are upstream defaults (main.py argparser + constants.py):
seed 2, 25 steps, FlowEdit window 1..15, target guidance 5.5, source guidance 1.5, MFF double-block steps 5 /
single 0, ControlNet weights 0.5/0.5 annealed 0.5->0, neg prompt 'bad photo', 512x512 (= upstream auto-resolution for
square inputs), feature guidance requested but disabled internally by the FlowEdit path (upstream behaviour).

Glue-only deviations (no algorithmic change):
  * util.py does `from optimum.quanto import requantize` (only for fp8 checkpoints); optimum is not installed in the
    env, so util.py is executed with that single import removed (AST).
  * Offline local weights instead of hf_hub downloads: FLUX.1-dev flux1-dev.safetensors / ae.safetensors (via the
    upstream FLUX_DEV / AE env hooks), T5-XXL and CLIP-L text encoders + tokenizers from the local FLUX.1-dev diffusers
    folder (text_encoder_2/tokenizer_2, text_encoder/tokenizer) instead of xlabs-ai/xflux_text_encoders and
    openai/clip-vit-large-patch14 (both are the FLUX.1-dev text encoders; byte-identity not verified), ControlNets /
    Depth-Anything-V2 / HED / RoMa / DINOv2 from the local maf_prerequisites weights directory.
  * --offload (default ON, upstream flag): T5/CLIP are created on CPU and the DiT is parked on CPU after ControlNet
    setup, so only the stage in use sits on the GPU (upstream's own --offload still loads T5/CLIP to GPU at init).
  * Captions: the official benchmark uses GPT-4o-written captions with per-image pose/background text.  We use no VLM;
    captions.json has only the shared fields, which upstream supports (image_path_to_prompt falls back to one shared
    prompt):  src = 'a {noun}.',  edit = '<target description without "a photo of">.'  ->  prompt
    'Stacked image grid with nearby views of a bright blue backpack. Best quality, hyperrealistic, extremely detailed.'
  * RoMa matches are computed once per group (cached in <out>/_cache_maf/matches/<group>) before FLUX is loaded.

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
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

METHOD = 'maf'
REPO = (Path(os.environ.get("STATESLIDER_BASELINES", "third_party")) / 'match-and-fuse').resolve()
FLUX = (Path(os.environ.get("STATESLIDER_MODELS", "models")) / 'FLUX.1-dev').resolve()
PRE = (Path(os.environ.get("STATESLIDER_MODELS", "models")) / 'maf_prerequisites').resolve()
WEIGHTS = [FLUX / 'flux1-dev.safetensors', FLUX / 'ae.safetensors', FLUX / 'text_encoder_2/config.json',
           FLUX / 'tokenizer_2/spiece.model', FLUX / 'text_encoder/model.safetensors', FLUX / 'tokenizer/vocab.json',
           PRE / 'flux-depth-controlnet-v3.safetensors', PRE / 'flux-hed-controlnet-v3.safetensors',
           PRE / 'depth_anything_v2_metric_hypersim_vitl.pth', PRE / 'ControlNetHED.pth', PRE / 'roma_indoor.pth',
           PRE / 'dinov2_vitl14_pretrain.pth']
ST = {'offload': True}


def captions(c):
    edit = C.target_noun_phrase(c['edit'], c['noun'])
    art = 'an' if edit[0].lower() in 'aeiou' else 'a'
    src_art = 'an' if c['noun'][0].lower() in 'aeiou' else 'a'
    return {'src': f"{src_art.capitalize()} {c['noun']}.", 'edit': f'{art.capitalize()} {edit}.',
            'prompt_shared': edit, 'prompt_theme': None,
            'note': 'no VLM captions; shared-only fields (upstream fallback path)'}


def import_upstream():
    """Import upstream modules with the optimum.quanto import stripped and local weight hooks installed."""
    os.environ['FLUX_DEV'] = str(FLUX / 'flux1-dev.safetensors')   # read by util.configs at import
    os.environ['AE'] = str(FLUX / 'ae.safetensors')
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    import src.maf_flux  # noqa: F401
    path = REPO / 'src/maf_flux/util.py'
    tree = ast.parse(path.read_text())
    n0 = len(tree.body)
    tree.body = [n for n in tree.body if not (isinstance(n, ast.ImportFrom) and n.module == 'optimum.quanto')]
    if len(tree.body) != n0 - 1:
        raise RuntimeError('upstream util.py changed: optimum.quanto import not found exactly once')
    util = types.ModuleType('src.maf_flux.util')
    util.__file__, util.__package__ = str(path), 'src.maf_flux'
    sys.modules['src.maf_flux.util'] = util
    exec(compile(ast.fix_missing_locations(tree), str(path), 'exec'), util.__dict__)
    if util.configs['flux-dev'].ckpt_path != os.environ['FLUX_DEV'] or util.configs['flux-dev'].ae_path != os.environ['AE']:
        raise RuntimeError('FLUX_DEV/AE env hooks not picked up')

    import torch
    from torch import nn
    from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5Tokenizer
    from safetensors.torch import load_file
    from src.maf_flux import maf_pipeline
    from src.maf_flux.modules.conditioner import HFEmbedder
    import src.maf_flux.annotator.hed as hed
    import src.maf_flux.annotator.depth_anything as depth
    from src.maf_flux import compute_matches as cm

    def embedder(is_clip, tok_dir, model_dir, max_length, device):
        e = HFEmbedder.__new__(HFEmbedder)
        nn.Module.__init__(e)
        e.is_clip, e.max_length = is_clip, max_length
        e.output_key = 'pooler_output' if is_clip else 'last_hidden_state'
        e.tokenizer = (CLIPTokenizer if is_clip else T5Tokenizer).from_pretrained(str(tok_dir), max_length=max_length)
        e.hf_module = (CLIPTextModel if is_clip else T5EncoderModel).from_pretrained(
            str(model_dir), torch_dtype=torch.bfloat16).eval().requires_grad_(False)
        return e.to('cpu' if ST['offload'] else device)

    maf_pipeline.load_t5 = lambda device='cuda', max_length=512: embedder(False, FLUX / 'tokenizer_2', FLUX / 'text_encoder_2', max_length, device)
    maf_pipeline.load_clip = lambda device='cuda': embedder(True, FLUX / 'tokenizer', FLUX / 'text_encoder', 77, device)
    maf_pipeline.load_checkpoint = lambda local_path, repo_id, name: load_file(str(PRE / name), device='cpu')
    hed.annotator_ckpts_path = str(PRE)
    depth._CKPT_DIR = PRE
    roma_orig = cm.roma_indoor

    def roma_local(device):
        return roma_orig(device=device, weights=torch.load(PRE / 'roma_indoor.pth', map_location=device),
                         dinov2_weights=torch.load(PRE / 'dinov2_vitl14_pretrain.pth', map_location=device))
    cm.roma_indoor = roma_local

    spec = importlib.util.spec_from_file_location('maf_main', REPO / 'main.py')
    main_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(main_mod)          # guarded by __name__ == '__main__'; only defines functions
    from src.maf_flux import constants
    return main_mod, maf_pipeline, cm, constants


def official_args(main_mod, c, save_path, matches_dir, offload):
    argv = ['--images', *map(str, c['views']), '--flowedit', '--save_path', str(save_path),
            '--matches_dir', str(matches_dir), '--width', '512', '--height', '512']
    if offload:
        argv.append('--offload')
    return main_mod.create_argparser().parse_args(argv)


def settings(a, constants, offload):
    return {'method': 'Match-and-Fuse (official FlowEdit mode, native 3-view joint set)', 'repo': str(REPO),
            'repo_commit': 'ab5e396c21c46e892c512c3ecd107f425ffad480', 'model': 'flux-dev (FLUX.1-dev bf16)',
            'seed': a.seed, 'neg_prompt': a.neg_prompt, 'control_type': a.control_type, 'controlnets': a.name,
            'controlnet_weights': [0.5, 0.5], 'pair_graph': True, 'mff': True, 'feat_guide_requested': True,
            'feat_guide_effective': False, 'flowedit': True, 'num_steps': constants.NUM_STEPS,
            'flowedit_start_step': constants.FLOWEDIT_START_STEP, 'flowedit_stop_step': constants.FLOWEDIT_STOP_STEP,
            'guidance': constants.FLOWEDIT_GUIDANCE, 'src_guidance': constants.FLOWEDIT_SRC_GUIDANCE,
            'true_gs': constants.TRUE_GS, 'timestep_to_start_cfg': constants.TIMESTEP_TO_START_CFG,
            'mff_double_steps': constants.FLOWEDIT_MFF_DOUBLE_BLOCK_STEP_LIMIT,
            'mff_single_steps': constants.FLOWEDIT_MFF_SINGLE_BLOCK_STEP_LIMIT,
            'controlnet_gs_start': constants.FLOWEDIT_CONTROLNET_GS_START, 'width': 512, 'height': 512,
            'max_adjacent_nodes': None, 'matches': 'RoMa-indoor, occurrence, conf 0.05, patch 16 (upstream compute_matches)',
            'captions': 'shared-only (no VLM): src="A {noun}.", edit="<target noun phrase>."', 'offload': offload,
            'text_encoders': 'local FLUX.1-dev text_encoder(_2)/tokenizer(_2)'}


def main():
    p = C.base_parser(METHOD, __doc__)
    p.add_argument('--seed', type=int, default=None, help='default: upstream main.py default (2)')
    p.add_argument('--no-offload', action='store_true', help='keep everything on GPU (needs ~45+ GB free)')
    args = p.parse_args()
    ST['offload'] = not args.no_offload
    out = C.out_root(args)
    method = args.method_name
    cases = C.load_cases(args)
    for c in cases:
        C.check_inputs(c)
    C.require_files(WEIGHTS + [REPO / 'main.py'])
    pending = C.report_pending(cases, out, method)
    if args.limit is not None:
        pending = pending[:args.limit]
    cache = out / '_cache_maf' / 'matches'

    if args.dry_run:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        main_mod, maf_pipeline, cm, constants = import_upstream()
        for c in pending:
            a = official_args(main_mod, c, C.case_dir(out, c) / f'_aux_{method}', cache / c['gid'], ST['offload'])
            cap = captions(c)
            prompts, src_prompts = main_mod._build_prompts([str(v) for v in c['views']], 512, 512, cap, True, None, True)
            print(f"  {c['gid']}/{c['edit']}: seed={a.seed if args.seed is None else args.seed} target={prompts} src={src_prompts}")
        print(f'[maf] dry-run OK: upstream imported (util patched), settings={json.dumps(settings(a, constants, ST["offload"]))[:400]}...')
        return
    if not pending:
        return

    gpu = C.gpu_guard()
    main_mod, maf_pipeline, cm, constants = import_upstream()
    import torch
    from PIL import Image
    from src.maf_flux.utils.image_utils import center_crop_and_resize

    # phase 1: RoMa matches per group (upstream compute_matches; FLUX not yet on the GPU)
    for gid in dict.fromkeys(c['gid'] for c in pending):
        c = next(x for x in pending if x['gid'] == gid)
        need = [cache / gid / f'v{a}_v{b}_matches.pth' for a, b in ((0, 1), (0, 2), (1, 2))]
        if not all(n.exists() for n in need):
            t = time.time()
            cm.compute_matches([str(v) for v in c['views']], cache / gid, 512, 512, device='cuda')
            print(f'[maf] matches {gid} {time.time() - t:.1f}s', flush=True)
    gc.collect()
    torch.cuda.empty_cache()

    # phase 2: one pipeline for all cases (matches swapped per case)
    a0 = official_args(main_mod, pending[0], out / '_cache_maf', cache / pending[0]['gid'], ST['offload'])
    if args.seed is not None:
        a0.seed = args.seed
    st = settings(a0, constants, ST['offload'])
    st['physical_gpu'] = gpu
    t_load = time.time()
    pipe = maf_pipeline.MatchAndFusePipeline('flux-dev', a0.device, a0.offload, mff=True, matches=None,
                                             use_pair_graph=True, feat_guide=True, max_adjacent_nodes=None,
                                             flowedit=True)
    pipe.set_controlnet(a0.control_type, a0.local_path, a0.repo_id, a0.name)
    if ST['offload']:
        pipe.model.cpu()            # set_controlnet moved the DiT to GPU; upstream offload parks it until denoising
        torch.cuda.empty_cache()
    print(f'[maf] pipeline loaded in {time.time() - t_load:.1f}s', flush=True)

    for n, c in enumerate(pending):
        if C.is_done(out, c, method): continue          # 11-07: several workers share the case list (claim files)
        claim = C.case_dir(out, c) / f'claim_{method}'; claim.parent.mkdir(parents=True, exist_ok=True)
        try: os.close(os.open(claim, os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            if time.time() - claim.stat().st_mtime < 3 * 3600: continue
            claim.touch()                                   # stale claim of a dead worker
        t0 = time.time()
        aux = C.aux_dir(out, c, method)
        torch.cuda.reset_peak_memory_stats()
        try:
            a = official_args(main_mod, c, aux, cache / c['gid'], ST['offload'])
            if args.seed is not None:
                a.seed = args.seed
            paths = [str(v) for v in c['views']]
            images = [center_crop_and_resize(Image.open(q).convert('RGB'), 512, 512) for q in paths]
            pipe.matches = main_mod._resolve_matches(a, paths, True, True, True, 512, 512)
            cap = captions(c)
            (aux / 'captions.json').write_text(json.dumps(cap, indent=2))
            prompts, src_prompts = main_mod._build_prompts(paths, 512, 512, cap, True, None, True)
            outputs, _ = pipe(prompts=prompts, src_prompts=src_prompts, controlnet_image=images, width=512, height=512,
                              guidance=constants.FLOWEDIT_GUIDANCE, seed=a.seed, true_gs=constants.TRUE_GS,
                              neg_prompt=a.neg_prompt, timestep_to_start_cfg=constants.TIMESTEP_TO_START_CFG)
            torch.cuda.synchronize()
            if len(outputs) != 3:
                raise ValueError(f'expected 3 outputs, got {len(outputs)}')
            import numpy as np
            for im in outputs:
                x = np.asarray(im, np.float32) / 255.
                if x.mean() < 0.01 and np.percentile(x, 99) < 0.02:
                    raise FloatingPointError('near-black MaF output')
            pk = C.peak_gib()
            C.write_case(out, c, method, outputs, time.time() - t0, st,
                         extra={'target_prompts': prompts, 'src_prompts': src_prompts, 'peak_alloc_gib': pk[0],
                                'peak_reserved_gib': pk[1]})
            claim.unlink(missing_ok=True)
            print(f'[maf] {n + 1}/{len(pending)} {c["gid"]}/{c["edit"]} {time.time() - t0:.1f}s peak={pk}GiB', flush=True)
        except Exception:
            (C.case_dir(out, c) / f'FAILED_{method}.txt').write_text(traceback.format_exc())
            raise


if __name__ == '__main__':
    main()
