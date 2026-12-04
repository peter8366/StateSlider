"""External single-image slider SOTA applied to every view independently (same benchmark cases, u = 0,.25,.5,.75,1).

  kk  : Kontinuous Kontext (CVPR 2026; FLUX.1-Kontext-dev + strength projector + LoRA, official HF-space weights).
        Instruction = the benchmark edit instruction, slider value = u.
  fsl : FlowSlider (2026; training-free, FLUX.1-dev, fidelity/steering decomposition of FlowEdit).
        src = "a photo of a {noun}", target = edit description, fidelity anchor = src prompt, strength = SMAX * u.
  sle : SliderEdit (CVPR 2026; ArmanZarei/SliderEdit, released example GSTLoRA iter500 on FLUX.1-Kontext-dev). The GSTLoRA
        scale slider_alpha suppresses the edit for positive values and leaves the base edit at 0, so u -> slider_alpha = 1 - u
        (u = 1: the editor's own full edit; u = 0: the input).
Outputs <out>/<g>/<e>/<name>_v{i}_u{k}.png (512x512) and done.json[name] = {s, seconds}.
Baselines of Round 1 are linked so evaluate.py can compare in one run directory.
"""
import argparse, json, sys, time, os
from pathlib import Path
import torch
from PIL import Image

ROOT = Path(__file__).parent
REPOS = (Path(os.environ.get("STATESLIDER_BASELINES", "third_party"))).resolve(); MODELS = (Path(os.environ.get("STATESLIDER_MODELS", "models"))).resolve()
BENCH = ROOT / 'data/bench'
U = [0., .25, .5, .75, 1.]
BASE = ['indep', 'pr', 'ours_nomutual']
DESC = {'aged': 'a photo of an old, heavily worn and weathered {o}', 'gold': 'a photo of a {o} made of polished gold',
        'blue': 'a photo of a bright blue {o}', 'moss': 'a photo of a {o} covered with green moss',
        'burn': 'a photo of a burnt and charred {o}', 'frost': 'a photo of a {o} covered with frost',
        'patina': 'a photo of a {o} covered with green copper patina',
        'peel': 'a photo of a {o} with cracked, peeling paint', 'wet': 'a photo of a soaking wet {o}',
        'stone': 'a photo of a {o} turned to stone'}   # held-out families (11-10)


def load_kk(offload=False):
    sys.path.insert(0, str(REPOS / 'kontinuous_kontext'))
    from model.transformer_flux import FluxTransformer2DModelwithSliderConditioning
    from model.sliders_model import SliderProjector
    from model.sliders_pipeline import FluxKontextSliderPipeline
    w = REPOS / 'kontinuous_kontext/model_weights'
    tr = FluxTransformer2DModelwithSliderConditioning.from_pretrained(MODELS / 'FLUX.1-Kontext-dev', subfolder='transformer',
                                                                     torch_dtype=torch.bfloat16)
    sp = SliderProjector(out_dim=6144, pe_dim=2, n_layers=4, is_clip_input=True).eval()
    sp.load_state_dict(torch.load(w / 'slider_projector.pth', map_location='cpu', weights_only=True), strict=True)
    sp = sp.to(torch.bfloat16)
    pipe = FluxKontextSliderPipeline.from_pretrained(MODELS / 'FLUX.1-Kontext-dev', transformer=tr, slider_projector=sp,
                                                     torch_dtype=torch.bfloat16)
    pipe.load_lora_weights(str(w))
    # 12B transformer + T5 + activations exceed 48 GB: encode every benchmark instruction once, then drop the encoders
    pipe.text_encoder.to('cuda'); pipe.text_encoder_2.to('cuda')
    cache = {}
    with torch.no_grad():
        for t in sorted({t for m in json.load(open(BENCH / 'meta.json')) for t in m['edits'].values()}):
            pe, ppe, _ = pipe.encode_prompt(prompt=t, prompt_2=t, device='cuda')
            cache[t] = pe.cpu(), ppe.cpu()
    pipe.text_encoder = None; pipe.text_encoder_2 = None
    import gc; gc.collect(); torch.cuda.empty_cache()
    if offload:   # 11-10: the transformer streams block by block from pinned CPU memory (same bf16 weights, LoRA already merged
        pipe.transformer.enable_group_offload(onload_device=torch.device('cuda'), offload_device=torch.device('cpu'),   # by PEFT)
                                              offload_type='block_level', num_blocks_per_group=1, use_stream=True)
        pipe.vae.to('cuda'); pipe.slider_projector.to('cuda')
    else:
        pipe.to('cuda')
    cache = {t: (a.cuda(), b.cuda()) for t, (a, b) in cache.items()}

    def run(img, m, e, u, seed):
        text = m['edits'][e]
        pe, ppe = cache[text]
        if u == 0: return img
        gen = torch.Generator('cpu').manual_seed(seed)
        with torch.inference_mode():   # the released __call__ is not wrapped in no_grad
          out = pipe(image=img, height=512, width=512, num_inference_steps=28, prompt_embeds=pe, pooled_prompt_embeds=ppe,
                   generator=gen, text_condn=False, modulation_condn=True,
                   slider_value=torch.tensor(u, device='cuda', dtype=torch.bfloat16).reshape(1, 1), is_clip_input=True)
        return out.images[0].resize((512, 512))
    return run


SLE_EMB = Path(os.environ.get("STATESLIDER_CACHE", ".cache")) / 'sle_prompt_emb'


def sle_prompt_cache(texts):
    """SliderEdit prompt embeddings, encoded once on the CPU (weights loaded in bf16, computed in float32, stored in bf16) and
    kept on disk, so every worker reuses them (11-07: ~120 real-photo prompts took ~35 min of CPU per worker)"""
    import hashlib
    SLE_EMB.mkdir(parents=True, exist_ok=True)
    f = lambda t: SLE_EMB / (hashlib.sha1(t.encode()).hexdigest() + '.pt')
    todo = sorted(t for t in texts if not f(t).exists())
    if todo:
        from diffusers import FluxKontextPipeline
        enc = FluxKontextPipeline.from_pretrained(MODELS / 'FLUX.1-Kontext-dev', transformer=None, vae=None, torch_dtype=torch.bfloat16)
        enc.text_encoder.float(); enc.text_encoder_2.float()
        with torch.no_grad():
            for t in todo:
                pe, ppe, _ = enc.encode_prompt(prompt=t, prompt_2=t, device='cpu')
                tmp = f(t).with_suffix('.tmp'); torch.save((pe.to(torch.bfloat16), ppe.to(torch.bfloat16)), tmp); os.replace(tmp, f(t))
        del enc
    return {t: torch.load(f(t)) for t in texts}


def load_sle(offload=False, texts=None):
    """prompts are encoded once on the CPU in float32 (only those of the selected cases); offload: the transformer streams block
    by block from pinned CPU memory (diffusers group offloading, same bf16 weights), for GPU0 where we stay below 18.5 GB"""
    sys.path.insert(0, str(REPOS / 'SliderEdit'))
    from slideredit.pipelines import SliderEditFluxKontextPipeline
    cache = sle_prompt_cache(texts or {t for m in json.load(open(BENCH / 'meta.json')) for t in m['edits'].values()})
    pipe = SliderEditFluxKontextPipeline.from_pretrained(MODELS / 'FLUX.1-Kontext-dev', text_encoder=None, text_encoder_2=None,
                                                         torch_dtype=torch.bfloat16)
    if offload:                                   # LoRA first (PEFT wraps the linears), then the offload hooks on the wrapped blocks
        pipe.load_gstlora(str(MODELS / 'slideredit/gstlora_iter500'))
        pipe.transformer.enable_group_offload(onload_device=torch.device('cuda'), offload_device=torch.device('cpu'),
                                              offload_type='block_level', num_blocks_per_group=1, use_stream=True)
        pipe.vae.to('cuda')
    else:
        pipe.to('cuda'); pipe.load_gstlora(str(MODELS / 'slideredit/gstlora_iter500'))
    cache = {t: (a.cuda(), b.cuda()) for t, (a, b) in cache.items()}

    def run(img, m, e, u, seed):
        if u == 0: return img
        pe, ppe = cache[m['edits'][e]]
        gen = torch.Generator('cpu').manual_seed(seed)
        with torch.inference_mode():
            # condition AND output at 512 like KK (diffusers' Kontext pipeline otherwise rescales the output to max_area = 1024^2
            # while the condition stays 512, and the GSTLoRA then no longer suppresses the edit: checked 11-07 on cc_luggage_purse1)
            out = pipe(image=img, height=512, width=512, max_area=512 ** 2, num_inference_steps=28, prompt_embeds=pe,
                       pooled_prompt_embeds=ppe, generator=gen, slider_alpha=1.0 - u, _auto_resize=False)
        return out.images[0].resize((512, 512))
    return run


def load_fsl(smax, offload=False, prompts=()):
    sys.path.insert(0, str(REPOS / 'flowslider'))
    from FlowEdit_slider_utils import FlowEditFLUX_Slider
    from diffusers import FluxPipeline, FluxTransformer2DModel, AutoencoderKL
    d = MODELS / 'FLUX.1-dev'   # diffusers folder holds configs + text encoders; weights are the original single files
    tr = FluxTransformer2DModel.from_single_file(str(d / 'flux1-dev.safetensors'), config=str(d), subfolder='transformer',
                                                 torch_dtype=torch.float16)
    vae = AutoencoderKL.from_single_file(str(d / 'ae.safetensors'), config=str(d), subfolder='vae', torch_dtype=torch.float16)
    pipe = FluxPipeline.from_pretrained(d, transformer=tr, vae=vae, torch_dtype=torch.float16)
    if offload:   # 11-10 (small GPUs): every prompt of the cases is encoded once on the GPU and the text encoders leave; the
        # transformer streams block by block from pinned CPU memory (same fp16 weights, same computations)
        pipe.text_encoder.to('cuda'); pipe.text_encoder_2.to('cuda')
        enc, cache = pipe.encode_prompt, {}
        with torch.no_grad():
            for q in sorted(prompts): cache[q] = enc(prompt=q, prompt_2=None, device='cuda')
        pipe.text_encoder = None; pipe.text_encoder_2 = None
        import gc; gc.collect(); torch.cuda.empty_cache()
        pipe.encode_prompt = lambda prompt, prompt_2=None, device=None, **kw: tuple(t.clone() for t in cache[prompt])
        tr.enable_group_offload(onload_device=torch.device('cuda'), offload_device=torch.device('cpu'), offload_type='block_level',
                                num_blocks_per_group=1, use_stream=True)
        pipe.vae.to('cuda')
    else:
        pipe.to('cuda')

    def run(img, m, e, u, seed):
        if u == 0: return img
        t = pipe.image_processor.preprocess(img).to('cuda', dtype=torch.float16)
        with torch.autocast('cuda'), torch.inference_mode():
            x0 = pipe.vae.encode(t).latent_dist.mode()
        x0 = (x0 - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        src_p = f"a photo of a {m['noun']}"
        xt = FlowEditFLUX_Slider(pipe=pipe, scheduler=pipe.scheduler, x_src=x0, src_prompt=src_p,
                                 tar_prompt=m.get('desc', {}).get(e, DESC[e]).format(o=m['noun']), tar_prompt_neg=src_p, strength=smax * u,
                                 T_steps=28, n_avg=1, src_guidance_scale=3.5, tar_guidance_scale=3.5, n_min=0, n_max=20,
                                 normalize_v_dir=False)
        xd = (xt / pipe.vae.config.scaling_factor) + pipe.vae.config.shift_factor
        with torch.autocast('cuda'), torch.inference_mode():
            dec = pipe.vae.decode(xd, return_dict=False)[0]
        return pipe.image_processor.postprocess(dec)[0].resize((512, 512))
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True, choices=['kk', 'fsl', 'sle']); ap.add_argument('--out', default='runs/ext_dev')
    ap.add_argument('--base', default='runs/r1_dev'); ap.add_argument('--split', default='dev')
    ap.add_argument('--edits', default='aged,gold,blue,moss'); ap.add_argument('--cases', default='')
    ap.add_argument('--smax', type=float, default=5.0); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--bench', default='', help='alternative benchmark root with the data/bench layout (e.g. data/gso_bench)')
    ap.add_argument('--offload', action='store_true', help='block-level offloading of the transformer (small GPU budget; sle, and kk / fsl since 11-10)')
    ap.add_argument('--reverse', action='store_true', help='take the cases from the end (a second worker on the same list)')
    ap.add_argument('--stop', default='', help='return before the next case once this file exists (11-10: GPU1 hands over to other jobs)')
    a = ap.parse_args()
    global BENCH
    if a.bench: BENCH = ROOT / a.bench
    meta = [m for m in json.load(open(BENCH / 'meta.json')) if m['split'] == a.split]
    mm = {m['id']: m for m in meta}
    cases = [c.split(':') for c in a.cases.split(',')] if a.cases else [(m['id'], e) for e in a.edits.split(',') for m in meta]
    if a.reverse: cases = cases[::-1]
    run = load_kk(a.offload) if a.method == 'kk' else (load_sle(a.offload, {mm[g]['edits'][e] for g, e in cases}) if a.method == 'sle' else load_fsl(a.smax, a.offload, {f"a photo of a {mm[g]['noun']}" for g, e in cases} |
                                                                               {mm[g].get('desc', {}).get(e, DESC[e]).format(o=mm[g]['noun']) for g, e in cases}))
    out = ROOT / a.out
    for g, e in cases:
        if a.stop and Path(a.stop).exists(): print('STOPPED', flush=True); return
        m = mm[g]; cdir = out / g / e; bdir = ROOT / a.base / g / e
        tag = cdir / f'done_{a.method}.json'
        if tag.exists(): continue
        cdir.mkdir(parents=True, exist_ok=True)
        claim = cdir / f'claim_{a.method}'                  # several workers may share a case list (11-07)
        try: os.close(os.open(claim, os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            if time.time() - claim.stat().st_mtime < 3 * 3600: continue
            claim.touch()
        if bdir.exists():
            for f in bdir.glob('*.png'):
                if f.name.split('_v')[0] in BASE and not (cdir / f.name).exists(): os.symlink(f.resolve(), cdir / f.name)
            if not (cdir / 'done.json').exists() and (bdir / 'done.json').exists():
                b = json.load(open(bdir / 'done.json')); (cdir / 'done.json').write_text(json.dumps({k: b[k] for k in BASE if k in b}))
        t0 = time.time()
        for i in range(3):
            img = Image.open(BENCH / g / f'v{i}.png').convert('RGB').resize((512, 512))
            for k, u in enumerate(U):
                run(img, m, e, u, a.seed).save(cdir / f'{a.method}_v{i}_u{k}.png')
        log = json.load(open(cdir / 'done.json')) if (cdir / 'done.json').exists() else {}
        log[a.method] = dict(s=[[u * (a.smax if a.method == 'fsl' else 1) for u in U]] * 3, seconds=time.time() - t0)
        (cdir / 'done.json').write_text(json.dumps(log, indent=1)); tag.write_text('1'); claim.unlink(missing_ok=True)
        print(g, e, a.method, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
