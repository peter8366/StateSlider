import os
"""FLUX.2-klein-base-9B wrapper (diffusers 0.37.1), batched reference-conditioned velocity."""
import gc
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from diffusers import AutoencoderKLFlux2, Flux2KleinPipeline, Flux2Transformer2DModel, FlowMatchEulerDiscreteScheduler
from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu, retrieve_timesteps

MODEL = Path(os.environ.get("STATESLIDER_FLUX_MODEL",
                            Path(os.environ.get("STATESLIDER_MODELS", "models")) / "FLUX.2-klein-base-9B")).resolve()
RES = 512
GRID = RES // 16  # token grid (VAE x8, patchify x2)


TEXT_CACHE = Path(os.environ.get("STATESLIDER_DATA", "data")) / 'text_cache'      # prompt embeddings computed once on a GPU (bf16)


def _cache_file(p, max_len):
    import hashlib
    return TEXT_CACHE / f"{hashlib.sha1(f'{max_len}|{p}'.encode()).hexdigest()[:20]}.pt"


def encode_texts(prompts, device='cuda', max_len=256):
    """Qwen3 prompt embeddings; prompts already in the cache are loaded from disk (identical tensors), the rest are encoded
    on `device` and added to the cache."""
    out = {}
    todo = []
    for p in prompts:
        f = _cache_file(p, max_len)
        if f.exists():
            c = torch.load(f, map_location='cpu'); out[p] = dict(embeds=c['embeds'], ids=c['ids'])
        else:
            todo.append(p)
    if not todo:
        return out
    from transformers import Qwen3ForCausalLM, Qwen2TokenizerFast
    cpu = str(device) == 'cpu'
    dt = torch.float32 if cpu else torch.bfloat16                        # bf16 matmuls are extremely slow on this CPU
    if cpu: torch.set_num_threads(max(torch.get_num_threads(), 32))
    enc = Qwen3ForCausalLM.from_pretrained(MODEL / 'text_encoder', local_files_only=True,
                                           torch_dtype=dt).eval().to(device)
    tok = Qwen2TokenizerFast.from_pretrained(MODEL / 'tokenizer', local_files_only=True)
    with torch.no_grad():
        for p in todo:
            e = Flux2KleinPipeline._get_qwen3_prompt_embeds(enc, tok, prompt=[p], dtype=dt,
                                                            device=device, max_sequence_length=max_len).to(torch.bfloat16)
            out[p] = dict(embeds=e.cpu(), ids=Flux2KleinPipeline._prepare_text_ids(e).cpu())
            if str(device) != 'cpu':                                   # only GPU (reference-numerics) encodings are cached
                try:
                    TEXT_CACHE.mkdir(parents=True, exist_ok=True); f = _cache_file(p, max_len)
                    torch.save(dict(prompt=p, **out[p]), f.with_suffix('.tmp')); f.with_suffix('.tmp').replace(f)
                except OSError:
                    pass
    del enc, tok
    gc.collect(); torch.cuda.empty_cache()
    return out


class VAE:
    def __init__(self, device='cuda'):
        self.device = device
        self.vae = AutoencoderKLFlux2.from_pretrained(MODEL / 'vae', local_files_only=True,
                                                      torch_dtype=torch.bfloat16).eval().to(device)
        bn = self.vae.bn
        self.mean = bn.running_mean[None, :, None, None]
        self.std = (bn.running_var + self.vae.config.batch_norm_eps).sqrt()[None, :, None, None]

    @torch.no_grad()
    def encode(self, images):
        a = torch.stack([torch.from_numpy(np.asarray(im.convert('RGB'), dtype=np.float32)).permute(2, 0, 1) for im in images])
        a = (a.to(self.device, torch.bfloat16) / 127.5) - 1
        z = Flux2KleinPipeline._patchify_latents(self.vae.encode(a).latent_dist.mode())
        return ((z - self.mean.to(z)) / self.std.to(z)).float()  # (B,128,32,32)

    @torch.no_grad()
    def decode(self, z):
        outs = []
        for k in range(0, z.shape[0], 4):
            zz = z[k:k + 4].to(self.device, torch.bfloat16)
            zz = Flux2KleinPipeline._unpatchify_latents(zz * self.std.to(zz) + self.mean.to(zz))
            x = self.vae.decode(zz, return_dict=False)[0].float()
            x = ((x + 1) / 2).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
            outs += [Image.fromarray(np.rint(xi * 255).astype(np.uint8)) for xi in x]
        return outs


def pack(z):  # (B,128,H,W) -> (B,HW,128)
    return z.flatten(2).transpose(1, 2)


def unpack(x, h=GRID):
    return x.transpose(1, 2).reshape(x.shape[0], 128, h, -1)


class Klein:
    def __init__(self, device='cuda', offload=False):
        self.device = device
        self.model = Flux2Transformer2DModel.from_pretrained(MODEL / 'transformer', local_files_only=True,
                                                             torch_dtype=torch.bfloat16).eval()
        if offload:     # small-GPU worker: block-level group offloading (weights stay on CPU, same numerics)
            self.model.enable_group_offload(onload_device=torch.device(device), offload_device=torch.device('cpu'),
                                            offload_type='block_level', num_blocks_per_group=2, use_stream=True)
        else:
            self.model = self.model.to(device)
        self.model.requires_grad_(False)
        self.scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(MODEL / 'scheduler', local_files_only=True)
        tgt = Flux2KleinPipeline._prepare_latent_ids(torch.empty(1, 128, GRID, GRID))
        self.ids_by_nref = {}
        for r in range(1, 6):
            ref = Flux2KleinPipeline._prepare_image_ids([torch.empty(1, 128, GRID, GRID)] * r)
            self.ids_by_nref[r] = torch.cat([tgt, ref], 1).to(device)
        self.ids = self.ids_by_nref[1]

    def timesteps(self, steps):
        sig = np.linspace(1., 1 / steps, steps)
        ts, _ = retrieve_timesteps(self.scheduler, steps, 'cpu', sigmas=sig, mu=compute_empirical_mu(GRID * GRID, steps))
        return ts  # scheduler timesteps (sigma*1000)

    def sigmas(self, steps):
        self.timesteps(steps)
        return self.scheduler.sigmas.clone()  # length steps+1, last=0

    @torch.no_grad()
    def velocity(self, z, ref, t, text, chunk=None):
        """z: (B,N,128) noisy target tokens; ref: (B,R*N,128) clean reference tokens (R refs); t: sigma float;
        text: dict(embeds (1|B,L,D), ids). Returns float32 velocity (B,N,128)."""
        B, n, _ = z.shape
        if chunk is None: chunk = int(os.environ.get('GS_CHUNK', 16))
        ids = self.ids_by_nref[ref.shape[1] // n]
        out = []
        for k in range(0, B, chunk):
            b = min(chunk, B - k)
            hs = torch.cat([z[k:k + b], ref[k:k + b]], 1).to(self.device, torch.bfloat16)
            emb = text['embeds']; tid = text['ids']
            emb = (emb[k:k + b] if emb.shape[0] == B else emb.expand(b, -1, -1)).to(self.device, torch.bfloat16)
            tid = (tid[k:k + b] if tid.shape[0] == B else tid.expand(b, -1, -1)).to(self.device)
            v = self.model(hidden_states=hs, encoder_hidden_states=emb, timestep=torch.full((b,), t, device=self.device),
                           img_ids=ids.expand(b, -1, -1), txt_ids=tid, guidance=None, return_dict=False)[0]
            out.append(v[:, :n].float())
        return torch.cat(out, 0)


def stack_text(texts):
    """List of text dicts (each batch 1, same length) -> batched dict."""
    return dict(embeds=torch.cat([t['embeds'] for t in texts], 0), ids=torch.cat([t['ids'] for t in texts], 0))
