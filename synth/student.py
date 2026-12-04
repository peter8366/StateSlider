"""Group slider student: FLUX.2-klein-base-9B + LoRA + edit-STATE conditioning, all views of a group denoised jointly.

Sequence layout (one sample = one group of V views) = a COLLAGE:
  [ target_1 | ... | target_V | source_1 | ... | source_V ]  (+ text tokens)
Position ids (T,H,W,L): the V targets form one wide canvas (T = 0, view j at columns 32 j .. 32 j + 31) and the V
sources form one wide reference canvas (T = 10, same columns). For the pretrained editor this is an ordinary
single-reference edit of one wide image, so the views are denoised jointly and in-distribution (verified: the base model
already edits a 3-view collage consistently when every view has its own noise; separate T offsets per view or shared
noise break it).
Edit-state conditioning (both zero-initialised, so training starts exactly from the base model):
  * per-token state map s(x) in [0,1] (how far the edit has progressed at that token) -> Fourier features -> MLP ->
    added to the target tokens right after the input projection; the scalar slider is the map u * object_mask;
  * the mean object state -> Fourier features -> MLP -> added to the timestep embedding (global strength).
"""
import math
import numpy as np
import torch
import torch.nn as nn
from diffusers import Flux2KleinPipeline, FlowMatchEulerDiscreteScheduler
from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu, retrieve_timesteps

from gs.klein import MODEL

GRID = 32
LORA_RE = (r'.*(to_q|to_k|to_v|to_out\.0|add_q_proj|add_k_proj|add_v_proj|to_add_out|linear_in|linear_out|'
           r'to_qkv_mlp_proj)$|.*single_transformer_blocks\.\d+\.attn\.to_out$')


class StrengthEmbed(nn.Module):
    # nf = 3 (pi, 2pi, 4pi): the most the 1/8 spacing of the training levels supports; higher frequencies take values at
    # unseen u that never occur on the training grid and break interpolation between levels.
    def __init__(self, dim, nf=3, hidden=256):
        super().__init__()
        self.register_buffer('freqs', (2.0 ** torch.arange(nf)) * math.pi, persistent=False)
        self.mlp = nn.Sequential(nn.Linear(2 * nf + 1, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, dim))
        nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, u):
        """u (...,) -> (..., dim)"""
        x = u.float()[..., None] * self.freqs
        return self.mlp(torch.cat([x.sin(), x.cos(), u.float()[..., None]], -1))


class Student:
    """Wraps a loaded Flux2Transformer2DModel (already on device)."""

    def __init__(self, transformer, V=3, device='cuda'):
        self.m, self.V, self.device = transformer, V, device
        self._ids = {}                                                                    # position ids per number of photos
        self.semb = StrengthEmbed(transformer.inner_dim).to(device)             # global strength -> timestep embedding
        self.tokemb = StrengthEmbed(transformer.inner_dim).to(device)           # per-token state -> target tokens
        self.ctx = {}
        tge = transformer.time_guidance_embed
        orig = tge.forward

        def fwd(timestep, guidance, _orig=orig):
            t = _orig(timestep, guidance)
            if 'u' in self.ctx:
                t = t + self.semb(self.ctx['u']).to(t.dtype)
            return t
        tge.forward = fwd
        xe = transformer.x_embedder
        orig_xe = xe.forward

        def xfwd(x, _orig=orig_xe):
            h = _orig(x)
            if 'smap' in self.ctx:
                add = self.tokemb(self.ctx['smap']).to(h.dtype)                  # (B, V*N, D)
                h = torch.cat([h[:, :add.shape[1]] + add, h[:, add.shape[1]:]], 1)
            return h
        xe.forward = xfwd
        self.img_ids = self.ids_for(V)                                                    # (2VN,4)

    def ids_for(self, V):
        """position ids of the group canvas for V photos: targets at T=0 side by side (w + 32 j), sources at T=10"""
        if V not in self._ids:
            base = Flux2KleinPipeline._prepare_latent_ids(torch.empty(1, 128, GRID, GRID))[0]   # (N,4), T=0
            ids = []
            for tt in (0, 10):
                for j in range(V):
                    a = base.clone(); a[:, 0] = tt; a[:, 2] += GRID * j; ids.append(a)
            self._ids[V] = torch.cat(ids, 0).to(self.device)
        return self._ids[V]

    def modules(self):
        return {'semb': self.semb, 'tokemb': self.tokemb}

    def velocity(self, zt, src, sigma, u, text, smap=None):
        """zt, src: (B,V,N,C); sigma, u: (B,); smap: (B,V,N) per-token state or None (no token conditioning);
        text: dict(embeds (1|B,L,D), ids (1|B,L,4)). Returns v (B,V,N,C)."""
        B, V, N, C = zt.shape
        hs = torch.cat([zt.reshape(B, V * N, C), src.reshape(B, V * N, C)], 1).to(torch.bfloat16)
        emb = text['embeds'].to(self.device, torch.bfloat16)
        if emb.shape[0] != B: emb = emb.expand(B, -1, -1)
        self.ctx['u'] = u.to(self.device)
        if smap is not None: self.ctx['smap'] = smap.reshape(B, V * N).to(self.device)
        try:
            out = self.m(hidden_states=hs, encoder_hidden_states=emb, timestep=sigma.to(self.device, torch.bfloat16),
                         img_ids=self.ids_for(V), txt_ids=text['ids'].to(self.device)[:1], guidance=None, return_dict=False)[0]
        finally:
            self.ctx.pop('u', None); self.ctx.pop('smap', None)
        return out[:, :V * N].float().reshape(B, V, N, C)

    @torch.no_grad()
    def sample(self, src, text, u, steps=20, seed=0, mask=None, g=1.0, smap=None, z0_init=None, k_start=0, noise=None):
        """src (V,N,C) packed source latents; u float (global strength); mask (V,N,1) soft object mask or None;
        smap (V,N) per-token state map, default u * (mask > .5) (the scalar slider).
        g > 1 extrapolates from the state-0 prediction (identity) like the training-free sampler.
        z0_init (V,N,C): start from this clean latent re-noised to step k_start (composite-then-refine)."""
        V, N, C = src.shape
        sch = FlowMatchEulerDiscreteScheduler.from_pretrained(
            MODEL / 'scheduler', local_files_only=True)
        retrieve_timesteps(sch, steps, 'cpu', sigmas=np.linspace(1., 1 / steps, steps), mu=compute_empirical_mu(GRID * GRID, steps))
        sig = sch.sigmas.float()
        if smap is None:
            om = (mask[..., 0] > .5).float() if mask is not None else torch.ones(V, N)
            smap = float(u) * om.cpu()
        smap = smap[None].float()
        gen = torch.Generator('cpu').manual_seed(seed)
        z = (torch.randn(1, V, N, C, generator=gen) if noise is None else noise).to(self.device)   # independent noise per view
        s = src[None].to(self.device).float()
        if z0_init is not None:
            sg0 = float(sig[k_start]); z = (1 - sg0) * z0_init[None].to(self.device).float() + sg0 * z
        for k in range(k_start, steps):
            sg, sn = float(sig[k]), float(sig[k + 1])
            vu = self.velocity(z, s, torch.tensor([sg]), torch.tensor([float(u)]), text, smap)
            if g != 1.0:
                v0 = self.velocity(z, s, torch.tensor([sg]), torch.tensor([0.]), text, torch.zeros_like(smap))
                vu = v0 + g * (vu - v0)
            x0 = z - sg * vu
            e = (z - (1 - sg) * x0) / sg                     # noise estimate before the background blend
            if mask is not None:
                m = mask[None].to(self.device)
                x0 = m * x0 + (1 - m) * s
            z = (1 - sn) * x0 + sn * e
        return z[0]
