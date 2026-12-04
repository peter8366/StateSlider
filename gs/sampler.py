import os
"""SyncSlider sampler: joint (view x strength) identity-origin slider on Klein with
(i) object-region latent preservation, (ii) Group-Strength Consensus (GSC) of edit fields.

Notation (rectified flow, z_s = (1-s) x0 + s eps, v = eps - x0):
  x0_id = z - sigma v(z | x_i, "identity"),  x0_c = z - sigma v(z | x_i, c)
  edit field   d_i^s = g (x0_c - x0_id)              (full-CFG edit residual in clean-latent space)
  strength s:  x0(s) = x0_id + s * d_i^s             (s=0 identity, s=1 identity-origin CFG edit)
GSC: one Jacobi step of
  min_d  sum ||d_i^s - dhat_i^s||^2 + beta sum_{i,j,p} w_ij(p) ||d_i^s(p) - d_j^s(M_ij p)||^2
                                  + eta sum ||d_i^s - s dhat_i^1||^2
i.e. cross-view correspondence agreement + a strength-ray prior (intermediate edit fields lie on
the ray of the full edit field), active only in the early (layout) part of the trajectory.
"""
import torch
from . import shared_attn as SA


def consensus(d, s, d1, idx, w, beta, eta):
    """d: (V,K,N,C) edit fields for V views x K strengths. s: (K,) strengths.
    d1: (V,N,C) full-strength field (or None). idx,w: (V,V,N) correspondences."""
    V = d.shape[0]
    num = d.clone(); den = torch.ones(d.shape[:3] + (1,), device=d.device)
    if beta > 0:
        for i in range(V):
            for j in range(V):
                if i == j: continue
                ok = idx[i, j] >= 0
                if not ok.any(): continue
                q = idx[i, j].clamp(min=0)
                ww = (beta * w[i, j] * ok)[None, :, None]  # (1,N,1)
                num[i] += ww * d[j][:, q]
                den[i] += ww
    if eta > 0 and d1 is not None:
        e = (eta * (s < 1).float())[None, :, None, None]
        num += e * s[None, :, None, None] * d1[:, None]
        den += e
    return num / den


def align_stats(d, m, a, use_std=True):
    """d: (V,K,N,C) edit fields, m: (V,N,1) object weights. Moment-match each view toward the group mean."""
    w = m[:, None]                                         # (V,1,N,1)
    ws = w.sum(2, keepdim=True).clamp(min=1e-6)
    mu = (d * w).sum(2, keepdim=True) / ws                 # (V,K,1,C)
    sd = (((d - mu) ** 2 * w).sum(2, keepdim=True) / ws).sqrt().clamp(min=1e-6)
    mu_g, sd_g = mu.mean(0, keepdim=True), sd.mean(0, keepdim=True)
    sc = (sd_g / sd) if use_std else torch.ones_like(sd)
    tgt = (d - mu) * sc + mu_g
    return d + a * w * (tgt - d)


class SyncSampler:
    def grouped_velocity(self, z, ref, sg, text, tmask, cols=3, logit_bias=0.):
        """Edit-branch velocity with strength-synchronous cross-view attention.
        z, ref: (V,K,N,C). Processes whole strength columns per forward."""
        V, K, N, C = z.shape
        L = text['embeds'].shape[1]
        out = torch.empty_like(z)
        for k0 in range(0, K, cols):
            kk = list(range(k0, min(K, k0 + cols)))
            if isinstance(tmask, dict):
                SA.set_groups(V, len(kk), tmask['tmask'], L, N, tmask.get('bias', logit_bias), tmask.get('allow'))
            else:
                SA.set_groups(V, len(kk), tmask, L, N, logit_bias)
            try:
                v = self.k.velocity(z[:, kk].reshape(-1, N, C), ref[:, kk].reshape(-1, N, C), sg, text, chunk=10 ** 6)
            finally:
                SA.off()
            out[:, kk] = v.reshape(V, len(kk), N, C)
        return out

    def __init__(self, klein, texts, steps=20, g=4.0):
        self.k, self.texts, self.steps, self.g = klein, texts, steps, g
        self.sig = klein.sigmas(steps)

    @torch.no_grad()
    def run(self, src, S, edit, ident, seed=0, mask=None, corr=None, beta=0., eta=0., gsc_frac=0.6,
            d1_bank=None, record_d1=False, need_c=None, share=None, logit_bias=0., mutual=None, mutual_frac=1.0, mutual_start=0.0,
            pull=None, pull_lam=0.5, align=0., align_std=True, align_frac=1.0, guide=None, warp=None, extra_ref=None, s_sched=None, z0_init=None, k_start=0):
        """src (V,N,C) packed source latents (cuda). S: (V,K) strengths tensor (per view; may differ).
        mask: (V,N,1) soft preservation mask (1=editable) or None. corr=(idx,w) on cuda.
        d1_bank: list over steps of (V,N,C) full-strength fields (pass B ray prior).
        pull: text key of an appearance-transfer instruction. In the window [mutual_start, mutual_frac)
          the strength-s state of each view is pulled toward its transfer prediction conditioned on the
          other views' current x0 at the same strength column (one Jacobi consensus step in x0 space):
          x0 <- x0 + lam * m * (x0_tr - x0). Unlike `mutual`, the pull is not scaled by s*g.
        align: Group Edit-Statistics Alignment (GESA) strength in [0,1]. For each strength column, the
          object-region per-channel mean (and std) of every view's edit field d_i is moved toward the group
          average. Only first/second moments are exchanged, so no geometry can transfer between views,
          while the colour/material shift and the amount of change are synchronised. Applied for steps
          k < align_frac*steps; the source content and lighting of each view stay untouched.
        guide: callable guide(k, x0, s) -> x0 applied after the mask blend (e.g. perceptual path guidance).
        warp: (V,V,N) long source correspondences. With `mutual`, every other view's x0 is first warped into the
          token layout of view i (matched tokens take view j's content, the rest keep view i's own x0), so the
          extra references carry appearance but not shape.
        extra_ref: (V,K,M,C) fixed clean reference tokens per view and strength column (e.g. other views' finished
          images at the same u, warped into view i). With `mutual` they replace the x0-based references.
        share: (V,N) token masks or a dict for correspondence-local cross-view attention; active in the
          window [mutual_start, mutual_frac).
        Returns final latents (V,K,N,C) and optionally recorded d1 per step."""
        V, N, C = src.shape; K = S.shape[1]
        dev = src.device
        gen = torch.Generator(device='cpu').manual_seed(seed)
        eps = torch.randn(1, 1, N, C, generator=gen).to(dev)
        z = eps.expand(V, K, N, C).clone()
        if z0_init is not None:   # start mid-trajectory from a given clean latent (V,K,N,C), re-noised to step k_start
            sg0 = float(self.sig[k_start]); z = (1 - sg0) * z0_init.to(src.device) + sg0 * z
        ref = src[:, None].expand(V, K, N, C).reshape(V * K, N, C)
        s = S.to(dev).float()
        has_c = (s > 0) if need_c is None else need_c
        tc, ti = self.texts[edit], self.texts[ident]
        bank = []
        n_gsc = int(round(gsc_frac * self.steps))
        x_prev = None
        for k in range(k_start, self.steps):
            sg, sn = float(self.sig[k]), float(self.sig[k + 1])
            zf = z.reshape(V * K, N, C)
            vi = self.k.velocity(zf, ref, sg, ti).reshape(V, K, N, C)
            in_win = int(round(mutual_start * self.steps)) <= k < int(round(mutual_frac * self.steps))
            if mutual is not None and extra_ref is not None and in_win:
                refm = torch.cat([src[:, None].expand(V, K, N, C), extra_ref.to(dev)], 2).reshape(V * K, -1, C)
                vc = self.k.velocity(zf, refm, sg, self.texts[mutual], chunk=min(8, int(os.environ.get("GS_CHUNK", 8)))).reshape(V, K, N, C)
            elif mutual is not None and x_prev is not None and in_win:
                # synchronous mutual referencing: refs = [own source, other views' x0 at same strength]
                def other(i, j):
                    if warp is None: return x_prev[j]
                    w = x_prev[i].clone(); ok = warp[i, j] >= 0
                    w[:, ok] = x_prev[j][:, warp[i, j][ok]]
                    return w
                others = [torch.cat([src[i][None].expand(K, N, C)] + [other(i, j) for j in range(V) if j != i], 1)
                          for i in range(V)]
                refm = torch.stack(others).reshape(V * K, -1, C)
                vc = self.k.velocity(zf, refm, sg, self.texts[mutual], chunk=min(8, int(os.environ.get("GS_CHUNK", 8)))).reshape(V, K, N, C)
            elif share is not None and in_win:
                vc = self.grouped_velocity(z, ref.reshape(V, K, N, C), sg, tc, share, logit_bias=logit_bias)
            else:
                vc = vi.clone()
                sel = has_c.reshape(-1).nonzero().flatten()
                if len(sel):
                    vc.view(V * K, N, C)[sel] = self.k.velocity(zf[sel], ref[sel], sg, tc)
            x_id = z - sg * vi
            d = self.g * ((z - sg * vc) - x_id)
            # guided prediction before any intervention (defines eps_hat)
            sk = s if s_sched is None else s_sched(k).to(dev).float()   # optional per-step strength (V,K) or per-token (V,K,N)
            sk = sk[..., None, None] if sk.dim() == 2 else sk[..., None]
            x_g = x_id + sk * d
            eps_hat = (z - (1 - sg) * x_g) / sg
            if k < n_gsc and (beta > 0 or eta > 0):
                if d1_bank is not None:
                    d1 = d1_bank[k].to(dev)
                else:
                    full = (s == 1).float()
                    d1 = (d * full[..., None, None]).sum(1) / full.sum(1).clamp(min=1)[:, None, None]
                # consensus per strength column: views share the same strength column index
                d = consensus(d, s[0], d1, corr[0], corr[1], beta, eta) if corr is not None else \
                    consensus(d, s[0], d1, None, None, 0., eta)
            if align > 0 and k < int(round(align_frac * self.steps)):
                d = align_stats(d, mask if mask is not None else torch.ones(V, N, 1, device=dev), align, align_std)
            if record_d1:
                full = (s == 1).float()
                bank.append(((d * full[..., None, None]).sum(1) / full.sum(1).clamp(min=1)[:, None, None]).half().cpu())
            x0 = x_id + sk * d
            if mask is not None:
                x0 = mask[:, None] * x0 + (1 - mask[:, None]) * src[:, None]
            if guide is not None:
                x0 = guide(k, x0, s)
            if pull is not None and x_prev is not None and in_win:
                refm = torch.stack([torch.cat([src[i][None].expand(K, N, C)] + [x_prev[j] for j in range(V) if j != i], 1)
                                    for i in range(V)]).reshape(V * K, -1, C)
                sel = (s > 0).reshape(-1).nonzero().flatten()
                vt = self.k.velocity(zf[sel], refm[sel], sg, self.texts[pull], chunk=8)
                x_tr = torch.zeros_like(x0).reshape(V * K, N, C)
                x_tr[sel] = zf[sel] - sg * vt
                x_tr = x_tr.reshape(V, K, N, C)
                w = pull_lam * (s > 0).float()[..., None, None]
                if mask is not None: w = w * mask[:, None]
                x0 = x0 + w * (x_tr - x0)
            x_prev = x0.clone()
            z = (1 - sn) * x0 + sn * eps_hat
        return z, bank
