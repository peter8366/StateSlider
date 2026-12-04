"""Strength-synchronous cross-view attention for Flux2/Klein.

Within one forward batch, samples are grouped by strength column; each target-image query of
view i additionally attends to the *object* target tokens of the other views j at the same
strength (keys/values after RoPE). Text and reference queries are untouched.
With `allow` (correspondence-local mode) a query token p of view i only sees the foreign tokens of view j
inside a small window around its source correspondence M_ij(p); unmatched tokens see no foreign tokens.
"""
import math
import torch
import torch.nn.functional as F
from diffusers.models.transformers import transformer_flux2 as T

_orig = T.dispatch_attention_fn
CTX = {'on': False}


def _patched(query, key, value, attn_mask=None, backend=None, parallel_config=None, **kw):
    if not CTX['on'] or attn_mask is not None:
        return _orig(query, key, value, attn_mask=attn_mask, backend=backend, parallel_config=parallel_config, **kw)
    B, S, H, D = query.shape
    L, N = CTX['L'], CTX['N']
    others = CTX['others']        # (B, V-1) long batch indices
    fmask = CTX['fmask']          # (B, (V-1)*N) bool, foreign object tokens
    fk = key[:, L:L + N][others].flatten(1, 2)      # (B,(V-1)N,H,D)
    fv = value[:, L:L + N][others].flatten(1, 2)
    k2 = torch.cat([key, fk], 1); v2 = torch.cat([value, fv], 1)
    M = fk.shape[1]
    bias = torch.zeros(B, 1, S, S + M, device=query.device, dtype=query.dtype)
    blocked = torch.ones(B, 1, S, M, dtype=torch.bool, device=query.device)
    if CTX.get('allow') is not None:
        blocked[:, :, L:L + N] = ~CTX['allow'][:, None]          # (B,1,N,M) per-query windows
    else:
        blocked[:, :, L:L + N] = ~fmask[:, None, None, :].expand(B, 1, N, M)
    fb = bias[..., S:]
    fb.masked_fill_(blocked, float('-inf'))
    fb.masked_fill_(~blocked, CTX.get('logit_bias', 0.))
    out = F.scaled_dot_product_attention(query.transpose(1, 2), k2.transpose(1, 2), v2.transpose(1, 2), attn_mask=bias)
    return out.transpose(1, 2)


T.dispatch_attention_fn = _patched


def local_allow(idx, token_masks, radius=1, grid=32):
    """idx (V,V,N) source correspondences (-1 none). Returns (V,V,N,N) bool: query p of view i may attend
    key q of view j iff q lies within `radius` (Chebyshev, token grid) of M_ij(p) and inside j's object."""
    V, _, N = idx.shape
    out = torch.zeros(V, V, N, N, dtype=torch.bool, device=idx.device)
    for i in range(V):
        for j in range(V):
            if i == j: continue
            ok = idx[i, j] >= 0
            oh = torch.zeros(N, N, device=idx.device)
            oh[ok.nonzero().flatten(), idx[i, j][ok]] = 1.
            oh = F.max_pool2d(oh.reshape(N, 1, grid, grid), 2 * radius + 1, 1, radius).reshape(N, N)
            out[i, j] = (oh > 0) & token_masks[j][None]
    return out


def set_groups(V, K, token_masks, L, N, logit_bias=0., allow=None):
    """Batch order is view-major (b = i*K + k). token_masks: (V,N) bool object tokens.
    allow: optional (V,V,N,N) bool correspondence-local windows (see local_allow)."""
    idx = torch.arange(V * K).reshape(V, K)
    others, fm, al = [], [], []
    for i in range(V):
        for k in range(K):
            js = [j for j in range(V) if j != i]
            others.append(idx[js, k])
            fm.append(torch.cat([token_masks[j] for j in js]))
            if allow is not None: al.append(torch.cat([allow[i, j] for j in js], 1))   # (N,(V-1)N)
    CTX.update(on=True, L=L, N=N, logit_bias=logit_bias, others=torch.stack(others).to(token_masks.device),
               fmask=torch.stack(fm), allow=torch.stack(al) if allow is not None else None)


def off():
    CTX['on'] = False
