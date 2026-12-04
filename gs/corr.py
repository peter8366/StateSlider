"""Token-level (32x32) cross-view correspondences on source images.

Method uses DINOv3 ViT-B/16 (512px -> 32x32). Evaluation uses a *different* backbone
(DINOv2 ViT-B/14 at 448px -> 32x32) so the metric is not computed with the method's matcher.
"""
import numpy as np
import torch
import torch.nn.functional as F

MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def to_tensor(im, size):
    a = torch.from_numpy(np.asarray(im.convert('RGB').resize((size, size)), dtype=np.float32) / 255.).permute(2, 0, 1)
    return (a - MEAN) / STD


class Features:
    def __init__(self, kind='dinov3', device='cuda'):
        self.kind, self.device = kind, device
        if kind == 'dinov3':
            import timm
            self.m = timm.create_model('vit_base_patch16_dinov3.lvd1689m', pretrained=True, num_classes=0).to(device).eval()
            self.size, self.prefix = 512, self.m.num_prefix_tokens
        else:
            import os                             # local hub copy first: the GitHub lookup of torch.hub failed with 504 (11-08)
            loc = os.path.expanduser('~/.cache/torch/hub/facebookresearch_dinov2_main')
            self.m = (torch.hub.load(loc, 'dinov2_vitb14', source='local') if os.path.isdir(loc) else
                      torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')).to(device).eval()
            self.size = 448

    @torch.no_grad()
    def __call__(self, images):
        x = torch.stack([to_tensor(im, self.size) for im in images]).to(self.device)
        if self.kind == 'dinov3':
            t = self.m.forward_features(x)[:, self.prefix:]
        else:
            t = self.m.forward_features(x)['x_norm_patchtokens']
        return F.normalize(t.float(), dim=-1)  # (B,1024,C)


def token_mask(mask_img, grid=32, thr=0.5):
    m = torch.from_numpy(np.asarray(mask_img.convert('L').resize((grid, grid), resample=2), dtype=np.float32) / 255.)
    return (m.flatten() > thr)


def mutual_matches(feats, masks, min_sim=0.45):
    """feats (V,N,C), masks (V,N) bool. Returns idx (V,V,N) long (-1 none), w (V,V,N) float."""
    V, N, _ = feats.shape
    idx = -torch.ones(V, V, N, dtype=torch.long)
    w = torch.zeros(V, V, N)
    for i in range(V):
        for j in range(V):
            if i == j: continue
            S = feats[i] @ feats[j].T
            S[~masks[i]] = -1; S[:, ~masks[j]] = -1
            fwd = S.argmax(1); bwd = S.argmax(0)
            ar = torch.arange(N, device=S.device)
            ok = (bwd[fwd] == ar) & masks[i].to(S.device) & (S[ar, fwd] >= min_sim)
            sim = S[ar, fwd]
            idx[i, j][ok.cpu()] = fwd[ok].cpu()
            w[i, j][ok.cpu()] = sim[ok].cpu()
    return idx, w
