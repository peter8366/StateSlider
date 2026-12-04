"""Group Perceptual Path (GPP) guidance.

The slider path of every view is defined in a perceptual embedding space (DreamSim ensemble of
DINO/CLIP/OpenCLIP ViT-B/16, unit-normalised) on an object crop:
  e_i(0)  = embedding of source X_i,      e_i(1) = embedding of the pass-A endpoint Y_i(1)
  group edit displacement  D = mean_j (e_j(1) - e_j(0))
  target endpoint          t_i(1) = e_i(1) + gamma * (e_i(0) + D - e_i(1))   (pull toward the shared displacement)
  target path              t_i(u) = normalise((1-u) e_i(0) + u t_i(1))       (straight, constant-speed chord)
During sampling (window of steps) the clean prediction x0_i(u) is decoded, embedded and moved down the gradient of
1 - cos(e(x0_i(u)), t_i(u)) inside the object mask. Gradients go through the VAE decoder and DreamSim only (the 9B
transformer is never differentiated). Evaluation uses CLIP ViT-B/32, DINOv2, LPIPS and Lab colour, all disjoint
from the DreamSim control network.
"""
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import Flux2KleinPipeline
from .klein import unpack


def crop_box(mask_img, margin=0.08, size=512):
    """Square object box (pixels) from a PIL mask, with margin."""
    m = np.asarray(mask_img.convert('L').resize((size, size))) > 127
    ys, xs = np.nonzero(m)
    if len(ys) == 0: return 0, 0, size, size
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    h = max(ys.max() - ys.min(), xs.max() - xs.min()) * (1 + 2 * margin) / 2
    h = max(h, 48)
    y0, x0 = int(max(0, cy - h)), int(max(0, cx - h))
    y1, x1 = int(min(size, cy + h)), int(min(size, cx + h))
    return y0, x0, y1, x1


class PercepEmbed:
    def __init__(self, ds_model, vae):
        self.m, self.vae = ds_model, vae

    def embed_img(self, x, box):
        """x: (B,3,512,512) in [0,1] float. Returns unit embeddings (B,D)."""
        y0, x0, y1, x1 = box
        c = F.interpolate(x[:, :, y0:y1, x0:x1], (224, 224), mode='bilinear', align_corners=False, antialias=True)
        return F.normalize(self.m.embed(c).float(), dim=-1)

    def decode_grad(self, lat):
        """lat: (1,N,128) packed normalised latent (requires grad) -> (1,3,512,512) in [0,1]."""
        v = self.vae
        z = unpack(lat).to(torch.bfloat16)
        z = Flux2KleinPipeline._unpatchify_latents(z * v.std.to(z) + v.mean.to(z))
        x = v.vae.decode(z, return_dict=False)[0].float()
        return ((x + 1) / 2).clamp(0, 1)

    @torch.no_grad()
    def embed_pil(self, ims, boxes):
        out = []
        for im, b in zip(ims, boxes):
            x = torch.from_numpy(np.asarray(im.convert('RGB'), dtype=np.float32) / 255.).permute(2, 0, 1)[None].cuda()
            out.append(self.embed_img(x, b))
        return torch.cat(out)


def group_targets(e0, e1, U, gamma):
    """e0, e1: (V,D) unit embeddings of sources / endpoints. U: list of target fractions (may include 1).
    Returns (V,len(U),D) unit targets."""
    D = (e1 - e0).mean(0, keepdim=True)
    t1 = e1 + gamma * (e0 + D - e1)
    t = torch.stack([(1 - u) * e0 + u * t1 for u in U], 1)
    return F.normalize(t, dim=-1)


class GroupPathGuide:
    """Callable used by SyncSampler.run(guide=...). Called as guide(k, x0, s) with x0 (V,K,N,C)."""

    def __init__(self, pe, boxes, targets, mask, steps, win=(0.25, 0.75), lam=0.15, iters=1, log=None):
        self.pe, self.boxes, self.t, self.mask = pe, boxes, targets, mask
        self.k0, self.k1 = int(round(win[0] * steps)), int(round(win[1] * steps))
        self.lam, self.iters, self.log = lam, iters, log if log is not None else []

    def __call__(self, k, x0, s):
        if not (self.k0 <= k < self.k1): return x0
        V, K, N, C = x0.shape
        x0 = x0.clone()
        losses = []
        for i in range(V):
            m = self.mask[i]                                    # (N,1)
            for c in range(K):
                if float(s[i, c]) <= 0: continue
                for _ in range(self.iters):
                    lat = x0[i, c][None].detach().requires_grad_(True)
                    with torch.enable_grad():
                        e = self.pe.embed_img(self.pe.decode_grad(lat), self.boxes[i])
                        loss = 1 - (e[0] * self.t[i, c]).sum()
                        g, = torch.autograd.grad(loss, lat)
                    g = g[0] * m
                    rms = (g.pow(2).sum() / (m.sum() * C).clamp(min=1)).sqrt().clamp(min=1e-12)
                    x0[i, c] = x0[i, c] - self.lam * g / rms
                    losses.append(float(loss))
        self.log.append(dict(step=k, loss=float(np.mean(losses)) if losses else None))
        return x0


# ---------------------------------------------------------------- cycle 2: progress/detour decomposition
class AppEmbed(PercepEmbed):
    """Appearance embedding a(x) = [DreamSim(object crop) ; wc * (mean, std) of object RGB].
    DreamSim alone is nearly hue-blind (pure colour edits move it very little), so a low-dimensional colour
    statistic of the object region is appended."""

    def __init__(self, ds_model, vae, masks_px, wc=1.0):
        super().__init__(ds_model, vae)
        self.mpx, self.wc = masks_px, wc          # list of (512,512) float tensors on cuda

    def app(self, x, i, box):
        e = self.embed_img(x, box)
        if self.wc <= 0: return e
        m = self.mpx[i][None, None]
        n = m.sum().clamp(min=1)
        mu = (x * m).sum((2, 3)) / n
        sd = (((x - mu[..., None, None]) ** 2 * m).sum((2, 3)) / n).clamp(min=1e-6).sqrt()
        return torch.cat([e, self.wc * mu, self.wc * sd], -1)

    @torch.no_grad()
    def app_pil(self, ims, views, boxes):
        out = []
        for im, i, b in zip(ims, views, boxes):
            x = torch.from_numpy(np.asarray(im.convert('RGB'), dtype=np.float32) / 255.).permute(2, 0, 1)[None].cuda()
            out.append(self.app(x, i, b))
        return torch.cat(out)


def chord(e0, e1, gamma):
    """Group chord per view: start e0_i, direction T_i = t_i(1) - e0_i with t_i(1) pulled toward the shared
    displacement. Returns T (V,D)."""
    D = (e1 - e0).mean(0, keepdim=True)
    t1 = e1 + gamma * (e0 + D - e1)
    return t1 - e0


def progress(e, e0, T):
    """e (...,D) -> progress along chord p = <e-e0,T>/|T|^2 and relative detour |perp|/|T|."""
    d = e - e0
    tt = (T * T).sum(-1).clamp(min=1e-8)
    p = (d * T).sum(-1) / tt
    perp = d - p[..., None] * T
    return p, perp.norm(dim=-1) / tt.sqrt()


class GroupPathGuide2:
    """loss_i(u) = (p_i - u)^2 + beta * detour_i^2 on the group chord, applied to x0 in the window."""

    def __init__(self, ae, boxes, e0, T, U, mask, steps, win=(0.2, 0.8), lam=0.1, beta=1.0, log=None):
        self.ae, self.boxes, self.e0, self.T, self.U, self.mask = ae, boxes, e0, T, U, mask
        self.k0, self.k1 = int(round(win[0] * steps)), int(round(win[1] * steps))
        self.lam, self.beta, self.log = lam, beta, log if log is not None else []

    def __call__(self, k, x0, s):
        if not (self.k0 <= k < self.k1): return x0
        V, K, N, C = x0.shape
        x0 = x0.clone(); ps, ds = [], []
        for i in range(V):
            m = self.mask[i]
            for c in range(K):
                if float(s[i, c]) <= 0: continue
                lat = x0[i, c][None].detach().requires_grad_(True)
                with torch.enable_grad():
                    e = self.ae.app(self.ae.decode_grad(lat), i, self.boxes[i])[0]
                    p, det = progress(e, self.e0[i], self.T[i])
                    loss = (p - self.U[c]) ** 2 + self.beta * det ** 2
                    g, = torch.autograd.grad(loss, lat)
                g = g[0] * m
                rms = (g.pow(2).sum() / (m.sum() * C).clamp(min=1)).sqrt().clamp(min=1e-12)
                # step shrinks as the state approaches its chord target (|err| >= 0.2 -> full step)
                x0[i, c] = x0[i, c] - self.lam * min(1., float(loss) ** 0.5 / 0.2) * g / rms
                ps.append(float(p)); ds.append(float(det))
        self.log.append(dict(step=k, p=ps, detour=ds))
        return x0


# ---------------------------------------------------------------- cycle 3: group consensus instead of straightness
class GroupConsensusGuide:
    """Timing on the group chord + agreement of appearance displacements across views (no straightness prior):
      loss_i(u) = (p_i(u) - u)^2 + beta * |(a_i(u) - a_i(0)) - mean_{j!=i}(a_j(u) - a_j(0))|^2 / |T_i|^2
    The consensus displacement of the other views is computed from their current x0 (detached), so natural but
    shared intermediates (e.g. copper on the way to gold) are kept, while view-specific detours are removed."""

    def __init__(self, ae, boxes, e0, T, U, mask, steps, win=(0.2, 0.8), lam=0.1, beta=1.0, log=None):
        self.ae, self.boxes, self.e0, self.T, self.U, self.mask = ae, boxes, e0, T, U, mask
        self.k0, self.k1 = int(round(win[0] * steps)), int(round(win[1] * steps))
        self.lam, self.beta, self.log = lam, beta, log if log is not None else []

    def __call__(self, k, x0, s):
        if not (self.k0 <= k < self.k1): return x0
        V, K, N, C = x0.shape
        with torch.no_grad():
            E = torch.stack([torch.cat([self.ae.app(self.ae.decode_grad(x0[i, c][None]), i, self.boxes[i]) for c in range(K)])
                             for i in range(V)])                       # (V,K,D)
        disp = E - self.e0[:, None]
        x0 = x0.clone(); ps, cs = [], []
        for i in range(V):
            m = self.mask[i]
            others = torch.stack([disp[j] for j in range(V) if j != i]).mean(0)   # (K,D)
            for c in range(K):
                if float(s[i, c]) <= 0: continue
                lat = x0[i, c][None].detach().requires_grad_(True)
                with torch.enable_grad():
                    e = self.ae.app(self.ae.decode_grad(lat), i, self.boxes[i])[0]
                    p, _ = progress(e, self.e0[i], self.T[i])
                    tt = (self.T[i] * self.T[i]).sum()
                    cons = ((e - self.e0[i] - others[c]) ** 2).sum() / tt
                    loss = (p - self.U[c]) ** 2 + self.beta * cons
                    g, = torch.autograd.grad(loss, lat)
                g = g[0] * m
                rms = (g.pow(2).sum() / (m.sum() * C).clamp(min=1)).sqrt().clamp(min=1e-12)
                x0[i, c] = x0[i, c] - self.lam * min(1., float(loss) ** 0.5 / 0.2) * g / rms
                ps.append(float(p)); cs.append(float(cons))
        self.log.append(dict(step=k, p=ps, cons=cs))
        return x0


# ---------------------------------------------------------------- cycle 4
class GroupConsensusDarkGuide(GroupConsensusGuide):
    """gpc + colour-chord straightness (v2, after the smoke test: the luma hinge below never fired because the black
    mirror is not darker than the gold endpoint; it is *achromatic*, i.e. off the colour chord). Original v1 note: dark-collapse hinge. Cycle 3 showed consensus also agrees on *shared* black detours (chair gold, teapot
    gold): all views go black together, so the consensus term is zero. Natural intermediates (copper, purple) keep
    their luminance between source and target; black/dark collapse falls below both. Penalise only that:
      + dark * relu(Lfloor_i - L_i(u))^2,  L = luma of the object mean RGB,  Lfloor_i = min(L_i(0), L_i(1)) - margin."""

    def __init__(self, *args, dark=10.0, lfloor=None, wc=1.0, **kw):
        super().__init__(*args, **kw)
        self.dark, self.lfloor, self.wc = dark, lfloor, wc
        self.luma = torch.tensor([0.299, 0.587, 0.114], device=lfloor.device)

    def L(self, e):
        return (e[..., -6:-3] / self.wc * self.luma).sum(-1)

    def __call__(self, k, x0, s):
        if not (self.k0 <= k < self.k1): return x0
        V, K, N, C = x0.shape
        with torch.no_grad():
            E = torch.stack([torch.cat([self.ae.app(self.ae.decode_grad(x0[i, c][None]), i, self.boxes[i]) for c in range(K)])
                             for i in range(V)])
        disp = E - self.e0[:, None]
        x0 = x0.clone(); ps, cs, ls = [], [], []
        for i in range(V):
            m = self.mask[i]
            others = torch.stack([disp[j] for j in range(V) if j != i]).mean(0)
            for c in range(K):
                if float(s[i, c]) <= 0: continue
                lat = x0[i, c][None].detach().requires_grad_(True)
                with torch.enable_grad():
                    e = self.ae.app(self.ae.decode_grad(lat), i, self.boxes[i])[0]
                    p, _ = progress(e, self.e0[i], self.T[i])
                    tt = (self.T[i] * self.T[i]).sum()
                    cons = ((e - self.e0[i] - others[c]) ** 2).sum() / tt
                    # colour-only straightness: chord in the 6-d (mean, std) RGB part of the embedding. Linear colour
                    # paths already pass through the natural intermediates (pink->purple->blue, red->copper->gold);
                    # achromatic black/silver collapse lies far off it. Texture/structure (DreamSim part) stays consensus-only.
                    Tc = self.T[i, -6:]; dc = e[-6:] - self.e0[i, -6:]; tc = (Tc * Tc).sum().clamp(min=1e-8)
                    dk = (dc - ((dc * Tc).sum() / tc) * Tc).pow(2).sum() / tc
                    loss = (p - self.U[c]) ** 2 + self.beta * cons + self.dark * dk
                    g, = torch.autograd.grad(loss, lat)
                g = g[0] * m
                rms = (g.pow(2).sum() / (m.sum() * C).clamp(min=1)).sqrt().clamp(min=1e-12)
                x0[i, c] = x0[i, c] - self.lam * min(1., float(loss) ** 0.5 / 0.2) * g / rms
                ps.append(float(p)); cs.append(float(cons)); ls.append(float(dk))
        self.log.append(dict(step=k, p=ps, cons=cs, dark=ls))
        return x0


class LatentAnchorGuide:
    """gpp2 + latent anchor steering. Cycle 3 (gcl) showed that re-choosing s cannot fix the timing bias
    (p(.25) stays ~.16, p(.75) ~.84 even after inverting the measured curve): the s -> appearance map is bistable.
    For the first n guided steps the clean prediction of every intermediate u is pulled toward the latent
    interpolation of the two pilot endpoints, x0 <- x0 + rho * m * (z0 + u (z1 - z0) - x0), which seeds a partial
    state; the model re-renders it in the remaining steps and gpp2's perceptual guidance keeps it on the chord."""

    def __init__(self, base, z0, z1, U, mask, k0, n=4, rho=0.3, log=None):
        self.base, self.z0, self.z1, self.U, self.mask = base, z0, z1, U, mask
        self.k0, self.k1, self.rho, self.log = k0, k0 + n, rho, log if log is not None else []

    def __call__(self, k, x0, s):
        x0 = self.base(k, x0, s)
        if not (self.k0 <= k < self.k1): return x0
        V, K, N, C = x0.shape
        x0 = x0.clone()
        for i in range(V):
            for c in range(K):
                u = float(self.U[c])
                if float(s[i, c]) <= 0 or u >= 1: continue
                tgt = self.z0[i] + u * (self.z1[i] - self.z0[i])
                x0[i, c] = x0[i, c] + self.rho * self.mask[i] * (tgt - x0[i, c])
        self.log.append(dict(step=k, anchor=True))
        return x0
