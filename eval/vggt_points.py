"""3D-consistent onset fields, step 1 (run in the GroupEditing env, which has VGGT):
for every group (three photos), predict VGGT-1B world points (frame of the first camera) and camera extrinsics, estimate the
up direction as the mean camera up vector (upright photos), and save per-view token-pooled heights.
Writes <group dir>/vggt3d.npz with height_tok (3, 32*32), valid_tok (3, 32*32) and the up vector.
Usage: CUDA_VISIBLE_DEVICES=0 "$VGGT_PYTHON" eval/vggt_points.py data/gs2_test data/bench --points"""
import argparse, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F



def main():
    ap = argparse.ArgumentParser(); ap.add_argument('roots', nargs='+'); ap.add_argument('--memfrac', type=float, default=0.1)
    ap.add_argument('--cpu', action='store_true', help='run on CPU (fp32), e.g. when no GPU slot is free')
    ap.add_argument('--groups', default='', help='comma list: only these groups')
    ap.add_argument('--points', action='store_true', help='also save token-pooled world points (direction onsets) -> vggt3d_pts.npz')
    ap.add_argument('--model', default='facebook/VGGT-1B', help='Hugging Face model ID or a local model directory')
    ap.add_argument('--vggt-repo', type=Path, help='VGGT checkout to use instead of the installed package')
    a = ap.parse_args()
    if a.vggt_repo:
        sys.path.insert(0, str(a.vggt_repo.resolve()))
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    dev = 'cpu' if a.cpu else 'cuda'
    if a.cpu: torch.set_num_threads(24)
    else: torch.cuda.set_per_process_memory_fraction(a.memfrac)
    model = VGGT.from_pretrained(a.model).to(dev).eval()
    for root in a.roots:
        for g in sorted(Path(root).iterdir()):
            if not (g / 'v2.png').exists(): continue
            if a.groups and g.name not in a.groups.split(','): continue
            fp = g / 'vggt3d_pts.npz'
            done = (fp.exists() and 'normals_tok' in np.load(fp).files) if a.points else (g / 'vggt3d.npz').exists()
            if done: continue
            imgs = load_and_preprocess_images([str(g / f'v{k}.png') for k in range(3)], mode='pad').to(dev)   # (3,3,H,W)
            with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=not a.cpu):
                out = model(imgs)
            ext, _ = pose_encoding_to_extri_intri(out['pose_enc'], imgs.shape[-2:])                      # (1,3,3,4) world->cam
            R = ext[0, :, :, :3].float()                                                                   # (3,3,3)
            up = -(R[:, 1, :]).mean(0); up = up / up.norm()                                               # camera y points down
            P = out['world_points'][0].float()                                                             # (3,H,W,3)
            h = (P @ up)                                                                                   # (3,H,W)
            conf = out['world_points_conf'][0].float()
            h512 = F.interpolate(h[:, None], (512, 512), mode='bilinear', align_corners=False)
            c512 = F.interpolate(conf[:, None], (512, 512), mode='bilinear', align_corners=False)
            ht = F.avg_pool2d(h512, 16).reshape(3, -1).cpu().numpy(); ct = F.avg_pool2d(c512, 16).reshape(3, -1).cpu().numpy()
            if not (g / 'vggt3d.npz').exists(): np.savez(g / 'vggt3d.npz', height_tok=ht, conf_tok=ct, up=up.cpu().numpy())
            if a.points:   # world points (frame of camera 1: +x right, +y down, +z forward), pooled to the 32x32 token grid
                P512 = F.interpolate(P.permute(0, 3, 1, 2), (512, 512), mode='bilinear', align_corners=False)
                pt = F.avg_pool2d(P512, 16).reshape(3, 3, -1).permute(0, 2, 1).cpu().numpy()       # (3 views, 1024, 3)
                # surface normals (facing onsets): central differences of the point map at 128^2, oriented towards the
                # camera that sees them, averaged over each token and renormalised
                P128 = F.avg_pool2d(P512, 4)                                                          # (3,3,128,128)
                dx = F.pad(P128[..., :, 2:] - P128[..., :, :-2], (1, 1, 0, 0), mode='replicate')
                dy = F.pad(P128[..., 2:, :] - P128[..., :-2, :], (0, 0, 1, 1), mode='replicate')
                n = torch.cross(dx, dy, dim=1); n = n / n.norm(dim=1, keepdim=True).clamp(min=1e-8)
                Rk, tk = ext[0, :, :, :3].float(), ext[0, :, :, 3].float()                          # world->cam per view
                cen = -(Rk.transpose(1, 2) @ tk[..., None])[..., 0]                                  # camera centres (3,3)
                tocam = cen[:, :, None, None] - P128
                n = torch.where(((n * tocam).sum(1, keepdim=True) < 0), -n, n)
                nt = F.avg_pool2d(n, 4); nt = nt / nt.norm(dim=1, keepdim=True).clamp(min=1e-8)
                nt = nt.reshape(3, 3, -1).permute(0, 2, 1).cpu().numpy()                             # (3 views, 1024, 3)
                np.savez(g / 'vggt3d_pts.npz', points_tok=pt, normals_tok=nt, up=up.cpu().numpy(), extri=ext[0].float().cpu().numpy(),
                         centers=cen.cpu().numpy())
            print(g.name, 'up', np.round(up.cpu().numpy(), 3), flush=True)
    print('VGGT_DONE', flush=True)


if __name__ == '__main__':
    main()
