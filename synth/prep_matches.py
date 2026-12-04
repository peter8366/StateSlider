"""Token-level (32x32) DINOv3 mutual matches between the 3 source photos of every training group (for the cross-view
state-synchronisation loss). Writes <group>/matches.pt = dict(idx (V,V,N) long, -1 = none; w (V,V,N) similarity)."""
import sys
from pathlib import Path
import torch
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gs.corr import Features, token_mask, mutual_matches
from run_bench import CFG

torch.cuda.set_per_process_memory_fraction(0.1)
feat = Features('dinov3')
n = 0
for g in sorted((ROOT / 'data/train_groups').iterdir()):
    if not (g / 'v0.png').exists() or (g / 'matches.pt').exists(): continue
    ims = [Image.open(g / f'v{k}.png').convert('RGB') for k in range(3)]
    tm = torch.stack([token_mask(Image.open(g / f'm{k}.png')) for k in range(3)]).cuda()
    idx, w = mutual_matches(feat(ims), tm, CFG['min_sim'])
    torch.save(dict(idx=idx, w=w), g / 'matches.pt'); n += 1
    print(g.name, 'matched tokens per pair', [(int((idx[i, j] >= 0).sum())) for i in range(3) for j in range(3) if i != j], flush=True)
print('MATCHES_DONE', n)
