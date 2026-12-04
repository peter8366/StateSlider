"""Contact sheet per (object, edit): rows = for each view [RGB row, state row], columns = strengths.

usage: python contact_sheet.py <group_dir> [--edits gold,blue,aged,moss] [--out_dir DIR] [--tile 256] [--meta meta.json]
(--meta meta_paint.json for an edit added to an already rendered group: render times are read from that file)
State maps are drawn with the viridis colormap on the object (blended by the soft mask) over dark grey background,
so state 0 on the object (dark purple) is distinguishable from background (grey).
"""
import argparse, glob, json, os, re
import cv2
import numpy as np
from matplotlib import cm
from PIL import Image, ImageDraw, ImageFont


def load16(p):
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(p)
    im = im.astype(np.float32) / (65535.0 if im.dtype == np.uint16 else 255.0)
    return im[..., ::-1] if im.ndim == 3 else im


def state_vis(state, mask, bg=0.18):
    rgb = cm.viridis(np.clip(state, 0, 1))[..., :3]
    m = np.clip(mask, 0, 1)[..., None]
    return (m * rgb + (1 - m) * bg)


def font(sz):
    for f in ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', '/usr/share/fonts/dejavu/DejaVuSans.ttf'):
        if os.path.exists(f):
            return ImageFont.truetype(f, sz)
    return ImageFont.load_default()


def sheet(gdir, edit, out, tile=256, meta_name='meta.json'):
    files = glob.glob(os.path.join(gdir, edit, 'v*_s*_rgb.png'))
    keys = sorted({(int(m.group(1)), int(m.group(2))) for m in
                   (re.search(r'v(\d+)_s(\d+)_rgb', os.path.basename(f)) for f in files)})
    views = sorted({k for k, _ in keys})
    ss = sorted({s for _, s in keys})
    meta = {}
    if os.path.exists(os.path.join(gdir, meta_name)):
        meta = json.load(open(os.path.join(gdir, meta_name)))
    left, top, pad = 70, 58, 4
    W = left + len(ss) * (tile + pad)
    H = top + len(views) * 2 * (tile + pad) + 8
    canvas = Image.new('RGB', (W, H), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    f1, f2 = font(16), font(14)
    times = {(r['view'], r['edit'], int(round(r['s'] * 100))): r['time_s'] for r in meta.get('renders', [])}
    title = f"{meta.get('obj', os.path.basename(gdir))} | edit={edit} | HDRI={meta.get('hdri', '?')} | " \
            f"{meta.get('samples', '?')} spp, {meta.get('res', '?')}px, AgX"
    d.text((6, 4), title, fill=(0, 0, 0), font=f1)
    for j, s in enumerate(ss):
        d.text((left + j * (tile + pad) + tile // 2 - 24, 32), f's={s / 100:.2f}', fill=(0, 0, 0), font=f1)
    for i, k in enumerate(views):
        y0 = top + 2 * i * (tile + pad)
        d.text((4, y0 + tile // 2 - 8), f'v{k}\nRGB', fill=(0, 0, 0), font=f2)
        d.text((4, y0 + tile + pad + tile // 2 - 8), f'v{k}\nstate', fill=(0, 0, 0), font=f2)
        for j, s in enumerate(ss):
            stem = os.path.join(gdir, edit, f'v{k}_s{s:03d}')
            x0 = left + j * (tile + pad)
            if not os.path.exists(stem + '_rgb.png'):
                continue
            rgb = Image.open(stem + '_rgb.png').convert('RGB').resize((tile, tile), Image.LANCZOS)
            canvas.paste(rgb, (x0, y0))
            st, mk = load16(stem + '_state.png'), load16(stem + '_mask.png')
            vis = (state_vis(st, mk) * 255).astype(np.uint8)
            canvas.paste(Image.fromarray(vis).resize((tile, tile), Image.LANCZOS), (x0, y0 + tile + pad))
            on = mk > 0.5
            txt = f'mean {st[on].mean():.2f}' if on.any() else ''
            t = times.get((k, edit, s))
            if t is not None:
                txt += f'  {t:.1f}s'
            d.text((x0 + 4, y0 + tile + pad + 4), txt, fill=(255, 255, 255), font=f2)
    canvas.save(out, quality=90)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('group_dir')
    ap.add_argument('--edits', default='gold,blue,aged,moss')
    ap.add_argument('--out_dir', default='')
    ap.add_argument('--tile', type=int, default=256)
    ap.add_argument('--meta', default='meta.json', help='meta file with the render times (e.g. meta_paint.json)')
    a = ap.parse_args()
    od = a.out_dir or os.path.join(os.path.dirname(a.group_dir.rstrip('/')), 'contact')
    os.makedirs(od, exist_ok=True)
    name = os.path.basename(a.group_dir.rstrip('/'))
    for e in a.edits.split(','):
        if os.path.isdir(os.path.join(a.group_dir, e)):
            print(sheet(a.group_dir, e, os.path.join(od, f'{name}__{e}.jpg'), a.tile, a.meta))


if __name__ == '__main__':
    main()
