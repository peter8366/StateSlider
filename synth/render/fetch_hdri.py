"""Download a small, mixed indoor/outdoor set of CC0 HDRIs from Poly Haven (1k .hdr).

usage: python -I fetch_hdri.py [--out data/groupslide3d/hdri] [--res 1k]
Writes <out>/<id>_<res>.hdr and <out>/hdri_meta.json (id, categories, tags, md5, url, license).
Only image files are downloaded; nothing from the download directory is ever executed.
"""
import argparse, hashlib, json, os, time, urllib.request
from pathlib import Path

UA = 'groupslide3d-research/0.1 (academic synthetic benchmark)'
API = 'https://api.polyhaven.com'
# 6 indoor + 6 outdoor, mixed contrast / light type (picked from the most-downloaded list, no studio/night/pure-sky)
DEFAULT_IDS = {
    'indoor': ['lebombo', 'artist_workshop', 'hotel_room', 'comfy_cafe', 'reading_room', 'autoshop_01'],
    'outdoor': ['canary_wharf', 'meadow_2', 'wide_street_01', 'cannon', 'autumn_park', 'buikslotermeerplein'],
}


def get_json(url):
    req = urllib.request.Request(url, headers={'User-Agent': UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())


def download(url, path, md5=None):
    req = urllib.request.Request(url, headers={'User-Agent': UA})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    if md5 and hashlib.md5(data).hexdigest() != md5:
        raise RuntimeError(f'md5 mismatch for {url}')
    tmp = path + '.part'
    with open(tmp, 'wb') as f:
        f.write(data)
    os.replace(tmp, path)
    return len(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(Path(os.environ.get("STATESLIDER_DATA", "data")) / 'groupslide3d/hdri'))
    ap.add_argument('--res', default='1k')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta_all = get_json(f'{API}/assets?t=hdris')
    meta = []
    for kind, ids in DEFAULT_IDS.items():
        for hid in ids:
            files = get_json(f'{API}/files/{hid}')
            f = files['hdri'][a.res]['hdr']
            path = os.path.join(a.out, f'{hid}_{a.res}.hdr')
            if not os.path.exists(path):
                n = download(f['url'], path, f.get('md5'))
                print(f'{hid}: {n/1e6:.2f} MB', flush=True)
                time.sleep(0.5)
            info = meta_all.get(hid, {})
            meta.append(dict(id=hid, kind=kind, file=os.path.basename(path), url=f['url'], md5=f.get('md5'),
                             categories=info.get('categories', []), tags=info.get('tags', []),
                             license='CC0 (Poly Haven)', source=f'https://polyhaven.com/a/{hid}'))
    with open(os.path.join(a.out, 'hdri_meta.json'), 'w') as fh:
        json.dump(meta, fh, indent=1)
    print('done', len(meta))


if __name__ == '__main__':
    main()
