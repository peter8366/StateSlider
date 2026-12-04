"""Download Google Scanned Objects (GoogleResearch on Gazebo Fuel, CC-BY 4.0) as per-model zips and extract
meshes/model.obj + materials/textures/texture.png. Resumable; 4 parallel downloads."""
import json, sys, time, zipfile, io, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
OUT = Path(os.environ.get("STATESLIDER_DATA", "data")) / 'gso'; OUT.mkdir(parents=True, exist_ok=True)
API = 'https://fuel.gazebosim.org/1.0/GoogleResearch/models'


def get(url, tries=4):
    for t in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'research-download'}), timeout=120) as r:
                return r.read()
        except Exception as e:
            if t == tries - 1: raise
            time.sleep(5 * (t + 1))


lst = OUT / 'models.json'
if not lst.exists():
    models, page = [], 1
    while True:
        try:
            d = json.loads(get(f'{API}?per_page=100&page={page}', tries=1))
        except urllib.error.HTTPError as e:
            if e.code == 404: break
            raise
        if not d: break
        models += [dict(name=x['name'], filesize=x['filesize'], license=x['license_name']) for x in d]
        page += 1
    lst.write_text(json.dumps(models, indent=0))
models = json.loads(lst.read_text())
print(len(models), 'models,', round(sum(m['filesize'] for m in models) / 2 ** 30, 2), 'GB', flush=True)


def fetch(m):
    d = OUT / m['name']
    if (d / 'meshes' / 'model.obj').exists(): return 'skip'
    try:
        z = zipfile.ZipFile(io.BytesIO(get(f"{API}/{urllib.request.quote(m['name'])}.zip")))
        for n in z.namelist():
            if n.startswith(('meshes/', 'materials/', 'thumbnails/')) or n in ('model.config', 'model.sdf'):
                z.extract(n, d)
        return 'ok'
    except Exception as e:
        return f'fail {e}'


with ThreadPoolExecutor(4) as ex:
    for i, (m, r) in enumerate(zip(models, ex.map(fetch, models))):
        if r != 'skip' and (i % 50 == 0 or r.startswith('fail')): print(i, m['name'], r, flush=True)
print('GSO_DONE', flush=True)
