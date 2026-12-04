"""Pilot driver: 5 GSO objects x 4 edits x 5 strengths x 3 views = 300 renders, Cycles CPU only, 16 threads.

usage: python run_pilot.py [--config pilot_config.json] [--out data/groupslide3d/pilot]
Runs groups sequentially (one Blender process at a time, -t 16, nice 10, CUDA/HIP devices hidden), attaches cpumon.py
to every Blender process, skips groups whose meta.json already lists all renders (resumable), then builds contact
sheets and runs check_pilot.py. Never touches processes it did not start.

Adding an edit (e.g. the held-out 'paint' family) to groups that are already rendered, without touching their outputs:
  python -I run_pilot.py --config bench_config.json --first 30 --out .../bench --edits paint \
      --meta_name meta_paint.json --keep_views 1 --nice 10
  -> <obj>/paint/*, <obj>/meta_paint.json (= resume key), logs/<obj>_paint{.log,_cpumon.json},
     contact/<obj>__paint.jpg, checks_paint.json (paint vs gold s=0 / masks / pos maps of the existing renders).
Multi-stage families (burn, frost; patina = held-out, bench only), two Blender processes at a time:
  python -I run_pilot.py --config bench_ms_config.json --out .../bench --edits burn,frost,patina \
      --meta_name meta_ms.json --keep_views 1 --nice 10 --jobs 2
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
BLENDER = os.environ.get('BLENDER', 'blender')
PY = sys.executable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=os.path.join(HERE, 'pilot_config.json'))
    ap.add_argument('--out', default=str(Path(os.environ.get("STATESLIDER_DATA", "data")) / 'groupslide3d/pilot'))
    ap.add_argument('--gso-root', default=str(Path(os.environ.get("STATESLIDER_DATA", "data")) / "gso"))
    ap.add_argument('--hdri-dir', help='override the HDRI directory from the config')
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--edits', default='', help='override the config edits (e.g. paint = held-out test family)')
    ap.add_argument('--first', type=int, default=0, help='only the first N groups of the config (0 = all)')
    ap.add_argument('--meta_name', default='meta.json', help='per-group meta file = resume key; meta_<tag>.json adds '
                    'edits to already rendered groups without touching their meta.json (logs/checks get _<tag>)')
    ap.add_argument('--keep_views', type=int, default=0, help='-> render_group.py: never overwrite views/v<k>_pos.png')
    ap.add_argument('--nice', type=int, default=-1, help='absolute niceness of Blender (default: +10 relative)')
    ap.add_argument('--post', type=int, default=1, help='contact sheets + checks after rendering')
    ap.add_argument('--jobs', type=int, default=1, help='Blender processes at a time (one group each, -t threads each)')
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    os.makedirs(os.path.join(a.out, 'logs'), exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', HIP_VISIBLE_DEVICES='', ONEAPI_DEVICE_SELECTOR='opencl:cpu',
               OMP_NUM_THREADS=str(a.threads), OPENBLAS_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads))
    hdri_dir = a.hdri_dir or cfg['hdri_dir']
    common = cfg['common']
    edits = a.edits or common['edits']
    groups = cfg['groups'][:a.first] if a.first > 0 else cfg['groups']
    tag = os.path.splitext(a.meta_name)[0][len('meta'):]  # '' for meta.json, '_paint' for meta_paint.json
    extra = (['--meta_name', a.meta_name] if a.meta_name != 'meta.json' else []) + \
        (['--keep_views', '1'] if a.keep_views else [])
    nice_inc = 10 if a.nice < 0 else max(0, a.nice - os.nice(0))
    n_expected = len(edits.split(',')) * len(common['strengths'].split(',')) * common['nviews']
    summary = []

    def launch(g):
        gdir = os.path.join(a.out, g['obj'])
        cmd = ['nice', '-n', str(nice_inc), BLENDER, '-b', '--factory-startup', '-t', str(a.threads),
               '--python', os.path.join(HERE, 'render_group.py'), '--',
               '--obj', g['obj'], '--gso_root', a.gso_root, '--hdri', os.path.join(hdri_dir, g['hdri']), '--out', gdir,
               '--seed', str(g['seed']), '--roughness', str(g['roughness']), '--threads', str(a.threads),
               '--edits', edits, '--strengths', common['strengths'], '--nviews', str(common['nviews']),
               '--samples', str(common['samples']), '--res', str(common['res'])] + extra
        log = open(os.path.join(a.out, 'logs', f'{g["obj"]}{tag}.log'), 'w')
        t0 = time.time()
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        mon = subprocess.Popen([PY, '-I', os.path.join(HERE, 'cpumon.py'), str(p.pid),
                                os.path.join(a.out, 'logs', f'{g["obj"]}{tag}_cpumon.json'), '1.0'],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return g, p, mon, log, t0

    def finish(job):
        g, p, mon, log, t0 = job
        rc = p.wait()
        mon.wait()
        dt = time.time() - t0
        log.close()
        summary.append(dict(obj=g['obj'], rc=rc, wall_s=dt))
        print(f'[group] {g["obj"]}: rc={rc} wall={dt:.1f}s', flush=True)

    pending, running = [], []
    for g in groups:
        mp = os.path.join(a.out, g['obj'], a.meta_name)
        if os.path.exists(mp) and len(json.load(open(mp)).get('renders', [])) >= n_expected:
            print(f'[skip] {g["obj"]} already complete', flush=True)
            continue
        pending.append(g)
    while pending or running:   # at most --jobs Blender processes at a time (jobs = 1: sequential, as before)
        while pending and len(running) < max(1, a.jobs):
            running.append(launch(pending.pop(0)))
        done = [j for j in running if j[1].poll() is not None]
        if not done:
            time.sleep(1.0)
            continue
        for j in done:
            running.remove(j)
            finish(j)
    json.dump(summary, open(os.path.join(a.out, 'logs', f'driver{tag}_{int(time.time())}.json'), 'w'), indent=1)
    if not a.post:
        return
    for g in groups:
        subprocess.run([PY, '-I', os.path.join(HERE, 'contact_sheet.py'), os.path.join(a.out, g['obj']),
                        '--out_dir', os.path.join(a.out, 'contact')] +
                       (['--edits', edits, '--meta', a.meta_name] if tag else []), check=False)
    if tag:  # added edits: check them together with the existing gold renders (s=0 / mask reference)
        ce = edits if 'gold' in edits.split(',') else 'gold,' + edits
        subprocess.run([PY, '-I', os.path.join(HERE, 'check_pilot.py'), a.out, '--edits', ce,
                        '--metas', 'meta.json,' + a.meta_name, '--config', a.config, '--first', str(a.first),
                        '--mon_suffix', tag, '--out', os.path.join(a.out, f'checks{tag}.json')], check=False)
    else:
        subprocess.run([PY, '-I', os.path.join(HERE, 'check_pilot.py'), a.out], check=False)


if __name__ == '__main__':
    main()
