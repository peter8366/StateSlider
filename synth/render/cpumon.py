"""Monitor CPU usage of one process tree (ours) and check that it never appears on a GPU.

usage: python cpumon.py <pid> <out.json> [interval_s]
Samples /proc/<pid> (+ children) utime+stime every interval; records CPU% (100 = one core), thread count, and every
~10 s whether any of the PIDs shows up in `nvidia-smi --query-compute-apps`. Read-only: never signals any process.
"""
import json, os, subprocess, sys, time

CLK = os.sysconf('SC_CLK_TCK')


def tree(pid):
    pids, todo = [], [pid]
    while todo:
        p = todo.pop()
        pids.append(p)
        try:
            for t in os.listdir(f'/proc/{p}/task'):
                with open(f'/proc/{p}/task/{t}/children') as f:
                    todo += [int(c) for c in f.read().split()]
        except OSError:
            pass
    return sorted(set(pids))


def cpu_ticks(pid):
    try:
        with open(f'/proc/{pid}/stat') as f:
            x = f.read().rsplit(')', 1)[1].split()
        return int(x[11]) + int(x[12]), int(x[17])  # utime+stime, num_threads
    except OSError:
        return None


def gpu_pids():
    try:
        out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'],
                             capture_output=True, text=True, timeout=30).stdout
        return {int(x) for x in out.split() if x.strip().isdigit()}
    except Exception:
        return None


def main():
    pid, out = int(sys.argv[1]), sys.argv[2]
    dt = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    samples, gpu_hits, gpu_checks = [], [], 0
    prev, tprev, last_gpu = None, None, 0.0
    while os.path.exists(f'/proc/{pid}'):
        pids = tree(pid)
        tot, thr = 0, 0
        for p in pids:
            r = cpu_ticks(p)
            if r:
                tot += r[0]; thr += r[1]
        now = time.time()
        if prev is not None:
            samples.append(dict(t=now, cpu_pct=100.0 * (tot - prev) / CLK / (now - tprev), threads=thr))
        prev, tprev = tot, now
        if now - last_gpu > 10:
            g = gpu_pids()
            if g is not None:
                gpu_checks += 1
                hit = sorted(set(pids) & g)
                if hit:
                    gpu_hits.append(dict(t=now, pids=hit))
            last_gpu = now
        time.sleep(dt)
    cpu = [s['cpu_pct'] for s in samples]
    res = dict(n=len(samples), cpu_pct_max=max(cpu, default=0), cpu_pct_mean=sum(cpu) / max(len(cpu), 1),
               cpu_pct_p99=sorted(cpu)[int(0.99 * (len(cpu) - 1))] if cpu else 0,
               threads_max=max((s['threads'] for s in samples), default=0),
               gpu_checks=gpu_checks, gpu_hits=gpu_hits, samples=samples)
    with open(out, 'w') as f:
        json.dump(res, f)
    print(json.dumps({k: v for k, v in res.items() if k != 'samples'}))


if __name__ == '__main__':
    main()
