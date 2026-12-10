"""Shard forge benchmarks across rented Vast.ai boxes (label prefix 'forge-').

  python scripts/dist.py up 3 [--max-dph 0.25]       rent N many-core boxes (labels forge-d<k>), wait, set them up
  python scripts/dist.py setup                       (re)build the Python env on every forge box (idempotent)
  python scripts/dist.py push                        copy the code at HEAD to every box (+ a git shim with the hash)
  python scripts/dist.py run TAG --seeds 0-11 -- <bench_auction args incl. --params JSON>
                                                     seeds round-robin over boxes, one nohup shard per box
  python scripts/dist.py status TAG                  tail of every shard log
  python scripts/dist.py pull TAG                    shards -> results/dist/TAG/, merged.csv, summary.txt
  python scripts/dist.py down [--all]                destroy forge-d* boxes (--all: every forge-* box)

Tune once first (bench_auction.py --tune-only on one box) and pass the printed params to `run`, so every shard
evaluates the same tuned configuration. Results are identical to a single-machine run at the same commit.
"""
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REMOTE = '/root/fd'                 # separate from /root/forge (long lanes on forge-cpu1)
SSH = ['-o', 'StrictHostKeyChecking=accept-new', '-o', 'ConnectTimeout=20', '-o', 'ServerAliveInterval=30',
       '-o', 'LogLevel=ERROR']
PKGS = ('numpy==2.5.5 numba==0.68.1 llvmlite==0.50.0 pandas==3.1.2 scipy==1.18.1 warp-lang==1.20.0 '
        'ortools==9.15.6755 pytest==9.2.0 pytest-xdist pytest-timeout mujoco==4.1.0')
SETUP = (f'set -e; mkdir -p {REMOTE}; command -v uv >/dev/null || [ -x $HOME/.local/bin/uv ] || '
         f'(curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1); export PATH=$HOME/.local/bin:$PATH; '
         f'cd {REMOTE}; [ -x .venv/bin/python ] || uv venv -q -p 3.14 .venv; '
         f'uv pip install -q --python .venv/bin/python {PKGS}; .venv/bin/python -c "import numba, numpy; print(\'env ok\')"')


def sh(cmd, **kw):
    return subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, **kw)


def boxes(prefix='forge-'):
    out = json.loads(sh(['vastai', 'show', 'instances', '--raw']).stdout or '[]')
    bs = []
    for i in out:
        if not (i.get('label') or '').startswith(prefix) or i.get('actual_status') != 'running':
            continue
        bs.append(dict(id=i['id'], label=i['label'], host=i.get('ssh_host'), port=i.get('ssh_port'),
                       cores=int(i.get('cpu_cores_effective') or 8), dph=i.get('dph_total')))
        # direct ports are faster when present
        p = (i.get('ports') or {}).get('22/tcp')
        if p and i.get('public_ipaddr'):
            bs[-1].update(host=i['public_ipaddr'].strip(), port=int(p[0]['HostPort']))
    return sorted(bs, key=lambda b: b['label'])


def ssh(b, cmd, inp=None, timeout=900):
    return subprocess.run(['ssh', *SSH, '-p', str(b['port']), f"root@{b['host']}", cmd], input=inp,
                          capture_output=True, text=isinstance(inp, (str, type(None))), timeout=timeout)


def up(n, max_dph):
    q = ('cpu_cores_effective>=32 cpu_ram>=64 reliability>0.98 verified=true rentable=true '
         f'direct_port_count>=1 inet_down>=200 dph_total<={max_dph}')
    offers = json.loads(sh(['vastai', 'search', 'offers', q, '-o', 'dph_total', '--limit', str(4 * n), '--raw']).stdout)
    have = {b['label'] for b in boxes()}
    k, made = 1, []
    for o in offers:
        if len(made) == n:
            break
        while f'forge-d{k}' in have:
            k += 1
        r = sh(['vastai', 'create', 'instance', str(o['id']), '--image', 'vastai/base-image:@vastai-automatic-tag',
                '--disk', '40', '--ssh', '--direct', '--label', f'forge-d{k}', '--cancel-unavail', '--raw'])
        if '"success": true' in r.stdout.replace("'", '"') or 'new_contract' in r.stdout:
            print(f'rented offer {o["id"]} ({o["gpu_name"]}, {o["cpu_cores_effective"]} cores, '
                  f'{o["cpu_ram"] / 1024:.0f} GB, ${o["dph_total"]:.3f}/h) as forge-d{k}')
            made.append(f'forge-d{k}')
            have.add(f'forge-d{k}')
    t0 = time.time()
    while time.time() - t0 < 900:
        ready = {b['label'] for b in boxes()} & set(made)
        if ready == set(made):
            break
        time.sleep(15)
    print('running:', sorted({b['label'] for b in boxes()} & set(made)))
    setup(only=set(made))


def setup(only=None):
    for b in boxes():
        if only and b['label'] not in only:
            continue
        r = ssh(b, SETUP, timeout=1200)
        print(b['label'], (r.stdout.strip().splitlines() or ['?'])[-1], r.returncode)


def push(only=''):
    # default: only the shard boxes (forge-d*), as run(); worker boxes run their own branch trees in /root/fd
    h = sh(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT).stdout.strip()
    tar = subprocess.run(['git', 'archive', '--format=tar', 'HEAD'], cwd=ROOT, capture_output=True).stdout
    # the shim answers `git merge-base --is-ancestor <tag> HEAD` (forge/blocks.py) with the pushed commit's truth
    sys.path.insert(0, ROOT)
    from forge.blocks import METHOD_TAG
    anc = int(sh(['git', 'merge-base', '--is-ancestor', METHOD_TAG, 'HEAD'], cwd=ROOT).returncode != 0)
    shim = f'#!/bin/sh\\ncase \"$1\" in merge-base) exit {anc};; esac\\necho {h}\\n'
    for b in [b for b in boxes() if (b['label'] in only.split(',') if only else b['label'].startswith('forge-d'))]:
        r = ssh(b, f"mkdir -p {REMOTE} /root/bin && tar xf - -C {REMOTE} && printf '{shim}' > "
                   f"/root/bin/git && chmod +x /root/bin/git && echo pushed", inp=tar)
        print(b['label'], h, (r.stdout or b'').decode().strip().splitlines()[-1:] if isinstance(r.stdout, bytes)
              else r.stdout.strip())


def seeds_of(spec):
    out = []
    for part in spec.split(','):
        lo, _, hi = part.partition('-')
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def run(tag, seeds, args, only='', script='bench_auction.py'):
    # default: only the shard boxes (forge-d*); long-lane boxes (forge-cpu1, worker boxes) only when named
    bs = [b for b in boxes() if (b['label'] in only.split(',') if only else b['label'].startswith('forge-d'))]
    if not bs:
        sys.exit('no running forge boxes')
    shards = [seeds[i::len(bs)] for i in range(len(bs))]
    env = (f'cd {REMOTE} && export PATH=/root/bin:$PATH PYTHONPATH=. TMPDIR={REMOTE}/.tmp OPENBLAS_NUM_THREADS=1 '
           f'OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 && mkdir -p .tmp results/dist/{tag}')
    for k, (b, ss) in enumerate(zip(bs, shards)):
        if not ss:
            continue
        w = max(1, b['cores'] - 2)
        quoted = ' '.join("'" + x.replace("'", "'\\''") + "'" for x in args)
        cmd = (f"{env} && setsid nohup .venv/bin/python scripts/{script} {quoted} --workers {w} "
               f"--seed-list {','.join(map(str, ss))} --out results/dist/{tag}/shard{k}.csv "
               f"> results/dist/{tag}/shard{k}.log 2>&1 < /dev/null & echo started")
        try:
            subprocess.run(['ssh', '-n', *SSH, '-p', str(b['port']), f"root@{b['host']}", cmd],
                           capture_output=True, timeout=60)
        except subprocess.TimeoutExpired:
            pass                                   # the detached job keeps running
        print(b['label'], f'shard{k}', ss, 'launched')
    os.makedirs(os.path.join(ROOT, 'results', 'dist', tag), exist_ok=True)
    with open(os.path.join(ROOT, 'results', 'dist', tag, 'plan.json'), 'w') as f:
        json.dump(dict(boxes=[b['label'] for b in bs], shards=shards, args=args), f, indent=1)


def status(tag):
    for b in boxes():
        r = ssh(b, f'cd {REMOTE}/results/dist/{tag} 2>/dev/null && for f in shard*.log; do echo "$f: $(tail -1 $f '
                   f'| cut -c1-110)"; ls ${{f%.log}}.csv 2>/dev/null; done')
        print(b['label'], r.stdout.strip())


def pull(tag):
    dst = os.path.join(ROOT, 'results', 'dist', tag)
    os.makedirs(dst, exist_ok=True)
    for b in boxes():
        subprocess.run(['scp', *SSH, '-q', '-P', str(b['port']), f"root@{b['host']}:{REMOTE}/results/dist/{tag}/shard*",
                        dst + '/'], capture_output=True)
    csvs = sorted(f for f in os.listdir(dst) if f.startswith('shard') and f.endswith('.csv'))
    print(f'{len(csvs)} shard csvs in {dst}')
    if csvs:
        r = sh([sys.executable, os.path.join(ROOT, 'scripts', 'summarize.py'), *[os.path.join(dst, f) for f in csvs],
                '--out', os.path.join(dst, 'merged.csv')], cwd=ROOT, env=dict(os.environ, PYTHONPATH=ROOT))
        open(os.path.join(dst, 'summary.txt'), 'w').write(r.stdout)
        print(r.stdout)


def down(all_):
    for b in boxes():
        if all_ or b['label'].startswith('forge-d'):
            print(b['label'], sh(['vastai', 'destroy', 'instance', str(b['id']), '-y']).stdout.strip()[-60:])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd')
    ap.add_argument('arg', nargs='?')
    ap.add_argument('--max-dph', type=float, default=0.25)
    ap.add_argument('--seeds', default='0-11')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--only', default='', help='comma-separated box labels for run')
    ap.add_argument('--script', default='bench_auction.py', help='bench script under scripts/ (bench_baselines.py)')
    argv = sys.argv[1:]
    rest = []
    if '--' in argv:
        i = argv.index('--')
        argv, rest = argv[:i], argv[i + 1:]
    a = ap.parse_args(argv)
    if a.cmd == 'up':
        up(int(a.arg), a.max_dph)
    elif a.cmd == 'setup':
        setup()
    elif a.cmd == 'push':
        push(a.only)
    elif a.cmd == 'run':
        run(a.arg, seeds_of(a.seeds), rest, a.only, a.script)
    elif a.cmd == 'status':
        status(a.arg)
    elif a.cmd == 'pull':
        pull(a.arg)
    elif a.cmd == 'down':
        down(a.all)
    elif a.cmd == 'list':
        for b in boxes():
            print(b)
