"""CLI: run G1 probes on the active catalogue and write JSON + a markdown table.

  nice -n 15 env OMP_NUM_THREADS=2 FORGE_CATALOG=v0 .venv-scout/bin/python -m forge.validate.run \\
      --out docs/experiments/V0/data [--only latch_snap,coulomb_creep] [--skip conv_]"""
from __future__ import annotations
import argparse
import json
import os
import time
import numpy as np


def mem_ok(gb=3.0):
    kb = int(next(l for l in open('/proc/meminfo') if l.startswith('MemAvailable')).split()[1])
    assert kb > gb * 1e6, f'MemAvailable {kb / 1e6:.1f} GB < {gb} GB: not running'


SOURCES = ('forge/sim/**/*.py', 'forge/spec/**/*', 'forge/validate/**/*.py', 'forge/tasks/**/*.py', 'forge/control/**/*.py',
           'forge/analytic/params.py')


def source_hashes(root):
    """sha1 per source group and over all of them, of the files as they are on disk (path and content): the
    simulator with its assembly layer, the catalogue, the probes and their pass lines, the tasks with their guards,
    the controllers.  Works without git (a cluster box has none).  Line endings are normalised to LF before hashing: a
    worker that checks the same commit out with CRLF must record the same hash (G1 review 12-03: six wave-12 jobs on one
    host recorded 43d0635e8b67 for bde7f8b, whose LF hash is 1b73b835ae39).  A tree without CR bytes hashes as before."""
    import glob, hashlib
    out, allh = {}, hashlib.sha1()
    for pat in SOURCES:
        h = hashlib.sha1()
        files = sorted(f for f in glob.glob(os.path.join(root, pat), recursive=True)
                       if os.path.isfile(f) and '__pycache__' not in f and not f.endswith('.pyc'))
        for f in files:
            rel = os.path.relpath(f, root).replace(os.sep, '/').encode()
            b = open(f, 'rb').read().replace(b'\r\n', b'\n')
            h.update(rel); h.update(b); allh.update(rel); allh.update(b)
        out[pat.split('/*')[0]] = dict(files=len(files), sha1=h.hexdigest()[:12])
    return allh.hexdigest()[:12], out


def provenance(root):
    """What was judged: git HEAD (FORGE_COMMIT on a box without git), whether the tree is dirty, a hash of the sources
    as they are on disk (source_hashes), the simulator constants in force (forge.sim.compile.physics_hash), the
    catalogue version, MuJoCo."""
    import subprocess
    import mujoco
    from forge.sim.compile import physics_hash
    from forge.sim.spec import default_version
    sha, groups = source_hashes(root)
    def git(*a):
        try:
            return subprocess.run(['git', '-C', root, *a], capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:                                # noqa: BLE001
            return ''
    dirs = [p.split('/*')[0] for p in SOURCES]
    head = git('rev-parse', '--short', 'HEAD')
    # Without git (every cluster box) `head` is only what the job's FORGE_COMMIT variable says and `dirty` is empty because
    # nothing could be checked: head_source and dirty_checked say which case this record is.  src_sha1 identifies the code.
    return dict(head=head or os.environ.get('FORGE_COMMIT', '')[:12], head_source='git' if head else 'FORGE_COMMIT environment variable',
                dirty_checked=bool(head),
                dirty=git('status', '--short', '--', *dirs), src_sha1=sha, sources=groups, sim_sha1=groups['forge/sim']['sha1'],
                physics=physics_hash(), catalogue=default_version(), mujoco=mujoco.__version__,
                time=time.strftime('%Y-%m-%d %H:%M:%S'))


def enc(o):
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def table(results):
    out = ['| Probe | Class | Status | Result |', '|---|---|---|---|']
    for r in results:
        out.append(f"| `{r['name']}` | {r['cls']} | **{r['status']}** | {r['summary']} |")
    return '\n'.join(out) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--only', default='')
    ap.add_argument('--skip', default='')
    ap.add_argument('--tag', default='')
    ap.add_argument('--exact', action='store_true', help='--only / --skip name whole probes, not prefixes')
    a = ap.parse_args(argv)
    mem_ok()
    import mujoco
    from .probes import PROBES, ORDER, Ctx
    ctx = Ctx()
    hit = (lambda n, p: n == p) if a.exact else (lambda n, p: n.startswith(p))
    names = [n for n in ORDER if (not a.only or any(hit(n, p) for p in a.only.split(',')))
             and not (a.skip and any(hit(n, p) for p in a.skip.split(',')))]
    os.makedirs(a.out, exist_ok=True)
    tag = f'{ctx.version}{("_" + a.tag) if a.tag else ""}'
    results = []
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    prov = provenance(root)
    print('provenance', prov, flush=True)
    with open(os.path.join(a.out, f'provenance_{tag}.json'), 'w') as f:
        json.dump(dict(prov, catalog=ctx.version, mujoco=mujoco.__version__, probes=names), f, indent=1)
    for n in names:
        t = time.time()
        r = PROBES[n](ctx)
        row = dict(name=r.name, cls=r.cls, status=r.status, summary=r.summary, seconds=round(time.time() - t, 1),
                   catalog=ctx.version, mujoco=mujoco.__version__)
        results.append(row)
        with open(os.path.join(a.out, f'{n}_{tag}.json'), 'w') as f:
            json.dump(dict(row, metrics=r.metrics), f, indent=1, default=enc)
        print(f"{r.status:5s} {n:28s} {row['seconds']:7.1f}s  {r.summary}", flush=True)
        with open(os.path.join(a.out, f'summary_{tag}.json'), 'w') as f:
            json.dump(results, f, indent=1, default=enc)
        with open(os.path.join(a.out, f'summary_{tag}.md'), 'w') as f:
            f.write(table(results))
    end = provenance(root)
    if end['sim_sha1'] != prov['sim_sha1']:
        print('WARNING: simulator sources changed during the run', prov['sim_sha1'], '->', end['sim_sha1'], flush=True)
    with open(os.path.join(a.out, f'provenance_{tag}.json'), 'w') as f:
        json.dump(dict(prov, sim_sha1_end=end['sim_sha1'], time_end=end['time'], catalog=ctx.version,
                       mujoco=mujoco.__version__, probes=names), f, indent=1)
    return 0 if all(r['status'] in ('PASS', 'INFO') for r in results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
