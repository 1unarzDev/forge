"""GPU throughput per distinct assembly: env-steps per second (E x steps / wall) of CRANE-AC on the GPU
(forge.crane_ac.gpu.warp_step, float32, one thread per env, one launch per K steps), MuJoCo Warp and Newton's
SolverKamino, on the same assemblies, the same dt and the same open-loop command.  RTX 4070 Ti SUPER, shared machine.

Assemblies: s1 single M-base, s2 merged pair, s4 pair + arm (speed.py), v2 row of two Bm312 bases carrying a 20 kg
payload (catalogue v2, wheels on the DC line at full command, V2 contact stiffness).  "mixed" = all four in one batch,
E/4 envs each:
  CRANE         one launch: envs pick their assembly's row of the model table (midx), envs grouped by row.
  MuJoCo Warp   one model per assembly (it batches worlds of one model), so the four models are stepped in turn,
                E/4 worlds each; the time is the sum.  With D distinct assemblies (e.g. every env a different fleet
                configuration), MuJoCo Warp runs D launches of E/D worlds; at D = E that is the E = 1 rate.
                (Each model is timed in its own process -- two models in one process hit a CUDA illegal-address
                error in mujoco_warp here -- and the times are summed; concurrent streams, not measured, could overlap
                the small launches.)
  Newton Kamino one model whose worlds may be different robots (ModelBuilder.add_world per env).
Every engine is timed over K steps per launch / CUDA graph (K = 10), after N_SETTLE steps from rest, best of 3.
MuJoCo Warp and Kamino run the roller twin (explicit passive rollers, the validation reference); CRANE runs the
mecanum contact model it was validated with.  Kamino is stepped with zero control (Newton's MJCF import does not map
the twin's actuators one to one), and its buffers are sized by Newton's defaults (E = 1000 of the s1 twin asks for
7.3 GB, so Kamino is reported at E <= KAMINO_EMAX).  Each measurement runs in its own process.

    TMPDIR=~/forge/.tmp PYTHONPATH=. python -m forge.crane_ac.validate.speed_gpu      # rows -> stdout / speed_gpu.csv
"""
import csv
import os
import sys
import time

import mujoco
import numpy as np

os.environ.setdefault('TMPDIR', os.path.expanduser('~/.cache/warp/tmp'))
os.makedirs(os.environ['TMPDIR'], exist_ok=True)

import warp as wp  # noqa: E402

from forge.crane_ac import params as P, v2  # noqa: E402
from forge.crane_ac.gpu.warp_step import GpuBatch  # noqa: E402
from forge.crane_ac.validate import speed as S  # noqa: E402

wp.config.quiet = True
K = 10
N_SETTLE = S.N_SETTLE
WALL = 1.0
BATCHES = (1, 128, 1000, 10000)
KAMINO_EMAX = 128
OUT = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'results', 'crane_ac', 'speed_gpu.csv')


def cases():
    from forge.crane_ac.validate.cap_check import twin
    out = {}
    for nm, tw in S.models().items():
        out[nm] = (tw, S.command(tw), {})
    tw = twin(v2.row(2, payload=20.0))
    row = np.zeros(len(tw.comp.links))
    row[v2.wheel_links(tw.comp)] = v2.FULL
    out['v2 row2 + 20 kg'] = (tw, row, dict(k=P.V2_CONTACT_K, c=P.V2_CONTACT_C))
    return out


def _timed(fn, E_steps):
    best = 0.0
    n = 3
    for _ in range(4):
        t = time.perf_counter()
        for _ in range(n):
            fn()
        wp.synchronize()
        w = time.perf_counter() - t
        best = max(best, E_steps * n / w)
        n = max(n, int(n * WALL / max(w, 1e-6)))
    return best


def crane_gpu(items, E):
    """items: [(tw, row, kw)] (one per distinct assembly, all with the same solver kw)."""
    D = len(items)
    midx = np.minimum(np.arange(E) * D // max(E, 1), D - 1).astype(np.int32) if D > 1 else None
    b = GpuBatch([it[0].comp for it in items], E=E, midx=midx, real=wp.float32, **items[0][2])
    for e in range(E):
        row = items[b.midx[e]][1]
        b.ctrl[e, :len(row)] = row
    b.push()
    b.step(N_SETTLE)
    rate = _timed(lambda: b.launch(K), E * K)
    b.pull()
    return rate, bool(np.isfinite(b.q).all())


def _mjw_setup(tw, row, E, grow=1):
    import mujoco_warp as mjw
    m = tw.mj.model
    d = mujoco.MjData(m)
    S._settle_mj(tw, d, row)
    if tw.rr:
        tw.mj.data.qpos[:] = d.qpos
        tw.mj_rolling()                           # rolling-resistance friction loss at the settled loads, then held
    nc = grow * max(48, 4 * d.ncon)
    nj = grow * max(192, 4 * d.nefc)
    wm = mjw.put_model(m)
    wd = mjw.put_data(m, d, nworld=E, nconmax=nc, njmax=nj)
    mjw.step(wm, wd)
    wp.synchronize()
    with wp.ScopedCapture() as cap:
        for _ in range(K):
            mjw.step(wm, wd)
    return cap.graph, wd


def _overflow(wd):
    return int(wd.nacon.numpy()[0]) > wd.naconmax or int(wd.nefc.numpy().max()) > wd.njmax


def mjwarp(items, E):
    """Buffers sized from the settled CPU state (x4), doubled until no world overflows during the run."""
    D = len(items)
    for grow in (1, 2, 4, 8):
        try:
            sets = [_mjw_setup(tw, row, max(1, E // D), grow) for (tw, row, _) in items]
        except Exception as ex:
            return float('nan'), f'N/A: {type(ex).__name__}: {str(ex).splitlines()[0][:100]}'

        def go():
            for g, _ in sets:
                wp.capture_launch(g)
        for _ in range(N_SETTLE // K):
            go()
        wp.synchronize()
        if any(_overflow(wd) for _, wd in sets):
            continue
        rate = _timed(go, sum(max(1, E // D) for _ in items) * K)
        ok = all(np.isfinite(wd.qpos.numpy()).all() for _, wd in sets)
        over = any(_overflow(wd) for _, wd in sets)
        nef = max(int(wd.nefc.numpy().max()) for _, wd in sets)
        return rate, ('' if ok else 'non-finite state; ') + ('buffer overflow' if over else f'max {nef} rows/world')
    return float('nan'), 'N/A: contact buffers overflow at 8x'


def kamino(items, E):
    import newton
    try:
        ones = []
        for (tw, _, _) in items:
            o = newton.ModelBuilder()
            o.add_mjcf(tw.mj.xml, parse_visuals=False)
            ones.append(o)
        bld = newton.ModelBuilder()
        D = len(items)
        for e in range(E):
            bld.add_world(ones[min(e * D // E, D - 1)])
        m = bld.finalize()
        pipe = newton.CollisionPipeline(m)
        coll = pipe.contacts()
        sol = newton.solvers.SolverKamino(m)
        st = [m.state(), m.state()]
        ctl = m.control()
        dt = items[0][0].dt

        def steps():
            for _ in range(K):
                pipe.collide(st[0], coll)
                sol.step(st[0], st[1], ctl, coll, dt)
                st[0], st[1] = st[1], st[0]
        steps()
        wp.synchronize()
        with wp.ScopedCapture() as cap:
            steps()
        g = cap.graph
        for _ in range(N_SETTLE // K):
            wp.capture_launch(g)
        rate = _timed(lambda: wp.capture_launch(g), E * K)
        ok = bool(np.isfinite(st[0].body_q.numpy()).all())
        return rate, '' if ok else 'non-finite state'
    except Exception as ex:
        return float('nan'), f'N/A: {type(ex).__name__}: {str(ex).splitlines()[0][:100]}'


def groups():
    cs = cases()
    out = {nm: [c] for nm, c in cs.items()}
    # mixed: one CRANE launch has one set of solver constants -> the V2 contact k/c (the stiffest of the four) for all
    out['mixed (4 assemblies)'] = [(tw, row, dict(k=P.V2_CONTACT_K, c=P.V2_CONTACT_C)) for (tw, row, _) in cs.values()]
    return out


def one(engine, name, E):
    """One measurement (run in its own process by run(): a crash or a leaked device state cannot touch the others)."""
    items = groups()[name]
    if engine == 'crane':
        r, ok = crane_gpu(items, E)
        nvs = '/'.join(str(it[0].comp.nv) for it in items)
        return r, f'CRANE f32 nv {nvs}, 1 launch' + (', V2 contact k/c' if len(items) > 1 else '') + \
            ('' if ok else ', NON-FINITE')
    if engine == 'mjwarp':
        r, msg = mjwarp(items, E)
        nvm = '/'.join(str(it[0].mj.model.nv) for it in items)
        return r, f'MuJoCo Warp twin nv {nvm}, {len(items)} model(s), {msg}'
    r, msg = kamino(items, E)
    return r, f'Kamino (Newton {_newton_version()}) twin, zero control, {len(items)} world type(s) in one model' + \
        (f', {msg}' if msg else '')


def _sub(engine, name, E):
    import json
    import subprocess
    cmd = [sys.executable, '-m', 'forge.crane_ac.validate.speed_gpu', '--one', engine, name, str(E)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    for ln in p.stdout.splitlines()[::-1]:
        if ln.startswith('RESULT '):
            r, note = json.loads(ln[7:])
            return r, note
    tail = (p.stderr.strip().splitlines() or ['?'])[-1][:100]
    return float('nan'), f'{engine} N/A: exit {p.returncode}: {tail}'


def run(batches=BATCHES, only=None):
    gr = groups()
    groups_n = {nm: ([nm] if len(items) == 1 else [n for n, it in gr.items() if len(it) == 1]) for nm, items in gr.items()}
    names = [n for n in gr if not only or n in only]
    load = os.getloadavg()[0]
    rows = []
    for nm in names:
        for E in batches:
            D = len(groups_n[nm])
            if E < D:
                continue
            c, cn = _sub('crane', nm, E)
            if D == 1:
                m, mn = _sub('mjwarp', nm, E)
            else:
                # several MuJoCo Warp models in one process hit CUDA error 700 (illegal address) in mujoco_warp
                # 3.x here, so each model is timed in its own process at E/D worlds; the launches are sequential, so
                # the mixed rate is E / sum_d (E/D / rate_d)
                parts = [_sub('mjwarp', single, E // D) for single in groups_n[nm]]
                m = E / sum((E // D) / r for r, _ in parts) if all(r == r and r > 0 for r, _ in parts) else float('nan')
                mn = f'MuJoCo Warp {D} models x {E // D} worlds, timed one per process, launched in turn'
            k, kn = _sub('kamino', nm, E) if E <= KAMINO_EMAX else (float('nan'), '')
            f = lambda x: round(x) if x == x else 'N/A'
            rows.append(dict(case=nm, E=E, crane_gpu=f(c), mujoco_warp=f(m),
                             kamino=f(k) if E <= KAMINO_EMAX else '', unit='env-steps/s',
                             note='; '.join(x for x in (cn, mn, kn) if x) + f'; load avg {load:.0f}'))
            print(rows[-1], flush=True)
    return rows


def _newton_version():
    try:
        import newton
        return newton.__version__
    except Exception:
        return '?'


def write(rows, path=OUT):
    """Rows replace the existing rows of the same case (a partial rerun keeps the other cases)."""
    keep = []
    if os.path.exists(path):
        cases_new = {r['case'] for r in rows}
        with open(path) as f:
            keep = [r for r in csv.DictReader(f) if r['case'] not in cases_new]
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['case', 'E', 'crane_gpu', 'mujoco_warp', 'kamino', 'unit', 'note'])
        w.writeheader()
        w.writerows(keep + rows)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--one':
        import json
        r, note = one(sys.argv[2], sys.argv[3], int(sys.argv[4]))
        print('RESULT ' + json.dumps([r, note]), flush=True)
    else:
        only = sys.argv[1].split(',') if len(sys.argv) > 1 else None
        rows = run(only=only)
        write(rows)
