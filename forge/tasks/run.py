"""CLI for experiment TK1.

  nice -n 15 env OMP_NUM_THREADS=2 FORGE_CATALOG=v1 MUJOCO_GL=egl PYTHONPATH=. .venv-scout/bin/python -m forge.tasks.run \\
      refs [F3 F5 ...] | flips [F8 F3 ...] | renders       --out docs/experiments/TK1/data

refs     every reference pair (feasible / must-fail) of the named families (default: all open families)
flips    the parameter sweeps of forge.tasks.flips
renders  EGL frame strips of three families (one must-fail)"""
from __future__ import annotations
import argparse
import json
import os
import time
import numpy as np
from forge.validate.run import mem_ok, enc, provenance


def _save(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=1, default=enc)


def mem_wait(gb=3.0, poll=20.0):
    """Pause (not abort) while MemAvailable is under the 3 GB floor: other jobs share this machine."""
    while True:
        with open('/proc/meminfo') as f:
            kb = next(int(l.split()[1]) for l in f if l.startswith('MemAvailable'))
        if kb > gb * 1e6:
            return
        print(f'  MemAvailable {kb / 1e6:.1f} GB < {gb} GB: waiting', flush=True)
        time.sleep(poll)


def as_expected(o, kind):
    """Did a reference do what its label says?  None for a probe (no expectation) and for an INVALID episode (D0092:
    neither pass nor fail, so it can neither confirm nor contradict the label)."""
    from .core import status_of
    st = status_of(o)
    if kind == 'probe' or st == 'invalid':
        return None
    return (st == 'pass') == (kind == 'feasible')


def refs_summary(rows):
    """Per family and kind: references as expected / unexpected among the VALID episodes, invalid ones counted apart."""
    from .core import status_of
    out = {}
    for o in rows:
        c = out.setdefault(o['family'], {}).setdefault(o['kind'], dict(valid=0, as_expected=0, unexpected=0, invalid=0))
        if status_of(o) == 'invalid':
            c['invalid'] += 1
        else:
            c['valid'] += 1
            if o['as_expected'] is not None:
                c['as_expected' if o['as_expected'] else 'unexpected'] += 1
    return out


def refs(names, out):
    from . import registry, instance, evaluate, brief
    from .core import status_of
    rows = []
    for fid in names or registry.ORDER:
        fam = registry.get(fid)
        for r in fam.refs:
            mem_wait()
            inst = instance(fam.id, r.params, r.subtype)
            task = fam.build(inst, r.body, tier=r.tier, **r.kw)
            o = evaluate(task, fam.controllers[r.controller if r.controller != 'default' or 'default' in fam.controllers else r.subtype])
            o.update(label=r.label, kind=r.kind, why=r.why, as_expected=as_expected(o, r.kind))
            rows.append(o)
            tag = 'INVALID' if status_of(o) == 'invalid' else "ok " if o["as_expected"] else "-- " if o["as_expected"] is None else "UNEXPECTED"
            print(f'[{r.kind:9s}] {tag} {brief(o)}', flush=True)
        _save(os.path.join(out, f'refs_{fid}.json'), [x for x in rows if x['family'] == fid])
    summ = refs_summary(rows)
    _save(os.path.join(out, 'refs_summary.json'), summ)
    for fid, kinds in summ.items():
        print(f'{fid}: ' + '; '.join(f"{k}: {c['as_expected']} of {c['valid']} valid as expected, {c['unexpected']} unexpected, {c['invalid']} invalid" for k, c in kinds.items()), flush=True)
    return rows


def flips(names, out):
    from . import flips as F
    done = []
    for n in names or list(F.FLIPS):
        mem_wait()
        t = time.time()
        res = F.FLIPS[n]()
        res['preferred'] = F.preferred(res)
        res['wall_s'] = round(time.time() - t, 1)
        _save(os.path.join(out, f'flip_{res["name"]}.json'), res)
        done.append(res)
        print(f'{res["name"]}: ' + (f'preferred body along the sweep: {res["preferred"]}' if res['quotable'] else
                                    'NOT QUOTABLE (an INVALID point in the sweep): no threshold and no flip is counted from it'), flush=True)
    s = F.summary(done)
    _save(os.path.join(out, 'flips_summary.json'), s)
    print(f"flips: {s['quotable']} of {s['sweeps']} sweeps quotable, {s['thresholds']} thresholds and {s['flips']} flips counted; "
          f"left out as not quotable: {s['n_left_out']} {[x['name'] for x in s['left_out']]}", flush=True)


def renders(out):
    from . import registry, instance, evaluate, brief
    from forge.sim.render import frame, strip
    shots = [('F3', 0, dict(lookat=(0.9, 0, 0.2), distance=2.6, azimuth=110), 'F3_feasible_B4_blade'),
             ('F3', 1, dict(lookat=(0.3, 0, 0.2), distance=1.6, azimuth=110), 'F3_mustfail_bare_B4'),
             ('F11', 0, dict(lookat=(0.5, 0, 0.3), distance=2.2, azimuth=110), 'F11_feasible_high_blade'),
             ('F6', 0, dict(lookat=(0.6, 0, 0.25), distance=1.5, azimuth=120), 'F6_valve_feasible_twist_wrist'),
             ('F1', 0, dict(lookat=(0.6, 0, 0.3), distance=1.8, azimuth=110), 'F1_feasible_shelf')]
    os.makedirs(out, exist_ok=True)
    for fid, k, cam, name in shots:
        mem_wait()
        fam = registry.get(fid)
        r = fam.refs[k]
        task = fam.build(instance(fid, r.params, r.subtype), r.body, tier=r.tier, **r.kw)
        imgs, times = [], []

        class Cap:
            def post(self, ep):
                if len(imgs) < 400 and (not times or ep.d.time - times[-1] >= 0.25):
                    times.append(float(ep.d.time))
                    imgs.append(frame(ep.c.model, ep.d, size=(400, 320), **cam))
        task.ep.hooks.append(Cap())
        ctl = fam.controllers[r.controller if r.controller != 'default' or 'default' in fam.controllers else r.subtype]
        o = evaluate(task, ctl)
        idx = np.unique(np.linspace(0, len(imgs) - 1, 6).round().astype(int))
        strip([imgs[i] for i in idx], os.path.join(out, name + '.png'))
        print(name, brief(o), 'frames at', [round(times[i], 1) for i in idx], flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['refs', 'flips', 'renders', 'all'])
    ap.add_argument('names', nargs='*')
    ap.add_argument('--out', default='docs/experiments/TK1/data')
    a = ap.parse_args(argv)
    mem_wait()
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import forge.sim.episode, forge.sim.assembly.sim, forge.sim.sense, forge.analytic.mech   # noqa: F401  load the simulator now
    from . import registry
    registry.all_families()
    prov = provenance(root)                    # the simulator sources as imported; they are edited by others while this runs
    ppath = os.path.join(a.out, f'provenance_{a.what}_{"_".join(a.names) or "all"}.json')
    _save(ppath, prov)
    rdir = a.out if a.out.endswith('renders') else os.path.join(os.path.dirname(a.out.rstrip('/')), 'renders')
    if a.what in ('refs', 'all'):
        refs(a.names, a.out)
    if a.what in ('flips', 'all'):
        flips([n for n in (a.names or ['F8', 'F3', 'F11', 'F13', 'F5']) if a.what == 'flips' or n in ('F8', 'F3', 'F11', 'F13', 'F5')], a.out)
    if a.what in ('renders', 'all'):
        renders(rdir)
    end = provenance(root)
    prov.update(end_time=end['time'], sim_sha1_on_disk_at_end=end['sim_sha1'], sim_changed_on_disk_during_run=end['sim_sha1'] != prov['sim_sha1'])
    _save(ppath, prov)
    print('provenance', prov['sim_sha1'], 'sim changed on disk during the run:', prov['sim_changed_on_disk_during_run'], flush=True)

if __name__ == '__main__':
    main()
