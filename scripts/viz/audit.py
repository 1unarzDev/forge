"""Things watching the replays suggests checking, computed from the reconstruction (no new modelling):
  - edge sharing: two bodies on the same edge at the same time (the executor has no congestion / passing model);
    narrow (< 1 m) edges flagged, opposite directions flagged
  - idle bodies while open tasks wait (a body idle >= 120 s while some released task with value left is unserved)
  - back-to-back docks/splits of the same units (split then re-merge within 60 s)
  - sequential splits: one body split one unit per commit at the same node within T_SPLIT steps

  python scripts/viz/audit.py results/viz/runs/alns-greedy_s3.json [more runs]
"""
import json
import sys

sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from reconstruct import Recon                                         # noqa: E402
import replay as RP                                                   # noqa: E402

from forge.exec.fleet import Fleet                                    # noqa: E402
from forge.mission.world import generate_v2                          # noqa: E402


def audit(fn):
    run = json.load(open(fn))
    w = generate_v2(run['seed'], n_bases=8, load=4, scale=3)
    names = RP.node_names(w)
    rc = Recon(w, run).build()
    out = [f'== {run["method"]} seed {run["seed"]}: frac {run["result"]["frac"]}, issues {len(rc.issues)}']
    emap = {}
    for k, e in enumerate(w.edges):
        emap[(e.a, e.b)] = (k, +1)
        emap[(e.b, e.a)] = (k, -1)
    trav = []
    for gi, g in enumerate(rc.glyphs):
        if g['at'][0] == 'path':
            for (u, v, a, b) in g['at'][1]:
                k, d = emap[(u, v)]
                trav.append((k, d, a, b, gi, tuple(g['units'])))
    shared = []
    for i in range(len(trav)):
        for j in range(i + 1, len(trav)):
            k1, d1, a1, b1, g1, u1 = trav[i]
            k2, d2, a2, b2, g2, u2 = trav[j]
            if k1 == k2 and g1 != g2 and not set(u1) & set(u2) and min(b1, b2) - max(a1, a2) > 1.0:
                e = w.edges[k1]
                shared.append((max(a1, a2), k1, d1 != d2, e.width < 1.0, u1, u2))
    nar = [s for s in shared if s[3]]
    out.append(f'edge sharing: {len(shared)} overlaps ({sum(s[2] for s in shared)} opposite directions), '
               f'{len(nar)} on edges < 1 m wide')
    for t, k, opp, narrow, u1, u2 in sorted(nar)[:6]:
        e = w.edges[k]
        out.append(f'   t={RP.mmss(t)} {names[e.a]}-{names[e.b]} ({e.width * 100:.0f} cm wide): bodies {list(u1)} and '
                   f'{list(u2)}' + (' in opposite directions' if opp else ''))
    # idle while tasks wait
    rem = {tk.id: (tk.n_items if tk.kind == 'move' and tk.divisible else 1) for tk in w.tasks}
    jobs = [e for e in run['replay'] if e['ev'] == 'job']
    starts = {}
    for rec in jobs:
        starts.setdefault(rec['task'], rec['t'])
    idle = []
    for g in rc.glyphs:
        if g['phase'] == 'idle' and g['t1'] - g['t0'] >= 120 and g['t1'] < w.horizon - 1:
            waiting = [tk.id for tk in w.tasks if tk.release <= g['t0'] and starts.get(tk.id, 1e9) > g['t0']
                       and tk.value_at(g['t0']) > 0]
            if waiting:
                idle.append((g['t0'], g['t1'], g['units'], names[g['at'][1]], waiting))
    out.append(f'idle >= 120 s with unserved released tasks: {len(idle)} intervals')
    for t0, t1, us, nd, wt in idle[:8]:
        out.append(f'   {RP.mmss(t0)}-{RP.mmss(t1)} units {us} at {nd}; waiting tasks {wt[:6]}')
    # sequential splits
    seq = []
    for i in range(1, len(jobs)):
        a, b = jobs[i - 1], jobs[i]
        if (b['t'] - a['t'] > 0 and b['t'] - a['t'] <= 7.0 + 1e-6 and len(a['members']) == 1 and
                len(b['members']) == 1 and b['members'][0]['node'] == a['members'][0]['node'] and
                set(u[0] for u in b['members'][0]['units']) < set(u[0] for u in a['members'][0]['units'])):
            seq.append((a['t'], b['t'], names[a['members'][0]['node']]))
    out.append(f'sequential one-at-a-time splits (next commit {7:.0f} s later on the rest): {len(seq)}')
    for x in seq[:6]:
        out.append(f'   {RP.mmss(x[0])} -> {RP.mmss(x[1])} at {x[2]}')
    # split then re-merge of the same units within 60 s
    rem_ = []
    for i, a in enumerate(jobs):
        for b in jobs[i + 1:]:
            if b['t'] - a['t'] > 120:
                break
            if b['kind'] == 'latched':
                ua = set(a['used'])
                ub = set(b['used'])
                if len(ua & ub) >= 1 and len(ub) > len(ua) and b['t'] - a['t_end'] < 60 and b['t'] >= a['t_end']:
                    rem_.append((a['t_end'], b['t']))
    out.append(f're-merge within 60 s of a job end: {len(rem_)}')
    return '\n'.join(out)


if __name__ == '__main__':
    Fleet.EXACT_KEYS = True
    for fn in sys.argv[1:]:
        print(audit(fn))
