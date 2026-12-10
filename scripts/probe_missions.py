"""Mission validation (B1): one probe mission per capability family. Each isolates one capability on a small site with
the dev inventory (8 bases: 2 Bm435, 4 Bm312, 2 Bm117; 3 lifters, 2 cameras), states which body shape forge/cap/rules
says should win, and runs the executor's policies on it: split-merge greedy and Rollout (main8 parameters), singles,
coalition (frozen singles + coalitions), and every fixed partition (menu). The served shapes come from the logs.

  python scripts/probe_missions.py      # -> results/dev/probes.csv
"""
import csv, math, os
from collections import Counter

import numpy as np

from forge.cap import mech, rules
from forge.exec import fleet as F
from forge.exec.baselines import partitions
from forge.exec.fleet import Fleet, Rollout
from forge.mission.world import Edge, Task, World

INV = {'Bm435': 2, 'Bm312': 4, 'Bm117': 2, 'lifter': 3, 'camera': 2}
G_PAR = dict(lam=0.01657, premerge=True, prune=True, r1=True)


def site(edges_spec, n_nodes_xy):
    xy = np.array(n_nodes_xy, float)
    edges = []
    for a, b, kw in edges_spec:
        edges.append(Edge(a, b, float(np.hypot(*(xy[a] - xy[b]))), **kw))
    return xy, edges


def task(i, kind, a, b, worth, **kw):
    kw.setdefault('deadline', 1200.0)
    kw.setdefault('grace', 600.0)
    return Task(i, kind, a, b, worth, **kw)


def probes():
    out = []
    # P1/P2 heavy rigid pallet, short and long haul (R12: coalition below D*, latched above; wheel rating: n >= 2)
    for D in (30.0, 150.0):
        xy, ed = site([(0, 1, {})], [(0, 0), (D, 0)])
        tk = [task(i, 'move', 1, 0, 100.0, mass=100.0, length=1.2, width=0.8, divisible=False) for i in range(2)]
        dstar = rules.coalition_vs_latched(D, 1.0, 1.0, 2)[2]
        out.append((f'pallet100kg_D{D:g}', 'heavy rigid', xy, ed, tk, INV,
                    f'n>=2 (wheel rating 4x15 kg - m_b = 53.6 kg/base); R12 D*={dstar:.0f} m -> '
                    + ('coalition' if D < dstar else 'latched')))
    # P3 litter 80 kg, 2.0 m: latched row needs >= 5 bases for the overhang and R8 faces; coalition of two singles
    xy, ed = site([(0, 1, {})], [(0, 0), (60, 0)])
    tk = [task(0, 'move', 1, 0, 100.0, mass=80.0, length=2.0, width=0.55, divisible=False)]
    out.append(('litter80kg', 'heavy rigid', xy, ed, tk, INV,
                'coalition of two (latched row needs L >= 2.0 - 2x0.35 -> 5 bases, faces bind)'))
    # P4 gap 0.33 m, no detour (R6: g_max 0.28 / 0.37 / 0.58 for 2 / 3 / 4 bases, F-100 faces ~0.35 unloaded)
    xy, ed = site([(0, 1, {}), (1, 2, dict(gap=0.33))], [(0, 0), (20, 0), (50, 0)])
    tk = [task(i, 'move', 2, 0, 10.0, n_items=4, mass=5.0, length=0.4, width=0.3) for i in range(3)]
    out.append(('gap0.33', 'gaps', xy, ed, tk, INV, 'latched row of >= 3 (R6); singles cannot cross'))
    # P5 high reach 0.9 m (R11b: one lifter 0.54 m, two stages 1.08 m -> 3 bases + 2 lifters)
    xy, ed = site([(0, 1, {})], [(0, 0), (40, 0)])
    tk = [task(i, 'reach', 1, 0, 30.0, mass=5.0, height=0.9) for i in range(3)]
    out.append(('reach0.9', 'high reach', xy, ed, tk, INV, '2-stage stack: >= 3 bases, 2 lifters (R11b)'))
    # P6 narrow low passage: inspect behind width 0.40 x height 0.28 (R11d: camera scout 0.18 m fits; lifter 0.30 no)
    xy, ed = site([(0, 1, {}), (1, 2, dict(width=0.40, height=0.28)), (2, 3, {}), (2, 4, {}), (2, 5, {})],
                  [(0, 0), (15, 0), (30, 0), (40, 8), (40, -8), (48, 0)])
    tk = [task(i, 'inspect', n, n, 25.0) for i, n in enumerate((2, 3, 4, 5))]
    out.append(('narrow_inspect', 'narrow passages', xy, ed, tk, INV,
                '1-wide body with a camera (0.30 + 0.03 <= 0.40; mech.fits ignores length, so 1-wide rows pass)'))
    # P7 many small parallel totes (R1: splitting dominates; every base its own body)
    nodes = [(0, 0)] + [(20 + 10 * (i % 4), -15 + 10 * (i // 4)) for i in range(8)]
    xy, ed = site([(0, i, {}) for i in range(1, 9)], nodes)
    tk = [task(i - 1, 'move', i, 0, 10.0, n_items=3, mass=8.0, length=0.4, width=0.3, deadline=600.0, grace=300.0)
          for i in range(1, 9)]
    out.append(('totes8x3', 'parallel totes', xy, ed, tk, INV, 'all singles in parallel (R1)'))
    # P8 tows (R5/R10: drawbar ~26.5 N per mecanum base at any gear; sled 15 kg -> 2 bases, 40 kg -> 6)
    for m in (15.0, 40.0):
        xy, ed = site([(0, 1, {}), (1, 2, {})], [(0, 0), (20, 0), (60, 0)])
        tk = [task(0, 'tow', 1, 2, 30.0, mass=m)]
        need = math.ceil(F.MU_SLED * m * mech.G / rules.drawbar_max(['Bm312'], 0.0, 0.6) - 1e-9)
        out.append((f'tow{m:g}kg', 'tows', xy, ed, tk, INV, f'latched row of >= {need} (R5/R10 traction)'))
    # P9 wet ramp 6 deg climbed with a 30 kg crate (R3/R9d: one Bm117 sustains it, a Bm312 needs a partner)
    xy, ed = site([(0, 1, {}), (1, 2, dict(slope=math.radians(6), surface='wet'))], [(0, 0), (20, 0), (50, 0)])
    tk = [task(i, 'move', 0, 2, 60.0, mass=30.0, length=0.6, width=0.4, divisible=False) for i in range(2)]
    out.append(('wetramp6_crate30', 'slopes/wet', xy, ed, tk, INV,
                f'single Bm117 (R3 n_min: Bm117 {rules.n_min(30, math.radians(6), "Bm117")}, '
                f'Bm312 {rules.n_min(30, math.radians(6), "Bm312")})'))
    # P10 wet ramp 9 deg: climbable (R2 10.0 deg) but not descendable while braking at A_BRAKE (R10 descent ceiling
    # 7.2 deg wet for mecanum, 11.2 for a lone Bbig): a one-way trap for every mecanum body, at any mass
    xy, ed = site([(0, 1, {}), (1, 2, dict(slope=math.radians(9), surface='wet'))], [(0, 0), (20, 0), (50, 0)])
    tk = [task(i, 'inspect', 2, 2, 25.0) for i in range(2)]
    out.append(('wetramp9_trap', 'slopes/wet', xy, ed, tk, INV,
                f'nothing (mecanum descent ceiling {math.degrees(rules.theta_desc_mixed(["Bm312"], 0, 0.25)):.1f} deg)'))
    # P11 wet ramp 10.5 deg: beyond every mecanum row both ways; a lone Bbig climbs (14.0) and descends (11.2)
    inv = {'Bm435': 2, 'Bm312': 3, 'Bm117': 2, 'Bbig': 1, 'lifter': 3, 'camera': 2}
    xy, ed = site([(0, 1, {}), (1, 2, dict(slope=math.radians(10.5), surface='wet'))], [(0, 0), (20, 0), (50, 0)])
    tk = [task(i, 'move', 2, 0, 10.0, n_items=2, mass=6.0, length=0.4, width=0.3) for i in range(2)]
    out.append(('wetramp10.5_bbig', 'slopes/wet', xy, ed, tk, inv,
                'a lone Bbig (R10 descent ceiling: Bbig 11.2, Bbig+Bm312 '
                f'{math.degrees(rules.theta_desc_mixed(["Bbig", "Bm312"], 0, 0.25)):.1f}, mecanum 7.2 deg)'))
    # P12 low ceiling 0.22 m: a camera scout (0.18 m) passes, any body with a lifter cell (0.24 m) does not
    xy, ed = site([(0, 1, {}), (1, 2, dict(width=0.5, height=0.22)), (2, 3, {}), (2, 4, {})],
                  [(0, 0), (15, 0), (30, 0), (40, 8), (40, -8)])
    tk = [task(i, 'inspect', n, n, 25.0) for i, n in enumerate((2, 3, 4))]
    out.append(('lowceiling_inspect', 'narrow passages', xy, ed, tk, INV,
                'base + camera without a lifter (R11d: 0.18 <= 0.22 < 0.24)'))
    return out


def shapes(f):
    c = Counter()
    for (t0, t1, tid, kind, jkind, n, items, val) in f.log:
        if val > 0:
            c[f'{jkind}{n}'] += 1
    return ' '.join(f'{k}x{v}' for k, v in sorted(c.items()))


def main():
    rows = []
    for name, fam, xy, ed, tk, inv, pred in probes():
        w = World(xy, ed, 0, tk, 2400.0, dict(inv), name)
        n = sum(inv.get(k, 0) for k in F.BASE_ORDER)
        res = {}
        for meth in ('singles', 'coalition', 'greedy', 'rollout'):
            if meth == 'greedy':
                f = Fleet(w, 'splitmerge', 0, score='lam', **G_PAR)
            elif meth == 'rollout':
                f = Rollout(w, K=6, seed=0, **G_PAR)
            else:
                f = Fleet(w, meth, 0)
            r = f.run()
            res[meth] = (r['frac'], shapes(f))
        menus = []
        for p in partitions(n):
            f = Fleet(w, 'menu', 0, menu=list(p))
            r = f.run()
            menus.append((r['frac'], tuple(p), shapes(f)))
        best = max(menus, key=lambda x: x[0])
        worst = min(menus, key=lambda x: x[0])
        m8 = next(m for m in menus if m[1] == (n,))
        m1 = next(m for m in menus if m[1] == (1,) * n)
        row = dict(probe=name, family=fam, rule_prediction=pred,
                   singles=res['singles'][0], coalition=res['coalition'][0], greedy=res['greedy'][0],
                   rollout=res['rollout'][0], greedy_shapes=res['greedy'][1], rollout_shapes=res['rollout'][1],
                   menu_best=best[0], menu_best_partition=str(best[1]), menu_best_shapes=best[2],
                   menu_worst=worst[0], menu_worst_partition=str(worst[1]), menu_all_merged=m8[0],
                   menu_all_singles=m1[0], n_partitions_at_best=sum(abs(m[0] - best[0]) < 1e-9 for m in menus))
        rows.append(row)
        print(row, flush=True)
        F.ROUTERS.pop(id(w), None)
    os.makedirs('results/dev', exist_ok=True)
    with open('results/dev/probes.csv', 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == '__main__':
    main()
