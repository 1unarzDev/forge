"""Mated-face (latch) loads of forge.cap.mech.face_loads against the CRANE-AC rollout harness's latch utilisation.

    PYTHONPATH=. .venv/bin/python -m forge.crane_ac.validate.face_check

Tree bodies (rows of 2-5 bases, L-shapes; the harness's latches are the spanning tree, so on trees both sides cut the
same faces) carry one item (10-50 kg, centred, on an end cell, or between cells; CoM 0.1 or 0.25 m above the deck)
on flat ground and on 8 deg climbs and descents (mu 0.75, no slip), driving at 0.2 m/s under the speed loop.  The
harness's per-chunk max latch utilisation (F-100, the same interaction) is taken as the median over the steady
part of the run (after the ramp, before the end); mech.face_u is evaluated quasi-statically on the slope with no
acceleration.  Writes results/crane_ac/face_check.csv: case, n_bases, mass, place, z, slope, mech_u, crane_u,
crane_u_p90, rel_err.
"""
import csv
import math
import os

import numpy as np

from forge.cap import mech
from forge.cap.body import Body, Item
from forge.crane_ac import rollout as RO

SHAPES = {'row2': [(0, 0), (1, 0)], 'row3': [(0, 0), (1, 0), (2, 0)], 'row4': [(k, 0) for k in range(4)],
          'row5': [(k, 0) for k in range(5)], 'L3': [(0, 0), (1, 0), (1, 1)], 'L4': [(0, 0), (1, 0), (2, 0), (2, 1)]}
V_CMD, LENGTH, MU = 0.2, 2.0, 0.75


def cases():
    out = []
    for name, cells in SHAPES.items():
        p = 0.30
        xs = [c[0] for c in cells]
        for mass in (10.0, 30.0, 50.0):
            for place in ('centre', 'end', 'between'):
                for z in (0.1, 0.25):
                    for slope in (0.0, 8.0, -8.0):
                        if place == 'centre':
                            pos = tuple(np.mean([[i * p, j * p] for i, j in cells], axis=0))
                        elif place == 'end':
                            pos = (max(xs) * p, 0.0)
                        else:
                            pos = ((max(xs) - 0.5) * p, 0.0)
                        if mass == 30.0 or (z == 0.1 and slope == 0.0):
                            out.append((name, cells, mass, place, pos, z, slope))
    return out


def main():
    rows, jobs, bodies = [], [], []
    for name, cells, mass, place, pos, z, slope in cases():
        b = Body({c: 'Bm312' for c in cells}, items=[Item(mass, None, z, length=0.2, width=0.2, pos=pos)])
        j = RO.Job([b], [RO.Segment(LENGTH, slope, MU)], v_cmd=V_CMD)
        RO.nominal_variance(j)
        jobs.append(j)
        bodies.append(b)
        rows.append(dict(case=f'{name} {mass:g}kg {place} z{z:g} {slope:+g}deg', n_bases=len(cells), mass=mass,
                         place=place, z=z, slope=slope,
                         mech_u=round(mech.face_u(b, math.radians(slope), (1, 0), 0.0, conn='f100_assumed'), 4)))
    preps = [RO.Prepared(j) for j in jobs]
    trace = []
    RO.simulate(preps, device='cpu', trace=trace)
    t = np.array([r['t'] for r in trace])
    U = np.array([r['u'] for r in trace])                     # chunks x E
    X = np.array([r['x'] for r in trace])
    for e, (r, p) in enumerate(zip(rows, preps)):
        t_ramp = V_CMD / RO.A_RAMP
        steady = (t > t_ramp + 1.0) & (X[:, e] > p.X[0] + 0.2) & (X[:, e] < p.X[-1] - 0.2)
        u = U[steady, e]
        r['crane_u'] = round(float(np.median(u)), 4) if len(u) else float('nan')
        r['crane_u_p90'] = round(float(np.quantile(u, 0.9)), 4) if len(u) else float('nan')
        r['rel_err'] = round((r['mech_u'] - r['crane_u']) / max(r['crane_u'], 1e-6), 4)
    os.makedirs('results/crane_ac', exist_ok=True)
    with open('results/crane_ac/face_check.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    err = np.array([abs(r['mech_u'] - r['crane_u']) for r in rows])
    rel = np.array([abs(r['rel_err']) for r in rows if r['crane_u'] > 0.1])
    print(f'{len(rows)} cases: |mech - crane| median {np.median(err):.3f}, max {err.max():.3f}; relative (u > 0.1) '
          f'median {np.median(rel):.3f}, p90 {np.quantile(rel, 0.9):.3f}, max {rel.max():.3f}')
    for r in sorted(rows, key=lambda r: -abs(r['mech_u'] - r['crane_u']))[:8]:
        print(r)
    return rows


if __name__ == '__main__':
    main()
