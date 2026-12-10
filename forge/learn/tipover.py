"""Tip-over measures as predictors of observed tipping in the 50k CRANE-AC rollouts (lead request after Papadopoulos &
Rey 1996, docs/papers/papadopoulos_rey_1996_force_angle_tipover.pdf).

mech.TIP_MARGIN is a 0.02 m distance from the ZMP (CoM projected along the net force: gravity on the slope plus the
planned +-A_BRAKE) to the support-polygon edge. A distance alone is insensitive to CoM height (the paper's critique).
Compared here, per tip axis i (support hull edge) in the plane normal to it, CoM at height h and horizontal distance e_i
inside the axis, the net force line hitting the ground m_i inside the axis (m_i = the ZMP distance mech uses):
  dist     m_i (mech.tip_margin; worst over planned accel)
  angle    theta_i = atan2(e_i, h) - atan2(e_i - m_i, h): angle between the net force and the axis-to-CoM normal (the
           paper's theta_i with no angular load; static on the flat it is the classic tip angle atan(e_i / h))
  alpha    theta_i * ||f_r||                 (paper eq. 15, 1996)
  beta     theta_i * ||d_i|| * ||f_r||       (the lead's form, with d_i the distance from the axis to the force line,
           d_i = m_i h / sqrt((m_i - e_i)^2 + h^2); the ||d|| factor is from the authors' later version, not this paper)
Each measure is the minimum over axes, over the cap bodies, and over accel in {+A, -A} ("brake") or 0 ("static").

    TMPDIR=.tmp PYTHONPATH=. python -m forge.learn.tipover [rollouts.csv] [--workers 5]
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

from forge.cap import mech
from forge.spec.catalog_v2 import G

MEASURES = ('dist', 'angle', 'alpha', 'beta')


def tip_measures(body, slope, accel=0.0, d=(1, 0)):
    """dist (m), angle (rad), alpha (N rad), beta (N m rad) for one body: minimum over support-hull axes."""
    pts, hull = mech.support(body)
    c = body.com()
    h = max(float(c[2]), 1e-6)
    p, gn = mech.zmp(body, slope, d, accel)
    eq = hull.equations
    e = -(eq[:, :2] @ c[:2] + eq[:, 2])
    m = -(eq[:, :2] @ p + eq[:, 2])
    th = np.arctan2(e, h) - np.arctan2(e - m, h)
    fr = body.mass * math.hypot(G * math.sin(slope) + accel, G * math.cos(slope))
    dd = np.abs(m) * h / np.sqrt((m - e) ** 2 + h * h)
    return dict(dist=float(m.min()), angle=float(th.min()), alpha=float((th * fr).min()),
                beta=float((th * dd * fr).min()))


def segment_measures(bodies, slope):
    out = {}
    for tag, accs in (('static', (0.0,)), ('brake', (mech.A_BRAKE, -mech.A_BRAKE))):
        for k in MEASURES:
            out[f'{k}_{tag}'] = np.inf
        for b in bodies:
            for a in accs:
                r = tip_measures(b, slope, a)
                for k in MEASURES:
                    out[f'{k}_{tag}'] = min(out[f'{k}_{tag}'], r[k])
    return out


def _worker(args):
    from forge.crane_ac import rollout as RO
    from forge.crane_ac.validate import learn_rollouts as LR
    out = []
    for job, seed, segs in args:
        j = LR.sample_job(np.random.default_rng(int(seed)), int(seed))
        bodies = RO.cap_bodies(j)
        for k in segs:
            r = segment_measures(bodies, math.radians(j.route[k].slope))
            r['job'], r['seg'] = int(job), int(k)
            out.append(r)
    return out


def table(d, workers=5):
    """Tip measures for every row of the feasibility table d (job, seg, seed)."""
    import pandas as pd
    tasks = [(jb, g['seed'].iloc[0], list(g['seg'])) for jb, g in d.groupby('job')]
    chunks = [tasks[i::workers * 8] for i in range(workers * 8)]
    if workers > 1:
        from multiprocessing import get_context
        with get_context('fork').Pool(workers) as pool:
            res = pool.map(_worker, chunks)
    else:
        res = [_worker(c) for c in chunks]
    M = pd.DataFrame([r for rr in res for r in rr])
    return d.merge(M, on=['job', 'seg'], how='left', validate='one_to_one')


def _youden(x, y):
    """Threshold t (flag tip when x < t) maximising TPR - FPR on (x, y = tipped)."""
    qs = np.unique(np.quantile(x, np.linspace(0.001, 0.6, 300)))
    best, bt = -1.0, qs[0]
    for t in qs:
        f = x < t
        j = f[y].mean() - f[~y].mean()
        if j > best:
            best, bt = j, t
    return bt


def evaluate(d, folds=5):
    """Held-out (by job) separation of tip / no-tip for each measure; lines of text."""
    from forge.learn.feasibility import auc
    lines = ['\n== tip-over measures vs observed tipping (lead request; Papadopoulos & Rey 1996)']
    fold = d['job'].to_numpy() % folds
    yt = (d['fail'] == 'tip').to_numpy()
    sets = (('all reached', np.ones(len(d), bool)), ('no gap', (d['gap'] <= 0).to_numpy()),
            ('mission envelope', d['env'].to_numpy()))
    cols = [f'{k}_{t}' for t in ('static', 'brake') for k in MEASURES]
    for lab, q in sets:
        y = yt[q]
        lines.append(f'[{lab}] n {q.sum()}, tipped {y.sum()} ({y.mean():.3%})')
        lines.append('  measure        AUC    held-out @Youden thr (tuned per fold): thr(median)  flagged  TPR    FPR    '
                     'precision')
        for c in cols:
            x = d[c].to_numpy(float)[q]
            fq = fold[q]
            flag = np.zeros(len(x), bool)
            thr = []
            for k in range(folds):
                t = _youden(x[fq != k], y[fq != k])
                thr.append(t)
                flag[fq == k] = x[fq == k] < t
            lines.append(f'  {c:13s} {auc(~y, x):.3f}   {np.median(thr):10.4f}  {flag.mean():.3f}  {flag[y].mean():.3f}  '
                         f'{flag[~y].mean():.3f}  {y[flag].mean() if flag.any() else float("nan"):.3f}')
        # current rule
        cur = d['dist_brake'].to_numpy(float)[q] < mech.TIP_MARGIN
        lines.append(f'  current TIP_MARGIN {mech.TIP_MARGIN} m on dist_brake: flagged {cur.mean():.3f}  TPR '
                     f'{cur[y].mean():.3f}  FPR {cur[~y].mean():.3f}  precision {y[cur].mean() if cur.any() else 0:.3f}')
        # matched flag rate: each measure flags the same share as the current rule
        share = cur.mean()
        msg = []
        for c in ('dist_brake', 'angle_brake', 'alpha_brake', 'beta_brake'):
            x = d[c].to_numpy(float)[q]
            t = np.quantile(x, share)
            f = x <= t
            msg.append(f'{c} TPR {f[y].mean():.3f} (thr {t:.4f})')
        lines.append(f'  at the current rule\'s flag share {share:.3f}: ' + '; '.join(msg))
    # tips the statics cannot see: by slope transition and speed
    s = d[(d['dist_brake'] >= mech.TIP_MARGIN)]
    yt2 = (s['fail'] == 'tip')
    lines.append('  tips with dist_brake >= TIP_MARGIN (statics say safe): '
                 f'{int(yt2.sum())} of {int((d["fail"] == "tip").sum())}; tip rate by |slope - prev_slope| and gap:')
    tr = (s['slope'] - s['prev_slope']).abs()
    for lo, hi in ((0, 2), (2, 8), (8, 15), (15, 41)):
        qq = (tr >= lo) & (tr < hi)
        for g, gq in (('no gap', s['gap'] <= 0), ('gap', s['gap'] > 0)):
            z = qq & gq
            if z.sum():
                lines.append(f'    transition [{lo}, {hi}) deg, {g:6s}: n {int(z.sum()):6d} tip {yt2[z].mean():.4f}')
    return lines


def main(argv):
    from forge.learn import feasibility as FE
    csv = next((a for a in argv if a.endswith('.csv')), os.path.join(FE.OUT, 'rollouts.csv'))
    workers = int(argv[argv.index('--workers') + 1]) if '--workers' in argv else 5
    d = FE.build_table(csv, workers)
    d = table(d, workers)
    txt = '\n'.join(evaluate(d)) + '\n'
    with open(os.path.join(FE.OUT, 'tipover_report.txt'), 'w') as f:
        f.write(txt)
    print(txt)


if __name__ == '__main__':
    main(sys.argv[1:])
