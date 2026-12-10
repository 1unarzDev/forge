"""Dataset for the embodiment-value residual: ~50k sampled jobs through forge.crane_ac.rollout, one row per
(job, segment) with job features, segment features, forge/cap's prediction, the observed outcome and the drawn unit
variance (uv_* columns: what self-test could measure).  Writes results/learn/rollouts.parquet (csv if pyarrow is
missing) and results/learn/divergence.csv (prediction vs observation by feature).

Sampling: bodies of 1-8 catalogue-v2 bases (rows along x or y, blocks, L-shapes, random polyominoes; base types
mostly Bm312, some Bm435 / Bm117 / mixed), attachments on 20 % of cells, 0-2 items with 0-80 kg in total at
continuous positions, 20 % coalitions (two bodies in tandem under a 5-80 kg plank); routes of 1-3 segments (0.6-2 m,
slope -20..20 deg with 65 % climbs, surface mu 0.25-0.75, a 0.02-0.6 m gap on 35 % of segments), commanded speed
0.15-1 m/s.  Boundary weighting: a candidate is kept with probability 0.2 + 0.8 exp(-d^2 / 2), d = its smallest
normalised distance to a forge/cap limit (traction / stall ratio 1 +- 0.15, tip margin TIP_MARGIN +- 0.03 m static
or braking, commanded speed at the line speed +- 15 %, gap width at the gap_ok limit +- 0.08 m).

    TMPDIR=~/forge/.tmp PYTHONPATH=. python -m forge.crane_ac.validate.learn_rollouts [N] [--summary-only]
"""
import math
import os
import sys
import time

import numpy as np

from forge.cap import mech
from forge.cap.body import Body, Item
from forge.crane_ac import rollout as RO

OUT_DIR = os.environ.get('LEARN_OUT') or os.path.join(os.path.dirname(__file__), '..', '..', '..', 'results', 'learn')
N_JOBS = 50000
WORKERS = int(os.environ.get('LEARN_WORKERS', 7))
BLOCK = 2048
ATTS = ('deck', 'lifter', 'camera', 'light', 'pack', 'gripper')


# --------------------------------------------------------------------------------------------- sampling
def _polyomino(rng, n):
    cells = {(0, 0)}
    while len(cells) < n:
        i, j = list(cells)[rng.integers(len(cells))]
        di, dj = ((1, 0), (-1, 0), (0, 1), (0, -1))[rng.integers(4)]
        cells.add((i + di, j + dj))
    mi, mj = min(c[0] for c in cells), min(c[1] for c in cells)
    return sorted((i - mi, j - mj) for i, j in cells)


def _shape(rng, n):
    opts = ['row_x', 'row_y']
    fac = [(a, n // a) for a in range(2, n) if n % a == 0]
    if fac:
        opts.append('block')
    if n >= 3:
        opts.append('L')
    if n >= 4:
        opts.append('poly')
    kind = opts[rng.integers(len(opts))]
    if kind == 'row_x':
        cells = [(k, 0) for k in range(n)]
    elif kind == 'row_y':
        cells = [(0, k) for k in range(n)]
    elif kind == 'block':
        a, b = fac[rng.integers(len(fac))]
        cells = [(i, j) for i in range(a) for j in range(b)]
    elif kind == 'L':
        a = rng.integers(2, n) if n > 2 else 2
        cells = [(k, 0) for k in range(a)] + [(0, k) for k in range(1, n - a + 1)]
        if rng.random() < 0.5:
            cells = [(j, i) for i, j in cells]
    else:
        cells = _polyomino(rng, n)
    return kind, cells


def _types(rng, cells):
    u = rng.random()
    if u < 0.7:
        return {c: 'Bm312' for c in cells}
    if u < 0.85:
        k = ('Bm435', 'Bm117')[rng.integers(2)]
        return {c: k for c in cells}
    return {c: ('Bm312', 'Bm435', 'Bm117')[rng.integers(3)] for c in cells}


def _items(rng, body, total):
    if total <= 0:
        return []
    lx, ly, _ = body.extent()
    c = body.centroid()
    n = 1 if rng.random() < 0.7 else 2
    shares = rng.dirichlet(np.ones(n)) if n > 1 else [1.0]
    out = []
    for s in shares:
        pos = (c[0] + rng.uniform(-0.45, 0.45) * lx, c[1] + rng.uniform(-0.45, 0.45) * ly)
        out.append(Item(float(total * s), None, float(rng.uniform(0.05, 0.3)), length=float(rng.uniform(0.2, 0.8)),
                        width=float(rng.uniform(0.15, 0.4)), pos=pos))
    return out


def sample_job(rng, seed):
    meta = {}
    if rng.random() < 0.2:
        bodies = []
        for _ in range(2):
            n = int(rng.integers(1, 4))
            cells = [(k, 0) for k in range(n)] if rng.random() < 0.7 else [(0, k) for k in range(n)]
            bodies.append(Body(_types(rng, cells)))
        spacing = float(rng.uniform(0.1, 0.6))
        job = RO.Job(bodies, [], 0.5, spacing=spacing, seed=seed, meta=dict(shape='coalition'))
        origin, _ = RO.layout(job)
        cx = [origin[k][0] + bodies[k].centroid()[0] for k in range(2)]
        dist = abs(cx[0] - cx[1])
        L = dist + float(rng.uniform(0.2, 0.7))
        off = float(rng.uniform(-0.15, 0.15))
        job.plank = RO.Plank(float(rng.uniform(5.0, 80.0)), L, off)
        ok = True
        _, (x0, x1) = RO.plank_geometry(job, origin)
        for k, b in enumerate(bodies):
            lo, hi, _, _ = RO._footprint(b)
            if min(hi + origin[k][0], x1) - max(lo + origin[k][0], x0) < 0.1:
                ok = False
        if not ok:
            job.plank.offset = 0.0
        total_len = (max(RO._footprint(b)[1] + origin[k][0] for k, b in enumerate(bodies))
                     - min(RO._footprint(b)[0] + origin[k][0] for k, b in enumerate(bodies)))
    else:
        n = int(rng.integers(1, 9))
        kind, cells = _shape(rng, n)
        body = Body(_types(rng, cells))
        for c in cells:
            if rng.random() < 0.2:
                body.attach[c] = [ATTS[rng.integers(len(ATTS))]]
        total = 0.0 if rng.random() < 0.15 else float(rng.uniform(0.0, 80.0))
        body.items = _items(rng, body, total)
        job = RO.Job([body], [], 0.5, seed=seed, meta=dict(shape=kind))
        total_len = body.extent()[0]
    nseg = int(rng.integers(1, 4))
    segs = []
    for k in range(nseg):
        u = rng.random()
        slope = 0.0 if u < 0.15 else (float(rng.uniform(0, 20)) if u < 0.8 else float(rng.uniform(-20, 0)))
        s = RO.Segment(float(rng.uniform(0.6, 2.0)), slope, float(rng.uniform(0.25, 0.75)))
        if rng.random() < 0.35:
            s.gap = float(rng.uniform(0.02, 0.6))
            lead = (total_len / 2 + 0.15) if k == 0 else 0.15
            need = lead + s.gap + total_len + 0.2
            s.length = max(s.length, need + 0.1)
            s.gap_at = float(rng.uniform(lead, s.length - s.gap - total_len - 0.2)) / s.length
        segs.append(s)
    job.route = segs
    job.v_cmd = float(rng.uniform(0.15, 1.0))
    RO.draw_variance(job)
    return job


def _gap_limit(bodies, npos=40):
    lo, hi = 0.0, 0.8
    if not all(mech.gap_ok(b, lo + 1e-3, n_pos=npos) for b in bodies):
        return 0.0
    if all(mech.gap_ok(b, hi, n_pos=npos) for b in bodies):
        return hi
    for _ in range(7):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if all(mech.gap_ok(b, m, n_pos=npos) for b in bodies) else (lo, m)
    return 0.5 * (lo + hi)


def boundary_distance(job, pr):
    bodies = RO.cap_bodies(job)
    d = []
    glim = None
    for s, a in zip(job.route, pr):
        d += [abs(a['pred_traction_ratio'] - 1) / 0.15, abs(a['pred_stall_ratio'] - 1) / 0.15,
              abs(a['pred_tip'] - mech.TIP_MARGIN) / 0.03, abs(a['pred_tip_brake'] - mech.TIP_MARGIN) / 0.03]
        if a['pred_face_u_brake'] > 0:
            d.append(abs(a['pred_face_u_brake'] - mech.FACE_LOAD_FRAC) / 0.15)
        if a['pred_vline'] > 0:
            d.append(abs(job.v_cmd / a['pred_vline'] - 1) / 0.15)
        if s.gap > 0:
            glim = _gap_limit(bodies) if glim is None else glim
            d.append(abs(s.gap - glim) / 0.08)
    return min(d)


def _worker(args):
    wid, n_want, seed0 = args
    rng = np.random.default_rng(seed0)
    out = []
    k = 0
    tried = 0
    while len(out) < n_want:
        seed = seed0 * 1000003 + k
        k += 1
        job = sample_job(np.random.default_rng(seed), seed)          # reproducible from its seed alone
        tried += 1
        pr = RO.predict(job, gap_npos=40)
        d = boundary_distance(job, pr)
        if rng.random() < 0.2 + 0.8 * math.exp(-0.5 * d * d):
            job.meta['boundary_d'] = float(d)
            out.append((job, RO.predict(job, gap_npos=200)))
    return out, tried


def sample(n, workers=WORKERS, seed=20261206):
    from multiprocessing import get_context
    per = [n // workers + (1 if i < n % workers else 0) for i in range(workers)]
    with get_context('fork').Pool(workers) as pool:
        res = pool.map(_worker, [(i, per[i], seed + i) for i in range(workers)])
    jobs = [jp for r, _ in res for jp in r]
    tried = sum(t for _, t in res)
    return jobs, tried


# --------------------------------------------------------------------------------------------- dataset
def _block_key(job, pr):
    """Blocks of similar model size and similar simulated duration (a block runs as long as its slowest job)."""
    n = sum(b.n_bases for b in job.bodies)
    size = 3 if job.plank is not None else (0 if n <= 2 else (1 if n <= 4 else 2))
    dur = math.sqrt(2 * (job.v_cmd ** 2 / (2 * RO.A_RAMP) + 0.3) / RO.A_RAMP)
    for s, a in zip(job.route, pr):
        if a['pred_v'] <= 0:
            dur += 3.0
            break
        dur += s.length / a['pred_v']
    return (size, dur)


def generate(n=N_JOBS, block=BLOCK, log=print):
    """Sample n jobs, simulate them block by block and write the dataset.  Each finished block is saved under
    OUT_DIR/parts_<n>_<block>/ at once, so an interrupted run resumes where it stopped (sampling is seeded, so the
    same n gives the same jobs) and the full table exists in memory only at the final concatenation."""
    import pandas as pd
    os.makedirs(OUT_DIR, exist_ok=True)
    pdir = os.path.join(OUT_DIR, f'parts_{n}_{block}')
    os.makedirs(pdir, exist_ok=True)
    t0 = time.time()
    jp, tried = sample(n)
    log(f'sampled {len(jp)} jobs from {tried} candidates in {time.time() - t0:.0f} s')
    for i, (j, _) in enumerate(jp):
        j.meta['job_id'] = i
    order = sorted(range(len(jp)), key=lambda i: _block_key(*jp[i]))
    nb = math.ceil(len(order) / block)
    files = []
    for k, b0 in enumerate(range(0, len(order), block)):
        fp = os.path.join(pdir, f'block_{k:03d}.csv')
        files.append(fp)
        if os.path.exists(fp):
            log(f'block {k + 1}/{nb}: done earlier')
            continue
        idx = order[b0:b0 + block]
        t1 = time.time()
        rows = RO.run([jp[i][0] for i in idx], batch=block, preds=[jp[i][1] for i in idx], ids=idx)
        for r, i in zip(rows, [i for i in idx for _ in jp[i][0].route]):
            r['boundary_d'] = jp[i][0].meta['boundary_d']
        pd.DataFrame(rows).to_csv(fp + '.tmp', index=False)
        os.replace(fp + '.tmp', fp)
        del rows
        log(f'block {k + 1}/{nb}: {len(idx)} jobs, {time.time() - t1:.0f} s (total {time.time() - t0:.0f} s)')
    del jp
    df = pd.concat([pd.read_csv(fp) for fp in files], ignore_index=True)
    return write(df)


def write(df):
    os.makedirs(OUT_DIR, exist_ok=True)
    try:
        import pyarrow  # noqa: F401
        path = os.path.join(OUT_DIR, 'rollouts.parquet')
        df.to_parquet(path, index=False)
    except ImportError:
        path = os.path.join(OUT_DIR, 'rollouts.csv')
        df.to_csv(path, index=False)
    return path, df


def load():
    import pandas as pd
    for nm in ('rollouts.parquet', 'rollouts.csv'):
        p = os.path.join(OUT_DIR, nm)
        if os.path.exists(p):
            return pd.read_parquet(p) if nm.endswith('parquet') else pd.read_csv(p, keep_default_na=True)
    raise FileNotFoundError(OUT_DIR)


# --------------------------------------------------------------------------------------------- divergence
def divergence(df):
    """Prediction vs observation by feature bin: log time ratio and log energy ratio on segments both completed
    and predicted feasible, and the outcome confusion (predicted feasible, observed failure and vice versa)."""
    import pandas as pd
    d = df.copy()
    d['obs_fail'] = d['obs_fail'].fillna('').astype(str)
    d['job_fail'] = d['job_fail'].fillna('').astype(str)
    reached = d['obs_reached'].astype(bool)
    d = d[reached].copy()
    d['obs_ok'] = d['obs_ok'].astype(bool)
    d['pred_ok'] = d['pred_ok'].astype(bool)
    both = d['obs_completed'].astype(bool) & (d['obs_fail'] == '') & d['pred_ok'] & np.isfinite(d['pred_time'])
    d['lt'] = np.where(both, np.log(d['obs_time'] / d['pred_time']), np.nan)
    d['le'] = np.where(both, np.log(d['obs_energy'] / d['pred_energy']), np.nan)
    bins = {
        'n_bases': [0, 1, 2, 4, 8, 16], 'payload': [-1, 0.1, 20, 40, 60, 90], 'slope': [-21, -5, 2, 8, 14, 21],
        'mu': [0.2, 0.35, 0.5, 0.65, 0.8], 'gap': [-0.01, 0.001, 0.15, 0.3, 0.45, 0.61],
        'v_cmd': [0.1, 0.3, 0.5, 0.75, 1.01], 'uv_n_worn': [-1, 0, 1, 3, 100], 'uv_mu_off_min': [-0.4, -0.2, -0.1, 0, 0.11],
        'uv_tau_min': [0.5, 0.75, 0.9, 1.0, 1.1], 'item_z': [-0.01, 0.001, 0.1, 0.2, 0.31],
        'pred_tip': [-1, 0.0, 0.02, 0.05, 0.1, 1], 'pred_traction_ratio': [0, 0.5, 0.85, 1.0, 1.15, 10],
        'pred_stall_ratio': [0, 0.5, 0.85, 1.0, 1.15, 10], 'boundary_d': [0, 0.5, 1, 2, 4, 1e9],
        'pred_face_u_brake': [-0.01, 0.001, 0.5, 0.85, 1.0, 1.15, 1e9],
    }
    out = []
    for feat, edges in list(bins.items()) + [('coalition', None), ('shape', None)]:
        key = d[feat] if edges is None else pd.cut(d[feat], edges)
        for b, g in d.groupby(key, observed=True):
            n = len(g)
            if n == 0:
                continue
            po, oo = g['pred_ok'], g['obs_ok']
            out.append(dict(feature=feat, bin=str(b), n=n,
                            log_time_ratio_mean=g['lt'].mean(), log_time_ratio_sd=g['lt'].std(),
                            log_energy_ratio_mean=g['le'].mean(), log_energy_ratio_sd=g['le'].std(),
                            pred_ok_obs_fail=float((po & ~oo).sum() / max(po.sum(), 1)),
                            pred_ok_obs_term=float((po & (g['obs_fail'] != '')).sum() / max(po.sum(), 1)),
                            pred_fail_obs_ok=float((~po & oo).sum() / max((~po).sum(), 1)),
                            agree=float((po == oo).mean()),
                            latch_break=float(g['obs_latch_break'].astype(bool).mean()),
                            fail_modes=';'.join(f'{k}:{v}' for k, v in g['obs_fail'][g['obs_fail'] != ''].value_counts()
                                                .items())))
    return pd.DataFrame(out)


def summary(df, log=print):
    """Divergence table (divergence.csv) and a plain-text first read of it (summary.txt) next to the dataset."""
    dv = divergence(df)
    dv.to_csv(os.path.join(OUT_DIR, 'divergence.csv'), index=False)
    lines = []
    out = lambda s: (lines.append(s), log(s))
    d = df[df['obs_reached'].astype(bool)]
    po = d['pred_ok'].astype(bool)
    oo = d['obs_ok'].astype(bool)
    fail = d['obs_fail'].fillna('').astype(str)
    j = df.groupby('job').first()
    out(f'{df["job"].nunique()} jobs, {len(df)} segment rows, {len(d)} reached; outcome agreement '
        f'{(po == oo).mean():.3f}; predicted ok but failed {(po & ~oo).sum()}, predicted fail but ok {(~po & oo).sum()}')
    out(f'segment failures {fail[fail != ""].value_counts().to_dict()}; jobs with a latch break '
        f'{(j["job_latch_break_seg"] >= 0).mean():.3f}')
    c = d[d['obs_completed'].astype(bool) & po & (fail == '')]
    for k in ('time', 'energy'):
        r = c[f'obs_{k}'] / c[f'pred_{k}']
        out(f'obs/pred {k} on completed predicted-ok segments: median {r.median():.3f}, '
            f'IQR {r.quantile(0.25):.3f}-{r.quantile(0.75):.3f}')
    cols = ['feature', 'bin', 'n', 'log_time_ratio_mean', 'log_energy_ratio_mean', 'pred_ok_obs_fail',
            'pred_ok_obs_term', 'pred_fail_obs_ok', 'latch_break', 'fail_modes']
    big = dv[dv['n'] >= 200]
    out('\n(pred_ok_obs_fail counts a latch break as a failure; pred_ok_obs_term counts only terminal failures)')
    out('bins with the largest outcome disagreement (terminal failures):')
    top = big.assign(score=big[['pred_ok_obs_term', 'pred_fail_obs_ok']].max(axis=1)).sort_values('score',
                                                                                                    ascending=False)
    out(top.head(12)[cols].round(3).to_string(index=False))
    for k in ('time', 'energy'):
        out(f'\nbins with the largest |mean log {k} ratio| (completed, predicted-ok segments):')
        s = big.reindex(big[f'log_{k}_ratio_mean'].abs().sort_values(ascending=False).index)
        out(s.head(8)[cols[:5]].round(3).to_string(index=False))
    if 'pred_faces_ok' in df:
        pf = d['pred_faces_ok'].astype(bool)
        lb = d['obs_latch_break'].astype(bool)
        out(f'latch break vs mech.faces_ok: predicted break {(~pf).sum()} (observed {(~pf & lb).sum()}), predicted '
            f'hold {pf.sum()} (observed break {(pf & lb).sum()})')
    out('\nlatch-break rate by bin:')
    out(big.sort_values('latch_break', ascending=False).head(8)[['feature', 'bin', 'n', 'latch_break']].round(3)
        .to_string(index=False))
    with open(os.path.join(OUT_DIR, 'summary.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return dv


if __name__ == '__main__':
    if '--summary-only' in sys.argv:
        summary(load())
    else:
        n = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else N_JOBS
        flog = lambda m: print(m, flush=True)
        path, df = generate(n, log=flog)
        flog(f'wrote {path} {len(df)}')
        summary(df, log=flog)
