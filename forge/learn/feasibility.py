"""Feasibility residual on the capability layer (owner #24: "understand what it can do, recognize what it cannot do
... learn from the difference between predicted and observed execution").

forge/cap says from statics whether a body can traverse a segment and how fast. The 50k CRANE-AC cap-vs-physics
rollouts (results/learn/rollouts.csv, forge/crane_ac/validate/learn_rollouts.py) say how often it is right. This
module turns that dataset into:
  * P(segment completes | planning-time features): a monotone additive logistic model (`GAM`: piecewise-linear
    ramps per feature, sign-constrained where physics fixes the direction) on the margins the cap layer computes
    (traction incl. the ramp acceleration, absolute friction margin, stall, continuous rating, tip, gap) plus body and
    terrain descriptors. "Completes" = the body crosses the segment without stall, tip, wheel drop or item slide.
  * a time and energy correction factor for completed segments (same basis, unconstrained, on log(obs/pred));
  * P(latch break) per segment (obs_latch_u > 1) from the face utilisation, payload and body (checks
    mech.FACE_LOAD_FRAC);
  * an executor hook (`Hook`, used by forge.exec.fleet.Router): an edge with P(success) < p_min is infeasible and its
    time is scaled by the learned factor. Off by default (feasibility=None leaves the executor bit-identical).

Train/serve parity: every feature comes from cap_features(), the function the hook calls. Training regenerates each
job's bodies from its seed (learn_rollouts.sample_job is reproducible from the seed alone; checked against the stored
pred_* columns), so no obs_* column ever enters a model. uv_* (the unit's drawn truth: tread mu offset, actuator
derate) enters only the separate "self-test" variant (what a planner that self-tests its units would know).

Splits are by job (FOLDS folds on job id; a second check holds out the last 10k job ids), never by row.
Baselines: pred_ok / the drive part of it as is, and two families of margin rules tuned per fold on the training jobs
(traction ratio, stall ratio, slope cap, braking tip margin; or absolute friction margin, stall, tip).

    TMPDIR=.tmp PYTHONPATH=. python -m forge.learn.feasibility [path/to/rollouts.csv] [--workers 5]
writes results/learn/feasibility_report.txt and results/learn/feasibility_model.json.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata

from forge.cap import mech
from forge.spec.catalog_v2 import BASES, G

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'results', 'learn')
MODEL_PATH = os.path.join(OUT, 'feasibility_model.json')
FOLDS = 5
TRAINED_BASES = ('Bm312', 'Bm435', 'Bm117')       # base families present in the 50k set (no Bbig)
N_MAX_TRAINED = 8                                 # largest body in the set (bases)

# mission envelope (forge/mission/world.py generate + forge/exec/fleet.py): surfaces from world.MU, slopes up to the
# 15 deg rubble ramp (wet ramp 5-12 deg, both directions), gaps 0.1-0.45 m on the flat, rows along x / 2-wide blocks /
# two-row coalitions under a rigid item, only lifter and camera mounted
ENV_SLOPE = 15.0
ENV_MU_TOL = 0.05
ENV_GAP = 0.45
ENV_SHAPES = ('row_x', 'block', 'coalition')


# ============================================================================================ planning-time features
def _family(key):
    return key.split('~')[0]                      # faults-layer unit variants are 'Bm312~p..u..m..'


def cap_features(bodies, slope, mu, gap=0.0, v_cmd=None, drawbar=0.0, gap_ok=None, coalition=None):
    """Planning-time features of one segment for the bodies forge/cap reasons about (one body, or each coalition
    carrier with its load share). slope in rad (climb positive), mu the surface mu (world.MU convention), v_cmd the
    commanded speed (None: the executor's choice, the sustained line speed capped at V_OPS)."""
    A = mech.A_BRAKE
    th = float(slope)
    s, c = math.sin(th), math.cos(th)
    agg = dict(trac=-np.inf, trac_acc=-np.inf, stall=-np.inf, stall_acc=-np.inf, cont=-np.inf, vline=np.inf,
               tip=np.inf, tip_brake=np.inf, face_u=0.0, face_u_brake=0.0)
    n = n117 = n435 = 0
    mass = payload = 0.0
    com_z = height = len_x = len_y = 0.0
    n_att = 0
    for b in bodies:
        M = b.mass
        W = M * G
        cap = mech.traction_cap(b, th, mu=mu)
        capw = max(cap / W, 1e-9)
        up = s + drawbar / W + A / G               # accelerate forward (up the grade) at the planned A_BRAKE
        dn = -s - drawbar / W + A / G              # brake forward (down the grade)
        wh = [(BASES[k].motor, BASES[k].wheel) for _, _, k in b.wheel_contacts()]
        fst = sum(m.tau_stall / w.radius for m, w in wh)
        fco = sum(m.tau_cont / w.radius for m, w in wh)
        F0 = mech.required_force(b, th, 0.0, drawbar=drawbar)
        terms = dict(trac=(W * s + drawbar) / max(cap, 1e-9), trac_acc=max(up, dn) / capw,
                     stall=F0 / fst, stall_acc=max(F0 + M * A, M * A - F0) / fst, cont=F0 / fco,
                     vline=mech.speed(b, th, mu=mu, sustained=False, faces=False, drawbar=drawbar),
                     tip=mech.tip_margin(b, th),
                     tip_brake=min(mech.tip_margin(b, th, (1, 0), -A), mech.tip_margin(b, th, (1, 0), A)),
                     face_u=mech.face_u(b, th, (1, 0), 0.0), face_u_brake=mech.face_u(b, th, (1, 0)))
        for k, v in terms.items():
            agg[k] = min(agg[k], v) if k in ('vline', 'tip', 'tip_brake') else max(agg[k], v)
        keys = [_family(k) for k in b.cells.values()]
        n += len(keys)
        n117 += keys.count('Bm117')
        n435 += keys.count('Bm435')
        mass += M
        payload += sum(it.mass for it in b.items)
        com_z = max(com_z, float(b.com()[2]))
        lx, ly, h = b.extent()
        height, len_x, len_y = max(height, h), max(len_x, lx), max(len_y, ly)
        n_att += sum(len(a) for a in b.attach.values())
    vline = agg['vline']
    if v_cmd is None:
        v_cmd = min(mech.V_OPS, vline)
    if gap > 0 and gap_ok is None:
        gap_ok = all(mech.gap_ok(b, gap, faces=False) for b in bodies)
    f = dict(agg)
    f.update(slope=math.degrees(th), mu=float(mu), gap=float(gap), gap_ok=float(True if gap <= 0 else bool(gap_ok)),
             gap_len=float(gap) / max(len_x, 1e-9), v=min(v_cmd, vline) if vline > 0 else 0.0,
             v_ratio=min(v_cmd / vline, 5.0) if vline > 0 else 5.0,
             mu_margin=float(mu) * (1.0 - agg['trac_acc']), n_bases=float(n), share_117=n117 / max(n, 1),
             share_435=n435 / max(n, 1), mass=mass, payload_frac=payload / max(mass, 1e-9), com_z=com_z,
             height=height, len_x=len_x, len_y=len_y, n_att=float(n_att),
             coalition=float(len(bodies) > 1 if coalition is None else bool(coalition)))
    f['face_u'] = min(f['face_u'], 5.0)
    f['face_u_brake'] = min(f['face_u_brake'], 5.0)
    return f


def selftest_features(f, uv):
    """Self-test variant: add the unit truths (tread mu offset mean / worst, actuator torque factor mean / worst) and
    the margins recomputed at the true friction and torque (rollout harness: ground mu = surface mu + offset)."""
    g = dict(f)
    g.update(uv)
    g['mu_margin_true'] = f['mu'] + uv['uv_mu_off_mean'] - f['mu'] * f['trac_acc']
    g['stall_true'] = f['stall_acc'] / max(uv['uv_tau_mean'], 1e-6)
    return g


TERM_SPEC = (('trac_acc', -1), ('mu_margin', +1), ('stall_acc', -1), ('cont', -1), ('v_ratio', 0), ('tip', +1),
             ('tip_brake', +1), ('gap', -1), ('gap_ok', +1), ('gap_len', -1), ('slope', 0), ('mu', 0),
             ('n_bases', 0), ('payload_frac', 0), ('com_z', -1), ('coalition', 0), ('share_117', 0),
             ('share_435', 0), ('len_x', 0), ('len_y', 0), ('n_att', 0))
SELFTEST_SPEC = TERM_SPEC + (('uv_mu_off_mean', +1), ('uv_mu_off_min', +1), ('uv_tau_mean', +1), ('uv_tau_min', +1),
                             ('mu_margin_true', +1), ('stall_true', -1))
# wear-model-portable variant: the friction margins at the true tread mu replace the nominal ones (and mu itself), so
# the harness's wear distribution is an input at planning time, not baked into the coefficients
PORTABLE_SPEC = tuple(s for s in TERM_SPEC if s[0] not in ('trac_acc', 'mu_margin', 'mu')) + (
    ('trac_true', -1), ('mu_margin_true', +1), ('stall_true', -1))
TIME_SPEC = tuple((k, 0) for k, _ in TERM_SPEC if k not in ('gap_ok',)) + (('v', 0),)
LATCH_SPEC = (('face_u_brake', +1), ('face_u', +1), ('payload_frac', 0), ('com_z', 0), ('n_bases', 0),
              ('coalition', 0), ('slope', 0), ('mu', 0), ('v', 0), ('gap', 0), ('len_x', 0), ('len_y', 0),
              ('share_117', 0), ('share_435', 0), ('n_att', 0))


def expected_wear(mode, mu):
    """(mean tread mu offset, mean actuator torque factor) a planner expects for nominal units.
    'harness': the rollout harness's model, absolute offset U(-0.1, 0.1) - U(0, 0.25) -> -0.125 at any surface.
    'faults':  forge/exec/faults.py's model, relative: spread mean 0, wear share U(0, 1) x 0.25 / 0.9 -> mu x -0.139.
    Torque: 10 % of gearmotors worn by 25 % -> 0.975 (both)."""
    from forge.spec import catalog_v1 as v1
    uv = v1.UnitVariance()
    tau = 1.0 - uv.worn_share * uv.worn_derate
    if mode == 'harness':
        return -0.5 * uv.tread_wear_max, tau
    if mode == 'faults':
        return -mu * 0.5 * uv.tread_wear_max / 0.9, tau
    if mode in (None, 'none'):
        return 0.0, 1.0
    raise ValueError(mode)


# ============================================================================================ models
def _sig(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


class GAM:
    """Additive model on piecewise-linear ramps between per-feature quantile knots: f_j(x) = sum_i b_ji ramp_i(x),
    ramp_i = clip((x - k_i) / (k_{i+1} - k_i), 0, 1) (flat outside the knot range). Signs +1 / -1 constrain every
    b_ji >= 0 / <= 0, so f_j is monotone in that feature; 0 leaves it free. link 'logit' (log loss) or 'identity'
    (squared loss); L2 on b. Fit by L-BFGS-B."""

    def __init__(self, spec, link='logit', n_knots=8, l2=1e-4):
        self.spec, self.link, self.n_knots, self.l2 = tuple(spec), link, n_knots, l2
        self.knots, self.coef, self.b0 = None, None, 0.0

    def _set_knots(self, D):
        self.knots = []
        for f, _ in self.spec:
            x = np.asarray(D[f], float)
            k = np.unique(np.quantile(x[np.isfinite(x)], np.linspace(0, 1, self.n_knots)))
            if len(k) < 2:
                k = np.array([k[0], k[0] + 1.0])
            self.knots.append(k)

    def basis(self, D):
        cols = []
        for (f, _), k in zip(self.spec, self.knots):
            x = np.atleast_1d(np.asarray(D[f], float))
            x = np.nan_to_num(x, nan=k[0], posinf=k[-1], neginf=k[0])
            cols.append(np.clip((x[:, None] - k[None, :-1]) / np.diff(k)[None, :], 0.0, 1.0))
        return np.hstack(cols)

    def fit(self, D, y, w=None):
        self._set_knots(D)
        B = self.basis(D)
        y = np.asarray(y, float)
        w = np.ones(len(y)) if w is None else np.asarray(w, float)
        w = w / w.sum()
        bounds = [(None, None)]
        for (f, sg), k in zip(self.spec, self.knots):
            bounds += [(0.0, None) if sg > 0 else (None, 0.0) if sg < 0 else (None, None)] * (len(k) - 1)
        l2 = self.l2

        def obj(th):
            z = th[0] + B @ th[1:]
            if self.link == 'logit':
                loss = np.sum(w * (np.logaddexp(0.0, z) - y * z))
                r = w * (_sig(z) - y)
            else:
                e = z - y
                loss = 0.5 * np.sum(w * e * e)
                r = w * e
            g = np.concatenate([[r.sum()], B.T @ r + l2 * th[1:]])
            return loss + 0.5 * l2 * th[1:] @ th[1:], g
        th0 = np.zeros(B.shape[1] + 1)
        th0[0] = (math.log((y.mean() + 1e-6) / (1 - y.mean() + 1e-6)) if self.link == 'logit'
                  else float(np.sum(w * y)))
        res = minimize(obj, th0, jac=True, method='L-BFGS-B', bounds=bounds, options=dict(maxiter=3000))
        self.b0, self.coef = float(res.x[0]), res.x[1:]
        return self

    def raw(self, D):
        return self.b0 + self.basis(D) @ self.coef

    def predict(self, D):
        z = self.raw(D)
        return _sig(z) if self.link == 'logit' else z

    def shape(self, f, grid):
        """Contribution of feature f on a grid (others held at their lowest knot)."""
        j = [s[0] for s in self.spec].index(f)
        k = self.knots[j]
        off = sum(len(kk) - 1 for kk in self.knots[:j])
        x = np.asarray(grid, float)
        R = np.clip((x[:, None] - k[None, :-1]) / np.diff(k)[None, :], 0.0, 1.0)
        return R @ self.coef[off:off + len(k) - 1]

    def to_dict(self):
        return dict(kind='gam', spec=[list(s) for s in self.spec], link=self.link, n_knots=self.n_knots, l2=self.l2,
                    knots=[k.tolist() for k in self.knots], coef=self.coef.tolist(), b0=self.b0)

    @classmethod
    def from_dict(cls, d):
        m = cls([tuple(s) for s in d['spec']], d['link'], d['n_knots'], d['l2'])
        m.knots = [np.asarray(k, float) for k in d['knots']]
        m.coef = np.asarray(d['coef'], float)
        m.b0 = float(d['b0'])
        return m


class GBM:
    """Small histogram gradient-boosted trees (log loss, Newton leaves, depth-limited, unconstrained): a capacity
    check on the GAM, not the deployed model."""

    def __init__(self, feats, n_trees=300, depth=4, lr=0.1, n_bins=32, min_hess=10.0, l2=1.0):
        self.feats, self.n_trees, self.depth, self.lr = list(feats), n_trees, depth, lr
        self.n_bins, self.min_hess, self.l2 = n_bins, min_hess, l2

    def _bin(self, D):
        X = np.column_stack([np.nan_to_num(np.asarray(D[f], float), posinf=1e9, neginf=-1e9) for f in self.feats])
        return np.column_stack([np.searchsorted(e, X[:, j], side='right') for j, e in enumerate(self.edges)])

    def fit(self, D, y):
        X = np.column_stack([np.nan_to_num(np.asarray(D[f], float), posinf=1e9, neginf=-1e9) for f in self.feats])
        self.edges = [np.unique(np.quantile(X[:, j], np.linspace(0, 1, self.n_bins + 1)[1:-1])) for j in
                      range(X.shape[1])]
        Xb = self._bin(D)
        nb = self.n_bins
        n = len(y)
        y = np.asarray(y, float)
        self.f0 = math.log((y.mean() + 1e-6) / (1 - y.mean() + 1e-6))
        F = np.full(n, self.f0)
        self.trees = []
        rows = np.arange(n)
        for _ in range(self.n_trees):
            p = _sig(F)
            g, h = p - y, np.maximum(p * (1 - p), 1e-6)
            node = np.zeros(n, int)
            levels = []
            for lev in range(self.depth):
                nn = 2 ** lev
                best = np.full(nn, 0.0)
                bf = np.zeros(nn, int)
                bt = np.full(nn, nb + 1)
                for j in range(Xb.shape[1]):
                    idx = node * (nb + 1) + Xb[:, j]
                    Gh = np.bincount(idx, g, nn * (nb + 1)).reshape(nn, nb + 1)
                    Hh = np.bincount(idx, h, nn * (nb + 1)).reshape(nn, nb + 1)
                    GL, HL = np.cumsum(Gh, 1), np.cumsum(Hh, 1)
                    Gt, Ht = GL[:, -1:], HL[:, -1:]
                    GR, HR = Gt - GL, Ht - HL
                    gain = GL ** 2 / (HL + self.l2) + GR ** 2 / (HR + self.l2) - Gt ** 2 / (Ht + self.l2)
                    gain[(HL < self.min_hess) | (HR < self.min_hess)] = 0.0
                    k = gain.argmax(1)
                    gk = gain[np.arange(nn), k]
                    upd = gk > best
                    best[upd], bf[upd], bt[upd] = gk[upd], j, k[upd]
                levels.append((bf.copy(), bt.copy()))
                node = node * 2 + (Xb[rows, bf[node]] > bt[node])
            nl = 2 ** self.depth
            Gs = np.bincount(node, g, nl)
            Hs = np.bincount(node, h, nl)
            leaf = -Gs / (Hs + self.l2)
            F += self.lr * leaf[node]
            self.trees.append((levels, leaf))
        return self

    def predict(self, D):
        Xb = self._bin(D)
        n = len(Xb)
        rows = np.arange(n)
        F = np.full(n, self.f0)
        for levels, leaf in self.trees:
            node = np.zeros(n, int)
            for bf, bt in levels:
                node = node * 2 + (Xb[rows, bf[node]] > bt[node])
            F += self.lr * leaf[node]
        return _sig(F)


# ============================================================================================ metrics
def auc(y, p):
    y = np.asarray(y, bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float('nan')
    r = rankdata(p)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def reliability(y, p, bins=10):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = np.linspace(0, 1, bins + 1)
    k = np.clip(np.digitize(p, e[1:-1]), 0, bins - 1)
    out = []
    ece = 0.0
    for i in range(bins):
        m = k == i
        if m.sum():
            out.append((e[i], e[i + 1], int(m.sum()), float(p[m].mean()), float(y[m].mean())))
            ece += m.sum() / len(y) * abs(p[m].mean() - y[m].mean())
    return out, float(ece)


def metrics(y, p, thr=0.5):
    """y: 1 = segment succeeded. p: P(success) (or a 0/1 verdict). At threshold thr: agreement, accept share,
    observed failure among accepted (the planner's exposure), feasible segments kept."""
    y = np.asarray(y, bool)
    p = np.asarray(p, float)
    a = p >= thr
    rel, ece = reliability(y, p)
    eps = 1e-6
    pc = np.clip(p, eps, 1 - eps)
    return dict(n=int(len(y)), base=float(y.mean()), auc=auc(y, p), brier=float(np.mean((p - y) ** 2)),
                logloss=float(-np.mean(y * np.log(pc) + (~y) * np.log(1 - pc))), ece=ece,
                agree=float((a == y).mean()), accept=float(a.mean()),
                fail_accepted=float((~y[a]).mean()) if a.any() else float('nan'),
                kept=float(a[y].mean()) if y.any() else float('nan'), rel=rel)


# ============================================================================================ margin rules
RULE_GRID_A = dict(r=np.round(np.arange(0.30, 1.001, 0.05), 3), s=np.round(np.arange(0.3, 1.001, 0.1), 3),
                   th=(4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 21.0), t=(0.0, 0.02, 0.04, 0.06))
RULE_GRID_B = dict(m=np.round(np.arange(-0.05, 0.401, 0.025), 3), s=np.round(np.arange(0.3, 1.001, 0.1), 3),
                   t=(0.0, 0.02, 0.04, 0.06))


def rule_a(T, r, s, th, t):
    """pred drive-ok and traction ratio <= r, stall ratio <= s, |slope| <= th, braking tip margin >= t."""
    return (T['pred_drive_ok'] & (T['pred_traction_ratio'] <= r) & (T['pred_stall_ratio'] <= s)
            & (np.abs(T['slope']) <= th) & (T['pred_tip_brake'] >= t))


def rule_b(T, m, s, t):
    """pred drive-ok and absolute friction margin mu (1 - trac_acc) >= m, stall_acc <= s, braking tip >= t."""
    return T['pred_drive_ok'] & (T['mu_margin'] >= m) & (T['stall_acc'] <= s) & (T['tip_brake'] >= t)


RULE_COLS = ('pred_drive_ok', 'pred_traction_ratio', 'pred_stall_ratio', 'slope', 'pred_tip_brake', 'mu_margin',
             'stall_acc', 'tip_brake')


def _arrays(T):
    return {k: np.asarray(T[k]) for k in RULE_COLS}


def tune_rule(T, y, fam):
    """Grid search on the training rows for the highest agreement. Returns (params, train agreement)."""
    import itertools
    y = np.asarray(y, bool)
    T = _arrays(T)
    grid = RULE_GRID_A if fam == 'a' else RULE_GRID_B
    fn = rule_a if fam == 'a' else rule_b
    best, bp = -1.0, None
    keys = list(grid)
    for vals in itertools.product(*[grid[k] for k in keys]):
        a = np.asarray(fn(T, *vals), bool)
        acc = float((a == y).mean())
        if acc > best:
            best, bp = acc, dict(zip(keys, vals))
    return bp, best


def rule_prob(Ttr, ytr, Tte, fam, params):
    """A rule as a probability: training success rate among accepted / rejected rows (for Brier and calibration)."""
    fn = rule_a if fam == 'a' else rule_b
    atr = np.asarray(fn(_arrays(Ttr), **params), bool)
    ate = np.asarray(fn(_arrays(Tte), **params), bool)
    ytr = np.asarray(ytr, bool)
    p1 = ytr[atr].mean() if atr.any() else 1.0
    p0 = ytr[~atr].mean() if (~atr).any() else 0.0
    return np.where(ate, p1, p0), ate


# ============================================================================================ dataset
def _features_worker(args):
    from forge.crane_ac import rollout as RO
    from forge.crane_ac.validate import learn_rollouts as LR
    out = []
    for job, seed, segs in args:
        j = LR.sample_job(np.random.default_rng(int(seed)), int(seed))
        bodies = RO.cap_bodies(j)
        for k, gok in segs:
            s = j.route[k]
            f = cap_features(bodies, math.radians(s.slope), s.mu, s.gap, j.v_cmd, 0.0, bool(gok),
                             coalition=j.plank is not None)
            f['job'], f['seg'] = int(job), int(k)
            out.append(f)
    return out


def build_table(csv, workers=5, cache=True, log=print):
    """Reached segments of the rollout set with labels, baselines, regenerated planning-time features and the
    mission-envelope flag. Cached as a pickle in TMPDIR keyed by the csv's size and mtime."""
    import pandas as pd
    st = os.stat(csv)
    cp = os.path.join(os.environ.get('TMPDIR', '/tmp'), f'feas_table_{st.st_size}_{int(st.st_mtime)}.pkl')
    if cache and os.path.exists(cp):
        return relabel(pd.read_pickle(cp))
    t0 = time.time()
    d = pd.read_csv(csv)
    d['fail'] = d['obs_fail'].fillna('').astype(str)
    d['reached'] = d['obs_reached'].astype(bool)
    # harness attribution: a wheel drop at the gap of segment k+1 (gap 0.15 m into it) happens while the centroid is
    # still on k, so row k is "reached, not completed, no failure" and row k+1 is "not reached". Give the failure to
    # k+1 (its terrain caused it) and drop row k (its own outcome is unknown).
    orphan = d['reached'] & ~d['obs_completed'].astype(bool) & (d['fail'] == '')
    nxt = d.loc[orphan, ['job', 'seg', 'job_fail', 'job_fail_seg']]
    fix = nxt[nxt['job_fail_seg'] == nxt['seg'] + 1]
    key = pd.MultiIndex.from_frame(d[['job', 'seg']])
    tgt = pd.MultiIndex.from_arrays([fix['job'], fix['seg'] + 1])
    m = key.isin(tgt)
    d.loc[m, 'reached'] = True
    d.loc[m, 'fail'] = d.loc[m, 'job_fail'].astype(str)
    d.loc[m, 'obs_completed'] = False
    n_orphan, n_fixed = int(orphan.sum()), int(m.sum())
    d = d[d['reached'] & ~orphan].copy()
    d['y_term'] = d['obs_completed'].astype(bool) & (d['fail'] == '')
    d['y_latch'] = d['obs_latch_u'] > 1.0
    d['y_ok'] = d['y_term'] & ~d['y_latch']
    d['pred_ok'] = d['pred_ok'].astype(bool)
    d['pred_drive_ok'] = ((d['pred_v'] > 0) & d['pred_gap_ok'].astype(bool) & (d['pred_tip'] >= mech.TIP_MARGIN)
                          & d['pred_descent_ok'].astype(bool))
    jobs = d.groupby('job')
    tasks = [(jb, g['seed'].iloc[0], list(zip(g['seg'], g['pred_gap_ok'].astype(bool)))) for jb, g in jobs]
    chunks = [tasks[i::workers * 8] for i in range(workers * 8)]
    if workers > 1:
        from multiprocessing import get_context
        with get_context('fork').Pool(workers) as pool:
            res = pool.map(_features_worker, chunks)
    else:
        res = [_features_worker(c) for c in chunks]
    F = pd.DataFrame([r for rr in res for r in rr])
    F = F.rename(columns={'slope': 'slope_f', 'mu': 'mu_f', 'gap': 'gap_f'})
    d = d.drop(columns=[c for c in F.columns if c in d.columns and c not in ('job', 'seg')])   # cap_features' own
    d = d.merge(F, on=['job', 'seg'], how='left', validate='one_to_one')
    for a, b in (('trac', 'pred_traction_ratio'), ('stall', 'pred_stall_ratio'), ('tip', 'pred_tip'),
                 ('tip_brake', 'pred_tip_brake')):
        dev = float(np.nanmax(np.abs(d[a] - d[b])))
        if dev > 1e-6:
            raise AssertionError(f'regenerated {a} differs from the stored {b} by {dev}')
    fub = np.minimum(d['pred_face_u_brake'].astype(float), 5.0)
    if float(np.nanmax(np.abs(d['face_u_brake'] - fub))) > 1e-6:
        raise AssertionError('regenerated face_u_brake differs from the stored pred_face_u_brake')
    d = d.drop(columns=['slope_f', 'mu_f', 'gap_f'])
    d['env'] = in_envelope(d)
    d.attrs.update(n_orphan=n_orphan, n_fixed=n_fixed)
    if cache:
        d.to_pickle(cp)
    log(f'table: {len(d)} reached segments ({n_orphan} orphan rows dropped, {n_fixed} wheel drops reassigned), '
        f'{time.time() - t0:.0f} s')
    return relabel(d)


OVERSPEED = 1.25            # obs speed / commanded speed above which a completed segment was an uncontrolled slide


def relabel(d):
    """Harness gap: the rollouts have no overspeed / slide failure, so a body whose wheels cannot hold a descent slides
    down it and is scored as completed (median 2.1x the commanded speed where the cap's braking check said no). A
    completed descent (slope < -2 deg) faster than OVERSPEED x v_cmd becomes a failure 'overspeed'; other overspeed
    rows (momentum carried from a slide on the previous segment) are dropped as unknown."""
    d = d.copy()
    over = d['y_term'] & (d['obs_speed'] > OVERSPEED * d['v_cmd'])
    slide = over & (d['slope'] < -2.0)
    d.loc[slide, 'fail'] = 'overspeed'
    d.loc[slide, 'y_term'] = False
    d = d[~(over & ~slide)].copy()
    d['y_ok'] = d['y_term'] & ~d['y_latch']
    d.attrs.update(n_overspeed=int(slide.sum()), n_carry=int((over & ~slide).sum()))
    return d


def in_envelope(d):
    from forge.mission.world import MU
    mu_ok = np.zeros(len(d), bool)
    for v in MU.values():
        mu_ok |= np.abs(d['mu'].to_numpy() - v) <= ENV_MU_TOL
    no_side = (d[['n_deck', 'n_gripper', 'n_light', 'n_pack']].sum(axis=1) == 0).to_numpy()
    return ((np.abs(d['slope'].to_numpy()) <= ENV_SLOPE) & mu_ok & (d['gap'].to_numpy() <= ENV_GAP)
            & d['shape'].isin(ENV_SHAPES).to_numpy() & no_side)


def uv_columns(d):
    return {k: d[k] for k in ('uv_mu_off_mean', 'uv_mu_off_min', 'uv_tau_mean', 'uv_tau_min')}


def with_selftest(d, off=None, tau=None):
    """Add the true-friction / true-torque margins from the drawn unit truths (or from given expected values)."""
    e = d.copy()
    if off is not None:
        e['uv_mu_off_mean'] = e['uv_mu_off_min'] = off(e) if callable(off) else off
    if tau is not None:
        e['uv_tau_mean'] = e['uv_tau_min'] = tau
    mu_t = (e['mu'] + e['uv_mu_off_mean']).clip(lower=0.02)
    e['mu_margin_true'] = mu_t - e['mu'] * e['trac_acc']
    e['trac_true'] = e['trac_acc'] * e['mu'] / mu_t
    e['stall_true'] = e['stall_acc'] / e['uv_tau_mean'].clip(lower=1e-6)
    return e


# ============================================================================================ evaluation
def _cv(d, folds):
    """Held-out predictions of every model and baseline, fold by fold (folds: array of fold ids per row)."""
    n = len(d)
    out = {k: np.full(n, np.nan) for k in ('gam', 'gam_selftest', 'gam_portable', 'gam_portable_exp', 'gbm', 'rule_a', 'rule_b', 'rule_a_env',
                                           'rule_b_env', 'drive', 'pred_ok', 'latch_gam', 'latch_faces', 'lt', 'le',
                                           'p_ok')}
    acc = {k: np.zeros(n, bool) for k in ('rule_a', 'rule_b', 'rule_a_env', 'rule_b_env')}
    params = []
    ds = with_selftest(d)
    off_h, tau_h = expected_wear('harness', 0.0)
    dx = with_selftest(d, off_h, tau_h)          # what a planner knows: the harness's expected wear, not the draw
    y = d['y_term'].to_numpy()
    yl = d['y_latch'].to_numpy()
    comp = (d['y_term'] & np.isfinite(d['pred_time']) & (d['pred_v'] > 0)).to_numpy()
    lt = np.log(d['obs_time'] / d['pred_time']).to_numpy()
    le = np.log(d['obs_energy'] / d['pred_energy']).to_numpy()
    env = d['env'].to_numpy()
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        Dtr, Dte = d[tr], d[te]
        g = GAM(TERM_SPEC).fit(Dtr, y[tr])
        out['gam'][te] = g.predict(Dte)
        out['gam_selftest'][te] = GAM(SELFTEST_SPEC).fit(ds[tr], y[tr]).predict(ds[te])
        gp = GAM(PORTABLE_SPEC).fit(ds[tr], y[tr])
        out['gam_portable'][te] = gp.predict(ds[te])
        out['gam_portable_exp'][te] = gp.predict(dx[te])
        out['gbm'][te] = GBM([f for f, _ in TERM_SPEC]).fit(Dtr, y[tr]).predict(Dte)
        for fam in ('a', 'b'):
            pa, _ = tune_rule(Dtr, y[tr], fam)
            out[f'rule_{fam}'][te], acc[f'rule_{fam}'][te] = rule_prob(Dtr, y[tr], Dte, fam, pa)
            pe, _ = tune_rule(Dtr[env[tr]], y[tr][env[tr]], fam)       # tuned on envelope training rows only
            out[f'rule_{fam}_env'][te], acc[f'rule_{fam}_env'][te] = rule_prob(Dtr[env[tr]], y[tr][env[tr]], Dte,
                                                                               fam, pe)
            params.append((int(k), fam, pa, pe))
        for nm, col in (('drive', 'pred_drive_ok'), ('pred_ok', 'pred_ok')):
            a_tr, a_te = d[col].to_numpy()[tr], d[col].to_numpy()[te]
            out[nm][te] = np.where(a_te, y[tr][a_tr].mean(), y[tr][~a_tr].mean())
        lg = GAM(LATCH_SPEC).fit(Dtr, yl[tr])
        out['latch_gam'][te] = lg.predict(Dte)
        fo_tr, fo_te = d['pred_faces_ok'].astype(bool).to_numpy()[tr], d['pred_faces_ok'].astype(bool).to_numpy()[te]
        out['latch_faces'][te] = np.where(fo_te, yl[tr][fo_tr].mean(), yl[tr][~fo_tr].mean())
        ctr = tr & comp
        for nm, tgt in (('lt', lt), ('le', le)):
            r = GAM(TIME_SPEC, link='identity', l2=1e-3).fit(d[ctr], tgt[ctr])
            out[nm][te] = r.predict(Dte)
        yo = d['y_ok'].to_numpy()
        out['p_ok'][te] = GAM(TERM_SPEC + tuple(s for s in LATCH_SPEC if s[0] not in dict(TERM_SPEC))).fit(
            Dtr, yo[tr]).predict(Dte)
    return out, acc, params


def _fmt_m(name, m):
    return (f'{name:<26s} n {m["n"]:6d}  AUC {m["auc"]:.3f}  Brier {m["brier"]:.4f}  logloss {m["logloss"]:.3f}  '
            f'ECE {m["ece"]:.3f}  agree {m["agree"]:.3f}  accept {m["accept"]:.3f}  fail|acc {m["fail_accepted"]:.3f}'
            f'  kept {m["kept"]:.3f}')


def _block(lines, title, y, preds, verdicts, thr=0.5):
    lines.append(title + f'   (success base rate {np.mean(y):.3f})')
    for nm, p in preds.items():
        m = metrics(y, p, thr) if nm not in verdicts else metrics(y, verdicts[nm].astype(float), 0.5)
        if nm in verdicts:                         # verdict metrics, but Brier / logloss / ECE from rule_prob
            mp = metrics(y, p, 0.5)
            m.update(brier=mp['brier'], logloss=mp['logloss'], ece=mp['ece'])
        lines.append(_fmt_m(nm, m))


def evaluate(d, log=print):
    """Cross-validated report (text lines) plus the held-out predictions."""
    lines = []
    folds = (d['job'].to_numpy() % FOLDS)
    out, acc, params = _cv(d, folds)
    y = d['y_term'].to_numpy()
    env = d['env'].to_numpy()
    verd = {'rule_a': acc['rule_a'], 'rule_b': acc['rule_b'], 'rule_a_env': acc['rule_a_env'],
            'rule_b_env': acc['rule_b_env'], 'drive': d['pred_drive_ok'].to_numpy(), 'pred_ok': d['pred_ok'].to_numpy()}
    names = ['gam', 'gbm', 'gam_selftest', 'gam_portable', 'gam_portable_exp', 'rule_a', 'rule_b', 'drive', 'pred_ok']
    lines.append(f'== P(segment completes): {FOLDS}-fold by job, held-out metrics (threshold 0.5 for models; rules '
                 f'and pred_ok as verdicts, their Brier from training pass/fail rates)')
    _block(lines, 'all segments', y, {k: out[k] for k in names}, verd)
    names_env = names[:5] + ['rule_a_env', 'rule_b_env', 'drive', 'pred_ok']
    _block(lines, '\nmission envelope', y[env], {k: out[k][env] for k in names_env},
           {k: v[env] for k, v in verd.items()})
    from forge.mission.world import MU
    for sname, mv in MU.items():
        mm = env & (np.abs(d['mu'].to_numpy() - mv) <= ENV_MU_TOL)
        for lab, sm in (('flat', np.abs(d['slope'].to_numpy()) < 2), ('climb 5-15', (d['slope'] >= 5).to_numpy()),
                        ('descent 5-15', (d['slope'] <= -5).to_numpy())):
            q = mm & sm
            if q.sum() < 50:
                lines.append(f'  {sname} {lab}: n {q.sum()} (too thin)')
                continue
            a = lambda k: float(((out[k][q] >= 0.5) == y[q]).mean())
            lines.append(f'  {sname:5s} {lab:13s} n {q.sum():5d} success {y[q].mean():.3f}  agree: gam {a("gam"):.3f} '
                         f'portable@exp {a("gam_portable_exp"):.3f} '
                         f'rule_a {float((acc["rule_a"][q] == y[q]).mean()):.3f} rule_b '
                         f'{float((acc["rule_b"][q] == y[q]).mean()):.3f} drive '
                         f'{float((d["pred_drive_ok"].to_numpy()[q] == y[q]).mean()):.3f}   AUC gam {auc(y[q], out["gam"][q]):.3f}')
    # held-out job range
    hold = d['job'].to_numpy() >= 40000
    o2, a2, _ = _cv(d, hold.astype(int))
    q = hold
    lines.append('\nheld-out job range (job id >= 40000, trained on the rest):')
    for k in ('gam', 'gbm', 'rule_a', 'rule_b'):
        m = metrics(y[q], o2[k][q]) if k[:4] != 'rule' else metrics(y[q], a2[k][q].astype(float))
        lines.append('  ' + _fmt_m(k, m))
    lines.append('\nreliability (gam, all held-out): p_lo-p_hi n mean_p observed')
    for lo, hi, n, mp, mo in metrics(y, out['gam'])['rel']:
        lines.append(f'  {lo:.1f}-{hi:.1f} {n:6d} {mp:.3f} {mo:.3f}')
    lines.append('reliability (gam, envelope):')
    for lo, hi, n, mp, mo in metrics(y[env], out['gam'][env])['rel']:
        lines.append(f'  {lo:.1f}-{hi:.1f} {n:6d} {mp:.3f} {mo:.3f}')
    lines.append('\noperating points (gam, held-out): p_min  agree  accept  fail|accepted  feasible kept   '
                 '[envelope: same]')
    for pm in (0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        m, me = metrics(y, out['gam'], pm), metrics(y[env], out['gam'][env], pm)
        lines.append(f'  {pm:.2f}  {m["agree"]:.3f}  {m["accept"]:.3f}  {m["fail_accepted"]:.3f}  {m["kept"]:.3f}'
                     f'   [{me["agree"]:.3f}  {me["accept"]:.3f}  {me["fail_accepted"]:.3f}  {me["kept"]:.3f}]')
    # matched acceptance: the model at the rule's acceptance share
    for k in ('rule_a', 'rule_b'):
        for lab, q in (('all', np.ones(len(y), bool)), ('env', env)):
            share = acc[k][q].mean()
            thr = np.quantile(out['gam'][q], 1 - share)
            a = out['gam'][q] >= thr
            lines.append(f'  matched to {k} ({lab}): accept {share:.3f}; fail|accepted rule {(~y[q][acc[k][q]]).mean():.3f}'
                         f' vs gam {(~y[q][a]).mean():.3f}; kept rule {acc[k][q][y[q]].mean():.3f} vs gam '
                         f'{a[y[q]].mean():.3f}')
    lines.append('\ntuned rules per fold (fold, family, all-data params, envelope params):')
    for p in params:
        lines.append(f'  {p}')
    # time / energy
    comp = (d['y_term'] & np.isfinite(d['pred_time']) & (d['pred_v'] > 0)).to_numpy()
    lines.append('\n== time / energy on completed segments (held-out log(obs/pred))')
    for nm, col in (('time', 'obs_time'), ('energy', 'obs_energy')):
        t = np.log(d[col] / d[f'pred_{nm}']).to_numpy()
        pr = out['lt' if nm == 'time' else 'le']
        for lab, q in (('all', comp), ('env', comp & env), ('pred_ok', comp & d['pred_ok'].to_numpy()),
                       ('trac>0.75', comp & (d['pred_traction_ratio'] > 0.75).to_numpy()),
                       ('stall>0.5', comp & (d['pred_stall_ratio'] > 0.5).to_numpy())):
            if q.sum() < 30:
                continue
            r0 = np.sqrt(np.mean(t[q] ** 2))
            rc = np.sqrt(np.mean((t[q] - np.median(t[comp & (folds >= 0)])) ** 2))
            rm = np.sqrt(np.mean((t[q] - pr[q]) ** 2))
            lines.append(f'  {nm:6s} {lab:9s} n {q.sum():6d}  RMSE log ratio: cap {r0:.3f}  constant {rc:.3f}  '
                         f'model {rm:.3f}   median ratio obs {np.exp(np.median(t[q])):.3f} model {np.exp(np.median(pr[q])):.3f}'
                         f'  |err|>10%: cap {np.mean(np.abs(t[q]) > math.log(1.1)):.3f} model '
                         f'{np.mean(np.abs(t[q] - pr[q]) > math.log(1.1)):.3f}')
    # latch
    yl = d['y_latch'].to_numpy()
    multi = (d['n_bases'] > 1).to_numpy() & (d['pred_face_u_brake'] > 0).to_numpy()
    lines.append('\n== latch break per segment (obs_latch_u > 1), multi-base bodies (single bases have no mated face)')
    for lab, q in (('all', multi), ('env', multi & env)):
        lines.append(f'  [{lab}] base rate {yl[q].mean():.3f}')
        hold_ = 1 - yl[q]
        for nm in ('latch_gam', 'latch_faces'):
            m = metrics(hold_, 1 - out[nm][q], 0.5) if nm == 'latch_gam' else metrics(
                hold_, d['pred_faces_ok'].astype(float).to_numpy()[q], 0.5)
            if nm == 'latch_faces':
                mp = metrics(hold_, 1 - out[nm][q])
                m.update(brier=mp['brier'], logloss=mp['logloss'], ece=mp['ece'])
            lines.append('  ' + _fmt_m(nm + ' (P hold)', m))
    lines += latch_threshold_table(d[multi])
    lines += latch_levels(d[multi], d[multi & env])
    lines.append('\n== combined P(success incl. latch hold) vs pred_ok on y_ok (term & no latch break), held-out')
    yo = d['y_ok'].to_numpy()
    for lab, q in (('all', np.ones(len(y), bool)), ('env', env)):
        lines.append('  ' + _fmt_m(f'p_ok gam [{lab}]', metrics(yo[q], out['p_ok'][q])))
        lines.append('  ' + _fmt_m(f'term*hold [{lab}]', metrics(yo[q], (out['gam'] * (1 - out['latch_gam']))[q])))
        lines.append('  ' + _fmt_m(f'pred_ok [{lab}]', metrics(yo[q], d['pred_ok'].astype(float).to_numpy()[q])))
    return lines, out


def latch_threshold_table(d):
    """Observed break rate by planned face utilisation and the agreement of faces_ok at alternative thresholds."""
    lines = ['\nlatch break rate by pred_face_u_brake (multi-base):  bin  n  break   | obs_latch_u / pred_face_u_brake'
             ' median (p90)']
    u = np.minimum(d['pred_face_u_brake'].to_numpy(float), 50.0)
    yl = d['y_latch'].to_numpy()
    ou = d['obs_latch_u'].to_numpy(float)
    edges = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.5, 2.0, 50]
    for lo, hi in zip(edges[:-1], edges[1:]):
        q = (u > lo) & (u <= hi)
        if q.sum():
            amp = ou[q] / np.maximum(u[q], 1e-6)
            lines.append(f'  ({lo:.2f}, {hi:.2f}]  {q.sum():6d}  {yl[q].mean():.3f}   | {np.median(amp):.2f} '
                         f'({np.quantile(amp, 0.9):.2f})')
    lines.append('  FACE_LOAD_FRAC candidates: frac  agreement(faces_ok vs hold)  accepted  break|accepted  '
                 'hold kept')
    for fr in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.15):
        a = u <= fr
        lines.append(f'    {fr:.2f}  {float((a == ~yl).mean()):.3f}  {a.mean():.3f}  {yl[a].mean():.3f}  '
                     f'{a[~yl].mean():.3f}')
    return lines


def latch_levels(d, de):
    """Peak face utilisation u = obs_latch_u (load / f100_assumed rated value, 50 ms boxcar) at several levels. With
    the ATI QC framing (dynamic moment capacity 3x the static rating, tested failure 10-12x), u >= 1 is a rating
    exceedance, u >= 3 exceeds the dynamic capacity, u >= 10 is the failure range."""
    lines = ['\nlatch utilisation levels per segment (multi-base): u >= 1 rating exceeded, >= 3 dynamic capacity '
             '(ATI 3x), >= 10 failure range (ATI 10-12x)']
    for lab, g in (('all', d), ('env', de)):
        u = g['obs_latch_u'].to_numpy(float)
        qs = np.quantile(u, [0.5, 0.75, 0.9, 0.95, 0.99, 0.999])
        lines.append(f'  [{lab}] n {len(u)}  share u>=1 {np.mean(u >= 1):.3f}  >=3 {np.mean(u >= 3):.3f}  >=10 '
                     f'{np.mean(u >= 10):.4f}   peak u quantiles 50/75/90/95/99/99.9 %: '
                     + ' '.join(f'{x:.2f}' for x in qs) + f'  max {u.max():.1f}')
        yt = g['y_term'].to_numpy()
        lines.append(f'    completed segments: >=1 {np.mean(u[yt] >= 1):.3f} >=3 {np.mean(u[yt] >= 3):.3f} >=10 '
                     f'{np.mean(u[yt] >= 10):.4f};  terminally failed: >=1 {np.mean(u[~yt] >= 1):.3f} >=3 '
                     f'{np.mean(u[~yt] >= 3):.3f} >=10 {np.mean(u[~yt] >= 10):.4f}')
    u = d['obs_latch_u'].to_numpy(float)
    pu = np.minimum(d['pred_face_u_brake'].to_numpy(float), 50.0)
    lines.append('  by planned pred_face_u_brake (all multi-base): bin  n  P(u>=1)  P(u>=3)  P(u>=10)')
    for lo, hi in ((0, 0.25), (0.25, 0.5), (0.5, 0.8), (0.8, 1.0), (1.0, 1.5), (1.5, 3.0), (3.0, 50)):
        q = (pu > lo) & (pu <= hi)
        if q.sum():
            lines.append(f'    ({lo:.2f}, {hi:.2f}]  {q.sum():6d}  {np.mean(u[q] >= 1):.3f}  {np.mean(u[q] >= 3):.3f}  '
                         f'{np.mean(u[q] >= 10):.4f}')
    lines.append('  working limit FACE_LOAD_FRAC (planned u <= frac) vs outcome level: frac  accepted  '
                 'P(u>=1|acc)  P(u>=3|acc)  P(u>=10|acc)')
    for fr in (0.5, 0.8, 1.0, 1.5, 2.0, 3.0):
        a = pu <= fr
        lines.append(f'    {fr:.2f}  {a.mean():.3f}  {np.mean(u[a] >= 1):.3f}  {np.mean(u[a] >= 3):.3f}  '
                     f'{np.mean(u[a] >= 10):.4f}')
    return lines


def physics_notes(d, out):
    """What the residual says the cap layer misses, in numbers."""
    lines = ['\n== what the cap layer gets wrong (pred drive-ok, climbs and flat)']
    po = d[d['pred_drive_ok'] & (d['slope'] >= 0)]
    yt = po['y_term']
    lines.append('  success by nominal traction ratio (cap, nominal tread) vs by the ratio at the drawn tread mu '
                 '(surface + unit offset, mean over bases):')
    eff = po['pred_traction_ratio'] * po['mu'] / (po['mu'] + po['uv_mu_off_mean']).clip(lower=0.02)
    for lo, hi in ((0, 0.5), (0.5, 0.75), (0.75, 0.85), (0.85, 1.0), (1.0, 1.1), (1.1, 1.25), (1.25, 10)):
        q1 = (po['pred_traction_ratio'] > lo) & (po['pred_traction_ratio'] <= hi)
        q2 = (eff > lo) & (eff <= hi)
        lines.append(f'    ({lo:.2f}, {hi:.2f}]  nominal n {q1.sum():5d} success {yt[q1].mean() if q1.any() else float("nan"):.3f}'
                     f'   at drawn mu n {q2.sum():5d} success {yt[q2].mean() if q2.any() else float("nan"):.3f}')
    st = po[po['fail'] == 'stall']
    e_st = eff[po['fail'] == 'stall']
    lines.append(f'  stalls on predicted-ok climbs: {len(st)}; with the drawn tread mu {np.mean(e_st > 1.0):.3f} of '
                 f'them have traction ratio > 1 (wheels cannot hold the grade at all), {np.mean(e_st > 0.9):.3f} > 0.9')
    q = (eff <= 0.9) & (po['slope'] > 2)
    lines.append(f'  climbs with ratio <= 0.9 at the drawn mu: n {q.sum()}, success {yt[q].mean():.3f} (start-up '
                 f'transients / load transfer are a small residual)')
    q = (eff <= 0.9) & (po['slope'] > 2) & (po['uv_tau_min'] < 0.8)
    lines.append(f'    ... of which with a worn gearmotor (tau factor < 0.8): n {q.sum()}, success {yt[q].mean():.3f}')
    # absolute vs relative friction loss
    lines.append('  drawn tread offset (absolute, harness): mean {:.3f}, 5-95 % {:.3f}..{:.3f}; relative to the surface '
                 'mu it is a {:.0%} loss at mu 0.25 and {:.0%} at mu 0.6'.format(
                     d['uv_mu_off_mean'].mean(), d['uv_mu_off_mean'].quantile(0.05), d['uv_mu_off_mean'].quantile(0.95),
                     -d['uv_mu_off_mean'].mean() / 0.25, -d['uv_mu_off_mean'].mean() / 0.6))
    # failure rates of pred drive-ok segments by mu band at modest grade
    lines.append('  pred drive-ok climbs 5-12 deg, success by surface mu:')
    for lo, hi in ((0.25, 0.3), (0.3, 0.4), (0.4, 0.5), (0.5, 0.65), (0.65, 0.75)):
        q = (po['mu'] >= lo) & (po['mu'] < hi) & (po['slope'] >= 5) & (po['slope'] <= 12)
        if q.sum():
            lines.append(f'    mu [{lo:.2f}, {hi:.2f}) n {q.sum():5d} success {yt[q].mean():.3f}  mean nominal ratio '
                         f'{po["pred_traction_ratio"][q].mean():.2f}')
    return lines


def gam_shapes(g, d):
    lines = ['\n== fitted GAM (all data) feature effects on log-odds of success: value at quantiles 5/25/50/75/95 %']
    for f, sg in g.spec:
        x = d[f].to_numpy(float)
        x = x[np.isfinite(x)]
        qs = np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])
        v = g.shape(f, qs)
        lines.append(f'  {f:14s} ({"+" if sg > 0 else "-" if sg < 0 else "free"}) x ' + ' '.join(f'{a:8.3f}' for a in qs)
                     + '  effect ' + ' '.join(f'{b:7.2f}' for b in v - v[2]))
    return lines


# ============================================================================================ deployable model
class Feasibility:
    """Fitted models for the executor: P(complete), time / energy factor, P(latch hold)."""

    def __init__(self, term, time_m, energy_m, latch, info=None, portable=None):
        self.term, self.time_m, self.energy_m, self.latch = term, time_m, energy_m, latch
        self.portable = portable
        self.info = info or {}
        self.digest = hashlib.sha1(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:12]

    def p_complete(self, f, wear=None):
        """wear None: the nominal model (the harness's absolute tread wear baked in); 'faults' / 'harness': the
        portable model at that wear model's expected tread offset and torque factor."""
        if wear is None or self.portable is None:
            return float(self.term.predict(f)[0])
        off, tau = expected_wear(wear, f['mu'])
        g = dict(f)
        mu_t = max(f['mu'] + off, 0.02)
        g.update(mu_margin_true=mu_t - f['mu'] * f['trac_acc'], trac_true=f['trac_acc'] * f['mu'] / mu_t,
                 stall_true=f['stall_acc'] / tau)
        return float(self.portable.predict(g)[0])

    def p_hold(self, f):
        return 1.0 - float(self.latch.predict(f)[0]) if self.latch is not None else 1.0

    def time_factor(self, f):
        return float(np.clip(np.exp(self.time_m.predict(f)[0]), 0.5, 2.0)) if self.time_m is not None else 1.0

    def energy_factor(self, f):
        return float(np.clip(np.exp(self.energy_m.predict(f)[0]), 0.5, 3.0)) if self.energy_m is not None else 1.0

    def to_dict(self):
        return dict(term=self.term.to_dict(), time=self.time_m.to_dict() if self.time_m else None,
                    energy=self.energy_m.to_dict() if self.energy_m else None,
                    latch=self.latch.to_dict() if self.latch else None, info=self.info,
                    portable=self.portable.to_dict() if self.portable else None)

    def save(self, path=MODEL_PATH):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f)
        return path

    @classmethod
    def from_dict(cls, d):
        g = lambda x: GAM.from_dict(x) if x else None
        return cls(g(d['term']), g(d['time']), g(d['energy']), g(d['latch']), d.get('info'), g(d.get('portable')))

    @classmethod
    def load(cls, path=MODEL_PATH):
        with open(path) as f:
            return cls.from_dict(json.load(f))


def fit_all(d):
    comp = (d['y_term'] & np.isfinite(d['pred_time']) & (d['pred_v'] > 0)).to_numpy()
    term = GAM(TERM_SPEC).fit(d, d['y_term'].to_numpy())
    tm = GAM(TIME_SPEC, link='identity', l2=1e-3).fit(d[comp], np.log(d['obs_time'] / d['pred_time']).to_numpy()[comp])
    em = GAM(TIME_SPEC, link='identity', l2=1e-3).fit(d[comp],
                                                      np.log(d['obs_energy'] / d['pred_energy']).to_numpy()[comp])
    lt = GAM(LATCH_SPEC).fit(d, d['y_latch'].to_numpy())
    pt = GAM(PORTABLE_SPEC).fit(with_selftest(d), d['y_term'].to_numpy())
    info = dict(n=int(len(d)), trained_bases=list(TRAINED_BASES), n_max=N_MAX_TRAINED, connector=mech.CONNECTOR,
                fit=time.strftime('%Y-%m-%d'))
    return Feasibility(term, tm, em, lt, info, pt)


# ============================================================================================ executor hook
class Hook:
    """Executor hook for forge.exec.fleet.Router (feasibility=Hook(...)); feasibility=None is the old executor.

    After every cap check passes, an edge's P(success) = P(complete) (x P(latch hold) if latch) from cap_features
    at the executor's speed; p < p_min makes it infeasible (the model only tightens the cap layer: the rollouts score
    some uncontrolled slides as completions, so loosening would be unsafe); otherwise the edge time is multiplied by
    the learned time factor (time_corr; off by default: the cap's time is already unbiased, median obs/pred 0.999;
    the factor trims the held-out RMSE of log(obs/pred) from 0.104 to 0.091, mostly near the traction limit).

    wear: which tread-wear model the planner expects. 'faults' (default; forge/exec/faults.py and SOURCES: relative,
    mean -14 % of the surface mu) or 'harness' (the rollout harness: absolute -0.125 at any surface, -50 % on a wet
    floor) use the portable model at that model's expected tread offset; None uses the nominal model, which has the
    harness's absolute wear baked into its coefficients. Faults-layer unit variants ('Bm312~...') already carry
    their self-tested mu and torque in the catalogue entry, so they are evaluated with no extra wear.

    Expected-time accounting: no 1/p retry inflation. Every failure mode in the rollouts is terminal for that body
    on that edge: a stall is a traction or torque shortfall on the grade, so the same body fails again on a retry;
    tip and wheel drop leave the body down (a fault-layer rescue, not a retry); an item slide could be re-loaded
    but is 0.3 % of segments. So p is a feasibility gate plus, with risk=True, a value factor: a job's value is
    multiplied by the product of p over the edges of its travel legs (expected value when failure forfeits the task).

    Bodies with a base family outside the training set (Bbig) or more than N_MAX_TRAINED + 2 bases get p = 1 and
    factor 1 (cap verdict only); `oos` counts them."""

    def __init__(self, model, p_min=0.5, time_corr=False, latch=False, risk=False, wear='faults'):
        self.model, self.p_min, self.time_corr, self.latch, self.risk = model, float(p_min), time_corr, latch, risk
        self.wear = wear
        self.tag = ('feas', model.digest, self.p_min, bool(time_corr), bool(latch), bool(risk), wear)
        self.oos = 0

    def in_support(self, bodies):
        n = sum(b.n_bases for b in bodies)
        return n <= N_MAX_TRAINED + 2 and all(_family(k) in TRAINED_BASES for b in bodies for k in b.cells.values())

    def edge(self, body, members, slope, mu, gap, v, drawbar=0.0):
        """(P(success), time factor) for `body` driving an edge at the executor's speed v (members: coalition rows,
        used for the gap check as the router does)."""
        bodies = [body]
        if not self.in_support(members or bodies):
            self.oos += 1
            return 1.0, 1.0
        gok = all(mech.gap_ok(m, gap, faces=False) for m in (members or bodies)) if gap > 0 else True
        f = cap_features(bodies, slope, mu, gap, v, drawbar, gok, coalition=members is not None and len(members) > 1)
        variant = any('~' in k for b in bodies for k in b.cells.values())
        wear = self.wear if not variant or self.wear is None else 'none'
        p = self.model.p_complete(f, wear) * (self.model.p_hold(f) if self.latch else 1.0)
        return p, (self.model.time_factor(f) if self.time_corr else 1.0)


def load_hook(path=MODEL_PATH, **kw):
    return Hook(Feasibility.load(path), **kw)


# ============================================================================================ main
def main(argv):
    csv = next((a for a in argv if a.endswith('.csv')), os.path.join(OUT, 'rollouts.csv'))
    workers = int(argv[argv.index('--workers') + 1]) if '--workers' in argv else 5
    flog = lambda m: print(m, flush=True)
    d = build_table(csv, workers, log=flog)
    flog(f'{len(d)} segments, {d["job"].nunique()} jobs, envelope {int(d["env"].sum())}')
    lines = [f'feasibility residual on {csv}: {len(d)} reached segments from {d["job"].nunique()} jobs; '
             f'{d.attrs.get("n_orphan", "?")} orphan rows dropped, {d.attrs.get("n_fixed", "?")} next-segment wheel '
             f'drops reassigned; {d.attrs.get("n_overspeed", "?")} completed descents faster than {OVERSPEED} x v_cmd '
             f'relabelled overspeed, {d.attrs.get("n_carry", "?")} carried-overspeed rows dropped; mission envelope {int(d["env"].sum())} segments ({d.loc[d["env"], "job"].nunique()} '
             f'jobs)']
    lines += envelope_coverage(d)
    t0 = time.time()
    rep, out = evaluate(d, flog)
    lines += rep
    lines += physics_notes(d, out)
    model = fit_all(d)
    lines += gam_shapes(model.term, d)
    lines += mission_table(model)
    p = model.save()
    lines.append(f'\nmodel {model.digest} saved to {os.path.relpath(p, ROOT)} ({time.time() - t0:.0f} s)')
    txt = '\n'.join(lines) + '\n'
    with open(os.path.join(OUT, 'feasibility_report.txt'), 'w') as f:
        f.write(txt)
    print(txt)


def mission_table(model):
    """P(complete) for executor-style bodies on the dev missions' terrain under the three wear assumptions."""
    from forge.cap.body import Body, Item
    from forge.mission.world import MU
    lines = ['\n== deployed model on dev-mission terrain (executor rows; v = the executor speed): P(complete) under '
             'wear None (nominal model) / harness / faults; cap verdict in brackets']
    bodies = {'1 Bm312': Body.row(1), '2 Bm312': Body.row(2), '4 mixed': Body({(0, 0): 'Bm435', (1, 0): 'Bm312',
                                                                                 (2, 0): 'Bm312', (3, 0): 'Bm117'})}
    b4 = Body.row(4)
    b4.items.append(Item(40.0, None, 0.15, 0.6, 0.4))
    bodies['4 Bm312 + 40 kg crate'] = b4
    for nm, b in bodies.items():
        row = []
        for surf, deg in (('dry', 0), ('dusty', 8), ('dusty', 12), ('dusty', 15), ('dusty', -12), ('wet', 5),
                          ('wet', 8), ('wet', 12), ('wet', -8)):
            th = math.radians(deg)
            v = mech.speed(b, th, mu=MU[surf])
            f = cap_features([b], th, MU[surf], 0.0, min(v, mech.V_OPS) if v > 0 else None)
            ps = '/'.join(f'{model.p_complete(f, w):.2f}' for w in (None, 'harness', 'faults'))
            row.append(f'{surf} {deg:+d}: {ps} [{"ok" if v > 0 else "no"}]')
        lines.append(f'  {nm:22s} ' + '; '.join(row))
    return lines


def envelope_coverage(d):
    lines = ['\nmission-envelope coverage (rows in the set / what dev missions produce):']
    e = d[d['env']]
    lines.append(f'  slopes |deg| <= {ENV_SLOPE:g}, mu within {ENV_MU_TOL} of world.MU, gap <= {ENV_GAP}, shapes '
                 f'{ENV_SHAPES}, only lifter/camera mounts: {len(e)} segments')
    lines.append('  by n_bases: ' + ', '.join(f'{k}: {v}' for k, v in e['n_bases'].value_counts().sort_index().items())
                 + '  (executor builds latched bodies up to fleet.N_MAX = 10: 9-10 bases absent)')
    lines.append(f'  payload kg: median {e["payload"].median():.0f}, max {e["payload"].max():.0f} (missions: totes '
                 f'2-12 kg x 1-n, crates 25-45, litter 80, pallets 60-150: > 80 kg absent)')
    lines.append('  base families: Bm312/Bm435/Bm117 only; Bbig (fleets from 10 bases) absent; tows (drawbar) absent')
    lines.append('  segment length 0.6-4.6 m vs mission edges 1-30 m (p is applied per edge, not per metre)')
    return lines


if __name__ == '__main__':
    main(sys.argv[1:])
