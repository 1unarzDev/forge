"""Learned option value for split/merge dispatch, trained by approximate policy iteration (Bertsekas, "Rollout,
Policy Iteration, and Distributed Reinforcement Learning", 2020, ch. 5; Bertsekas & Tsitsiklis 1996 s6.2).

Decision: at an event time t the executor (forge.exec.fleet) lists every option (body or coalition, size, shape,
members, mounts) for every open known task. A policy picks one option or WAIT (dispatch nothing more at t).

Target (no imitation): for a policy pi and a decision state s with candidate o,
    A_pi(s, o) = J_pi(s after committing o at t)  -  J_pi(s after committing pi(s) at t)
where J_pi is the total mission value reached by following pi from there to the horizon on the tasks known at t
(clone + loop(known=t), exactly as forge.exec.fleet.Rollout values its candidates). WAIT's J is the clone resuming
at the next time a body frees up. A is divided by the state's value scale (mean remaining worth of an open known
task), so targets are comparable across fleet sizes and loads. The targets come only from simulated returns of
the current policy; nothing is fit to a planner's or a library's choices.

Policy iteration: pi_0 = greedy (value - lam x base-seconds, the tuned dispatch rule); Q_k is fit to A_{pi_k};
pi_{k+1}(s) = argmax over options and WAIT of Q_k(s, .). Optionally a K-candidate rollout (top-K of Q_k plus WAIT;
with topm = K exactly the base greedy's top-K options) with pi_{k+1} as the continuation (`K`).

Features (`features`): size-agnostic, from the option, the task, the capability layer (forge/cap: loaded speed,
tip margin, R8 face utilisation, R3 and R6 slack), and the fleet state (what the option takes from parallel service,
scarce attachments, open-task pressure by kind); see FEATURES for the list. The model is a small numpy MLP (`MLP`).

Status (2026-12-07, D3: ongoing work, no claim of beating rollout). Final model results/learn/q2.npz (Q_2 of the v1
track: 3 PI iterations on v1 training missions 1000+, sizes 6-20, loads 3-5, drift 0-5; ~13.5k rows / 2.26k
decisions / 171 missions per iteration; bagged 3 x MLP(128, 64)). Policies: learned = argmax Q over the base greedy's
top-4 options + its own choice, WAIT only where greedy waits (--nowait 1); learned-K<k> = rollout with the learned
continuation over the base greedy's top-k options plus WAIT (Q shapes the continuation, not the candidates).
  PI (v1, 30 val missions, exact keys): pi1 +1.14, pi2 +1.87, pi3 +2.15 pts vs greedy (results/learn/logs/val2.log).
  paper-world-v1 V2, 8 bases, dev 0-11 (power only), review-fixed code, faults on (results/learn/dev_v2_on.csv):
    greedy 0.652, learned 0.649 (7 s), K2 0.670, K4 0.671 (119 s), rollout-K6 0.679 (113 s, no WAIT);
    K4 - greedy +1.92 +- 1.89 (paired SD 6.5), K4 - rollout -0.75 +- 1.89.
  Faults off (val 5000-5023 = the selection set, not a result; results/learn/vb_v2_q2.csv): K4 - greedy +5.81
    (SD 3.4), K4 - rollout-K6 +1.59 (SD 4.1); learned +2.92. Under the sampled layer the edge shrinks to ~+2 vs greedy.
  Full-mission-return targets (future arrivals, frozen world, 94 missions): worse than known-task targets
    (-1.01 +- 0.64); a control variate recovers +1.48 of it (results/learn/logs/val0_v2var*.log): target noise.
"""

import math
import os

import numpy as np

from forge.cap import mech, rules
from forge.cap.body import Item
from forge.exec.fleet import NEED, T_HITCH
from forge.exec.fleet import (MU_SLED, T_DOCK_NOM, P_DOCK, T_SPLIT, T_GRASP, T_INSPECT, T_LOAD_RIGID, T_LOAD_TOTE,
                              T_FORM, FORM_SPEED, Fleet, coalition_body, compose, sig_of)

# base greedy of pi_0 and of the learned policy's candidate set: the paper-world-v1 re-tune (8 bases, 24 training
# missions, 528 runs, exact keys; lead 2026-12-07). q0-q2 and the v2first models were trained with GREEDY_V1.
GREEDY_V1 = dict(score='lam', lam=0.01657, premerge=True, prune=True, r1=True)   # v1 dev tuning (scripts/bench_auction)
GREEDY = dict(GREEDY_V1, lam=0.02184)
DEV_SEEDS = range(0, 12)                 # dev missions: never used for training data or model selection
TRAIN_SEED0 = 1000                       # training missions: seeds 1000+
VAL_SEED0 = 5000                         # validation missions (iteration selection): seeds 5000+
CACHE_MAX = 4000                         # option / Q memo entries before clearing (memory bound)
KINDS = ('move_div', 'move_rigid', 'reach', 'inspect', 'tow', 'grasp', 'drag')

FEATURES = (
    # task
    'k_move_div', 'k_move_rigid', 'k_reach', 'k_inspect', 'k_tow', 'worth', 'value', 'timely', 'items', 'items_frac',
    'left_after', 'slack_now', 'slack_end', 'mass',
    # option shape and cost
    'n', 'log_n', 'n_frac', 'n_idle_frac', 'latched', 'coalition', 'single', 'split_off', 'members', 'dock', 'mounts',
    'dt', 'travel', 'work', 'go', 'base_time_share',
    # rank within the decision
    'score', 'score_gap', 'is_greedy', 'rate', 'dt_gap', 'n_gap', 'value_gap',
    # capability margins (forge/cap)
    'speed', 'tip', 'face_u', 'r3_slack', 'r6_slack',
    # what the option takes from the fleet
    'scarce_used', 'idle_left', 'need_att',
    # opportunity cost at t (relational: what committing o leaves for the other open tasks right now)
    'disp', 'excl', 'match_val', 'match_gap', 'match_k', 'task_alts',
    # state context
    'p_move_div', 'p_move_rigid', 'p_reach', 'p_inspect', 'p_tow', 'open_worth', 'idle_frac', 't_frac', 'lifters_free',
    'cameras_free', 'log_N', 'open_per_idle', 'n_opts',
    'wait',
    # observed demand context (released tasks only; no generator mix or phase knowledge): arrivals of each kind in
    # the last DEMAND_WIN s per base, the mix of all arrivals so far, the recent / mean arrival rate (burst) and the
    # mean arrival rate so far per base
    'arr_move_div', 'arr_move_rigid', 'arr_reach', 'arr_inspect', 'arr_tow',
    'mix_move_div', 'mix_move_rigid', 'mix_reach', 'mix_inspect', 'mix_tow', 'burst', 'arr_rate',
    # manipulation tasks (paper-world-v1: arms / grippers in the inventory; grasp-and-place, drag)
    'k_grasp', 'k_drag', 'p_grasp', 'p_drag', 'arr_grasp', 'arr_drag', 'mix_grasp', 'mix_drag', 'arms_free',
    'grippers_free',
)
D = len(FEATURES)
D0 = FEATURES.index('wait') + 1          # inputs of the models trained before the demand context (q0-q2, v2first)
DEMAND_WIN = 300.0                       # s
IX = {k: i for i, k in enumerate(FEATURES)}


def task_kind(tk):
    if tk.kind == 'move':
        return 'move_div' if tk.divisible else 'move_rigid'
    return tk.kind


# ------------------------------------------------------------------------------------------------ route terrain
def _terrain(w):
    """Per node: (max gap, max |slope|) on the shortest-length path from the depot (geometric route; cached on w)."""
    tr = getattr(w, '_q_terrain', None)
    if tr is not None:
        return tr
    import heapq
    adj = w.adj()
    dist, prev = {w.depot: 0.0}, {}
    pq = [(0.0, w.depot)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, math.inf):
            continue
        for v, k, _ in adj[u]:
            nd = d + w.edges[k].length
            if nd < dist.get(v, math.inf):
                dist[v], prev[v] = nd, (u, k)
                heapq.heappush(pq, (nd, v))
    tr = {}
    for v in range(len(w.xy)):
        g = s = 0.0
        u = v
        while u in prev:
            u, k = prev[u]
            e = w.edges[k]
            g, s = max(g, e.gap), max(s, abs(e.slope))
        tr[v] = (g, s)
    w._q_terrain = tr
    return tr


# ------------------------------------------------------------------------------------------------ cap margins
CAPC = {}                                  # (signature, shape, load) -> (speed, tip margin, face u)


def _cap(f, job, task):
    shape = job.info.get('shape', 'row')
    if job.kind == 'coalition':
        ua = [f.units[i] for i in job.groups[0]]
        ub = [f.units[i] for i in job.groups[1]]
        sg = getattr(f, '_sig', sig_of)             # arrangement-exact under Fleet.EXACT_KEYS
        key = ('coal', sg(ua, 'row'), sg(ub, 'row'), round(task.mass), task.length, task.width)
        r = CAPC.get(key)
        if r is None:
            cb = coalition_body(ua, ub, Item(task.mass, None, 0.15, task.length, task.width))
            r = (mech.speed(cb, 0.0, faces=False) * FORM_SPEED, mech.tip_margin(cb), 0.0)
            CAPC[key] = r
        return r
    units = [f.units[i] for i in job.split_extra]
    units = [type(u)(u.id, u.key, u.att + [job.mounts[u.id]]) if u.id in job.mounts else u for u in units]
    kind = task_kind(task)
    key = (getattr(f, '_sig', sig_of)(units, shape), kind, job.items, round(task.mass, 1), task.length, task.width)
    r = CAPC.get(key)
    if r is None:
        bb = compose(units, shape)
        db = 0.0
        if kind == 'move_div':
            slots = list(bb.cells)
            for j in range(job.items):
                bb.items.append(Item(task.mass, slots[j % len(slots)], 0.15, task.length, task.width))
        elif kind == 'move_rigid':
            bb.items.append(Item(task.mass, None, 0.15, task.length, task.width))
        elif kind == 'reach':
            bb.items.append(Item(task.mass, None, 0.1))
        elif kind in ('tow', 'drag'):
            db = MU_SLED * task.mass * mech.G
        elif kind == 'grasp':
            bb.items.append(Item(task.mass, None, 0.1))
        try:
            v = mech.speed(bb, 0.0, drawbar=db)
            tip = mech.tip_margin(bb)
            fu = mech.face_u(bb) if len(units) > 1 else 0.0
        except Exception:                   # degenerate hull etc.: neutral values
            v, tip, fu = 0.0, 0.0, 0.0
        r = (float(v), float(tip), float(min(fu, 5.0)))
        CAPC[key] = r
    return r


def _work_time(task, job):
    k = task_kind(task)
    if k == 'move_div':
        return job.items * T_LOAD_TOTE * 2
    if k == 'move_rigid':
        return 2 * T_LOAD_RIGID + (T_FORM if job.kind == 'coalition' else 0.0)
    if k == 'reach':
        return 2 * task.height / 0.007 + T_GRASP
    if k == 'inspect':
        return T_INSPECT
    if k == 'grasp':
        return 2 * T_GRASP
    if k == 'drag':
        return 2 * T_HITCH
    return 30.0


def value_scale(f, t):
    """Mean remaining worth of an open known task (value units of the state)."""
    tv = min(t, getattr(f, '_known', math.inf))
    ws = [tk.worth * f.remaining[tk.id] for tk in f.w.tasks if tk.release <= tv and f.remaining[tk.id] > 0]
    return float(np.mean(ws)) if ws else 1.0


# ------------------------------------------------------------------------------------------------ features
def _demand(w, t, N, ctx, tv=None):
    """Observed demand context at t (tasks released by tv = min(t, the fleet's known time) only)."""
    rel = getattr(w, '_q_rel', None)
    if rel is None or rel[2] != len(w.tasks):          # a fault layer can add (reopened) tasks during the run
        order = sorted(w.tasks, key=lambda tk: tk.release)
        rel = (np.array([tk.release for tk in order]), [task_kind(tk) for tk in order], len(w.tasks))
        w._q_rel = rel
    r, kinds, _ = rel
    tv = t if tv is None else tv
    n_all = int(np.searchsorted(r, tv, side='right'))
    n_old = int(np.searchsorted(r, t - DEMAND_WIN, side='right'))
    for k in kinds[n_old:n_all]:
        ctx[IX['arr_' + k]] += 1.0 / N
    if n_all:
        for k in kinds[:n_all]:
            ctx[IX['mix_' + k]] += 1.0 / n_all
    span = max(t, DEMAND_WIN)
    mean_rate = n_all / span
    ctx[IX['burst']] = ((n_all - n_old) / DEMAND_WIN) / mean_rate if mean_rate > 0 else 0.0
    ctx[IX['arr_rate']] = 100.0 * mean_rate / N


def features(f, opts, t, scale=None):
    """(len(opts) + 1) x D feature matrix; the last row is WAIT."""
    w = f.w
    H = w.horizon
    N = len(f.units)
    idle = [b for b, s in f.bodies.items() if s.free <= t]
    idle_units = [u for b in idle for u in f.us(b)]
    n_idle = max(1, len(idle_units))
    tv = min(t, getattr(f, '_known', math.inf))        # rollout clones: only the tasks known when the clone started
    open_ = [tk for tk in w.tasks if tk.release <= tv and f.remaining[tk.id] > 0]
    scale = scale or value_scale(f, t)
    terr = _terrain(w)
    X = np.zeros((len(opts) + 1, D))
    # context
    ctx = np.zeros(D)
    for tk in open_:
        ctx[IX['p_' + task_kind(tk)]] += 1.0 / N
    ctx[IX['open_worth']] = sum(tk.worth * f.remaining[tk.id] for tk in open_) / (scale * N)
    ctx[IX['idle_frac']] = len(idle_units) / N
    ctx[IX['t_frac']] = t / H
    for a, nm in (('lifter', 'lifters_free'), ('camera', 'cameras_free'), ('arm', 'arms_free'),
                  ('gripper', 'grippers_free')):
        tot = w.inventory.get(a, 0)
        free = f.pool.get(a, 0) + sum(a in u.att for u in idle_units)
        ctx[IX[nm]] = free / tot if tot else 0.0
    ctx[IX['log_N']] = math.log(N)
    ctx[IX['open_per_idle']] = len(open_) / n_idle
    ctx[IX['n_opts']] = math.log1p(len(opts))
    _demand(w, t, N, ctx, tv)
    X[:] = ctx
    X[-1, IX['wait']] = 1.0
    if not opts:
        return X
    scores = np.array([f.score_of(o, t) for o in opts])
    best = scores.max()
    ig = int(np.argmax(scores)) if best > 0 else -1
    per_task = {}
    for o in opts:
        d = per_task.setdefault(o.task, [math.inf, math.inf, -math.inf])
        d[0] = min(d[0], o.t_end - t)
        d[1] = min(d[1], o.n)
        d[2] = max(d[2], o.value)
    trav = {}
    for i, o in enumerate(opts):
        x = X[i]
        tk = w.tasks[o.task]
        kind = task_kind(tk)
        x[IX['k_' + kind]] = 1.0
        x[IX['worth']] = tk.worth / scale
        x[IX['value']] = o.value / scale
        x[IX['timely']] = o.value / (tk.worth * max(o.items, 1))
        x[IX['items']] = o.items
        x[IX['items_frac']] = o.items / max(f.remaining[tk.id], 1)
        x[IX['left_after']] = (f.remaining[tk.id] - o.items) / max(tk.n_items, 1)
        x[IX['slack_now']] = np.clip((tk.release + tk.deadline - t) / 1000.0, -2, 3)
        x[IX['slack_end']] = np.clip((tk.release + tk.deadline - o.t_end) / 1000.0, -2, 3)
        x[IX['mass']] = tk.mass / 100.0
        x[IX['n']] = o.n
        x[IX['log_n']] = math.log(o.n)
        x[IX['n_frac']] = o.n / N
        x[IX['n_idle_frac']] = o.n / n_idle
        x[IX['latched']] = o.kind == 'latched'
        x[IX['coalition']] = o.kind == 'coalition'
        x[IX['single']] = o.kind == 'single'
        mem_units = sum(len(f.bodies[b].units) for b in o.members)
        x[IX['split_off']] = (mem_units - o.n) / N
        x[IX['members']] = len(o.members)
        if o.kind == 'latched' and len(o.members) > 1:
            x[IX['dock']] = math.ceil(math.log2(len(o.members))) * T_DOCK_NOM / P_DOCK / 100.0
        x[IX['mounts']] = len(o.mounts)
        dt = o.t_end - t
        x[IX['dt']] = dt / 1000.0
        t0 = max(t, max(f.bodies[b].free for b in o.members))      # = t: options use idle bodies only
        tv = 0.0
        for b in o.members:
            kk = (b, tk.a)
            if kk not in trav:
                trav[kk] = f.travel(b, tk.a, t)
            tv = max(tv, trav[kk])
        tv = min(tv, dt) if math.isfinite(tv) else dt
        wk = _work_time(tk, o)
        x[IX['travel']] = tv / 1000.0
        x[IX['work']] = wk / 1000.0
        x[IX['go']] = max(0.0, dt - (t0 - t) - tv - wk) / 1000.0
        x[IX['base_time_share']] = o.n * dt / (N * max(H - t, 1.0))
        x[IX['score']] = scores[i] / scale
        x[IX['score_gap']] = (scores[i] - best) / scale
        x[IX['is_greedy']] = i == ig
        x[IX['rate']] = o.value / (o.n * max(dt, 1.0)) * 1000.0 / scale
        pt = per_task[o.task]
        x[IX['dt_gap']] = (dt - pt[0]) / 1000.0
        x[IX['n_gap']] = o.n - pt[1]
        x[IX['value_gap']] = (o.value - pt[2]) / scale
        v, tip, fu = _cap(f, o, tk)
        x[IX['speed']] = v
        x[IX['tip']] = tip * 10.0
        x[IX['face_u']] = fu
        g_a, s_a = terr[tk.a]
        g_b, s_b = terr[tk.b]
        if kind in ('move_rigid', 'tow', 'drag'):
            P = tk.mass if kind == 'move_rigid' else MU_SLED * tk.mass
            nm = rules.n_min(P, max(s_a, s_b))
            x[IX['r3_slack']] = np.clip(o.n - nm, -5, 5) if math.isfinite(nm) else -5.0
        g = max(g_a, g_b)
        x[IX['r6_slack']] = np.clip(rules.gap_max(o.n) - g, -1, 1) if g > 0 else 1.0
        need = NEED.get(tk.kind)
        units = [f.units[u] for u in (o.split_extra or [])]
        att = sum(len([a for a in u.att if a != need]) for u in units)
        tot = sum(w.inventory.get(a, 0) for a in set(NEED.values()))
        x[IX['scarce_used']] = att / tot if tot else 0.0
        x[IX['idle_left']] = (len(idle_units) - o.n) / N
        x[IX['need_att']] = need is not None
    _opportunity(f, opts, scores, X, scale, N)
    return X


def _opportunity(f, opts, scores, X, scale, N):
    """Per option: displacement (sum over the other tasks of best score minus best score among options that share no
    body with o), tasks left with no option at all (excl), and the greedy concurrent matching at t that starts with o
    (value, gap to the best start, tasks served). WAIT row: the matching without o is not started (value 0)."""
    bid = {}
    masks = []
    for o in opts:
        mk = 0
        for b in o.members:
            mk |= 1 << bid.setdefault(b, len(bid))
        masks.append(mk)
    pos = [j for j in np.argsort(-scores) if scores[j] > 0]
    by_task = {}
    for j in np.argsort(-scores):
        by_task.setdefault(opts[j].task, []).append(j)
    best_t = {T: scores[js[0]] for T, js in by_task.items()}
    n_open = max(1, len(by_task))
    mv = np.zeros(len(opts))
    for i, o in enumerate(opts):
        mi = masks[i]
        disp = excl = 0.0
        for T, js in by_task.items():
            if T == o.task:
                continue
            bs = None
            for j in js:
                if not masks[j] & mi:
                    bs = scores[j]
                    break
            if bs is None:
                excl += 1
                disp += max(best_t[T], 0.0)
            else:
                disp += max(best_t[T], 0.0) - max(bs, 0.0)
        used, tasks, val, k = mi, {o.task}, o.value, 1
        for j in pos:
            if masks[j] & used or opts[j].task in tasks:
                continue
            used |= masks[j]
            tasks.add(opts[j].task)
            val += opts[j].value
            k += 1
        mv[i] = val
        x = X[i]
        x[IX['disp']] = disp / scale
        x[IX['excl']] = excl / N
        x[IX['match_k']] = k / n_open
        x[IX['task_alts']] = math.log(len(by_task[o.task]))
    top = mv.max() if len(mv) else 0.0
    X[:-1, IX['match_val']] = mv / scale
    X[:-1, IX['match_gap']] = (mv - top) / scale
    X[-1, IX['match_gap']] = -top / scale


# ------------------------------------------------------------------------------------------------ model
class MLP:
    """Small numpy MLP (D -> h -> h -> 1, ReLU), standardised inputs, Huber loss, Adam."""

    def __init__(self, d=D, hidden=(64, 64), seed=0):
        rng = np.random.default_rng(seed)
        sizes = (d,) + tuple(hidden) + (1,)
        self.W = [rng.normal(0, math.sqrt(2.0 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.mu, self.sd = np.zeros(d), np.ones(d)
        self.ysd = 1.0

    def _fwd(self, Z):
        hs = [Z]
        for k, (W, b) in enumerate(zip(self.W, self.b)):
            Z = Z @ W + b
            if k < len(self.W) - 1:
                Z = np.maximum(Z, 0.0)
            hs.append(Z)
        return hs

    def predict(self, X):
        X = X[:, :len(self.mu)]                  # models trained before the demand context use the first D0 inputs
        return self._fwd((X - self.mu) / self.sd)[-1][:, 0] * self.ysd

    def fit(self, X, y, Xv=None, yv=None, epochs=60, lr=1e-3, batch=256, wd=1e-4, delta=1.0, seed=0, log=None,
            g=None, gv=None, listw=0.0, tau=0.1, center=False, init=None):
        """Huber regression on y, plus (listw > 0, decision ids g) a listwise term: cross-entropy between the softmax
        of the predictions and softmax(y / tau) within each decision (ListNet, Cao et al. ICML 2007). Batches hold
        whole decisions. Early stopping on validation decision regret when gv is given, else validation MAE.
        init: an MLP of the same shape to warm-start from (its weights and input/target scaling are kept)."""
        rng = np.random.default_rng(seed)
        if init is not None:
            self.W = [W.copy() for W in init.W]
            self.b = [b.copy() for b in init.b]
            self.mu, self.sd, self.ysd = init.mu.copy(), init.sd.copy(), init.ysd
        else:
            self.mu = X.mean(0)
            sd = X.std(0)
            self.sd = np.where(sd < 1e-6, 1.0, sd)
            self.ysd = float(np.std(y) + 1e-9)
        Z = (X - self.mu) / self.sd
        yt = y / self.ysd
        if g is None:
            g = np.arange(len(y))
        order = np.argsort(g, kind='stable')
        _, starts = np.unique(g[order], return_index=True)
        groups = np.split(order, starts[1:])
        per = max(1, int(round(batch * len(groups) / len(y))))          # decisions per batch
        P = self.W + self.b
        m = [np.zeros_like(p) for p in P]
        v = [np.zeros_like(p) for p in P]
        step, best, best_p = 0, math.inf, None
        for ep in range(epochs):
            gi = rng.permutation(len(groups))
            for s0 in range(0, len(groups), per):
                gs = [groups[k] for k in gi[s0:s0 + per]]
                bi = np.concatenate(gs)
                hs = self._fwd(Z[bi])
                out = hs[-1][:, 0]
                grad = np.clip(out - yt[bi], -delta, delta) / len(bi)          # Huber gradient
                if center:                          # shift-invariant within a decision: only differences matter
                    o = 0
                    for grp in gs:
                        n = len(grp)
                        r = out[o:o + n] - yt[grp]
                        h = np.clip(r - r.mean(), -delta, delta)
                        grad[o:o + n] = (h - h.mean()) / len(bi)
                        o += n
                if listw > 0:
                    o = 0
                    for grp in gs:
                        n = len(grp)
                        if n > 1:
                            sc = out[o:o + n] * self.ysd / tau
                            p_ = np.exp(sc - sc.max())
                            p_ /= p_.sum()
                            tt = y[grp] / tau
                            t_ = np.exp(tt - tt.max())
                            t_ /= t_.sum()
                            grad[o:o + n] += listw * (p_ - t_) * self.ysd / tau / len(gs)
                        o += n
                gr = grad[:, None]
                grads_W, grads_b = [None] * len(self.W), [None] * len(self.W)
                for k in range(len(self.W) - 1, -1, -1):
                    grads_W[k] = hs[k].T @ gr + wd * self.W[k]
                    grads_b[k] = gr.sum(0)
                    if k:
                        gr = (gr @ self.W[k].T) * (hs[k] > 0)
                step += 1
                for j, (p, gw) in enumerate(zip(P, grads_W + grads_b)):
                    m[j] = 0.9 * m[j] + 0.1 * gw
                    v[j] = 0.999 * v[j] + 0.001 * gw * gw
                    p -= lr * (m[j] / (1 - 0.9 ** step)) / (np.sqrt(v[j] / (1 - 0.999 ** step)) + 1e-8)
            if Xv is not None:
                qp = self.predict(Xv)
                lv = decision_metrics(qp, yv, gv)[1] if gv is not None else float(np.mean(np.abs(qp - yv)))
                if log:
                    log(f'  epoch {ep:3d}  val {"regret" if gv is not None else "MAE"} {lv:.4f}')
                if lv < best:
                    best, best_p = lv, ([W.copy() for W in self.W], [b.copy() for b in self.b])
        if best_p is not None:
            self.W[:], self.b[:] = best_p
        return self

    def save(self, path):
        np.savez(path, mu=self.mu, sd=self.sd, ysd=self.ysd, n=len(self.W),
                 **{f'W{k}': W for k, W in enumerate(self.W)}, **{f'b{k}': b for k, b in enumerate(self.b)})

    @classmethod
    def load(cls, path):
        z = np.load(path)
        if 'members' in z:
            return Ensemble.load(path)
        return cls._from(z, '')

    @classmethod
    def _from(cls, z, p):
        m = cls.__new__(cls)
        n = int(z[p + 'n'])
        m.W = [z[f'{p}W{k}'] for k in range(n)]
        m.b = [z[f'{p}b{k}'] for k in range(n)]
        m.mu, m.sd, m.ysd = z[p + 'mu'], z[p + 'sd'], float(z[p + 'ysd'])
        return m


class Ensemble:
    """Mean of several MLPs fit with different seeds (variance reduction of the argmax)."""

    def __init__(self, members):
        self.members = list(members)

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.members], axis=0)

    def save(self, path):
        d = {'members': len(self.members)}
        for j, m in enumerate(self.members):
            p = f'e{j}_'
            d.update({p + 'mu': m.mu, p + 'sd': m.sd, p + 'ysd': m.ysd, p + 'n': len(m.W)})
            d.update({f'{p}W{k}': W for k, W in enumerate(m.W)})
            d.update({f'{p}b{k}': b for k, b in enumerate(m.b)})
        np.savez(path, **d)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls([MLP._from(z, f'e{j}_') for j in range(int(z['members']))])


# ------------------------------------------------------------------------------------------------ policy
class QFleet(Fleet):
    """Split-merge fleet whose dispatch is argmax of a learned option value over the options and WAIT
    (model None: the greedy base policy pi_0). K >= 2: rollout with this policy as the continuation over the
    top-K candidates of Q plus WAIT; with topm = K these are exactly the base greedy's top-K options, so Q shapes
    the continuation, not the candidate set.

    explore / recorder are used only while generating training data (see `gen_mission`)."""

    def __init__(self, world, model=None, K=0, seed=0, sampled=False, topm=0, margin=0.0, nowait=False,
                 kbase='self', **kw):
        p = dict(GREEDY)
        p.update(kw)
        super().__init__(world, 'splitmerge', seed=seed, sampled=sampled, **p)
        self.model, self.K, self.topm, self.margin, self.nowait = model, K, topm, margin, nowait
        self.kbase = kbase                          # base policy of the K-candidate rollout: 'self' or 'greedy'
        self.explore, self.recorder, self.erng = 0.0, None, np.random.default_rng(seed + 7919)
        self.n_choose = 0
        self.ocache, self.qcache = {}, {}           # shared with clones (copy.copy keeps the references)

    # option generation is a pure function of the decision state in expected mode (forge/plan/alns.Decoder, tested
    # there and in tests/learn), so continuations that revisit a state reuse its options and Q values
    def _skey(self, idle, t):
        return (t, tuple((b, tuple(self.bodies[b].units), self.bodies[b].node) for b in idle),
                tuple(tuple(u.att) for u in self.units), tuple(self.pool.values()))

    def options(self, task, idle, t):
        if self.sampled or self.fx is not None:
            return Fleet.options(self, task, idle, t)
        key = (task.id, self.remaining[task.id], self._skey(idle, t))
        out = self.ocache.get(key)
        if out is None:
            out = Fleet.options(self, task, idle, t)
            if len(self.ocache) >= CACHE_MAX:
                self.ocache.clear()
            self.ocache[key] = out
        return out

    def _eval(self, task, members, units, shape, t, latched, mounts=None):
        job = Fleet._eval(self, task, members, units, shape, t, latched, mounts)
        if job is not None:
            job.info['shape'] = shape
        return job

    # ranking of candidates (options + WAIT, WAIT = index len(opts)) under this policy
    def qvalues(self, opts, t, X=None):
        if self.model is None:                       # pi_0 greedy: score; WAIT = 0 (greedy commits only score > 0)
            return np.r_[[self.score_of(o, t) for o in opts], 0.0]
        if X is None:
            X = features(self, opts, t)
        q = self.model.predict(X)
        sc = X[:-1, IX['score']]
        g = int(np.argmax(sc)) if len(opts) and sc.max() > 0 else len(opts)      # the greedy rule's choice
        if self.topm and len(opts) > self.topm:            # restrict to the base rule's top-M options (+ WAIT)
            keep = set(np.argsort(-sc)[:self.topm].tolist()) | {g}
            q[[j for j in range(len(opts)) if j not in keep]] = -np.inf
        if self.nowait and g < len(opts):                  # WAIT only where the greedy rule would wait too
            q[-1] = -np.inf
        q[g] += self.margin                                # deviate from the greedy rule only on a margin
        return q

    def policy_index(self, opts, t, q=None):
        q = self.qvalues(opts, t) if q is None else q
        if self.model is None:
            i = int(np.argmax(q[:-1])) if len(opts) else len(opts)
            return i if len(opts) and q[i] > 0 else len(opts)
        return int(np.argmax(q))

    def continuation(self, opts, i, t, greedy=False, full=False):
        """J_pi after committing candidate i at t (WAIT: resume at the next time a body frees up).
        full=False: known tasks only (what a rollout planner can compute at decision time; used by the K-rollout).
        full=True (training targets only): the rest of the training mission, future arrivals included, under pi --
        the policy still sees each task only once it is released; the same future for every candidate (paired).
        greedy=True: the continuation follows the greedy rule instead of this policy."""
        c = self.clone()
        c.__class__ = QFleet
        c.K, c.explore, c.recorder = 0, 0.0, None
        if greedy:
            c.model = None
        fut = sorted({tk.release for tk in self.w.tasks if tk.release > t}) if full else []
        known = math.inf if full else min(t, getattr(self, '_known', math.inf))
        c._known = known                            # features in the clone read only the tasks known at t
        if i < len(opts):
            c.commit(opts[i], t)
            c.loop(sorted(set(fut) | {t}), known=known)
        else:
            nxt = sorted(s.free for s in c.bodies.values() if s.free > t)
            pend = sorted(set(fut) | set(nxt[:1]))
            if pend:
                c.loop(pend, known=known)
        return c.value

    def choose(self, opts, t):
        if not opts:
            return None
        self.n_choose += 1
        X = q = None
        memo = self.model is not None and self.recorder is None and not self.sampled and self.fx is None
        if memo:
            key = (tuple(sorted(self.remaining.items())), self._skey([b for b, s in self.bodies.items()
                                                                      if s.free <= t], t),
                   tuple(sorted({o.task for o in opts})), getattr(self, '_known', math.inf))
            hit = self.qcache.get(key)
            if hit is not None and len(hit) == len(opts) + 1:
                q = hit
        if q is None:
            X = features(self, opts, t) if (self.model is not None or self.recorder is not None) else None
            q = self.qvalues(opts, t, X)
            if memo:
                if len(self.qcache) >= CACHE_MAX:
                    self.qcache.clear()
                self.qcache[key] = q
        i = self.policy_index(opts, t, q)
        if self.K >= 2:
            # rollout with the learned continuation over the top-K candidates of q (with topm = K: exactly the base
            # greedy's top-K options), plus WAIT always (same candidate set as forge.exec.fleet.Rollout with WAIT)
            top = [int(j) for j in np.argsort(-q)[:self.K] if np.isfinite(q[j])]
            if len(opts) not in top:
                top.append(len(opts))
            vals = [self.continuation(opts, j, t, greedy=self.kbase == 'greedy') for j in top]
            i = int(top[int(np.argmax(vals))])
        if self.recorder is not None:
            self.recorder.record(self, opts, t, X, q, i)
        if self.explore and self.erng.random() < self.explore:
            top = list(np.argsort(-q)[:8])
            i = int(self.erng.choice(top))
        return opts[i] if i < len(opts) else None


class Recorder:
    """Advantage targets at a random subset of the behaviour policy's decisions: the policy's choice, its top
    `n_top` candidates, `n_rand` random other options, and WAIT, each valued by the policy's own continuation."""

    def __init__(self, p_rec=0.5, n_top=4, n_rand=3, max_dec=15, seed=0, full=False):
        self.p_rec, self.n_top, self.n_rand, self.max_dec = p_rec, n_top, n_rand, max_dec
        self.full = full                            # full-mission targets (future arrivals) instead of known tasks
        self.rng = np.random.default_rng(seed)
        self.X, self.y, self.v, self.g, self.pi, self.meta = [], [], [], [], [], []
        self.n_dec = 0

    def record(self, f, opts, t, X, q, i_pi):
        if self.n_dec >= self.max_dec or self.rng.random() >= self.p_rec:
            return
        n = len(opts)
        order = [int(j) for j in np.argsort(-q)]
        cand = [i_pi] + [j for j in order[:self.n_top] if j != i_pi]
        rest = [j for j in range(n) if j not in cand]
        if rest:
            cand += [int(j) for j in self.rng.choice(rest, min(self.n_rand, len(rest)), replace=False)]
        if n not in cand:
            cand.append(n)
        vals = np.array([f.continuation(opts, j, t, full=self.full) for j in cand])
        scale = value_scale(f, t)
        Xc = features(f, opts, t, scale)[cand] if X is None else X[cand]
        self.X.append(Xc)
        self.y.append((vals - vals[0]) / scale)
        self.v.append(vals)
        self.g.append(np.full(len(cand), self.n_dec))
        self.pi.append(np.r_[1, np.zeros(len(cand) - 1)])
        self.meta.append(np.tile([t, scale, n], (len(cand), 1)))
        self.n_dec += 1

    def arrays(self):
        if not self.X:
            return None
        return dict(X=np.vstack(self.X), y=np.concatenate(self.y), v=np.concatenate(self.v),
                    g=np.concatenate(self.g), pi=np.concatenate(self.pi), meta=np.vstack(self.meta))


# ------------------------------------------------------------------------------------------------ data generation
def train_config(seed):
    """Training-mission condition drawn from the seed: 6-20 bases, load 3-5 (6 is held out), drift 0-5,
    arrival share 0.5 (0.8 is held out), scale 3, connector as the catalogue default (hotdock held out)."""
    assert seed >= TRAIN_SEED0, 'training missions use seeds >= 1000 (dev seeds 0-11 are never trained on)'
    r = np.random.default_rng(10_000_019 + seed)
    nb = int(r.choice([6, 7, 8, 9, 10, 11, 12, 14, 16, 20], p=[.11, .11, .18, .11, .14, .08, .14, .05, .04, .04]))
    return dict(n_bases=nb, load=float(np.round(r.uniform(3.0, 5.0), 2)), drift=float(np.round(r.uniform(0, 5), 1)),
                scale=3.0, arrival_share=0.5)


def world_of(seed, world='v1'):
    """Mission generator name for a seed: 'v1' (forge.mission.world.generate); 'v2first' (the first dev world v2:
    world.V2_0 with v1's rubble gaps, no heavy_site / phases -- the v2 the learned value was trained on); 'v2' (the
    current world.V2, i.e. the paper world, W-a); 'mix' (v2first on odd seeds, v1 on even)."""
    return world if world in ('v1', 'v2first', 'v2', 'v2var', 'v2ph') else ('v2first' if seed % 2 else 'v1')


def phase_strength(seed):
    """'v2var' training / validation worlds: world.V2 (paper-world-v1: manip on, phases off) with demand phases
    (n as world.V2_PHASES) of strength U[0, 3] per seed, so the policy reads demand shifts from what it observes and
    covers both the frozen world (no phases) and the demand-shift condition (V2_PHASES)."""
    return float(np.round(np.random.default_rng([seed, 4242]).uniform(0.0, 3.0), 2))


def make_world(seed, cfg, world='v1'):
    from forge.mission import world as W
    wn = world_of(seed, world)
    if wn == 'v1':
        return W.generate(seed, **cfg)
    if wn == 'v2first':                 # every knob V2 added after V2_0 switched off (generate_v2 docstring)
        return W.generate_v2(seed, **cfg, **W.V2_0, **{k: None for k in W.V2 if k not in W.V2_0})
    if wn == 'v2ph':                    # the demand-shift condition (world.V2_PHASES)
        return W.generate_v2(seed, **cfg, phases=W.V2_PHASES['phases'])
    if wn == 'v2var':
        return W.generate_v2(seed, **cfg, phases=(phase_strength(seed), W.V2_PHASES['phases'][1]))
    return W.generate_v2(seed, **cfg)


def gen_mission(seed, model_path=None, out_dir='results/learn/data', p_rec=None, explore=0.1, tag='', topm=0,
                margin=0.0, nowait=False, rep=0, world='v1', full=False):
    """Run the behaviour policy (pi_k with epsilon exploration) on one training mission and write its advantage
    targets to out_dir/m{seed}.npz. Returns (path, n decisions, mission frac)."""
    from forge.exec import fleet as _fleet
    cfg = train_config(seed)
    w = make_world(seed, cfg, world)
    model = MLP.load(model_path) if model_path else None
    # decisions recorded per mission ~ constant across sizes (large fleets have many more decisions)
    p = p_rec if p_rec is not None else min(0.5, 12.0 / (5.0 * cfg['n_bases']))
    rec = Recorder(p_rec=p, seed=seed + 7777 * rep, max_dec=15 if cfg['n_bases'] <= 12 else 6, full=full)
    f = QFleet(w, model, seed=seed, topm=topm, margin=margin, nowait=nowait)
    f.explore, f.recorder = explore, rec
    f.erng = np.random.default_rng(seed + 7919 + 7777 * rep)       # replicates explore differently
    r = f.run()
    _fleet.ROUTERS.pop(id(w), None)              # memory: per-world router caches
    arr = rec.arrays()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f'm{seed}.npz')
    if arr is not None:
        np.savez_compressed(path + '.tmp.npz', seed=seed, frac=r['frac'], tag=tag,
                            cfg=np.array([cfg['n_bases'], cfg['load'], cfg['drift']]), **arr)
        os.replace(path + '.tmp.npz', path)
    return path, rec.n_dec, r['frac']


def load_dir(d):
    """Concatenate every mission file in d; group ids made unique; returns dict of arrays + per-row seed."""
    out = {k: [] for k in ('X', 'y', 'v', 'g', 'pi', 'meta', 'seed')}
    g0 = 0
    for fn in sorted(os.listdir(d)):
        if not (fn.startswith('m') and fn.endswith('.npz')) or '.tmp' in fn:
            continue
        z = np.load(os.path.join(d, fn))
        for k in ('X', 'y', 'v', 'pi', 'meta'):
            out[k].append(z[k])
        out['g'].append(z['g'] + g0)
        g0 += int(z['g'].max()) + 1
        out['seed'].append(np.full(len(z['y']), int(z['seed'])))
    return {k: np.concatenate(v) for k, v in out.items()} if out['X'] else None


def decision_metrics(q, y, g):
    """Per decision: top-1 agreement with the target argmax, and regret (target max - target at argmax q)."""
    acc, reg = [], []
    for k in np.unique(g):
        m = g == k
        qi, yi = q[m], y[m]
        acc.append(np.argmax(qi) == np.argmax(yi))
        reg.append(yi.max() - yi[np.argmax(qi)])
    return float(np.mean(acc)), float(np.mean(reg))
