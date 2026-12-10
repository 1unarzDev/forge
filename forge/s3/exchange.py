"""Fleet-level exchange bound N2 (derivation: PROOF_N2 of the research loop, not in this repository).

    pi^phi(beta) = J_L - (J(T_{-k} u {phi_beta}) - V_phi)

phi_beta is a phantom column in task k with key beta = (arm part A, base part B): bill A + B, base bill B, time 0
(V_phi = v_phi - attach.(A + B), v_phi = the most a column of task k can be worth, supplied by the caller), and an
assembly-optimistic signature: every first build, rebuild and strip it takes
part in needs NONE, and it can help as a peer at the top lift level.  T_{-k} = the library tables with task k's
columns removed, so task k can be served by phi alone.  Links, robot sharing, stages, helper kits and peers all stay
inside the solve, which runs on solve_J's deterministic path (solve_det, A1), exactly like J_L.

The bound (PROOF_N2 s3, valid under (T) t_hat <= t only):
    gain_alone(x) <= max(0, max_e [v_hat_e(x) - pi^lo(beta_e(x))])
over x's entries e whose full bill fits inv.  beta_e = (arm bill + extra bill of entry e, base bill), and
v_hat_e = the entry's optimistic value - attach.(full bill of e).  The extra bill of an entry is the same for every body (it
comes from the evaluator entry, not from the body), so the bound needs no evaluation.

Envelopes (PROOF_N2 s4): with c_t = attach_t + T_DETACH (0 for core) and M_t = the most of type t that any other
task's library column holds (the most a link can keep),
    cost(beta, p) = sum_t c_t * max(0, min(beta_t, M_t) - p_t),    p <= beta meaning p_A <= A and p_B <= B
    lo(beta) = max over points p <= beta of [pi_lo(p) - cost(beta, p)]
    hi(beta) = min(J_L.hi, min over points q >= beta of [pi_hi(q) + cost(q, beta)])
    pi_lo(p) = J_L.lo - (J^phi(p).hi - V_phi(p)),    pi_hi(p) = J_L.hi - (J^phi(p).lo - V_phi(p)) if the returned
    plan uses phi, else J_L.hi
    mid = (lo + hi) / 2;  exact iff hi - lo <= 1e-6.
Lattice key (`project`): kappa(beta): B' = min(B, M), A' = min(A, M - B') per type.  cost(beta, kappa(beta)) = 0, so
the projection is free in lo (PROOF s4).  Lattice rule: the zero key, then `must` keys, then the remaining distinct
keys by descending count (ties: ascending lexicographic key), capped at `cap`; points are solved in sorted order.

API: solve_det, plan_usage, binding_types (descriptive only, not used by the lattice), project, build_pi -> PiTask
(.lo/.hi/.mid/.exact/.bound(v, bill, base_bill)/.add_point/.summary, n_solves, cpu, points), gain_from_pi, gate_n2.

Consolidation (2026-12): the per-body helpers that read the research loop's evaluator table (entry_bills, entries_of,
v_of, v_hat_of, bound_hat, bound_eval, exact_gain, body_bill, base_bill) were built on the quarantined
forge.analytic.tasks / forge.s3.evaltab and are not carried over.  Column values come from alloc.column_value (the
mission model's 'v'); the phantom's value v_phi is an explicit argument (no fixed PEN).  Solver settings of the
deterministic path (J_ITER, J_DET, DET_SEED, DEPOT) are the research loop's defaults, as module constants."""
from __future__ import annotations
import math
import time
import numpy as np

PI_CAP = 256
EPS = 1e-6
J_ITER, J_DET = 40, 20.0                              # lazy-loop rounds and CP-SAT deterministic seconds per solve
DET_SEED = 0                                          # CP-SAT random seed of the deterministic path
DEPOT = dict(scenario='pre', rail=1, prop=0)          # depot setting of the solves (helpers pre-assembled, one rail)


# ----------------------------------------------------------------------------------------------- basics
def _types():
    from forge.analytic.params import TYPES, TI
    return TYPES, TI['core']


def _vec(bill):
    from forge.analytic.params import pad_bill
    return np.asarray(pad_bill(np.asarray(bill)), int)


def cvec():
    """c_t = attach_t + T_DETACH, 0 for core (core has no stock, keep or detach terms in solve_real)."""
    from forge.analytic.alloc import attach_cost
    from forge.analytic.params import P3
    _, core = _types()
    c = np.asarray(attach_cost(P3), float) + float(P3.T_DETACH)
    c[core] = 0.0
    return c


def solve_det(asm, tasks, inv, R, nlib=None, max_iter=J_ITER, det_time=J_DET, seed=DET_SEED, depot=None) -> dict:
    """alloc_v2.realizable_optimum on the deterministic path (one worker, fixed seed, deterministic time limit), plus
    pairs, helpers and kit bills of the returned plan.  nlib: per-task library column counts; used_added counts the
    plan columns at index >= nlib[k] (added columns)."""
    from forge.analytic import alloc_v2
    old = alloc_v2.RANDOM_SEED
    alloc_v2.set_random_seed(seed)
    try:
        t0 = time.process_time()
        J = alloc_v2.realizable_optimum(asm, tasks, np.asarray(inv), int(R), max_iter=max_iter, det_time=det_time,
                                        workers=1, **(DEPOT if depot is None else depot))
        cpu = time.process_time() - t0
    finally:
        alloc_v2.set_random_seed(old)
    kits = J.get('kits') or []
    kb = [None if body is None else asm.L.body_bill(*body).astype(int).tolist() for body in kits]
    return dict(lo=float(J['lo']), hi=float(max(J['hi'], J['lo'])), exact=bool(J['exact']), cpu=float(cpu),
                used_added=None if nlib is None else int(sum(int(j >= list(nlib)[k]) for _, k, j in J['plan'])),
                plan=[tuple(int(v) for v in x) for x in J.get('plan', [])],
                pairs=[tuple(int(v) for v in x) for x in J.get('pairs', [])],
                helpers=[int(h) for h in J.get('helpers', [])], kit_bills=kb,
                kits=[None if b is None else tuple(int(v) for v in b) for b in kits])


def plan_usage(J, tasks, R=None):
    """(use0, use1, robots, known): stock upper bounds of J's plan per stage and robots used (descriptive)."""
    TYPES, core = _types()
    n = len(TYPES)
    use0 = np.zeros(n, int); use1 = np.zeros(n, int)
    pairs = J.get('pairs'); known = pairs is not None and J.get('helpers') is not None
    outl = {int(a) for a, _ in (pairs or [])}
    for s, k, j in J['plan']:
        b = _vec(tasks[int(k)]['bill'][int(j)])
        if int(s) == 0:
            use0 += b
            if int(k) not in outl:
                use1 += b
        else:
            use1 += b
    nh = 0
    for h, kb in zip(J.get('helpers') or [], J.get('kit_bills') or []):
        if h and kb is not None:
            use0 += int(h) * _vec(kb); use1 += int(h) * _vec(kb); nh += int(h)
    return use0, use1, len(J['plan']) - len(pairs or []) + nh, known


def binding_types(JL, base, inv, R=None) -> np.ndarray:
    """Descriptive only (the pi^phi lattice does not project on it): types with slack <= 0 in J_L's plan, plus core
    when the robots used reach R."""
    TYPES, core = _types()
    inv = _vec(inv)
    use0, use1, robots, _ = plan_usage(JL, base)
    slack = inv - np.maximum(use0, use1)
    out = [t for t in range(len(TYPES)) if t != core and slack[t] <= 0]
    if robots >= (int(inv[core]) if R is None else int(R)):
        out.append(core)
    return np.array(sorted(out), int)


def gain_from_pi(v, pi):
    return max(0.0, float(v) - float(pi))


def gate_n2(bound) -> bool:
    """N2 passes a body iff its bound on gain_alone is > 0."""
    return bool(float(bound) > 0.0)


# ----------------------------------------------------------------------------------------------- phantom solve
class _LProxy:
    """asm.L with one extra base row (the phantom's base bill); everything else delegates to the real library."""

    def __init__(self, L, bb):
        self._L = L
        Bb = np.asarray(L.bbill)
        self.bbill = np.vstack([Bb, np.asarray(bb, Bb.dtype)[None, :Bb.shape[1]]])

    def __getattr__(self, name):
        return getattr(self._L, name)


class _PhantomAsm:
    """Assembly whose phantom body PH = (-1, n_bases) needs NONE for every first build, rebuild (either side) and
    strip, and helps as a peer at the top level; every other body is answered by the real Assembly."""

    def __init__(self, asm, base_bill_vec):
        from forge.analytic.alloc_v2 import NONE
        self._asm, self._none = asm, NONE
        self.levels = asm.levels
        self.L = _LProxy(asm.L, base_bill_vec)
        self.PH = (-1, int(np.asarray(asm.L.bbill).shape[0]))

    def _is(self, x):
        return x is not None and (int(x[0]), int(x[1])) == self.PH

    def need(self, src, dst):
        if self._is(src) or self._is(dst):
            return self._none, 0
        return self._asm.need(src, dst)

    def first(self, cols):
        r = [self.need(None, (a, b)) for a, b in zip(cols['a'], cols['b'])]
        return np.array([x[0] for x in r], int), np.array([x[1] for x in r], int)

    def strip(self, cols):
        return [(self._none, 0) if self._is((a, b)) else self._asm.strip(dict(a=[a], b=[b]))[0]
                for a, b in zip(map(int, cols['a']), map(int, cols['b']))]

    def helper_level(self, cols):
        top = len(self.levels) - 1
        return np.array([top if self._is((a, b)) else int(self._asm.helper_level(dict(a=[a], b=[b]))[0])
                         for a, b in zip(map(int, cols['a']), map(int, cols['b']))], int)

    def kits(self, *a, **kw):
        return self._asm.kits(*a, **kw)


def project(bill, base_bill_vec, M) -> tuple:
    """kappa(beta) as a hashable key (A', B'): B' = min(B, M), A' = min(A, M - B'), A = bill - base bill.
    kappa(beta) <= beta part by part and cost(beta, kappa(beta)) = 0 (PROOF_N2 s4)."""
    bill, B = _vec(bill), _vec(base_bill_vec)
    A = bill - B
    M = np.asarray(M, int)
    Bp = np.minimum(B, M)
    Ap = np.minimum(A, M - Bp)
    return tuple(int(x) for x in Ap), tuple(int(x) for x in Bp)


class PiTask:
    """pi^phi envelopes of one task k.  points: {(A, B) key: record}."""

    def __init__(self, asm, base, inv, R, k, JL, v_phi, cap=PI_CAP):
        """v_phi: the most a column of task k can be worth (alloc.column_value units, before the build charge); the
        bound is valid for bodies whose value does not exceed it."""
        TYPES, core = _types()
        self.asm, self.base, self.inv, self.R, self.k = asm, base, _vec(inv), int(R), int(k)
        self.JL_lo, self.JL_hi, self.JL_exact = float(JL['lo']), float(JL['hi']), bool(JL['exact'])
        self.cap, self.core = int(cap), core
        self.c = cvec()
        others = [_vec(np.asarray(c['bill'])).reshape(-1, len(TYPES)) for j, c in enumerate(base) if j != self.k and len(c['t'])]
        self.M = np.max(np.vstack(others), 0) if others else np.zeros(len(TYPES), int)
        self.M[core] = 0
        from forge.analytic.alloc import attach_cost
        from forge.analytic.params import P3
        self.att, self.v_phi = np.asarray(attach_cost(P3), float), float(v_phi)
        self.points: dict = {}
        self.n_solves = 0
        self.cpu = 0.0
        self.capped = 0
        self._P = None

    # -- solves
    def add_point(self, A, B):
        """Solve J(T_{-k} u {phi_(A,B)}) and add the point (A, B are int vectors: arm part, base part)."""
        A, B = _vec(A), _vec(B)
        key = (tuple(int(x) for x in A), tuple(int(x) for x in B))
        if key in self.points:
            return self.points[key]
        bill = A + B
        assert (A >= 0).all() and (B >= 0).all() and (bill <= self.inv).all(), 'phantom key must fit inv'
        pa = _PhantomAsm(self.asm, B)
        dt = np.asarray(self.base[self.k]['bill']).dtype if len(self.base[self.k]['t']) else np.int16
        phi = dict(bill=bill[None, :].astype(np.int16 if dt == np.int8 else dt), t=np.zeros(1, np.float32),
                   v=np.array([self.v_phi]), a=np.array([pa.PH[0]]), b=np.array([pa.PH[1]]), idx=np.arange(1))
        tasks = [phi if j == self.k else c for j, c in enumerate(self.base)]
        J = solve_det(pa, tasks, self.inv, self.R)
        self.n_solves += 1; self.cpu += J['cpu']
        Vphi = self.v_phi - float(bill @ self.att)
        used = [(s, j) for s, kk, j in J['plan'] if kk == self.k]
        rec = dict(key=key, A=A, B=B, Vphi=Vphi, J=dict(lo=J['lo'], hi=J['hi'], exact=J['exact'], cpu=J['cpu']),
                   lo=self.JL_lo - (J['hi'] - Vphi),
                   # J.lo bounds R_used(p) from below only if the returned plan uses phi (PROOF_N2 s2); else the cap
                   hi=(self.JL_hi - (J['lo'] - Vphi)) if used else self.JL_hi,
                   phi_used=bool(used), phi_stage=used[0][0] if used else None,
                   phi_linked=bool(used) and any(self.k in p for p in J['pairs']))
        self.points[key] = rec
        self._P = None
        return rec

    def _arrays(self):
        if self._P is None:
            recs = list(self.points.values())
            n, d = len(recs), len(self.inv)
            self._P = dict(A=np.array([r['A'] for r in recs], int).reshape(n, d),
                           B=np.array([r['B'] for r in recs], int).reshape(n, d),
                           lo=np.array([r['lo'] for r in recs]), hi=np.array([r['hi'] for r in recs]))
        return self._P

    def fits(self, bill) -> bool:
        b = _vec(bill)
        return bool((b <= self.inv).all() and b[self.core] <= self.R)

    def _split(self, bill, base_bill_vec):
        B = _vec(base_bill_vec)
        return _vec(bill) - B, B

    # -- envelopes
    def lo(self, bill, base_bill_vec) -> float:
        if not self.fits(bill):
            return math.inf
        A, B = self._split(bill, base_bill_vec)
        P = self._arrays()
        dom = (P['A'] <= A[None]).all(1) & (P['B'] <= B[None]).all(1)
        if not dom.any():
            return -math.inf
        m = np.minimum(A + B, self.M)[None]
        cost = (self.c[None] * np.maximum(0, m - (P['A'] + P['B']))).sum(1)
        return float((P['lo'] - cost)[dom].max())

    def hi(self, bill, base_bill_vec) -> float:
        if not self.fits(bill):
            return math.inf
        A, B = self._split(bill, base_bill_vec)
        P = self._arrays()
        up = (P['A'] >= A[None]).all(1) & (P['B'] >= B[None]).all(1)
        h = self.JL_hi
        if up.any():
            q = P['A'] + P['B']
            cost = (self.c[None] * np.maximum(0, np.minimum(q, self.M[None]) - (A + B)[None])).sum(1)
            h = min(h, float((P['hi'] + cost)[up].min()))
        return float(h)

    def mid(self, bill, base_bill_vec) -> float:
        lo = self.lo(bill, base_bill_vec)
        if lo == math.inf:
            return math.inf
        return 0.5 * (lo + self.hi(bill, base_bill_vec))

    def exact(self, bill, base_bill_vec) -> bool:
        if not self.fits(bill):
            return True
        return bool(self.hi(bill, base_bill_vec) - self.lo(bill, base_bill_vec) <= EPS)

    def bound(self, v, bill, base_bill_vec) -> float:
        """max(0, v - pi^lo(bill, base bill)): the N2 upper bound on the gain of a column of value <= v and this key."""
        return gain_from_pi(v, self.lo(bill, base_bill_vec))

    def summary(self) -> dict:
        return dict(k=self.k, n_points=len(self.points), n_solves=self.n_solves, cpu=self.cpu, capped=self.capped,
                    JL=[self.JL_lo, self.JL_hi, self.JL_exact], M=self.M.tolist(),
                    n_inexact=int(sum(not r['J']['exact'] for r in self.points.values())),
                    n_phi_unused=int(sum(not r['phi_used'] for r in self.points.values())),
                    n_phi_linked=int(sum(r['phi_linked'] for r in self.points.values())))


def build_pi(asm, base, inv, R, nlib, k, JL, bills, base_bills, v_phi, cap=PI_CAP, must=None, types=None) -> PiTask:
    """PiTask for task k.  bills [n, d] full bills and base_bills [n, d] their base bills (the class key).  must:
    [(bill, base bill)] always made points.  v_phi: see PiTask.  nlib and types are accepted for call compatibility
    and unused."""
    pt = PiTask(asm, base, inv, R, k, JL, v_phi, cap)
    Bl = np.asarray(bills, int); Bb = np.asarray(base_bills, int)
    Bl = Bl.reshape(-1, Bl.shape[-1]) if Bl.size else np.zeros((0, len(pt.inv)), int)
    Bb = Bb.reshape(-1, Bb.shape[-1]) if Bb.size else np.zeros((0, len(pt.inv)), int)
    assert len(Bl) == len(Bb)
    cnt: dict = {}
    for b, bb in zip(Bl, Bb):
        if pt.fits(b):
            key = project(b, bb, pt.M); cnt[key] = cnt.get(key, 0) + 1
    z = tuple([0] * len(pt.inv))
    first = [(z, z)] + [project(b, bb, pt.M) for b, bb in (must or []) if pt.fits(b)]
    order = list(dict.fromkeys(first))
    seen = set(order)
    rest = sorted((c for c in cnt if c not in seen), key=lambda c: (-cnt[c], c))
    room = max(0, cap - len(order))
    pt.capped = max(0, len(rest) - room)
    for key in sorted(order + rest[:room]):
        pt.add_point(np.array(key[0], int), np.array(key[1], int))
    return pt
