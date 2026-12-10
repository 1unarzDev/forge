"""S1 exact pruning rules R12-R15 (DEEP_PLAN_GEN_V2 s3).  D0048: a column may be dropped only by dominance that is
exact w.r.t. the evaluator (forge.analytic.tasks.evaluate, times ceiled to 1 s as in every column table).

Scope of 'exact'.  R12 / R14 dominance (bill <= and t <= ) is exact for any objective that is non-increasing in the
time and in every part count: the abstract allocation (alloc.solve_mip, seqsolve) and the static value
PEN - t - attach charge.  The realizable planner J (alloc_v2.realizable_optimum) also charges assembly capacity
(first build / rebuild / strip needs, peer helpers), which is not monotone in the bill: a dominated body could be
easier to assemble or a better peer helper.  R14's optional `need` argument restricts witnesses to bodies that are
no harder to build first; rebuild and peer-help effects are measured empirically (docs/experiments/S1RULES).
"""
from __future__ import annotations
import numpy as np
from forge.analytic.params import TI

# alloc_v2 need codes: NONE, PROP, RAIL, EITHER, BOTH, HELP = range(6)
def _realized(code, lev, prop, rail, h):
    """Is a first build of need `code` at lift level `lev` realized by a depot with a prop, a rail slot and a helper
    of level h (-1 = none)?  A capable helper stands in for any fixture (alloc_v2 OPTIONS)."""
    help_ = h >= lev
    return {0: True, 1: prop or help_, 2: rail or help_, 3: prop or rail or help_, 4: (prop and rail) or help_,
            5: help_}[int(code)]


def need_le(na, la, nb, lb, levels=3):
    """Is need (na, level la) no harder than (nb, lb): every depot that realizes B realizes A?"""
    return all(_realized(na, la, p, r, h) or not _realized(nb, lb, p, r, h)
               for p in (False, True) for r in (False, True) for h in range(-1, levels))


# --------------------------------------------------------------------------------------------------------------- R12
def r12_dominated(t_b, bill_b, t_a, bill_a):
    """R12 for one pair: body B (t_b, bill_b) is never useful for this task if a body A whose modules are a
    sub-multiset of B's (bill_a <= bill_b) is no slower.  Returns (holds = B prunable, explanation)."""
    sub = bool((np.asarray(bill_a) <= np.asarray(bill_b)).all())
    ok = sub and t_a <= t_b
    return ok, ('A is a sub-multiset of B and no slower: B never useful' if ok else
                'A is not a sub-multiset of B' if not sub else f'A slower ({t_a} > {t_b})')


def r12_prune(L, T):
    """R12 on one evaluate() entry T[A, B] (times ceiled): an arm body (a > 0, b) is dropped when some bare base b'
    whose bill is a sub-multiset of base b's (L.domB) is no slower: removing the appendage (and parts of the base)
    loses nothing.  Independent restatement of the first step of frontier.instance_columns.
    Returns (drop mask [A, B], witness base index [B] or -1)."""
    T = np.asarray(T, float)
    bare = np.where(L.domB, T[0][:, None], np.inf)            # [b', b]: time of bare base b' if bill_b' <= bill_b
    wit = np.argmin(bare, 0)
    t0 = bare[wit, np.arange(T.shape[1])]
    drop = np.isfinite(T) & (T >= t0[None, :])
    drop[0] = False
    return drop, np.where(np.isfinite(t0), wit, -1)


# --------------------------------------------------------------------------------------------------------------- R13
def r13_beam_variants(codes):
    """R13 (library symmetry 'adjacent beams commute'): the other orders of each run of adjacent beams.  The library
    keeps descending length only; returns the excluded permutations as code tuples."""
    from itertools import permutations
    codes = tuple(codes)
    out = set()
    i = 0
    while i < len(codes):
        j = i
        while j < len(codes) and codes[j].startswith('B') and codes[j][1:].isdigit():
            j += 1
        if j - i >= 2:
            for p in set(permutations(codes[i:j])):
                if p != codes[i:j]:
                    out.add(codes[:i] + p + codes[j:])
        i = max(j, i + 1)
    return sorted(out)


def r13_same_class(key_a, key_b):
    """R13: two bodies with the same canonical key (forge.gen.canon.key) are one body; a CP-SAT model keeps one
    representative and orders identical robots.  Returns (holds = same class, explanation)."""
    return key_a == key_b, 'same canonical class' if key_a == key_b else 'different canonical classes'


# --------------------------------------------------------------------------------------------------------------- R14
def r14_pareto(bill, t, need=None, chunk=512):
    """R14: column Pareto dominance by brute force.  Column j dominates i if t_j <= t_i, bill_j <= bill_i in every
    type (and, with need = (code[n], level[n]), j is no harder to build first) and (j is strictly better somewhere or
    j < i: one copy of identical columns survives).  Returns the keep mask (the Pareto set)."""
    bill = np.asarray(bill, np.int16); t = np.asarray(t, float)
    n = len(t)
    keep = np.ones(n, bool)
    idx = np.arange(n)
    if need is not None:
        code, lev = map(np.asarray, need)
        if n > 4000:
            raise ValueError('need-aware R14 brute force is limited to 4000 columns')
        easier = np.array([[need_le(code[j], lev[j], code[i], lev[i]) for i in range(n)] for j in range(n)])
    for s in range(0, n, chunk):
        r = slice(s, min(n, s + chunk))
        le = (bill[None, :, :] <= bill[r][:, None, :]).all(2) & (t[None, :] <= t[r][:, None])      # [i, j]: j <= i
        eq = (bill[None, :, :] == bill[r][:, None, :]).all(2) & (t[None, :] == t[r][:, None])
        dom = le & (~eq | (idx[None, :] < idx[r][:, None]))
        if need is not None:
            dom &= easier[:, r].T
        keep[r] = ~dom.any(1)
    return keep


def r14_witness(bill_q, t_q, bill_f, t_f):
    """For query columns (bill_q, t_q) and a candidate frontier (bill_f, t_f): does a frontier column dominate or equal
    each query (bill_f <= bill_q, t_f <= t_q)?  Completeness test of a frontier.  Returns bool [nq]."""
    out = np.zeros(len(t_q), bool)
    bf = np.asarray(bill_f, np.int16); tf = np.asarray(t_f, float)
    for s in range(0, len(t_q), 2048):
        bq = np.asarray(bill_q[s:s + 2048], np.int16); tq = np.asarray(t_q[s:s + 2048], float)
        out[s:s + 2048] = ((bf[None] <= bq[:, None]).all(2) & (tf[None] <= tq[:, None])).any(1)
    return out


# --------------------------------------------------------------------------------------------------------------- R15
def r15_pair_useful(t_pair, bill_pair, singles_t, singles_bill):
    """R15: a two-robot team column (two cores, bill_pair, time t_pair) is useful only if no single robot whose bill is
    within the pair's (one core fewer) serves no slower.  Returns (useful, explanation)."""
    st = np.asarray(singles_t, float); sb = np.asarray(singles_bill)
    if len(st):
        w = (sb <= np.asarray(bill_pair)[None, :]).all(1) & (st <= t_pair)
        if w.any():
            j = int(np.flatnonzero(w)[np.argmin(st[w])])
            return False, f'single column {j} (t={st[j]:g}) within the pair bill serves no slower: pair pruned'
    return True, 'no single within the pair bill is as fast: pair kept'


def r15_prune_pairs(cols, t_pair_fn=None, max_cols=200, rng=None):
    """Brute-force R15 over unordered pairs of the single-robot columns of one task (a random subset of max_cols
    columns when there are more).  Team time t_pair_fn(i, j); default min(t_i, t_j): the current evaluator has no
    cooperative capability, so a pair serves only as fast as its faster member.  Team bill = sum of both bills (two
    cores).  Every pair is tested against every single column of the task.  Returns (n pairs, n pruned)."""
    t = np.asarray(cols['t'], float); b = np.asarray(cols['bill'], np.int32)
    sel = np.arange(len(t))
    if len(t) > max_cols:
        sel = np.sort((rng or np.random.default_rng(0)).choice(len(t), max_cols, replace=False))
    npairs = pruned = 0
    for x, i in enumerate(sel):
        j = sel[x + 1:]
        if not j.size:
            continue
        tp = np.minimum(t[i], t[j]) if t_pair_fn is None else np.array([t_pair_fn(i, k) for k in j])
        bp = b[i][None, :] + b[j]
        w = ((b[None, :, :] <= bp[:, None, :]).all(2) & (t[None, :] <= tp[:, None])).any(1)
        npairs += int(j.size); pruned += int(w.sum())
    return npairs, pruned


# ---------------------------------------------------------------------------------------- R12/R14 assembly-aware (S1RULES-2)
class AAContext:
    """Assembly-aware dominance (D0185 c) over the column tables of ONE mission as the realizable planner J sees them
    (alloc_v2.solve_real): per column (task k, index j) the first-build need, the strip need and kept base, the
    peer-helper level, and the rebuild needs to / from every column of every other task (the only pairs J's model can
    use: a robot serves task a at stage 0 and task b != a at stage 1).

    A witness w replaces a column c of the same task without loss in ANY plan of J when
      (1) capability: t_w <= t_c and bill_w <= bill_c (stock and value PEN - t - attach charge monotone; part reuse is
          NOT, see (6));
      (2) first build: need(seed -> w) no harder than need(seed -> c) (need_le, lift levels included);
      (3) strip: if c's appendage can be taken off, w's can too with a need no harder and a kept base no larger, or
          w has no appendage and its bill is within c's kept base; if c cannot be stripped, nothing is required;
      (4) peer help: helper level of w >= that of c;
      (5) rebuild: for every column x of every other task, need(w -> x) <= need(c -> x) and need(x -> w) <= need(x -> c);
      (6) keep (found by the AA wave, x0.6 missions 1 and 13, +5.0 = T_DETACH each): parts a stage-0 robot keeps into
          its stage-1 body are refunded their attach charge AND spare a detach (alloc_v2: keep_in[b] <= n1[b], the
          rest of n0 is held or detached at T_DETACH each).  A stage-1 body with fewer parts of type t absorbs fewer,
          so bill_w < bill_c loses up to T_DETACH per part.  Required, per non-core type t:
          bill_w[t] >= min(bill_c[t], max over other-task columns x of bill_x[t]).
          (Stage 0 is monotone: a part w lacks is neither attached nor detached, net equal to c attaching and keeping it.)
    Then every plan using c maps to a plan using w with value >= and every capacity constraint still met (an easier
    need is realized by any option that realizes the harder one; alloc_v2 OPTIONS).  Exact w.r.t. J over the given
    column universe; helper kits are library bodies chosen independently of the columns."""

    def __init__(s, asm, tasks):
        s.asm, s.tasks = asm, tasks
        s.first = [asm.first(c) for c in tasks]
        s.strip = [asm.strip(c) for c in tasks]
        s.hlev = [asm.helper_level(c) if len(c['t']) else np.zeros(0, int) for c in tasks]
        L = asm.L
        s.base = [L.bbill[np.asarray(c['b'], int)] for c in tasks]
        s.calls = 0
        s.maxbill = []                     # per task k: elementwise max bill over the columns of every OTHER task
        nb = max((np.asarray(c['bill']).shape[1] for c in tasks if len(c['t'])), default=0)
        for k in range(len(tasks)):
            o = [np.asarray(c['bill']).max(0) for k2, c in enumerate(tasks) if k2 != k and len(c['t'])]
            s.maxbill.append(np.max(o, 0) if o else np.zeros(nb, int))

    def body(s, k, j):
        c = s.tasks[k]
        return int(c['a'][j]), int(c['b'][j])

    def need(s, src, dst):
        s.calls += 1
        return s.asm.need(src, dst)

    def why_not(s, k, c, w):
        """None if column w of task k assembly-dominates column c, else the first failed condition."""
        T = s.tasks[k]
        if not (T['t'][w] <= T['t'][c] and (T['bill'][w] <= T['bill'][c]).all()):
            return 'capability'
        f, fl = s.first[k]
        if not need_le(f[w], fl[w], f[c], fl[c]):
            return 'first'
        sc, sw = s.strip[k][c], s.strip[k][w]
        if sc is not None:
            aw = s.body(k, w)[0]
            if aw == 0:
                if not (np.asarray(T['bill'][w]) <= s.base[k][c] + (np.arange(len(s.base[k][c])) == 0)).all():
                    return 'strip'
            elif sw is None or not need_le(sw[0], sw[1], sc[0], sc[1]) or not (s.base[k][w] <= s.base[k][c]).all():
                return 'strip'
        if s.hlev[k][w] < s.hlev[k][c]:
            return 'peer'
        bwv, bcv = np.asarray(T['bill'][w]), np.asarray(T['bill'][c])
        keep = bwv >= np.minimum(bcv, s.maxbill[k][:len(bcv)])
        keep[TI['core']] = True
        if not keep.all():
            return 'keep'
        bc, bw = s.body(k, c), s.body(k, w)
        for k2, X in enumerate(s.tasks):
            if k2 == k:
                continue
            for x in range(len(X['t'])):
                bx = s.body(k2, x)
                a = s.need(bw, bx); b = s.need(bc, bx)
                if not need_le(a[0], a[1], b[0], b[1]):
                    return 'rebuild'
                a = s.need(bx, bw); b = s.need(bx, bc)
                if not need_le(a[0], a[1], b[0], b[1]):
                    return 'rebuild'
        return None

    def prune(s, k, cand, witnesses):
        """Columns in `cand` (indices into task k) that some column in `witnesses` assembly-dominates.  Returns
        (drop mask over cand, reasons: the failed condition of the last witness tried, per kept candidate)."""
        T = s.tasks[k]
        drop = np.zeros(len(cand), bool); why = []
        wl = np.asarray(witnesses, int)
        for i, c in enumerate(cand):
            ok = wl[(T['t'][wl] <= T['t'][c]) & (T['bill'][wl] <= T['bill'][c][None, :]).all(1)] if wl.size else wl
            r = 'no capability witness'
            for w in ok:
                r = s.why_not(k, c, int(w))
                if r is None:
                    break
            drop[i] = r is None
            why.append(r)
        return drop, why
