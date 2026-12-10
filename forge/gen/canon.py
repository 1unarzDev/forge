"""Canonical form, graph distance, skeleton classes and the random-grammar sampler (GEN/PLAN.md s1.1, s2.1).

Canonical form.  Two BodySpecs are the same body when their zero-pose geometry in the core frame is the same up to
the symmetry group of every module (a hub turned by 90 deg is the same hub, a beam has no front) and the same faces
are latched.  Units cannot share a place, so the geometry itself identifies the units and no graph-isomorphism
search is needed: every unit is turned to the lexicographically smallest orientation of its symmetry class, the ports
are renamed accordingly, and the body is renumbered breadth-first from the core with ports in catalogue order.
    canonical(spec) -> BodySpec      key(spec) -> 16 hex characters, equal iff the bodies are the same
The core frame is not divided out: left and right, front and rear are different bodies.

Graph distance (PLAN s2.1): tree edit distance between the core-rooted canonical trees.  Siblings have no order (each
sits on its own port, and the port is part of the label), so this is the constrained unordered edit distance (Zhang
1996; polynomial, children matched by assignment): insert / delete a unit 1, change type 1, change port or roll 0.5
(a relabel that changes both costs 1.5); loop mates add the difference of their counts.  It is a metric, and
|n_a - n_b| is a lower bound.

Skeleton class: the unordered rooted tree of role markers (C core, d rolling unit, s support on the datum, j joint,
t tool, n other) after in-line beams are removed, plus the number of loops.  topo_class is the coarse summary
(limbs, branching limb, closed loop) used for the sampler's diversity table.  (The research loop's held-out HM
classes -- forge/gen/splits_gen.py, classify(), trainable() -- belonged to the quarantined imitation trainer and are not
carried over.)"""
from __future__ import annotations
import hashlib
import math
import numpy as np
from .bodyspec import BodySpec, default_types, poses, roll_of, on_datum, library_keys

# ====================================================================================================== canonical form
def _code(R):
    return tuple(int(x) for x in np.ravel(R))


def _canon_unit(info, R):
    """(canonical orientation, port renaming old -> new) of a unit standing at orientation R."""
    if len(info.sym) == 1:
        return R, {p: p for p in info.ports}
    g = min(info.sym, key=lambda g: _code(R @ g))
    ren = {}
    for p in info.spec.ports:
        x, n = g.T @ np.array(p.pos, float), g.T @ np.array(p.out, float)
        ren[p.name] = next(q.name for q in info.spec.ports if q.kind == p.kind and q.part == p.part
                           and np.abs(np.array(q.pos) - x).max() < 1e-9 and np.abs(np.array(q.out) - n).max() < 1e-9)
    return R @ g, ren


def canonical(spec, types=None):
    T = types or default_types()
    if spec.abstract:                    # no geometry: the labelled graph in construction order is its own form
        o = spec.ordered(T)
        return BodySpec(o.types, o.edges, o.loops, o.phi, (), o.abstract, o.lib)
    R, _ = poses(spec, T)
    info = [T[t] for t in spec.types]
    cu = [_canon_unit(info[i], R[i]) for i in range(spec.n)]
    from forge.sim.morph import Morph
    m = Morph()
    for i, t in enumerate(spec.types):
        m.add(f'n{i}', t)
    for a, pa, b, pb, _ in spec.mates():
        qa, qb = cu[a][1][pa], cu[b][1][pb]
        roll = roll_of(info[a], qa, cu[a][0], info[b], qb, cu[b][0])
        assert roll is not None, 'mate faces are not opposed'
        m.attach(f'n{a}', qa, f'n{b}', qb, roll)
    c = BodySpec.from_morph(m, root='n0', types=T)
    phi = tuple(spec.phi[int(u[1:])] for u in c.uids) if spec.phi else ()
    return BodySpec(c.types, c.edges, c.loops, phi)


def key(spec, types=None):
    return _hash(canonical(spec, types))


def _hash(c):
    return hashlib.sha1(repr((c.types, c.edges, c.loops) + ((c.abstract,) if c.abstract else ())).encode()).hexdigest()[:16]


def same(a, b, types=None):
    return a.n == b.n and key(a, types) == key(b, types)


# ====================================================================================================== tree edit distance
def _tree(spec):
    """Children lists, labels (type, (parent port, child port, roll)) and a post-order of the core-rooted tree."""
    ch = spec.children()
    lab = [(spec.types[0], None)] + [(spec.types[i + 1], tuple(e[1:])) for i, e in enumerate(spec.edges)]
    post, stack = [], [0]
    while stack:
        u = stack.pop()
        post.append(u)
        stack += ch[u]
    post.reverse()
    size = [1] * spec.n
    for u in post:
        size[u] += sum(size[c] for c in ch[u])
    return ch, lab, post, size


def ted(a, b, canon=True, c_type=1.0, c_attach=0.5, types=None):
    """Graph distance of two bodies (see module docstring).  canon=False skips the canonicalisation (the caller
    passes canonical bodies)."""
    from scipy.optimize import linear_sum_assignment
    if canon:
        a, b = canonical(a, types), canonical(b, types)
    cha, la, pa, sa = _tree(a); chb, lb, pb, sb = _tree(b)
    Dt = np.zeros((a.n, b.n)); Df = np.zeros((a.n, b.n))
    for i in pa:
        ki = cha[i]
        for j in pb:
            kj = chb[j]
            fi, fj = sa[i] - 1, sb[j] - 1                        # the forests of children, deleted / inserted whole
            if not ki or not kj:
                f = fi + fj
            else:
                m, n = len(ki), len(kj)
                C = np.zeros((m + n, m + n))
                C[:m, :n] = Dt[np.ix_(ki, kj)]
                C[:m, n:] = np.array([sa[k] for k in ki], float)[:, None]
                C[m:, :n] = np.array([sb[l] for l in kj], float)[None, :]
                r, c = linear_sum_assignment(C)
                f = min(float(C[r, c].sum()),
                        fj + min(Df[i, l] - (sb[l] - 1) for l in kj),         # all of i's children go under one child of j
                        fi + min(Df[k, j] - (sa[k] - 1) for k in ki))
            Df[i, j] = f
            t = f + c_type * (la[i][0] != lb[j][0]) + c_attach * (la[i][1] != lb[j][1])
            if kj:
                t = min(t, sb[j] + min(Dt[i, l] - sb[l] for l in kj))         # j is inserted above i
            if ki:
                t = min(t, sa[i] + min(Dt[k, j] - sa[k] for k in ki))
            Dt[i, j] = t
    return float(Dt[0, 0]) + abs(len(a.loops) - len(b.loops))


def distance_to_set(spec, others, types=None):
    """d(m, S) = min over S (PLAN s2.1); `others` are canonical bodies.  inf for an empty set."""
    c = canonical(spec, types)
    best = math.inf
    for o in sorted(others, key=lambda o: abs(o.n - c.n)):
        if abs(o.n - c.n) >= best:
            break                                    # the size difference is a lower bound
        best = min(best, ted(c, o, canon=False))
        if best == 0:
            break
    return best


# ====================================================================================================== skeletons
def roles(spec, types=None):
    """Role marker of every unit: C core, d rolling unit, s passive support standing on the datum, j joint (a
    hinge or slide that is not a wheel, powered or free), t tool (a terminal with one active face that is none of
    the above), n anything else."""
    T = types or default_types()
    R, t = poses(spec, T)
    out = []
    for i, ty in enumerate(spec.types):
        info = T[ty]
        sp = info.spec
        if i == 0:
            out.append('C')
        elif info.rolling:
            out.append('d')
        elif info.support and on_datum(info, R[i], t[i]):
            out.append('s')
        elif any(d.kind in ('hinge', 'slide') and d.mode in ('pos', 'free') for d in sp.drives):
            out.append('j')
        elif sum(p.kind == 'F100' for p in sp.ports) == 1:
            out.append('t')
        else:
            out.append('n')
    return out


def _inline_beam(spec, T, ch, i):
    sp = T[spec.types[i]].spec
    return sp.family == 'S-beam' and len(ch[i]) == 1 and i > 0


def skeleton(spec, types=None):
    """Canonical string of the skeleton class."""
    T = types or default_types()
    ch = spec.children()
    ro = roles(spec, T)

    def enc(u):
        while _inline_beam(spec, T, ch, u):
            u = ch[u][0]
        return ro[u] + '(' + ''.join(sorted(enc(c) for c in ch[u])) + ')'
    return enc(0) + (f'L{len(spec.loops)}' if spec.loops else '')


def topology(spec, types=None):
    """Coarse descriptors: limbs = joints with no joint between them and the core; dof = joints; tools; branch = a
    unit beyond a joint with two or more children; loops; depth; drive = rolling units by kind."""
    T = types or default_types()
    ro = roles(spec, T)
    ch = spec.children()
    par = [None] + [e[0] for e in spec.edges]
    depth = [0] * spec.n; behind = [False] * spec.n
    for i in range(1, spec.n):
        depth[i] = depth[par[i]] + 1
        behind[i] = behind[par[i]] or ro[par[i]] == 'j'
    limbs = sum(ro[i] == 'j' and not behind[i] for i in range(spec.n))
    tr = sum(T[t].rolling and len(T[t].spec.drives) > 1 for t in spec.types)
    wh = sum(T[t].rolling for t in spec.types) - tr
    return dict(n=spec.n, limbs=limbs, dof=ro.count('j'), tools=ro.count('t'), loops=len(spec.loops),
                branch=any((behind[i] or ro[i] == 'j') and len(ch[i]) >= 2 for i in range(spec.n)),
                depth=max(depth), wheels=wh, tracks=tr)


def topo_class(spec, types=None):
    d = topology(spec, types)
    return f"limbs{min(d['limbs'], 3)}{'+' if d['limbs'] > 3 else ''}" + ('/branch' if d['branch'] else '') + ('/loop' if d['loops'] else '')


# ====================================================================================================== sampler
def sample_body(g, rng, n_lo=5, n_hi=None, p_close=0.5, p_early=0.03, need_bias=True, max_tries=200, accept=None):
    """One random valid body from grammar g (the RND baseline's proposal).  A target size is drawn uniformly in
    [n_lo, n_hi]; each step draws a module type uniformly among the types that have a legal action, then one of that
    type's legal (port, child port, roll) uniformly; an available loop closure is taken with probability p_close;
    STOP is taken at the target size (or earlier with probability p_early) as soon as it is legal.  need_bias: when
    the units left before the target are only as many as STOP still requires (pack, two rolling units, a third
    contact), the draw is restricted to types that meet a requirement.  A construction that reaches the unit cap
    without a legal STOP is discarded and redrawn; so is a body that `accept` (BodySpec -> bool) turns down.
    Returns (BodySpec, tries)."""
    n_hi = g.max_units if n_hi is None else min(n_hi, g.max_units)
    for attempt in range(1, max_tries + 1):
        s = g.reset()
        target = int(rng.integers(n_lo, n_hi + 1))
        while True:
            att, close, stop = g.legal(s)
            n = len(s.types)
            if stop and (n >= target or rng.random() < p_early or not (att.any() or close)):
                g.step(s, ('stop',))
                if accept is not None and not accept(g.spec(s)):
                    break
                return g.spec(s), attempt
            if close and rng.random() < p_close:
                g.step(s, close[int(rng.integers(len(close)))])
                continue
            if not att.any():
                break
            ty = att.any(axis=(0, 2))                       # [type]
            if need_bias:
                need = g.needs(s)
                if need['count'] and max(target, n + 1) - n <= need['count'] + 0:
                    want = ty & need['types']
                    if want.any():
                        ty = want
            ti = int(rng.choice(np.flatnonzero(ty)))
            pc = np.argwhere(att[:, ti, :])
            p, c = pc[int(rng.integers(len(pc)))]
            g.step(s, g.action(s, int(p), ti, int(c)))
    raise RuntimeError(f'no valid body in {max_tries} tries')


def sample(n, seed=0, grammar=None, **kw):
    """n random valid bodies; returns (specs, mean tries per body)."""
    from .grammar import Grammar
    g = grammar or Grammar()
    rng = np.random.default_rng(seed)
    out, tries = [], 0
    for _ in range(n):
        b, k = sample_body(g, rng, **kw)
        out.append(b); tries += k
    return out, tries / max(n, 1)


def _entropy(counts):
    p = np.array(list(counts), float); p = p[p > 0] / p.sum()
    return float(-(p * np.log2(p)).sum())


def diversity(specs, types=None, pairs=300, seed=0, classifier=None):
    """Diversity statistics of a set of bodies across topology classes.  classifier: optional callable
    BodySpec -> label, tabulated when given (key 'hm_classes')."""
    T = types or default_types()
    can = [canonical(b, T) for b in specs]
    keys = [_hash(c) for c in can]
    sk, tc, topo = {}, {}, []
    for c in can:
        k = skeleton(c, T); sk[k] = sk.get(k, 0) + 1
        k = topo_class(c, T); tc[k] = tc.get(k, 0) + 1
        topo.append(topology(c, T))
    use = {}
    for c in can:
        for t in set(c.types):
            use[t] = use.get(t, 0) + 1
    rng = np.random.default_rng(seed)
    d = []
    if len(can) > 1:
        for _ in range(pairs):
            i, j = rng.choice(len(can), 2, replace=False)
            d.append(ted(can[i], can[j], canon=False))
    N = len(specs)
    uniq = {}
    for k, c in zip(keys, can):
        uniq.setdefault(k, c)
    inlib = sum(bool(library_keys(c, T)) for c in uniq.values())
    arr = lambda f: np.array([x[f] for x in topo], float)
    out = dict(n=N, unique=len(uniq), unique_share=len(uniq) / max(N, 1),
               skeleton_classes=len(sk), skeleton_entropy_bits=_entropy(sk.values()),
               skeleton_singletons=sum(v == 1 for v in sk.values()), skeleton_top_share=max(sk.values()) / max(N, 1),
               topo_classes=dict(sorted(tc.items(), key=lambda kv: -kv[1])), topo_entropy_bits=_entropy(tc.values()),
               units=dict(mean=float(arr('n').mean()), min=int(arr('n').min()), max=int(arr('n').max()),
                          hist={int(k): int(v) for k, v in zip(*np.unique(arr('n'), return_counts=True))}),
               dof=dict(mean=float(arr('dof').mean()), max=int(arr('dof').max()),
                        hist={int(k): int(v) for k, v in zip(*np.unique(arr('dof'), return_counts=True))}),
               limbs_hist={int(k): int(v) for k, v in zip(*np.unique(arr('limbs'), return_counts=True))},
               loop_share=float((arr('loops') > 0).mean()), tracked_share=float((arr('tracks') > 0).mean()),
               types_used=len(use), types_total=len(T.names) - 1,
               type_share={t: use.get(t, 0) / max(N, 1) for t in T.names if t != 'core'},
               in_library_grammar=inlib, in_library_grammar_share=inlib / max(len(uniq), 1),
               ted=dict(pairs=len(d), mean=float(np.mean(d)) if d else 0.0, median=float(np.median(d)) if d else 0.0,
                        p10=float(np.percentile(d, 10)) if d else 0.0, min=float(np.min(d)) if d else 0.0))
    if classifier is not None:
        hm = {}
        for c in can:
            k = str(classifier(c)); hm[k] = hm.get(k, 0) + 1
        out['hm_classes'] = dict(sorted(hm.items(), key=lambda kv: -kv[1]))
    return out
