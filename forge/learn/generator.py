"""Body generator over the catalogue-v2 design space (SYSTEM s5.2; BRIEF Amendment 3: "a scalable algorithm that
learns which morphologies to generate (unseen as well)"; 12-05: "the sheer number of combinations").

Design space. A body is a polyomino of base modules (side-by-side latches) x a base type per cell x attachment
placements on top faces (lifter, camera, arm, gripper) x an optional 2-stage stack (a base with its own lifter carried
on a ground lifter). Shapes are fixed polyominoes with the long side along x (the executor's travel axis: gap_ok and
the router check along body x), identified under the axis-preserving symmetries {id, flip x, flip y, rotate 180};
a design is identified under the automorphisms of its shape (same mechanics). `count_space` gives the exact counts.

Evaluator. `evaluate(design, spec)` scores a design for a task spec with the capability layer (forge/cap), following
the executor's job model (forge/exec/fleet.py `_ecore`): members drive to the pick unloaded and singly, dock in
ceil(log2 n) rounds, do the work (load totes / rigid item, lift, grasp, hitch), then the merged body drives the
loaded leg. Value rate = items x worth / (bases x seconds), the greedy dispatcher's score.

Learned value / generator. `features()` maps (design, spec) to physics-typed graph features built from module
datasheet properties (masses, wheel radius and mu, motor stall torque and no-load speed, continuous rating, lifter
force and stroke, gripper payload, arm reach and joint torques), body-graph statistics (cells, mated faces, cycles,
leaves, diameter, column profile, support extents, CoM offset, attachment-cell distances to the support edge) and the
task's route terrain -- never module identities, so an unseen base or attachment type is scored from its datasheet.
`ValueNet` is a numpy MLP with a feasibility head (logistic) and a log-rate head trained on capability-layer
evaluations of random designs on random task specs (self-play over random missions; no library to imitate).
`Generator.propose(spec, inventory)` enumerates or samples thousands of designs the inventory can build, scores them
with the model, and returns the top k (optionally verified by the capability layer, `verify=`).

Run the held-out study with scripts/gen_heldout.py and the mission study with scripts/gen_missions.py.

Executor glue: Fleet(gen=Generator, gen_k=4, gen_mode='add' | 'fallback') in forge/exec/fleet.py (`_gen_options`;
default gen=None is bit-identical). Mission arms in gen_missions: greedy-gen, greedy-genfb, rollout-gen.

Status (2026-12-07, evidence map: Ongoing work, no fresh row). Design level (87 held-out tasks, exhaustive optimum
over <= 5 cells): top-1 regret model 0.073 vs rows/blocks 0.119, additive-trait ridge 0.397, random@8 0.745; unseen
Bbig 0.163; unseen task family (grasp/drag) 0.345 -- fails. Mission level, headline condition (sampled physical layer,
--faults on, exact keys, cold caches), off-menu mix (manip share 0.4, tow 20-80 kg), dev seeds 200-247 (n=48), code
dbccd5f5 merged, lambda greedy 0.02879 (tune48) and greedy-gen 0.02879 (own tune: seeds 1000-1047, 22 lambdas x 48):
    arm            frac     - greedy   paired SD  se      W/T/L     delta/SD
    greedy         0.4908
    greedy-gen     0.5021   +0.0112    0.0340     0.0049  26/9/13   0.33
    greedy-genfb   0.4967   +0.0059    0.0280     0.0040  9/36/3    0.21
Same settings, paper world (seeds 200-247): greedy 0.5761, greedy-gen +0.0027 (SD 0.0258, 23/11/14, delta/SD 0.10),
greedy-genfb +0.0006 (SD 0.0030, 4/43/1). Below the pre-set bar for a fresh row (delta/SD >= 0.4). Mechanism: base-type choice (117 of the 134 committed
generated jobs use a type mix outside the executor's typed menu, e.g. Bbig solo for 80-90 kg crates, Bm312-Bbig-Bm312
tow rows), not new shapes (3 of 134 off rows/blocks). On the paper world templates + mounts + coalitions already
serve almost every task (odd inventory 2 Bbig + small modules, val seeds 5000-5015: +0.0007 +- 0.0045).
Limits: generated 2-stage stacks are left to the executor's stack rule; after a job the body is a row; physical-layer
responses that change the unit count fall back to block / row (fleet.fit_shape); step obstacles are no model feature.
"""
from __future__ import annotations

import itertools
import json
import math
import os
from dataclasses import dataclass, field

import numpy as np

from forge.cap import mech
from forge.cap.body import Body, Item
from forge.spec.catalog_v2 import ATTACH, BASES, G, MOTORS, WHEELS, BaseVariant

# ------------------------------------------------------------------------------------------------ executor constants
# (imported lazily from forge.exec.fleet to keep the dependency one-way; values mirrored here for the docs)
_FC = None


def _fleet():
    global _FC
    if _FC is None:
        from forge.exec import fleet
        _FC = fleet
    return _FC


NEED = {'reach': 'lifter', 'inspect': 'camera', 'grasp': 'arm', 'drag': 'gripper'}
KINDS = ('move', 'rigid', 'reach', 'inspect', 'tow', 'grasp', 'drag')
REAL_BASES = ('Bm435', 'Bm312', 'Bm117', 'Bbig')
# synthetic training modules from the same sourced gearmotor ladder (goBILDA 5203 223 and 84 rpm, catalog_v2.MOTORS)
# on the sourced mecanum wheel: more motor diversity for the model, registered only by `register_synthetic()`
SYNTH = {'Bm223': ('yj223', 'mec100'), 'Bm84': ('yj84', 'mec100')}


def register_synthetic():
    """Add the synthetic ladder bases to catalog_v2.BASES (keys unused by any inventory; idempotent)."""
    for k, (m, w) in SYNTH.items():
        if k not in BASES:
            BASES[k] = BaseVariant(k, MOTORS[m], WHEELS[w])


# ------------------------------------------------------------------------------------------------ shapes
_SYMS = ((1, 1), (-1, 1), (1, -1), (-1, -1))          # axis-preserving symmetries (sx, sy)


def _norm(cells):
    mi = min(i for i, _ in cells)
    mj = min(j for _, j in cells)
    return tuple(sorted((i - mi, j - mj) for i, j in cells))


def _fixed(n, _memo={}):
    """All fixed polyominoes with n cells (translation-normalised)."""
    if n in _memo:
        return _memo[n]
    if n == 1:
        out = {((0, 0),)}
    else:
        out = set()
        for p in _fixed(n - 1):
            s = set(p)
            for i, j in p:
                for c in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                    if c not in s:
                        out.add(_norm(p + (c,)))
    _memo[n] = out
    return out


def _canon(cells):
    return min(_norm([(sx * i, sy * j) for i, j in cells]) for sx, sy in _SYMS)


def shapes(n, _memo={}):
    """Fixed polyominoes with n cells, long side along x (lx >= ly), one per axis-preserving symmetry class."""
    if n not in _memo:
        out = set()
        for p in _fixed(n):
            lx = max(i for i, _ in p) + 1
            ly = max(j for _, j in p) + 1
            if lx >= ly:
                out.add(_canon(p))
        _memo[n] = sorted(out)
    return _memo[n]


def automorphisms(cells):
    """Permutations (index maps) of `cells` induced by the axis-preserving symmetries that map the shape onto itself."""
    cells = tuple(cells)
    idx = {c: k for k, c in enumerate(cells)}
    out = []
    for sx, sy in _SYMS:
        img = [(sx * i, sy * j) for i, j in cells]
        mi, mj = min(i for i, _ in img), min(j for _, j in img)
        img = [(i - mi, j - mj) for i, j in img]
        if set(img) == set(cells):
            out.append(tuple(idx[c] for c in img))
    return out


def _orient(cells):
    """Cells transposed if needed so the long side is along x, then mapped by the axis-preserving symmetry that gives
    the canonical shape. Returns (canonical cells in sorted order, index of each original cell in that order)."""
    cells = list(cells)
    ly = max(j for _, j in cells) - min(j for _, j in cells) + 1
    lx = max(i for i, _ in cells) - min(i for i, _ in cells) + 1
    if ly > lx:
        cells = [(j, i) for i, j in cells]
    target = _canon(cells)
    for sx, sy in _SYMS:
        img = [(sx * i, sy * j) for i, j in cells]
        mi, mj = min(i for i, _ in img), min(j for _, j in img)
        img = [(i - mi, j - mj) for i, j in img]
        if tuple(sorted(img)) == target:
            break
    order = sorted(range(len(img)), key=lambda k: img[k])
    return target, [order.index(k) for k in range(len(img))]


def shape_family(cells):
    """'row' (1 x n), 'block' (the executor's 2-wide fill (k // 2, k % 2), n >= 3), or 'other'."""
    n = len(cells)
    c = tuple(sorted(cells))
    if c == tuple((k, 0) for k in range(n)):
        return 'row'
    if n >= 3 and c == _orient([(k // 2, k % 2) for k in range(n)])[0]:
        return 'block'
    return 'other'


def make_design(cells, types, att, stack=()):
    """Canonical Design from any placement of cells (any orientation): types / att aligned with `cells`, stack =
    (index into cells, top base key) or ()."""
    canon, pos = _orient(cells)
    n = len(canon)
    t2, a2 = [None] * n, [None] * n
    for k in range(n):
        t2[pos[k]] = types[k]
        a2[pos[k]] = tuple(att[k])
    st = (pos[stack[0]], stack[1]) if stack else ()
    return Design(tuple(canon), tuple(t2), tuple(a2), st).canonical()


# ------------------------------------------------------------------------------------------------ designs
@dataclass(frozen=True)
class Design:
    cells: tuple                       # ((i, j), ...) canonical shape
    types: tuple                       # base key per cell
    att: tuple                         # attachments per cell: tuple of tuples
    stack: tuple = ()                  # (cell index of the ground lifter, top base key): 2-stage lift

    @property
    def n_bases(self):
        return len(self.cells) + (1 if self.stack else 0)

    def counts(self):
        """Inventory use: {base key or attachment key: count}."""
        c = {}
        for t in self.types:
            c[t] = c.get(t, 0) + 1
        for a in self.att:
            for x in a:
                c[x] = c.get(x, 0) + 1
        if self.stack:
            c[self.stack[1]] = c.get(self.stack[1], 0) + 1
            c['lifter'] = c.get('lifter', 0) + 1
        return c

    def body(self):
        b = Body({c: t for c, t in zip(self.cells, self.types)},
                 {c: list(a) for c, a in zip(self.cells, self.att) if a})
        return b

    def key(self):
        """Canonical identity under the shape's automorphisms."""
        best = None
        for perm in automorphisms(self.cells):
            inv = [0] * len(perm)
            for k, p in enumerate(perm):
                inv[p] = k
            # cell perm[k] receives the content of cell k
            types = [None] * len(perm)
            att = [None] * len(perm)
            for k, p in enumerate(perm):
                types[p], att[p] = self.types[k], self.att[k]
            st = (perm[self.stack[0]], self.stack[1]) if self.stack else ()
            r = (tuple(types), tuple(att), st)
            if best is None or r < best:
                best = r
        return (self.cells,) + best

    def canonical(self):
        k = self.key()
        return Design(k[0], k[1], k[2], k[3])

    def family(self):
        return shape_family(self.cells)


def _within(c, inv):
    return all(v <= inv.get(k, 0) for k, v in c.items())


def enumerate_designs(kind, inventory, n_max, base_types=None, families=None, stacks=True, k_need=None):
    """Every distinct design for a task kind the inventory can build with n <= n_max ground cells: shapes x type
    assignments (multiset-limited by the inventory) x placements of the attachment the kind needs (1 cell; 2 cells for
    reach and drag when the inventory has two) x for reach a 2-stage stack (top base with its own lifter on a ground
    lifter). Other attachments are not mounted (they add mass only). Yields canonical Designs, each once."""
    need = NEED.get(kind)
    types = [t for t in (base_types or REAL_BASES) if inventory.get(t, 0) > 0]
    n_att = inventory.get(need, 0) if need else 0
    for n in range(1, n_max + 1):
        for cells in shapes(n):
            fam = shape_family(cells)
            if families is not None and fam not in families:
                continue
            seen = set()
            for tt in itertools.product(types, repeat=n):
                cnt = {}
                for t in tt:
                    cnt[t] = cnt.get(t, 0) + 1
                if not _within(cnt, inventory):
                    continue
                if need is None:
                    places = [()]
                else:
                    ks = k_need or ((1, 2) if kind in ('reach', 'drag') else (1,))
                    places = [p for k in ks if k <= min(n_att, n) for p in itertools.combinations(range(n), k)]
                for pl in places:
                    att = tuple((need,) if k in pl else () for k in range(n))
                    sts = [()]
                    if kind == 'reach' and stacks and n_att >= 2 and len(pl) == 1:
                        sts += [(pl[0], t) for t in types if cnt.get(t, 0) + 1 <= inventory.get(t, 0)]
                    for st in sts:
                        d = Design(cells, tt, att, st)
                        k = d.key()
                        if k in seen:
                            continue
                        seen.add(k)
                        yield Design(k[0], k[1], k[2], k[3])


def count_space(kind, inventory, n_max, **kw):
    """{n: number of distinct designs with n ground cells}."""
    out = {}
    for d in enumerate_designs(kind, inventory, n_max, **kw):
        out[len(d.cells)] = out.get(len(d.cells), 0) + 1
    return out


def count_space_burnside(kind, inventory, n_max, base_types=None, stacks=True):
    """{n: number of distinct designs} as enumerate_designs defines them, counted by Burnside's lemma over each
    shape's automorphisms (no enumeration, so usable at 8-10 cells). A cell's colour is (base type, carries the
    needed attachment, top base of a 2-stage stack or none); a DP over the cycles of each automorphism counts the
    colourings it fixes that respect the inventory."""
    need = NEED.get(kind)
    types = [t for t in (base_types or REAL_BASES) if inventory.get(t, 0) > 0]
    T = len(types)
    n_att = inventory.get(need, 0) if need else 0
    K = ({1, 2} if kind in ('reach', 'drag') else {1}) if need else {0}
    colours = [(ti, 0, -1) for ti in range(T)]
    if need:
        colours += [(ti, 1, -1) for ti in range(T)]
        if kind == 'reach' and stacks:
            colours += [(ti, 1, tj) for ti in range(T) for tj in range(T)]
    lim = [inventory[t] for t in types]

    def fixed(perm):
        seen, cyc = set(), []
        for s0 in range(len(perm)):
            if s0 in seen:
                continue
            L, x = 0, s0
            while x not in seen:
                seen.add(x)
                x = perm[x]
                L += 1
            cyc.append(L)
        states = {(tuple([0] * T), 0, 0): 1}
        for L in cyc:
            nxt = {}
            for (tc, na, ns), w in states.items():
                for ti, a, top in colours:
                    c = list(tc)
                    c[ti] += L
                    if top >= 0:
                        c[top] += L
                    a2, s2 = na + a * L, ns + (L if top >= 0 else 0)
                    if s2 > 1 or a2 > 2 or any(c[i] > lim[i] for i in range(T)):
                        continue
                    key = (tuple(c), a2, s2)
                    nxt[key] = nxt.get(key, 0) + w
            states = nxt
        tot = 0
        for (tc, na, ns), w in states.items():
            if na not in K or (need and na + ns > n_att) or (ns and na != 1):
                continue
            tot += w
        return tot
    out = {}
    for n in range(1, n_max + 1):
        c = 0
        for cells in shapes(n):
            auts = automorphisms(cells)
            c += sum(fixed(p) for p in auts) // len(auts)
        out[n] = c
    return out


def random_design(rng, kind, inventory, n_max, base_types=None, families=None, p_extra=0.15, p_stack=0.3, p_miss=0.1):
    """One random design the inventory can build: n uniform, shape uniform over the (allowed) shapes of that size,
    types drawn without replacement from the inventory, the needed attachment on 1-2 random cells (missing with
    p_miss, so the model sees why it matters; 0 for proposals), extra attachments with p_extra per cell, a stack for reach with
    p_stack. None if the inventory cannot build any."""
    types = [t for t in (base_types or REAL_BASES) for _ in range(inventory.get(t, 0))]
    if not types:
        return None
    n_hi = min(n_max, len(types))
    for _ in range(20):
        n = int(rng.integers(1, n_hi + 1))
        pool = shapes(n)
        if families is not None:
            pool = [c for c in pool if shape_family(c) in families]
        if pool:
            break
    else:
        return None
    cells = pool[int(rng.integers(len(pool)))]
    tt = [types[i] for i in rng.permutation(len(types))[:n]]
    need = NEED.get(kind)
    att = [[] for _ in range(n)]
    left = {a: inventory.get(a, 0) for a in ('lifter', 'camera', 'arm', 'gripper')}
    if need and left[need] > 0 and rng.random() >= p_miss:
        k = 2 if (kind in ('reach', 'drag') and left[need] >= 2 and n >= 2 and rng.random() < 0.4) else 1
        for c in rng.permutation(n)[:k]:
            att[c].append(need)
            left[need] -= 1
    for c in range(n):
        if rng.random() < p_extra:
            a = [x for x in left if left[x] > 0 and x not in att[c]]
            if a:
                x = a[int(rng.integers(len(a)))]
                att[c].append(x)
                left[x] -= 1
    st = ()
    rest = types.copy()
    for t in tt:
        rest.remove(t)
    if kind == 'reach' and rest and left['lifter'] >= 1 and rng.random() < p_stack:
        lc = [c for c in range(n) if 'lifter' in att[c]]
        if lc:
            st = (lc[0], rest[int(rng.integers(len(rest)))])
    d = Design(tuple(cells), tuple(tt), tuple(tuple(a) for a in att), st)
    return d.canonical()


def rows_blocks(kind, inventory, n_max, orders=None):
    """Today's executor space: rows (1 x n) and blocks (2 x ceil(n/2)) of the first n units in a fixed type order
    (strong-first and fast-first, fleet.STRONG / fleet.FAST, i.e. typed=True), the needed attachment on the
    executor's mount unit (first units in BASE_ORDER that lack it: the strongest), 2 for reach / drag when n >= 3;
    for reach also the executor's 2-stage stack (next unit on top, needs two lifters)."""
    F = _fleet()
    orders = orders or (F.STRONG, F.FAST)
    need = NEED.get(kind)
    out, seen = [], set()
    for order in orders:
        units = [t for t in order for _ in range(inventory.get(t, 0))]
        for n in range(1, min(n_max, len(units)) + 1):
            for shape in (('row',) if n == 1 else ('row', 'block')):
                cells = [(k, 0) for k in range(n)] if shape == 'row' else [(k // 2, k % 2) for k in range(n)]
                for km in (((1, 2) if kind in ('reach', 'drag') else (1,)) if need else (0,)):
                    if km and (km > inventory.get(need, 0) or (km > 1 and n < 3)):
                        continue
                    us = units[:n]
                    att = [[] for _ in range(n)]
                    lack = sorted(range(n), key=lambda k: F.BASE_ORDER.index(us[k]))[:km]
                    for k in lack:
                        att[k].append(need)
                    sts = [()]
                    if kind == 'reach' and km == 1 and inventory.get('lifter', 0) >= 2 and len(units) > n:
                        sts.append((lack[0], units[n]))
                    for st in sts:
                        d = make_design(cells, us, att, st)
                        if d not in seen:
                            seen.add(d)
                            out.append(d)
    return out


# ------------------------------------------------------------------------------------------------ task specs
@dataclass(frozen=True)
class Seg:
    length: float
    slope: float = 0.0                 # rad, signed (climb > 0)
    surface: str = 'dry'
    gap: float = 0.0
    width: float = 5.0
    height: float = 5.0
    step: float = 0.0                  # m step obstacle (E2802 / E2828; mech.step_ok); not a model feature


@dataclass(frozen=True)
class TaskSpec:
    kind: str                          # move | rigid | reach | inspect | tow | grasp | drag
    mass: float = 0.0
    length: float = 0.3
    width: float = 0.2
    height: float = 0.0
    standoff: float = 0.0
    n_items: int = 1
    meet: tuple = ()                   # Segs from the depot to the pick (members drive it singly, unloaded)
    go: tuple = ()                     # Segs from the pick to the drop (the job body, loaded)


SLOPES = tuple(range(0, 16, 1))
GAPS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45)
WIDTHS = (0.38, 0.42, 0.45, 0.50, 0.60, 0.80, 1.2)
HEIGHTS = (0.25, 0.30, 0.35, 0.40, 0.45)


def random_seg(rng):
    """A route segment from the mission generator's terrain ranges (forge/mission/world.py: ramps 3-15 deg dusty or
    wet, gaps 0.10-0.45 m, passages 0.38-1.2 m wide, ceilings 0.25-0.45 m), on grids so mechanics caches are shared."""
    L = float(rng.choice((5.0, 8.0, 10.0, 16.0, 24.0)))
    r = rng.random()
    if r < 0.45:
        return Seg(L)
    if r < 0.65:
        s = math.radians(float(rng.choice(SLOPES[3:])))
        return Seg(L, s if rng.random() < 0.5 else -s, str(rng.choice(('dusty', 'wet', 'dry'))))
    if r < 0.80:
        return Seg(L, 0.0, str(rng.choice(('dusty', 'dry'))), gap=float(rng.choice(GAPS)))
    if r < 0.92:
        return Seg(L, width=float(rng.choice(WIDTHS)))
    return Seg(L, height=float(rng.choice(HEIGHTS)))


KIND_P = dict(move=0.25, rigid=0.2, reach=0.15, inspect=0.1, tow=0.1, grasp=0.12, drag=0.08)


def random_spec(rng, kind=None):
    """A random task spec over the v2 mission ranges (V2 / MANIP in forge/mission/world.py, a little wider)."""
    kind = kind or str(rng.choice(list(KIND_P), p=np.array(list(KIND_P.values())) / sum(KIND_P.values())))
    meet = tuple(random_seg(rng) for _ in range(int(rng.integers(1, 3))))
    go = tuple(random_seg(rng) for _ in range(int(rng.integers(1, 4)))) if kind != 'inspect' else ()
    q = lambda lo, hi, s: round(float(rng.uniform(lo, hi)) / s) * s           # noqa: E731
    if kind == 'move':
        return TaskSpec(kind, q(2, 12, 0.5), 0.4, 0.3, n_items=int(rng.integers(1, 13)), meet=meet, go=go)
    if kind == 'rigid':
        obj = rng.choice(['litter', 'pallet', 'crate'])
        m, L, W = {'litter': (80.0, 2.0, 0.55), 'pallet': (q(60, 150, 5), 1.2, 0.8),
                   'crate': (q(25, 90, 5), 0.6, 0.4)}[obj]
        return TaskSpec(kind, m, L, W, meet=meet, go=go)
    if kind == 'reach':
        return TaskSpec(kind, q(1, 8, 0.5), height=q(0.3, 1.2, 0.05), meet=meet, go=go)
    if kind == 'inspect':
        return TaskSpec(kind, meet=meet)
    if kind == 'tow':
        return TaskSpec(kind, q(10, 70, 5), meet=meet, go=go)
    if kind == 'grasp':
        return TaskSpec(kind, q(0.5, 4.0, 0.25), height=q(0.1, 0.8, 0.05), standoff=q(0.05, 0.40, 0.05),
                        meet=meet, go=go)
    return TaskSpec('drag', q(10, 70, 5), meet=meet, go=go)


def random_inventory(rng, base_types, n_lo=4, n_hi=8, att=True):
    """Random available inventory: n bases drawn from base_types, attachments ~ the world's ratios (lifters n/3,
    cameras n/4, arms and grippers n/4, at least 1-2)."""
    n = int(rng.integers(n_lo, n_hi + 1))
    inv = {}
    for t in rng.choice(list(base_types), size=n):
        inv[str(t)] = inv.get(str(t), 0) + 1
    if att:
        inv['lifter'] = int(rng.integers(1, max(2, round(n / 3)) + 1))
        inv['camera'] = int(rng.integers(1, max(2, round(n / 4)) + 1))
        inv['arm'] = int(rng.integers(1, max(1, round(n / 4)) + 1))
        inv['gripper'] = int(rng.integers(1, max(2, round(n / 4)) + 1))
    return inv


# ------------------------------------------------------------------------------------------------ evaluator
def _edge_time(body, s, drawbar=0.0):
    """Seconds over a segment (forge/exec/fleet.Router._edge_time, cap layer alone): clearance, tip on the slope,
    signed speed under load (descent braking, faces), gap crossing. inf if infeasible."""
    lx, ly, h = body.extent()
    if min(lx, ly) + mech.CLEAR > s.width or h > s.height:
        return math.inf
    if abs(s.slope) > 0 and not mech.tips_ok(body, abs(s.slope), ((1, 0), (-1, 0)), mech.A_BRAKE):
        return math.inf
    from forge.mission.world import MU
    v = mech.speed(body, s.slope, mu=MU[s.surface], drawbar=drawbar)
    if v <= 0:
        return math.inf
    if s.gap > 0 and not mech.gap_ok(body, s.gap):
        return math.inf
    if getattr(s, 'step', 0.0) > 0 and not mech.step_ok(body, s.step, mu=MU[s.surface]):
        return math.inf
    return s.length / v


def route_time(body, segs, drawbar=0.0):
    t = 0.0
    for s in segs:
        t += _edge_time(body, s, drawbar)
        if not math.isfinite(t):
            return math.inf
    return t


def _single_body(t, att):
    return Body({(0, 0): t}, {(0, 0): list(att)} if att else {})


def _stack_reach(design, mass):
    """2-stage lift: the ground body with a lifter at the stack cell carrying the top base with its own lifter
    (forge/exec/fleet.Fleet._stack_reach / _top_reach statics)."""
    F = _fleet()
    gb = design.body()
    c = design.cells[design.stack[0]]
    if 'lifter' not in gb.attach.get(c, []):
        return 0.0
    sb = Body({(0, 0): design.stack[1]}, {(0, 0): ['lifter']})
    gb.stack[c] = (sb, 0.0)
    if not mech.lift_reach(gb, 0.0):
        return 0.0
    return F.Fleet._top_reach(None, gb, c, sb, mass)


_EVAL = {}


def evaluate(design, spec, worth=1.0):
    """Capability-layer score of a design for a task spec: dict(ok, items, t (s), rate = items x worth / (bases x t),
    t_meet, t_work, t_go). Memoised on (design, spec)."""
    key = (design, spec, worth, mech._knobs())
    r = _EVAL.get(key)
    if r is not None:
        return r
    r = _evaluate(design, spec, worth)
    if len(_EVAL) > 150_000:
        _EVAL.clear()
    _EVAL[key] = r
    return r


def _bad(**kw):
    return dict(ok=False, items=0, t=math.inf, rate=0.0, **kw)


def _evaluate(design, spec, worth):
    F = _fleet()
    k_need = NEED.get(spec.kind)
    if k_need and not any(k_need in a for a in design.att):
        return _bad(why='no ' + k_need)
    n = design.n_bases
    # members drive to the pick singly (the executor's meet leg), unloaded
    t_meet = 0.0
    for t, a in zip(design.types, design.att):
        t_meet = max(t_meet, route_time(_single_body(t, a), spec.meet))
    if design.stack:
        t_meet = max(t_meet, route_time(_single_body(design.stack[1], ('lifter',)), spec.meet))
    if not math.isfinite(t_meet):
        return _bad(why='meet')
    t_build = math.ceil(math.log2(n)) * F.T_DOCK_NOM / F.P_DOCK if n > 1 else 0.0
    body = design.body()
    db = 0.0
    kind = spec.kind
    if kind == 'move':                          # totes (fleet TOTES: most totes with tip margin and wheel ratings)
        k = body.slots()
        while k > 0:
            bb = design.body()
            slots = [c for c in bb.cells if c not in bb.stack]
            for j in range(k):
                bb.items.append(Item(spec.mass, slots[j % len(slots)], 0.15, spec.length, spec.width))
            if mech.tip_margin(bb) >= mech.TIP_MARGIN and mech.wheel_load_ok(bb):
                break
            k -= 1
        k = min(k, spec.n_items)
        if k == 0:
            return _bad(why='totes')
        bb = design.body()
        slots = list(bb.cells)
        for j in range(k):
            bb.items.append(Item(spec.mass, slots[j % len(slots)], 0.15, spec.length, spec.width))
        t_work = k * F.T_LOAD_TOTE * 2
    elif kind == 'rigid':
        it = Item(spec.mass, None, 0.15, spec.length, spec.width)
        if not mech.carry_ok(body, it):
            return _bad(why='carry')
        bb = design.body()
        bb.items.append(it)
        k, t_work = 1, 2 * F.T_LOAD_RIGID
    elif kind == 'reach':
        reach = mech.lift_reach(body, spec.mass)
        if design.stack:
            reach = max(reach, _stack_reach(design, spec.mass))
        if reach < spec.height:
            return _bad(why='reach')
        bb = design.body()
        bb.items.append(Item(spec.mass, None, 0.1))
        k, t_work = 1, 2 * spec.height / 0.007 + F.T_GRASP
    elif kind == 'inspect':
        k, t_work, bb = 1, F.T_INSPECT, None
    elif kind == 'grasp':
        from forge.cap import arm
        if arm.capacity(body, spec.standoff, spec.height) < spec.mass:
            return _bad(why='grasp')
        bb = design.body()
        bb.items.append(Item(spec.mass, None, 0.1))
        k, t_work = 1, 2 * F.T_GRASP
    elif kind == 'drag':
        db = F.MU_SLED * spec.mass * G
        if sum('gripper' in a for a in design.att) * 2 * F.MU_PAD * F.F_GRIP < db:
            return _bad(why='grip')
        bb = design.body()
        k, t_work = 1, F.T_HITCH
    else:                                        # tow
        db = F.MU_SLED * spec.mass * G
        bb = design.body()
        k, t_work = 1, 30.0
    t_go = route_time(bb, spec.go, db) if bb is not None else 0.0
    if not math.isfinite(t_go):
        return _bad(why='go')
    T = t_meet + t_build + t_work + t_go
    return dict(ok=True, items=k, t=T, rate=k * worth / (n * T), t_meet=t_meet, t_work=t_work, t_go=t_go)


# ------------------------------------------------------------------------------------------------ features
_ATT_KEYS = ('lifter', 'camera', 'arm', 'gripper', 'deck', 'pack', 'light')


def _node_props(key):
    """Datasheet properties of a base module (no identity): mass, wheel radius, mu, rolling resistance, mecanum
    flag, strafe efficiency, motor stall / continuous torque, no-load speed, derived wheel forces and top speed,
    deck height, wheel load rating, pack Wh, idle W."""
    b = BASES[key]
    m, w = b.motor, b.wheel
    mec = 1.0 if w.kind == 'mecanum' else 0.0
    kap = w.mu / math.sqrt(2) if mec else w.mu
    return np.array([b.mass, w.radius, w.mu, w.c_rr, mec, w.eta_strafe, m.tau_stall, m.tau_cont, m.w_nl,
                     m.tau_stall / w.radius, m.tau_cont / w.radius, w.radius * m.w_nl, kap, b.height,
                     w.load_rating * G, b.pack_wh, b.p_idle])


NODE_NAMES = ('m', 'r', 'mu', 'crr', 'mec', 'eta_s', 'tau_s', 'tau_c', 'w_nl', 'F_s', 'F_c', 'v_nl', 'kappa',
              'h', 'rating', 'wh', 'idle')


def _att_props(a):
    from forge.cap import arm as _arm
    A = ATTACH[a]
    is_arm = a == 'arm'
    return dict(mass=A.mass, height=A.height, slots=A.slots, lift_force=A.lift_force, lift_stroke=A.lift_stroke,
                grip=A.grip_payload, reach=(_arm.ARM.L1 + _arm.ARM.L2) if is_arm else 0.0,
                tau=(_arm.ARM.tau_sh if is_arm else 0.0), hold=(2 * 0.5 * 170.0 if a == 'gripper' else 0.0))


_BODYF = {}


def body_features(d):
    """Task-independent feature vector of a design (cached)."""
    f = _BODYF.get(d)
    if f is not None:
        return f
    body = d.body()
    cells = d.cells
    n = len(cells)
    S = set(cells)
    p = body.pitch
    xs = [i for i, _ in cells]
    ys = [j for _, j in cells]
    lx, ly = max(xs) + 1, max(ys) + 1
    deg = [sum(c in S for c in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1))) for i, j in cells]
    edges = sum(deg) // 2
    # graph diameter (BFS from every cell)
    diam = 0
    for s in cells:
        dist, todo = {s: 0}, [s]
        while todo:
            u = todo.pop(0)
            for v in ((u[0] + 1, u[1]), (u[0] - 1, u[1]), (u[0], u[1] + 1), (u[0], u[1] - 1)):
                if v in S and v not in dist:
                    dist[v] = dist[u] + 1
                    todo.append(v)
        diam = max(diam, max(dist.values()))
    colcnt = [sum(1 for i, _ in cells if i == x) for x in range(lx)]
    rowcnt = [sum(1 for _, j in cells if j == y) for y in range(ly)]
    nodes = np.array([_node_props(t) for t in d.types])
    agg = np.r_[nodes.mean(0), nodes.min(0), nodes.max(0)]
    M = body.mass
    com = body.com()
    wc = np.array([(x, y) for x, y, _ in body.wheel_contacts()])
    sx = (wc[:, 0].min(), wc[:, 0].max())
    sy = (wc[:, 1].min(), wc[:, 1].max())
    # com margins to the support box (x and y), bare body
    mgx = min(com[0] - sx[0], sx[1] - com[0])
    mgy = min(com[1] - sy[0], sy[1] - com[1])
    Fs, Fc = nodes[:, 9].sum(), nodes[:, 10].sum()
    kap_load = float((nodes[:, 12] * nodes[:, 0]).sum() / nodes[:, 0].sum())
    # attachments: totals and the placement of each kind (distance of its cell to the support edge, x and y)
    att = {k: dict(n=0, mass=0.0, lift_force=0.0, lift_stroke=0.0, grip=0.0, reach=0.0, tau=0.0, hold=0.0,
                   edge=0.0, cdist=0.0) for k in ('lift', 'cam', 'manip', 'grip')}
    grp = dict(lifter='lift', camera='cam', arm='manip', gripper='grip')
    ctr = np.array([np.mean(xs), np.mean(ys)])
    for c, a_s in zip(cells, d.att):
        for a in a_s:
            g = grp.get(a)
            if g is None:
                continue
            pr = _att_props(a)
            A = att[g]
            A['n'] += 1
            for k in ('mass', 'lift_force', 'lift_stroke', 'grip', 'reach', 'tau', 'hold'):
                A[k] = max(A[k], pr[k]) if k in ('lift_stroke', 'reach', 'tau') else A[k] + pr[k]
            # outermost placement: distance from the cell centre to the far support edge (m), and to the centroid
            e = max(abs(c[0] * p - sx[0]), abs(sx[1] - c[0] * p), abs(c[1] * p - sy[0]), abs(sy[1] - c[1] * p))
            A['edge'] = max(A['edge'], e)
            A['cdist'] = max(A['cdist'], float(np.hypot(*(np.array(c) - ctr))) * p)
    attv = [v for g in ('lift', 'cam', 'manip', 'grip') for v in att[g].values()]
    deck = max(body.deck_z(c) for c in cells)
    top_m = BASES[d.stack[1]].mass if d.stack else 0.0
    f = np.r_[
        n, d.n_bases, lx * p, ly * p, n / (lx * ly), edges, edges - n + 1, sum(x == 1 for x in deg),
        max(deg), diam, min(colcnt), max(colcnt), min(rowcnt), max(rowcnt), lx, ly,
        M, Fs, Fc, Fs / (M * G), Fc / (M * G), nodes[:, 11].min(), kap_load,
        sx[1] - sx[0], sy[1] - sy[0], mgx, mgy, com[2], body.slots(), body.extent()[2], deck,
        1.0 if d.stack else 0.0, top_m, mech.energy_wh(body), agg, attv]
    if len(_BODYF) > 200_000:
        _BODYF.clear()
    _BODYF[d] = f
    return f


BODY_NAMES = (['n', 'n_bases', 'lx', 'ly', 'fill', 'edges', 'cycles', 'leaves', 'maxdeg', 'diam', 'colmin', 'colmax',
               'rowmin', 'rowmax', 'lx_c', 'ly_c', 'M', 'Fs', 'Fc', 'Fs_Mg', 'Fc_Mg', 'vmax', 'kappa', 'sup_x', 'sup_y',
               'mg_x', 'mg_y', 'com_z', 'slots', 'h', 'deck', 'stack', 'top_m', 'wh']
              + [f'{a}_{s}' for a in ('mean', 'min', 'max') for s in NODE_NAMES]
              + [f'{g}_{k}' for g in ('lift', 'cam', 'manip', 'grip')
                 for k in ('n', 'mass', 'lift_force', 'lift_stroke', 'grip', 'reach', 'tau', 'hold', 'edge',
                           'cdist')])


def _route_feats(segs):
    from forge.mission.world import MU
    if not segs:
        return [0.0, 0.0, 0.0, 0.60, 0.0, 5.0, 5.0, 0.0]
    up = max(max(s.slope for s in segs), 0.0)
    dn = max(max(-s.slope for s in segs), 0.0)
    mu_up = min([MU[s.surface] for s in segs if abs(s.slope) > 0] or [0.6])
    return [sum(s.length for s in segs), math.degrees(up), math.degrees(dn), mu_up, max(s.gap for s in segs),
            min(s.width for s in segs), min(s.height for s in segs), min(MU[s.surface] for s in segs)]


def task_features(spec):
    oh = [1.0 if spec.kind == k else 0.0 for k in KINDS]
    return np.r_[oh, spec.mass, spec.length, spec.width, spec.height, spec.standoff, spec.n_items,
                 _route_feats(spec.meet), _route_feats(spec.go)]


TASK_NAMES = ([f'k_{k}' for k in KINDS] + ['mass', 'len', 'wid', 'height', 'standoff', 'n_items']
              + [f'{r}_{k}' for r in ('meet', 'go') for k in ('L', 'up', 'dn', 'mu_up', 'gap', 'wmin', 'hmin', 'mu')])
_B = {k: i for i, k in enumerate(BODY_NAMES)}
_T = {k: i for i, k in enumerate(TASK_NAMES)}


def interactions(Bf, Tf):
    """Dimensionless body x task terms (vectorised over rows): drive force vs load on the steepest grade, traction vs
    grade, clearance margins, gap vs support length, item footprint vs deck, reach and grasp margins, drawbar."""
    b = lambda k: Bf[:, _B[k]]             # noqa: E731
    t = lambda k: Tf[:, _T[k]]             # noqa: E731
    load = np.where(t('k_move') > 0, np.minimum(t('n_items'), b('slots')) * t('mass'),
                    np.where((t('k_rigid') + t('k_reach') + t('k_grasp')) > 0, t('mass'), 0.0))
    draw = (t('k_tow') + t('k_drag')) * 0.35 * t('mass') * G
    W = (b('M') + load) * G
    th = np.radians(t('go_up'))
    thd = np.radians(t('go_dn'))
    req = W * (b('mean_crr') * np.cos(th) + np.sin(th)) + draw
    out = [b('Fc') / np.maximum(req, 1e-6), b('Fs') / np.maximum(req, 1e-6),
           b('kappa') * t('go_mu_up') / 0.6 - np.tan(th) - draw / W,
           b('kappa') * t('go_mu_up') / 0.6 - np.tan(thd) - 0.5 / G,
           t('go_wmin') - np.minimum(b('lx'), b('ly')) - 0.03, t('go_hmin') - b('h'),
           t('go_gap') - 0.7 * 2 * b('min_r'), (t('go_gap') - 0.7 * 2 * b('min_r')) / np.maximum(b('sup_x'), 1e-3),
           t('len') - b('lx') - 0.7, t('wid') - b('ly') - 0.7, load / np.maximum(b('M'), 1e-6),
           t('height') - b('deck') - b('lift_lift_stroke') * (1 + b('stack')),
           t('standoff') + b('manip_edge') - b('manip_reach'), t('mass') * G - b('lift_lift_force'),
           draw - b('grip_hold'), load * G / np.maximum(b('max_rating') * b('n') * 4, 1e-6),
           t('meet_wmin') - b('max_h') * 0 - 0.33, b('vmax')]
    return np.stack(out, 1)


INTER_NAMES = ('Fc_req', 'Fs_req', 'trac_up', 'trac_dn', 'wmarg', 'hmarg', 'gap_eff', 'gap_sup', 'len_marg',
               'wid_marg', 'load_M', 'reach_marg', 'grasp_marg', 'lift_marg', 'grip_marg', 'rating_u', 'meet_w',
               'vmax')


def featurize(designs, specs):
    """Rows for pairs (designs[i], specs[i]) -> X (n, F). specs may be one spec for all designs."""
    Bf = np.array([body_features(d) for d in designs])
    if isinstance(specs, TaskSpec):
        Tf = np.repeat(task_features(specs)[None], len(designs), 0)
    else:
        Tf = np.array([task_features(s) for s in specs])
    return np.hstack([Bf, Tf, interactions(Bf, Tf)])


FEAT_NAMES = list(BODY_NAMES) + list(TASK_NAMES) + list(INTER_NAMES)
# additive-trait baseline: per-module sums only (no shape / placement / interaction terms), crossed with the task
ADD_BODY = [_B[k] for k in ('n_bases', 'M', 'Fs', 'Fc', 'slots', 'wh', 'lift_n', 'lift_lift_force', 'cam_n',
                            'manip_n', 'manip_grip', 'grip_n', 'grip_hold')]


def additive_features(X):
    nb = len(BODY_NAMES)
    Bf = X[:, ADD_BODY]
    Tf = X[:, nb:nb + len(TASK_NAMES)]
    return np.hstack([Bf, (Bf[:, :, None] * Tf[:, None, :]).reshape(len(X), -1)])


# ------------------------------------------------------------------------------------------------ model
class ValueNet:
    """Numpy MLP over standardised features with two heads: feasibility logit and log rate (trained on feasible rows
    only). score = P(feasible) x exp(log rate). Adam, minibatches, L2."""

    def __init__(self, n_in, hidden=(128, 64), seed=0):
        rng = np.random.default_rng(seed)
        sizes = (n_in,) + tuple(hidden)
        self.W = [rng.normal(0, math.sqrt(2.0 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.Wo = rng.normal(0, math.sqrt(1.0 / sizes[-1]), (sizes[-1], 2))
        self.bo = np.zeros(2)
        self.mu = self.sd = None
        self.y_mu, self.y_sd = 0.0, 1.0

    def params(self):
        return self.W + self.b + [self.Wo, self.bo]

    def _fwd(self, X):
        hs = [X]
        h = X
        for W, b in zip(self.W, self.b):
            h = np.maximum(h @ W + b, 0.0)
            hs.append(h)
        return hs, h @ self.Wo + self.bo

    def _x(self, X):
        Z = (X - self.mu) / self.sd
        return np.clip(np.nan_to_num(Z, nan=0.0, posinf=10.0, neginf=-10.0), -10, 10)

    def fit(self, X, ok, lograte, epochs=40, lr=2e-3, batch=512, l2=1e-5, w_reg=1.0, seed=0, verbose=False):
        X = np.asarray(X, float)
        self.mu = np.nanmean(X, 0)
        self.sd = np.nanstd(X, 0) + 1e-6
        Z = self._x(X)
        ok = ok.astype(float)
        y = np.where(ok > 0, lograte, 0.0)
        self.y_mu = float(y[ok > 0].mean()) if ok.any() else 0.0
        self.y_sd = float(y[ok > 0].std() + 1e-6) if ok.any() else 1.0
        yz = (y - self.y_mu) / self.y_sd
        P = self.params()
        m = [np.zeros_like(p) for p in P]
        v = [np.zeros_like(p) for p in P]
        rng = np.random.default_rng(seed)
        step = 0
        for ep in range(epochs):
            perm = rng.permutation(len(Z))
            tot = 0.0
            for s in range(0, len(Z), batch):
                idx = perm[s:s + batch]
                hs, out = self._fwd(Z[idx])
                logit, pred = out[:, 0], out[:, 1]
                pr = 1.0 / (1.0 + np.exp(-np.clip(logit, -30, 30)))
                o = ok[idx]
                g_logit = (pr - o) / len(idx)
                g_pred = w_reg * o * (pred - yz[idx]) / max(o.sum(), 1.0)
                tot += float(-(o * np.log(pr + 1e-9) + (1 - o) * np.log(1 - pr + 1e-9)).sum()
                             + 0.5 * w_reg * (o * (pred - yz[idx]) ** 2).sum())
                go = np.stack([g_logit, g_pred], 1)
                grads_W, grads_b = [None] * len(self.W), [None] * len(self.b)
                gWo = hs[-1].T @ go + l2 * self.Wo
                gbo = go.sum(0)
                gh = go @ self.Wo.T
                for k in range(len(self.W) - 1, -1, -1):
                    gh = gh * (hs[k + 1] > 0)
                    grads_W[k] = hs[k].T @ gh + l2 * self.W[k]
                    grads_b[k] = gh.sum(0)
                    gh = gh @ self.W[k].T
                G_ = grads_W + grads_b + [gWo, gbo]
                step += 1
                lr_t = lr * (0.5 * (1 + math.cos(math.pi * ep / epochs)))
                for p, g, mm, vv in zip(P, G_, m, v):
                    mm *= 0.9
                    mm += 0.1 * g
                    vv *= 0.999
                    vv += 0.001 * g * g
                    p -= lr_t * (mm / (1 - 0.9 ** step)) / (np.sqrt(vv / (1 - 0.999 ** step)) + 1e-8)
            if verbose:
                print(f'  epoch {ep} loss {tot / len(Z):.4f}', flush=True)
        return self

    def predict(self, X):
        """(P(feasible), predicted log rate)."""
        _, out = self._fwd(self._x(np.asarray(X, float)))
        p = 1.0 / (1.0 + np.exp(-np.clip(out[:, 0], -30, 30)))
        return p, out[:, 1] * self.y_sd + self.y_mu

    def score(self, X):
        p, lr = self.predict(X)
        return p * np.exp(lr)

    def save(self, path, meta=None):
        d = dict(W=[w.tolist() for w in self.W], b=[x.tolist() for x in self.b], Wo=self.Wo.tolist(),
                 bo=self.bo.tolist(), mu=self.mu.tolist(), sd=self.sd.tolist(), y_mu=self.y_mu, y_sd=self.y_sd,
                 features=FEAT_NAMES, meta=meta or {})
        with open(path, 'w') as f:
            json.dump(d, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = json.load(f)
        if d['features'] != FEAT_NAMES:
            raise ValueError('feature set changed since the model was trained')
        net = cls(len(d['mu']), hidden=tuple(len(x) for x in d['b']))
        net.W = [np.array(w) for w in d['W']]
        net.b = [np.array(x) for x in d['b']]
        net.Wo, net.bo = np.array(d['Wo']), np.array(d['bo'])
        net.mu, net.sd = np.array(d['mu']), np.array(d['sd'])
        net.y_mu, net.y_sd = d['y_mu'], d['y_sd']
        net.meta = d.get('meta', {})
        return net


class Ridge:
    """Additive-trait baseline: ridge regression of the rate (0 when infeasible) on per-module sums x task."""

    def __init__(self, lam=1.0):
        self.lam = lam

    def fit(self, X, ok, lograte):
        A = additive_features(X)
        self.mu, self.sd = A.mean(0), A.std(0) + 1e-6
        Z = (A - self.mu) / self.sd
        y = np.where(ok, np.exp(lograte), 0.0)
        self.ym = y.mean()
        self.w = np.linalg.solve(Z.T @ Z + self.lam * len(Z) * 1e-3 * np.eye(Z.shape[1]), Z.T @ (y - self.ym))
        return self

    def score(self, X):
        Z = (additive_features(X) - self.mu) / self.sd
        return np.nan_to_num(Z, nan=0.0) @ self.w + self.ym


# ------------------------------------------------------------------------------------------------ dataset
def label(designs, specs):
    ok = np.zeros(len(designs), bool)
    lr = np.zeros(len(designs))
    for i, (d, s) in enumerate(zip(designs, specs)):
        r = evaluate(d, s)
        ok[i] = r['ok']
        lr[i] = math.log(r['rate']) if r['ok'] else 0.0
    return ok, lr


def selfplay(seed, n_tasks, per_task=24, base_types=REAL_BASES, n_max=8, families=None):
    """Self-play data: random task specs with random available inventories; per task `per_task` random designs the
    inventory can build, labelled by the capability layer. Returns (designs, specs)."""
    rng = np.random.default_rng(seed)
    D, S = [], []
    for _ in range(n_tasks):
        spec = random_spec(rng)
        inv = random_inventory(rng, base_types)
        for _ in range(per_task):
            d = random_design(rng, spec.kind, inv, n_max, base_types, families)
            if d is not None:
                D.append(d)
                S.append(spec)
    return D, S


# ------------------------------------------------------------------------------------------------ generator
def _has_need(d, kind):
    need = NEED.get(kind)
    return need is None or any(need in a for a in d.att)


def _connected(cells):
    S = set(cells)
    if not S:
        return False
    seen, todo = set(), [next(iter(S))]
    while todo:
        i, j = todo.pop()
        if (i, j) in seen:
            continue
        seen.add((i, j))
        todo += [c for c in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)) if c in S]
    return seen == S


def _edits(d, types, need):
    """Local edits of a design (canonical children; buildability is checked by the caller)."""
    cells, tt, att = list(d.cells), list(d.types), [tuple(a) for a in d.att]
    st = d.stack
    n = len(cells)
    out = []
    S = set(cells)
    free = sorted({c for i, j in cells for c in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1))} - S)
    for c in free:                                            # add a cell
        for t in types:
            out.append(make_design(cells + [c], tt + [t], att + [()], st))
    if n > 1:                                                 # remove a cell (stays connected, keeps the stack cell)
        for k in range(n):
            if st and st[0] == k:
                continue
            rest = cells[:k] + cells[k + 1:]
            if not _connected(rest):
                continue
            a2 = att[:k] + att[k + 1:]
            if need and att[k] and not any(a2):
                a2[0 if k else 0] = att[k]                    # the needed attachment moves to another cell
            st2 = (st[0] - (st[0] > k), st[1]) if st else ()
            out.append(make_design(rest, tt[:k] + tt[k + 1:], a2, st2))
    for k in range(n):                                        # change a type
        for t in types:
            if t != tt[k]:
                out.append(make_design(cells, tt[:k] + [t] + tt[k + 1:], att, st))
    if need:                                                  # move / add the needed attachment
        has = [k for k in range(n) if need in att[k]]
        for k in range(n):
            if need in att[k]:
                continue
            a2 = list(att)
            a2[k] = (need,)
            out.append(make_design(cells, tt, a2, st if not st else (st if st[0] != k else ())))
            for h in has:
                if st and st[0] == h:
                    continue
                a3 = list(a2)
                a3[h] = ()
                out.append(make_design(cells, tt, a3, st))
    for i in range(n):                                        # swap two types
        for j in range(i + 1, n):
            if tt[i] != tt[j]:
                t2 = list(tt)
                t2[i], t2[j] = t2[j], t2[i]
                out.append(make_design(cells, t2, att, st))
    return out


class Generator:
    """Proposal step. For a task kind and a full inventory, a candidate pool is built once: every buildable design
    with <= n_enum ground cells (exhaustive) plus n_sample random designs with up to n_max bases (sampled beyond),
    with its task-independent graph features. A call `propose(spec, available)` keeps the pool designs the available
    inventory can build (count vectors), scores them all with the value model for the spec (one vectorised pass) and
    returns the top k. verify=True checks the top verify_k with the capability layer and returns feasible ones, best
    verified rate first."""

    def __init__(self, model, n_enum=3, n_max=8, n_sample=3000, seed=0, base_types=REAL_BASES):
        self.model = model
        self.n_enum, self.n_max, self.n_sample = n_enum, n_max, n_sample
        self.seed = seed
        self.base_types = base_types
        self.pools = {}
        self.cache = {}
        self.n_scored = 0
        self.n_calls = 0

    def pool(self, kind, inventory):
        key = (kind, tuple(sorted(inventory.items())))
        P = self.pools.get(key)
        if P is None:
            rng = np.random.default_rng([self.seed, KINDS.index(kind)])
            ds = list(enumerate_designs(kind, inventory, self.n_enum, self.base_types))
            seen = set(ds)
            tries = extra = 0
            while extra < self.n_sample and tries < 5 * self.n_sample:
                tries += 1
                d = random_design(rng, kind, inventory, self.n_max, self.base_types, p_extra=0.0, p_miss=0.0)
                if d is not None and d not in seen and d.n_bases <= self.n_max and _has_need(d, kind):
                    seen.add(d)
                    ds.append(d)
                    extra += 1
            keys = sorted({k for d in ds for k in d.counts()})
            C = np.array([[d.counts().get(k, 0) for k in keys] for d in ds])
            Bf = np.array([body_features(d) for d in ds])
            P = self.pools[key] = (ds, keys, C, Bf)
        return P

    def propose(self, spec, available, k=8, verify=False, verify_k=32, inv_full=None):
        ckey = (spec, tuple(sorted(available.items())), k, verify, verify_k)
        if ckey in self.cache:
            return self.cache[ckey]
        self.n_calls += 1
        ds, keys, C, Bf = self.pool(spec.kind, inv_full or available)
        av = np.array([available.get(x, 0) for x in keys])
        idx = np.flatnonzero((C <= av).all(1))
        if len(idx) == 0:
            self.cache[ckey] = []
            return []
        Tf = np.repeat(task_features(spec)[None], len(idx), 0)
        X = np.hstack([Bf[idx], Tf, interactions(Bf[idx], Tf)])
        sc = self.model.score(X)
        self.n_scored += len(idx)
        order = idx[np.argsort(-sc, kind='stable')]
        if verify:
            res = []
            for i in order[:verify_k]:
                r = evaluate(ds[i], spec)
                if r['ok']:
                    res.append((-r['rate'], len(res), i))
            res.sort()
            out = [ds[i] for _, _, i in res[:k]]
        else:
            out = [ds[i] for i in order[:k]]
        if len(self.cache) > 50_000:
            self.cache.clear()
        self.cache[ckey] = out
        return out

    def search(self, spec, available, beam=64, iters=12, k=8, seeds=None, rng=None):
        """Model-guided beam search beyond the pool (any size the inventory allows): start from the pool's top
        `beam` designs (or `seeds`), expand each by every local edit (add a cell on a free side with an available
        type, remove a leaf-safe cell, change a cell's type, move or add the needed attachment, swap two types),
        score all children with the model in one pass, keep the best `beam` distinct designs; return the top k seen.
        Every proposal is buildable from `available`."""
        rng = rng or np.random.default_rng(0)
        if seeds is None:
            seeds = self.propose(spec, available, beam, inv_full=available)
        need = NEED.get(spec.kind)
        types = [t for t in self.base_types if available.get(t, 0) > 0]
        scored = {}

        def score(ds):
            new = [d for d in ds if d not in scored]
            if new:
                sc = self.model.score(featurize(new, spec))
                self.n_scored += len(new)
                for d, s in zip(new, sc):
                    scored[d] = float(s)
        score(seeds)
        front = list(seeds)
        for _ in range(iters):
            kids = []
            for d in front:
                kids += [c for c in _edits(d, types, need) if _within(c.counts(), available) and _has_need(c, spec.kind)]
            score(kids)
            pool = sorted(set(front) | set(kids), key=lambda d: -scored[d])
            if pool[:beam] == front:
                break
            front = pool[:beam]
        return sorted(scored, key=lambda d: -scored[d])[:k]

    # executor glue (forge/exec/fleet.Fleet._gen_options)
    @staticmethod
    def spec_of(task, world):
        return spec_from_task(task, world)

    @staticmethod
    def with_items(spec, n):
        from dataclasses import replace
        return replace(spec, n_items=int(n))


# ------------------------------------------------------------------------------------------------ world tasks
def spec_from_task(task, world, router=None):
    """TaskSpec of a mission task: the route is the shortest-length path depot -> pick (meet) and pick -> drop (go)
    on the site graph (the executor's router may take a feasible detour; the spec is the model's view only)."""
    import heapq
    adj = world.adj()

    def path(a, b):
        if a == b:
            return ()
        dist, pred, pq = {a: 0.0}, {}, [(0.0, a)]
        while pq:
            d, u = heapq.heappop(pq)
            if u == b:
                break
            if d > dist[u]:
                continue
            for v, k, sgn in adj[u]:
                nd = d + world.edges[k].length
                if nd < dist.get(v, math.inf):
                    dist[v], pred[v] = nd, (u, k, sgn)
                    heapq.heappush(pq, (nd, v))
        out, u = [], b
        while u in pred:
            p, k, sgn = pred[u]
            e = world.edges[k]
            out.append(Seg(e.length, e.slope * sgn, e.surface, e.gap, e.width, e.height, getattr(e, 'step', 0.0)))
            u = p
        return tuple(out[::-1])
    kind = task.kind
    if kind == 'move' and not task.divisible:
        kind = 'rigid'
    return TaskSpec(kind, task.mass, task.length, task.width, task.height, task.standoff,
                    task.n_items, path(world.depot, task.a), path(task.a, task.b) if kind != 'inspect' else ())
