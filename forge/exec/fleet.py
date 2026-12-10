"""Event executor for split-merge fleets, plus first dispatch policies.

State: base units (each a core, with mounted attachments and energy), partitioned into bodies; each body sits at
a node and is free from some time on. A *job* = one body (latched merge of member bodies) or one coalition
(unlatched member bodies holding one rigid item at its ends) doing one task leg. Merges pay
ceil(log2(members)) dock rounds (pairwise docking runs in parallel); splits pay one release round. In sampled
mode, dock attempts fail with probability 1 - p and are retried.

Policies (`policy=`):
  singles     every base is its own body forever: one robot per task (field practice / old J's assumption)
  coalition   singles plus unlatched multi-robot coalitions for rigid items (ITAGS-style, frozen bodies)
  menu        a fixed partition chosen at t=0 (tuned over all partitions), coalitions allowed, never rebuilt
  splitmerge  bodies merge for capability and split for parallelism at every decision (greedy, value rate)
"""

import copy
import heapq
import itertools
import math
import re
from dataclasses import dataclass, field

import numpy as np

from forge.cap import mech
from forge.cap.body import Body, Item
from forge.mission.world import MU

T_DOCK_NOM = 25.0                       # s per dock attempt: approach + align + latch + verify (S: swarm-bot 23-35 s from
                                        # 25-50 cm; SMORES-EP 6 s align; swept 15-35)
P_DOCK = 0.95                           # per-attempt success (S: ARCHES 174/183; ARMADAS 93.5-98.5 %; swept 0.90-0.99)
T_SPLIT = 5.0 + 2.0                     # s detach + release (A)
T_FORM = 15.0                           # s coalition formation under a rigid item, no latch (A)
FORM_SPEED = 0.8                        # coalition speed factor for formation keeping (A, swept)
T_LOAD_TOTE = 10.0                      # s per tote at a station (A)
T_LOAD_RIGID = 60.0                     # s to load a rigid heavy object (A)
T_GRASP = 20.0                          # s grasp at the top of a lift (A)
T_INSPECT = 60.0                        # s dwell to inspect (A)
MU_SLED = 0.35                          # sled-on-floor friction for E2830 tows (PROVISIONAL, swept 0.2-0.5)
EDGE_CAP = {}                           # (body signature, edge terrain) -> seconds per metre (global)
EDGE_P = {}                             # same keys (with a feasibility tag) -> learned P(success) of the edge
ROUTERS = {}                            # id(world) -> shared Router
TOTES = {}                              # (body signature, item) -> totes it carries
REACH = {}                              # (body signature, payload) -> lift reach [m]
N_MAX = 10
MEMO_MAX = 200_000                      # _eval memo entries per world and settings before it is cleared (memory)
T_MOUNT = 12.0                          # s to mount or unmount an attachment at the depot station (A, catalogue P3)
MOUNTABLE = ('lifter', 'camera', 'arm', 'gripper')   # arm / gripper only exist when the world's inventory has them
                                        # (forge.mission.world manip=..., default off), so the order of the frozen
                                        # round-robin mount and every result without them are unchanged
NEED = {'reach': 'lifter', 'inspect': 'camera', 'grasp': 'arm', 'drag': 'gripper'}
GRASP = {}                              # (body signature, standoff, height) -> heaviest grasp-and-place [kg] (cap.arm)
MU_PAD = 0.5                            # gripper pad friction on a handle (catalogue v1 G-grip pad_mu, A 0.3-0.8)
F_GRIP = 170.0                          # N grip force, RH-P12-RN (S); a drag holds 2 MU_PAD F_GRIP per gripper
T_HITCH = 30.0                          # s to grip and release a dragged object (= the tow handling, A)
BASE_ORDER = ('Bm117', 'Bbig', 'Bm312', 'Bm435')
PRUNE_SLACK = 2                         # extra bases tried beyond the smallest feasible body (R1, R4)
STRONG = ('Bm117', 'Bbig', 'Bm312', 'Bm435')
FAST = ('Bm435', 'Bm312', 'Bbig', 'Bm117')     # strong first (frozen mounts and menus fill in this order)                              # largest latched body the greedy policy forms (A; planner removes this)


@dataclass
class Unit:
    id: int
    key: str
    att: list = field(default_factory=list)
    wh: float = 0.0


@dataclass
class BodyS:
    id: int
    units: list
    node: int
    free: float = 0.0
    rel: float = 0.0                    # PARALLEL_RELEASE: a latch release of this body runs until rel


@dataclass
class Job:
    task: int
    members: list                       # body ids
    n: int                              # bases in the job body / coalition
    kind: str                           # single | latched | coalition
    t_end: float
    items: int
    value: float
    split_extra: list = field(default_factory=list)
    groups: list = field(default_factory=list)          # coalition member unit lists
    mounts: dict = field(default_factory=dict)          # unit id -> attachment mounted at the depot for this job
    info: dict = field(default_factory=dict)            # faults layer only (forge/exec/faults.py): phases, units, ...


# ------------------------------------------------------------------------------------------------ geometry helpers
def fit_shape(shape, n):
    """A generated shape (tuple of cells) fits n units only if it has n cells. When a physical-layer response
    rebuilds the body with other units (a helper joins, a failed unit leaves), the body falls back to the
    executor's own shape: block if the design spans two rows or more, else row. Strings pass unchanged."""
    if isinstance(shape, tuple) and len(shape) != n:
        return 'block' if len({c[1] for c in shape}) > 1 else 'row'
    return shape


def compose(units, shape='row', items=(), stack_lifter=False):
    """A cap.Body from units: row (1 x n), block (2 x ceil(n/2)), or a tuple of grid cells (a generated shape,
    forge/learn/generator.py: units[k] sits at shape[k]; fit_shape when the unit count differs); attachments stay
    on their unit's cell."""
    n = len(units)
    shape = fit_shape(shape, n)
    if isinstance(shape, tuple):
        cells = list(shape)
    else:
        cells = [(k, 0) for k in range(n)] if shape == 'row' else [(k // 2, k % 2) for k in range(n)]
    b = Body({c: u.key for c, u in zip(cells, units)}, {c: list(u.att) for c, u in zip(cells, units) if u.att})
    for k, it in enumerate(items):
        b.items.append(it)
    return b


def coalition_body(units_a, units_b, item):
    """Two member rows placed under the ends of a rigid item (support span ~ item length)."""
    p = 0.30
    na, nb = len(units_a), len(units_b)
    gap_cells = max(1, int(round((item.length - p) / p)) - (na - 1) - (nb - 1))
    cells = {}
    for k, u in enumerate(units_a):
        cells[(k, 0)] = u.key
    off = na - 1 + gap_cells
    for k, u in enumerate(units_b):
        cells[(off + k, 0)] = u.key
    return Body(cells, {}, [Item(item.mass, None, item.z, item.length, item.width)])


class Router:
    """Shortest feasible travel time for a body between nodes; cached by a capability signature.

    feasibility (forge.learn.feasibility.Hook, default None = the cap layer alone, bit-identical to before): after the
    cap checks pass, an edge whose learned P(success) is below the hook's p_min is infeasible and its time is scaled by
    the learned time factor. The hook's tag (model digest, p_min, switches) enters every cache key, and a Router is
    shared per (world, tag), so runs with and without a model never see each other's numbers."""

    def __init__(self, world, feasibility=None):
        self.w = world
        self.adj = world.adj()
        self.cache = {}
        self.ecache = {}
        self.tcache = {}
        self.feas = feasibility
        self.ftag = None if feasibility is None else feasibility.tag
        self.pcache = {}
        self._p = 1.0

        self.memo = {}                  # (premerge, home, exact_keys) -> Fleet._eval memo

    @staticmethod
    def _exact(sig):
        """Arrangement-exact signature (sig_exact; coalitions and the faults layer's groups built from it)."""
        if sig[0] == 'x':
            return True
        if sig[0] == 'coal':
            return sig[1][0] == 'x'
        if sig[0] in ('fx', 'fxp'):
            return bool(sig[1]) and sig[1][0][0] == 'x'
        return False

    def _ekey(self, sig, e, sgn, drawbar, speed_f):
        exact = self._exact(sig)
        if exact:                                                         # exact keys: unrounded terrain too
            key = (sig, e.slope * sgn, e.surface, e.gap, e.width, e.height, drawbar, speed_f)
        else:
            key = (sig, round(e.slope * sgn, 4), e.surface, round(e.gap, 3), round(e.width, 3), round(e.height, 3),
                   round(drawbar, 1), speed_f)
        if getattr(e, 'step', 0.0) > 0:            # step obstacles (E2802/E2828) only extend the key, so cached
            key += (('step', e.step if exact else round(e.step, 3)),)    # worlds without steps keep their keys
        return key if self.ftag is None else key + (self.ftag,)

    def edge_time(self, body, e, sgn, drawbar=0.0, members=None, speed_f=1.0, sig=None):
        """Seconds to traverse e. Mechanics are cached globally per (body signature, edge terrain), so they are
        shared across missions, policies and rollout clones; only length is per edge.
        Exact keys cache the length-free speed (v x speed_f, feasibility factor) and apply the edge's length as the
        uncached formula does, so the value never depends on which edge (of which mission) filled the entry; other
        keys cache seconds per metre of the first edge seen (as before)."""
        if sig is None:
            return self._edge_time(body, e, sgn, drawbar, members, speed_f)
        key = self._ekey(sig, e, sgn, drawbar, speed_f)
        if self._exact(sig):
            vf = EDGE_CAP.get(key)
            if vf is None:
                vf = EDGE_CAP[key] = self._edge_vf(body, e, sgn, drawbar, members, speed_f)
                if self.ftag is not None:
                    EDGE_P[key] = self._p
            return self._vf_time(e, vf)
        spm = EDGE_CAP.get(key)
        if spm is None:
            L = e.length
            spm = self._edge_time(body, e, sgn, drawbar, members, speed_f) / L
            EDGE_CAP[key] = spm
            if self.ftag is not None:
                EDGE_P[key] = self._p
        return spm * e.length

    def edge_p(self, body, e, sgn, drawbar=0.0, members=None, speed_f=1.0, sig=None):
        """Learned P(success) on e (1.0 without a feasibility hook or where the cap layer already says no)."""
        if self.ftag is None:
            return 1.0
        if sig is None:
            self._edge_time(body, e, sgn, drawbar, members, speed_f)
            return self._p
        key = self._ekey(sig, e, sgn, drawbar, speed_f)
        if key not in EDGE_P:
            self.edge_time(body, e, sgn, drawbar, members, speed_f, sig)
        return EDGE_P.get(key, 1.0)

    def _edge_time(self, body, e, sgn, drawbar=0.0, members=None, speed_f=1.0):
        return self._vf_time(e, self._edge_vf(body, e, sgn, drawbar, members, speed_f))

    @staticmethod
    def _vf_time(e, vf):
        """Seconds on e from _edge_vf: e.length / (v x speed_f) [x f], the same IEEE operations as before."""
        den, f = vf
        if den is None:
            return math.inf
        return e.length / den if f is None else e.length / den * f

    def _edge_vf(self, body, e, sgn, drawbar=0.0, members=None, speed_f=1.0):
        """Length-free part of the edge time: (v x speed_f, learned time factor or None); (None, None) infeasible."""
        self._p = 1.0
        # every check is pure and returns inf: cheapest first, the gap sweep (many face-load cuts) last
        bodies = members or [body]
        lx, ly, h = body.extent()
        if min(lx, ly) + mech.CLEAR > e.width or h > e.height:
            return None, None
        s = e.slope * sgn
        if abs(s) > 0 and not mech.tips_ok(body, abs(s), ((1, 0), (-1, 0)), mech.A_BRAKE):
            return None, None
        mu = MU[e.surface]
        v = mech.speed(body, s, mu=mu, drawbar=drawbar)          # signed: descents get the braking check
        if v <= 0:
            return None, None
        if e.gap > 0 and not all(mech.gap_ok(m, e.gap) for m in bodies):
            return None, None
        if getattr(e, 'step', 0.0) > 0 and not all(mech.step_ok(m, e.step, mu=mu) for m in bodies):
            return None, None                       # every member climbs the step on the edge's surface (R14)
        if self.feas is None:
            return v * speed_f, None
        p, f = self.feas.edge(body, members, s, mu, e.gap, v, drawbar)
        self._p = p
        if p < self.feas.p_min:
            return None, None
        return v * speed_f, f

    def turn_ok(self, ext, u, k_in, k_out):
        """The body (bounding box ext) can turn at node u from edge k_in onto k_out: corridor corners bind long
        bodies (mech.turn_ok; the angle comes from the site map's node coordinates)."""
        key = (ext, u, k_in, k_out)
        r = self.tcache.get(key)
        if r is None:
            e1, e2 = self.w.edges[k_in], self.w.edges[k_out]
            p = e1.a if e1.b == u else e1.b
            q = e2.b if e2.a == u else e2.a
            d1, d2 = self.w.xy[u] - self.w.xy[p], self.w.xy[q] - self.w.xy[u]
            n1, n2 = float(np.hypot(*d1)), float(np.hypot(*d2))
            phi = 0.0 if n1 < 1e-9 or n2 < 1e-9 else math.acos(max(-1.0, min(1.0, float(d1 @ d2) / (n1 * n2))))
            r = self.tcache[key] = mech.turn_ok(ext, e1.width, e2.width, phi)
        return r

    def search(self, body, a, b, etime):
        """Dijkstra over (node, arriving edge) states so turns at corridor corners are checked. etime(k, sgn) ->
        seconds. Returns (seconds, [(u, v, k, sgn, te), ...])."""
        ext = tuple(round(x, 4) for x in body.extent())
        dist, pred, pq = {(a, -1): 0.0}, {}, [(0.0, a, -1)]
        end = None
        while pq:
            d, u, kin = heapq.heappop(pq)
            if u == b:
                end = (u, kin)
                break
            if d > dist.get((u, kin), math.inf):
                continue
            for v, k, sgn in self.adj[u]:
                if k == kin or (kin >= 0 and not self.turn_ok(ext, u, kin, k)):
                    continue
                te = etime(k, sgn)
                nd = d + te
                if nd < dist.get((v, k), math.inf):
                    dist[(v, k)], pred[(v, k)] = nd, (u, kin, sgn, te)
                    heapq.heappush(pq, (nd, v, k))
        if end is None:
            return math.inf, []
        out, st = [], end
        while st in pred:
            u, kin, sgn, te = pred[st]
            out.append((u, st[0], st[1], sgn, te))
            st = (u, kin)
        return dist[end], out[::-1]

    def time(self, body, a, b, sig, drawbar=0.0, members=None, speed_f=1.0):
        """`body` may be a cap.Body or a zero-argument function building it: it is only built on a cache miss."""
        if a == b:
            return 0.0
        key = (sig, a, b)
        if key in self.cache:
            return self.cache[key]
        if callable(body):
            body = body()
        etime = {}

        def et(k, sgn):
            if (k, sgn) not in etime:
                etime[(k, sgn)] = self.edge_time(body, self.w.edges[k], sgn, drawbar, members, speed_f, sig)
            return etime[(k, sgn)]
        self.cache[key] = self.search(body, a, b, et)[0]
        return self.cache[key]

    def p_path(self, body, a, b, sig, drawbar=0.0, members=None, speed_f=1.0):
        """Product of the learned edge P(success) along the fastest path (1.0 without a feasibility hook)."""
        if self.ftag is None or a == b:
            return 1.0
        key = (sig, a, b)
        if key not in self.pcache:
            _, path = self.search(body, a, b, lambda k, sgn: self.edge_time(body, self.w.edges[k], sgn, drawbar,
                                                                              members, speed_f, sig))
            p = 1.0
            for _, _, k, sgn, _ in path:
                p *= self.edge_p(body, self.w.edges[k], sgn, drawbar, members, speed_f, sig)
            self.pcache[key] = p
        return self.pcache[key]


def sig_of(units, shape, extra=()):
    """Mechanics-cache key of a body: the multiset of base keys and of attachments. It does not fix which unit sits
    in which cell, so cached travel times, tote counts and reach can come from another arrangement of the same units
    (about 1 % of cache hits at 8 bases, a few flipping feasibility): results can depend on evaluation history."""
    return (tuple(sorted(u.key for u in units)), len(units), fit_shape(shape, len(units)),
            tuple(sorted(a for u in units for a in u.att)), extra)


def _exact_round(x, nd=None):
    return x


def sig_exact(units, shape, extra=()):
    """Arrangement-exact mechanics-cache key (Fleet(exact_keys=True)): units in cell order with their attachments."""
    return ('x', tuple((u.key, tuple(u.att)) for u in units), fit_shape(shape, len(units)), extra)


_DESC = {}


def _desc(key, att):
    """Small integer id of a (base key, attachments) unit description (compact memo keys)."""
    k = (key, tuple(att))
    d = _DESC.get(k)
    if d is None:
        d = _DESC[k] = len(_DESC)
    return d


def _udesc(u):
    """_desc of a Unit, cached on it (its attachment list only grows, so key and length identify the content)."""
    d = u.__dict__.get('_d')
    if d is None or d[0] is not u.key or d[1] != len(u.att):
        d = u._d = (u.key, len(u.att), _desc(u.key, u.att))
    return d[2]


class _Track(list):
    """A list that records the highest index read (by iteration, indexing or slicing). `Fleet.options` reads its
    distance-sorted candidates through it, so the event loop knows which idle bodies an option list depends on."""
    __slots__ = ('hi',)

    def __init__(self, it):
        super().__init__(it)
        self.hi = -1

    def __iter__(self):
        get = list.__getitem__
        for i in range(list.__len__(self)):
            if i > self.hi:
                self.hi = i
            yield get(self, i)

    def __getitem__(self, k):
        if isinstance(k, slice):
            r = range(*k.indices(len(self)))
            if len(r):
                self.hi = max(self.hi, max(r))
        else:
            self.hi = max(self.hi, k if k >= 0 else len(self) + k)
        return list.__getitem__(self, k)

    def read(self):
        return set(list.__getitem__(self, slice(0, self.hi + 1)))


# ------------------------------------------------------------------------------------------------ executor
def _mounted(u, a):
    """Unit u after the depot operation `a`: mount attachment a, or unmount the attachments in '-x|y' (Job.mounts)."""
    if a.startswith('-'):
        drop = a[1:].split('|')
        return Unit(u.id, u.key, [x for x in u.att if x not in drop])
    return Unit(u.id, u.key, u.att + [a])


def _n_ops(a):
    """Depot operations (T_MOUNT each) of one Job.mounts entry."""
    return len(a[1:].split('|')) if a.startswith('-') else 1


def _slot_blocking():
    """Top-face attachments that leave their cell no tote slot (catalogue v2: arm, gripper)."""
    from forge.spec.catalog_v2 import ATTACH, SIDE_MOUNT
    return frozenset(k for k, v in ATTACH.items() if v.slots == 0 and k not in SIDE_MOUNT)


def _cell_slots(att):
    """Tote slots of one base cell with attachments `att` (forge.cap.body.Body.slots, per cell)."""
    from forge.spec.catalog_v2 import ATTACH, SIDE_MOUNT, SLOTS_BARE_BASE
    top = [a for a in att if a not in SIDE_MOUNT]
    return sum(ATTACH[a].slots for a in top) if top else SLOTS_BARE_BASE


ORDERS = ('strong', 'weak', 'mixed')


def body_groups(sizes, n, rule='strong'):
    """Base-to-body assignment of a frozen partition (unit ids, strongest base first in BASE_ORDER); tuned with the
    partition and kit for every frozen-body method (2026-12-07 review: before, the first (largest) body always got
    the strongest bases).
    'strong': bodies in partition order take consecutive units strongest first (the rule before 2026-12-07);
    'weak': the same, weakest first; 'mixed': units strongest first dealt to the bodies in a snake draft
    (1..k, k..1, ...; a full body is skipped), so each multi-base body mixes strong and weak bases."""
    m = sum(sizes)
    if rule == 'strong':
        ids = iter(range(n))
        return [[next(ids) for _ in range(sz)] for sz in sizes]
    if rule == 'weak':
        ids = iter(range(m - 1, -1, -1))
        return [sorted(next(ids) for _ in range(sz)) for sz in sizes]
    assert rule == 'mixed', rule
    groups, ids, fwd = [[] for _ in sizes], iter(range(m)), True
    left = m
    while left:
        for j in (range(len(sizes)) if fwd else range(len(sizes) - 1, -1, -1)):
            if len(groups[j]) < sizes[j]:
                groups[j].append(next(ids))
                left -= 1
        fwd = not fwd
    return groups


def frozen_kit(units, sizes, pool, rule='spread'):
    """Mount the whole attachment kit on the units of a frozen-body fleet at t=0 (bodies: `sizes` = the partition's
    body sizes, consecutive units in BASE_ORDER, or explicit unit-id groups, body_groups).

    'roundrobin' (before 2026-12-07): kit kinds in MOUNTABLE order, one per unit in turn from the strongest base, blind
    to the partition. Arms and grippers are top-face attachments with no tote slot (catalogue v2; only cameras and
    lights are side-mounted), so it could leave whole bodies unable to carry any tote for the mission (paper world
    seed 9, SSI (3,2,2,1): a 2-base body with two arms and a single base with a gripper; worker 18's replay audit).

    'spread' (kit-aware, deterministic): lifters first (they keep their cell's slot and give arms / grippers a host
    that keeps it), then arms, grippers, cameras; each attachment goes to the unit minimising, in order,
    (1) the number of bodies left with no tote slot, (2) attachments of the same kind already on that body (spread
    kinds over bodies: an arm or camera per body serves more task kinds), (3) tote slots the mount removes (an arm
    or gripper on a lifter cell keeps its slot, catalogue v2 slot rule), (4) attachments already on that unit,
    (5) minus the body size (larger bodies first), (6) the unit index (strong bases first); at most one attachment
    of a kind per unit while any unit lacks that kind.

    'balanced': 'spread' with (4) ranked before (2) and (3): one attachment per unit while any unit has none. Stacking
    an arm or gripper on a lifter cell keeps a tote slot but concentrates mass on one cell, which can cost a two-base
    body its gap / step crossing (paper world seed 2, SSI (3,2,2,1): under 'spread' only one body reaches the litter
    pick, so no litter pair exists; mech.gap_ok)."""
    n = len(units)
    if rule == 'roundrobin':
        k = 0
        for a in MOUNTABLE:
            for _ in range(pool.get(a, 0)):
                units[k % n].att.append(a)
                k += 1
        return
    assert rule in ('spread', 'balanced'), rule
    groups = sizes if sizes and not isinstance(sizes[0], int) else body_groups(list(sizes), n)
    body_of, bodies = {}, []
    for g in groups:
        bodies.append(list(g))
        for u in g:
            body_of[u] = len(bodies) - 1
    for u in range(n):                      # units outside the partition (should not happen) are singles
        if u not in body_of:
            bodies.append([u])
            body_of[u] = len(bodies) - 1

    def zero_bodies():
        return sum(1 for b in bodies if sum(_cell_slots(units[u].att) for u in b) == 0)

    for a in ('lifter', 'arm', 'gripper', 'camera'):
        for _ in range(pool.get(a, 0)):
            best = None
            free = [u for u in range(n) if a not in units[u].att] or list(range(n))   # one of a kind per unit
            for u in free:
                units[u].att.append(a)
                z = zero_bodies()
                units[u].att.pop()
                b = bodies[body_of[u]]
                same = sum(units[v].att.count(a) for v in b)
                lost = max(0, _cell_slots(units[u].att) - _cell_slots(units[u].att + [a]))
                key = ((z, same, lost, len(units[u].att), -len(b), u) if rule == 'spread' else
                       (z, len(units[u].att), same, lost, -len(b), u))
                if best is None or key < best[0]:
                    best = (key, u)
            units[best[1]].att.append(a)


class Fleet:
    _track = False                      # options() records the candidates it read (set by loop, incremental mode)
    _read = None
    fx = None                           # faults / wear / unit-variance / energy layer (forge/exec/faults.py); None = off
    UNMOUNT = False                     # decision-changing, off by default: a split/merge body whose units carry arms or
                                        # grippers (top-face, no tote slot) may serve a tote order after unmounting them
                                        # at the depot (T_MOUNT each, back to the pool); Job.mounts entry '-arm|gripper'
    FROZEN_ORDER = 'strong'             # frozen-body base-to-body rule where none is tuned (body_groups)
    FROZEN_KIT = 'spread'               # frozen-body kit at t=0 (frozen_kit): 'spread' (kit-aware) | 'roundrobin'
                                        # (the rule before 2026-12-07, for goldens)
    EXACT_KEYS = False                  # class-wide default for exact_keys (benches set it for every method alike)
    PARALLEL_RELEASE = True             # decision-changing (on since 2026-12-07; False = before): units that leave a body in one
                                        # event round release in parallel (each latch opens independently, one T_SPLIT
                                        # in all). False: the rest of a body that a job peels units off is busy for
                                        # T_SPLIT, so a body handing units to k jobs at t pays k serial releases.
                                        # True: the rest is idle at once (another job may take units off it in the same
                                        # round, its own T_SPLIT overlapping) and a job that takes it whole starts no
                                        # earlier than the release ends (BodyS.rel).
    MOUNT_PREMERGE = True               # members needing a pool attachment may also gather at the depot, mount, merge
                                        # and drive on as one body (W-a fix; False = the behaviour before, for goldens)
    ALLSETS = False                     # decision-changing, off by default (the F3b ablation arms set it per fleet):
                                        # splitmerge also proposes every subset of the ALLSETS_N nearest idle bases
                                        # (row and block) as a member set, on top of the nearest-first sets (REALITY
                                        # s2: tiny proposal budgets); R1 tote options unchanged; ~4x greedy time
    ALLSETS_N = 8                       # bases enumerated: at most 2^8 - 1 = 255 subsets per task and event
    feasibility = None                  # learned feasibility hook for every Fleet subclass (forge/learn/feasibility.Hook,
                                        # equal treatment of baselines); None = the cap layer alone
    replay = None                       # opt-in replay log (scripts/viz): set `fleet.replay = []` after construction and
                                        # every commit appends a record of the member bodies before and the bodies after;
                                        # read-only (decisions and results unchanged, tests/exec/test_replay.py); clones
                                        # never record

    def __init__(self, world, policy='splitmerge', seed=0, sampled=False, menu=None, lazy=True, score='rate',
                 lam=0.0, home=True, typed=False, prune=False, r1=False, faults=None, premerge=False,
                 feasibility=None, memo=True, incremental=True, exact_keys=None, kit=None, order=None, gen=None,
                 gen_k=4, gen_mode='add'):
        self.w, self.policy, self.sampled = world, policy, sampled
        self.lazy, self.score, self.lam, self.home, self.typed = lazy, score, lam, home, typed
        self.prune, self.r1 = prune, r1
        self.incremental = incremental      # loop reuses option lists a commit cannot have changed (exact)
        self.premerge = premerge            # members may also merge at a member's node and drive on latched
        # gen (decision-changing, default None = bit-identical): a forge.learn.generator.Generator; splitmerge
        # options() also builds its top gen_k designs (shape + unit order + attachment placement) for each task
        # gen_mode 'add': generated options join every task's options; 'fallback': only for a task none of the
        # executor's own options (rows, blocks, mounts, coalitions) can serve
        self.gen, self.gen_k, self.gen_mode = gen, gen_k, gen_mode
        self.rng = np.random.default_rng(seed)
        self.feas = feasibility if feasibility is not None else type(self).feasibility
        if self.feas is None:
            self.router = ROUTERS.setdefault(id(world), Router(world))
        else:
            rk = (id(world), self.feas.tag)
            if rk not in ROUTERS:
                ROUTERS[rk] = Router(world, self.feas)
            self.router = ROUTERS[rk]
        # exact _eval memo (see _eval), shared by fleets on this world with the same executor settings; memo=False
        # turns it off (reference path for the identity tests)
        # exact_keys (decision-changing, off by default): arrangement-exact mechanics-cache keys, so results no
        # longer depend on evaluation history
        exact_keys = type(self).EXACT_KEYS if exact_keys is None else exact_keys
        self.exact_keys = exact_keys
        self._sig = sig_exact if exact_keys else sig_of
        self._rnd = _exact_round if exact_keys else round      # cache keys round payloads unless exact_keys
        self._memo = (self.router.memo.setdefault((premerge, home, exact_keys, self.MOUNT_PREMERGE), {}) if memo
                      else None)
        if self.feas is not None and self.feas.risk:
            raise NotImplementedError('feasibility risk mode is not merged with the memoised executor yet')
        inv = world.inventory
        keys = [k for k in BASE_ORDER for _ in range(inv.get(k, 0))]
        n = len(keys)
        self.units = [Unit(i, k) for i, k in enumerate(keys)]
        # attachments: frozen-body policies mount the whole kit at t=0 (frozen_kit, rule FROZEN_KIT);
        # splitmerge keeps them in the depot pool and mounts them on demand (T_MOUNT at the depot station)
        self.pool = {a: inv.get(a, 0) for a in MOUNTABLE}
        self.mounts = 0
        groups = None
        if policy != 'splitmerge':
            self.kit = kit or type(self).FROZEN_KIT          # frozen kit rule (tuned with the partition)
            self.order = order or type(self).FROZEN_ORDER    # base-to-body rule (tuned with the partition)
            groups = (body_groups(list(menu), n, self.order) if (policy == 'menu' and menu)
                      else [[u] for u in range(n)])
            frozen_kit(self.units, groups, self.pool, self.kit)
            for a in MOUNTABLE:
                self.pool[a] = 0
        self.bodies = {}
        if policy == 'menu' and menu:
            for us in groups:
                self.bodies[len(self.bodies)] = BodyS(len(self.bodies), list(us), world.depot)
        else:
            for u in self.units:
                self.bodies[u.id] = BodyS(u.id, [u.id], world.depot)
        self.next_id = max(self.bodies) + 1
        self.remaining = {t.id: (t.n_items if t.kind == 'move' and t.divisible else 1) for t in world.tasks}
        self.log = []
        self.value = 0.0
        self.merges = self.splits = self.docks_failed = 0
        self.timeline = []
        if faults is not None:
            from forge.exec.faults import attach
            attach(self, faults)

    # ---- option generation for one task from the idle bodies
    def us(self, b):
        return [self.units[i] for i in self.bodies[b].units]

    def bsig(self, b):
        """(row signature, attachment set) of body b. Cached on the BodyS: a body's units never change and their
        attachments change only when they join a job, which replaces the body (not with a faults layer)."""
        s = self.bodies[b]
        c = s.__dict__.get('_bsig')
        if c is None:
            us = self.us(b)
            c = (self._sig(us, 'row'), frozenset(a for u in us for a in u.att))
            if self.fx is None:
                s._bsig = c
        return c

    def travel(self, b, node, t):
        return self.router.time(lambda: compose(self.us(b), 'row'), self.bodies[b].node, node, self.bsig(b)[0])

    def risk(self, legs):
        """Expected-value factor of a job under the feasibility hook: product of learned edge P(success) over its
        travel legs [(body, a, b, sig, drawbar, members, speed_f)]. Failures are terminal (forge/learn/feasibility.Hook),
        so p scales value; it does not inflate time by 1/p retries."""
        p = 1.0
        for leg in legs:
            p *= self.router.p_path(*leg)
        return p

    def home_ok(self, units, node):
        """Invariant: a body left at `node` can drive back to the depot on its own (no stranding after a split)."""
        if not self.home or node == self.w.depot:
            return True
        return math.isfinite(self.router.time(lambda: compose(units), node, self.w.depot, self._sig(units, 'row')))

    def dock_time(self, members):
        if len(members) <= 1:
            return 0.0
        rounds = math.ceil(math.log2(len(members)))
        return rounds * T_DOCK_NOM / P_DOCK                # planners see the expected time; sampled at commit

    def sample_docks(self, members):
        """Sampled seconds for the dock rounds of a committed merge (base executor; the faults layer has its own)."""
        rounds = math.ceil(math.log2(len(members))) if len(members) > 1 else 0
        tot = 0.0
        for _ in range(rounds):
            tries = self.rng.geometric(P_DOCK)
            self.docks_failed += tries - 1
            tot += tries * T_DOCK_NOM
        return tot

    def options(self, task, idle, t):
        w = self.w
        pol = self.policy
        out = []
        need = NEED.get(task.kind)
        scarce = set(MOUNTABLE) - {need}
        # nearest first, but keep scarce attachments the task does not need for last
        cand = sorted(idle, key=lambda b: (not scarce.isdisjoint(self.bsig(b)[1]), self.travel(b, task.a, t)))
        if self._track:                 # incremental option cache (loop): record how far the candidates are read
            cand = _Track(cand)
            self._read = cand

        def pick(nb, must=None, k_must=1):
            """Nearest idle bodies supplying at least nb bases, k_must of them carrying `must`."""
            chosen, got, have = [], 0, 0
            if must:
                for b in cand:
                    if have >= k_must:
                        break
                    h = sum(must in u.att for u in self.us(b))
                    if h:
                        chosen.append(b)
                        have += h
                        got += len(self.bodies[b].units)
                if have < k_must:
                    return None
            for b in cand:
                if got >= nb:
                    break
                if b in chosen:
                    continue
                if pol in ('singles', 'coalition', 'menu') and len(chosen) >= 1:
                    break
                chosen.append(b)
                got += len(self.bodies[b].units)
            return chosen if got >= nb else None

        if pol == 'splitmerge' and self.r1 and task.kind == 'move' and task.divisible:
            # R1: with divisible loads a latched body is never better than its parts sharing the load, so try
            # existing idle bodies as they are and single bases split off them; latch only if none is feasible
            out = []
            seen_r1 = set()
            for b in cand:
                us_ = self.us(b)
                for units in ([us_] + ([[u] for u in us_[:2]] if len(us_) > 1 else [])):
                    key = (self._sig(units, 'row'), self.bodies[b].node)
                    if key in seen_r1:
                        continue
                    seen_r1.add(key)
                    o = self._eval(task, [b], units, 'row', t, latched=False)
                    if o:
                        out.append(o)
            if self.UNMOUNT:
                out += self._unmount_options(task, cand, t)
            if out:
                return out
        n_idle = sum(len(self.bodies[b].units) for b in idle)
        sizes = [1] if pol == 'singles' else ([None] if pol in ('coalition', 'menu') else
                                              range(1, min(N_MAX, n_idle) + 1))
        kms = (1, 2) if task.kind in ('reach', 'drag') and pol == 'splitmerge' else (1,)
        seen = set()
        base_cand = cand
        # R1: merging pays through heterogeneity, so also try strong-first and fast-first member choices
        orders = [base_cand]
        if pol == 'splitmerge' and self.typed:
            for rank in (STRONG, FAST):
                orders.append(sorted(base_cand, key=lambda b: (min(rank.index(u.key.split('~')[0])
                                                                   for u in self.us(b)),
                                                               self.travel(b, task.a, t))))
        n_first = None                  # R1/R4 pruning: sizes above the smallest feasible + PRUNE_SLACK are dominated
        for cand in orders:
          for n in sizes:
            if self.prune and n_first is not None and n is not None and n > n_first + PRUNE_SLACK:
                break
            for km in kms:
                if n is not None and km > 1 and n < 3:
                    continue
                for shape in (('row',) if n in (None, 1) else ('row', 'block')):
                    ch = pick(n or 1, need, km)
                    if ch is None:
                        continue
                    units = [u for b in ch for u in self.us(b)]
                    if n is not None:
                        units = self._trim(units, n, need, km)
                    key = (tuple(ch), tuple(u.id for u in units), shape)
                    if key in seen:
                        continue
                    seen.add(key)
                    o = self._eval(task, ch, units, shape, t, latched=(len(ch) > 1))
                    if o:
                        out.append(o)
                        if n is not None and n_first is None:
                            n_first = n
        if pol in ('singles', 'coalition', 'menu'):        # frozen bodies: every idle body is a candidate
            seen_sig = set()
            for b in base_cand:
                us_ = self.us(b)
                if need and not any(need in u.att for u in us_):
                    continue
                key = (self._sig(us_, 'row'), self.bodies[b].node)
                if key in seen_sig:
                    continue
                seen_sig.add(key)
                o = self._eval(task, [b], us_, 'row', t, latched=False)
                if o:
                    out.append(o)
        if need and pol == 'splitmerge' and self.pool.get(need, 0) > 0:
            out += self._mount_options(task, need, base_cand, sizes, kms, t)
        if task.kind == 'move' and not task.divisible and pol != 'singles':
            out += self._coalitions(task, base_cand, t)
        if pol == 'splitmerge' and self.ALLSETS:
            out += self._all_sets(task, base_cand, need, t)
        if self.gen is not None and pol == 'splitmerge' and (self.gen_mode == 'add' or not out):
            out += self._gen_options(task, need, base_cand, t)
        return out

    def _all_sets(self, task, cand, need, t):
        """Every subset of the ALLSETS_N nearest idle bases (in options' candidate order) that carries `need`, as a
        latched body (split off its bodies where it takes part of one), row and block shapes. Reads every idle body
        (the incremental option cache then keys the list on all of them)."""
        if self._track:
            self._read = None
        us = [(b, u) for b in cand for u in self.us(b)][:self.ALLSETS_N]
        out = []
        for n in range(1, min(N_MAX, len(us)) + 1):
            for sel in itertools.combinations(us, n):
                units = [u for _, u in sel]
                if need and not any(need in u.att for u in units):
                    continue
                ch = list(dict.fromkeys(b for b, _ in sel))
                for shape in (('row',) if n == 1 else ('row', 'block')):
                    o = self._eval(task, ch, units, shape, t, latched=(len(ch) > 1))
                    if o:
                        out.append(o)
        return out

    def _unmount_options(self, task, cand, t):
        """Tote orders: an idle body (or a single base of it) whose units carry slot-blocking attachments detours
        through the depot and unmounts them (T_MOUNT each, back to the pool), then serves the order."""
        out, block = [], _slot_blocking()
        for b in cand:
            us_ = self.us(b)
            if not any(a in block for u in us_ for a in u.att):
                continue
            for units in ([us_] + ([[u] for u in us_ if any(a in block for a in u.att)] if len(us_) > 1 else [])):
                drop = {u.id: '-' + '|'.join(sorted({a for a in u.att if a in block})) for u in units
                        if any(a in block for a in u.att)}
                mod = [_mounted(u, drop[u.id]) if u.id in drop else u for u in units]
                o = self._eval(task, [b], mod, 'row', t, latched=False, mounts=drop)
                if o:
                    out.append(o)
        return out

    def _mount_options(self, task, need, cand, sizes, kms, t):
        """Embodiment change: members detour through the depot and mount `need` from the pool (T_MOUNT each)."""
        out = []
        for n in sizes:
            for km in kms:
                if km > self.pool[need] or (km > 1 and n < 3):
                    continue
                chosen, got = [], 0
                for b in cand:
                    if got >= n:
                        break
                    chosen.append(b)
                    got += len(self.bodies[b].units)
                if got < n:
                    continue
                units = [u for b in chosen for u in self.us(b)][:n]
                lack = sorted([u for u in units if need not in u.att],
                              key=lambda u: BASE_ORDER.index(u.key.split('~')[0]))[:km]
                if len(lack) < km:
                    continue
                mounts = {u.id: need for u in lack}
                mod = [Unit(u.id, u.key, u.att + [need]) if u.id in mounts else u for u in units]
                for shape in (('row',) if n == 1 else ('row', 'block')):
                    o = self._eval(task, chosen, mod, shape, t, latched=(len(chosen) > 1), mounts=mounts)
                    if o:
                        out.append(o)
        return out

    def _gen_options(self, task, need, cand, t):
        """Generated embodiments (forge/learn/generator.py): the generator proposes its top gen_k designs for the task
        given the available inventory (idle bases, attachments on them and in the depot pool); each design cell is
        filled by the nearest idle unit of its base type (a unit already carrying the cell's attachment first, else
        one without scarce attachments, the attachment then mounted from the pool), and the job is evaluated by the
        executor as any other option (_eval: exact mechanics of the composed shape). 2-stage stack designs are left
        to the executor's own stack rule (_stack_reach)."""
        gen = self.gen
        specs = self.__dict__.setdefault('_gen_specs', {})
        sp = specs.get(task.id)
        if sp is None:
            sp = specs[task.id] = gen.spec_of(task, self.w)
        if task.kind == 'move' and task.divisible and sp.n_items != self.remaining[task.id]:
            sp = gen.with_items(sp, self.remaining[task.id])
        units = [u for b in cand for u in self.us(b)]
        typ_of = {u.id: re.split(r'[~|]', u.key)[0] for u in units}     # a physical layer's unit variants
        avail = {}                                                       # (faults.variant / degrade tags) by type
        for u in units:
            avail[typ_of[u.id]] = avail.get(typ_of[u.id], 0) + 1
            for a in u.att:
                avail[a] = avail.get(a, 0) + 1
        for a, k in self.pool.items():
            if k > 0:
                avail[a] = avail.get(a, 0) + k
        owner = {u.id: b for b in cand for u in self.us(b)}
        out = []
        for d in gen.propose(sp, avail, self.gen_k, inv_full=self.w.inventory):
            if d.stack or (need and not any(need in a for a in d.att)):
                continue                # (the executor's inspect job checks no camera: pick() supplies it)
            free = list(units)
            chosen, mounts, pool = [], {}, dict(self.pool)
            for typ, att in zip(d.types, d.att):
                same = [u for u in free if typ_of[u.id] == typ]
                if not same:
                    chosen = None
                    break
                if att:
                    have = [u for u in same if set(att) <= set(u.att)]
                    if have:
                        u = have[0]
                    else:
                        u = same[0]
                        lack = [x for x in att if x not in u.att]
                        if any(pool.get(x, 0) <= 0 for x in lack) or len(lack) > 1:
                            chosen = None
                            break
                        mounts[u.id] = lack[0]
                        pool[lack[0]] -= 1
                else:
                    plain = [u for u in same if not u.att]
                    u = plain[0] if plain else same[0]
                chosen.append(u)
                free.remove(u)
            if not chosen:
                continue
            members = list(dict.fromkeys(owner[u.id] for u in chosen))
            mod = [Unit(u.id, u.key, u.att + [mounts[u.id]]) if u.id in mounts else u for u in chosen]
            o = self._eval(task, members, mod, d.cells, t, latched=(len(members) > 1), mounts=mounts or None)
            if o:
                o.info['gen'] = d
                out.append(o)
        return out

    def _trim(self, units, n, need, k_must=1):
        keep = [u for u in units if need and need in u.att][:k_must]
        for u in units:
            if len(keep) >= n:
                break
            if u not in keep:
                keep.append(u)
        return keep

    def _ekey(self, task, members, units, shape, t, latched, mounts):
        """Canonical inputs of `_eval` with body and unit ids replaced by positions: for each member its node and its
        units in body order (key, attachments, used), the job's units as (member, position, key, attachments), the
        mounts by position, the task and its items left. The core of `_eval` (`_ecore`: leg durations and items,
        everything but the start time) is a pure function of these in expected mode without a faults layer: states
        that differ only in which identical bases stand where, or in the time, give the same core.
        None if a unit is not in a member body."""
        used = {u.id for u in units}
        pos = {}
        U = self.units
        key = [task.id, self.remaining[task.id], shape if isinstance(shape, tuple) else shape == 'block', bool(latched),
               len(members), len(units),
               len(mounts) if mounts else 0]
        for mi, b in enumerate(members):
            s = self.bodies[b]
            key += (s.node, len(s.units))
            for k, uid in enumerate(s.units):
                u = U[uid]
                pos[uid] = (mi, k)
                key.append(2 * _udesc(u) + (uid in used))
        try:
            for u in units:
                key += (*pos[u.id], _udesc(u))
            if mounts:
                for (mi, k), a in sorted((pos[i], a) for i, a in mounts.items()):
                    key += (mi, k, _desc(a, ()))
        except KeyError:
            return None
        return tuple(key)

    def _eval(self, task, members, units, shape, t, latched, mounts=None):
        """The job of `units` (drawn from `members`) doing one leg of `task` starting at t (or when its members are
        free), or None if infeasible. The time-independent core (`_ecore`) is memoised on the canonical inputs
        (`_ekey`) in expected mode without a faults layer; the memo is shared by every fleet on the same world and
        executor settings (rollout clones included). Exact: the memo returns what `_ecore` returned for the same
        inputs (the mechanics caches it reads are write-once) and `_finish` applies the start time as before."""
        if self.fx is not None or self._memo is None:
            return self._eval_raw(task, members, units, shape, t, latched, mounts)
        key = self._ekey(task, members, units, shape, t, latched, mounts)
        if key is None:
            return self._eval_raw(task, members, units, shape, t, latched, mounts)
        memo = self._memo
        c = memo.get(key, memo)
        if c is memo:
            c = self._ecore(task, members, units, shape, latched, mounts)
            if len(memo) >= MEMO_MAX:
                memo.clear()
            memo[key] = c = None if c is None else c[:5]
        if c is None:
            return None
        return self._finish(task, members, units, shape, t, latched, mounts, c + (None, 0.0))

    def _eval_raw(self, task, members, units, shape, t, latched, mounts=None):
        c = self._ecore(task, members, units, shape, latched, mounts)
        return None if c is None else self._finish(task, members, units, shape, t, latched, mounts, c)

    def _finish(self, task, members, units, shape, t, latched, mounts, c):
        """Start time, horizon and value checks, and the Job (t_end summed in the original order)."""
        t_meet, t_build, t_work, t_go, k, bb, db = c
        n = len(units)
        t0 = max(t, max(self.bodies[b].free for b in members))
        if self.PARALLEL_RELEASE and sum(len(self.bodies[b].units) for b in members) <= n:
            t0 = max(t0, max(self.bodies[b].rel for b in members))      # whole bodies: wait for their release
        mounts = mounts or {}
        t_end = t0 + t_meet + t_build + t_work + t_go
        if t_end > self.w.horizon:
            return None
        val = task.value_at(t_end) * k
        if val <= 0:
            return None
        job = Job(task.id, list(members), n, 'latched' if latched else 'single', t_end, k, val,
                  split_extra=[u.id for u in units], mounts=dict(mounts))
        if self.replay is not None:
            job.info['shape'] = shape
        if self.fx is not None:
            if callable(bb):
                bb = bb()
            if not self.fx.plan_ok(self, job, units, shape, latched, mounts, (t0, t_meet, t_build, t_work, t_go),
                                   bb, db):
                return None
        return job

    def _ecore(self, task, members, units, shape, latched, mounts=None):
        """Time-independent part of _eval: (t_meet, t_build, t_work, t_go, items, loaded body, drawbar) or None."""
        w = self.w
        n = len(units)
        rem = self.remaining[task.id]
        sig = self._sig(units, shape)
        mounts = mounts or {}

        used = {u.id for u in units}

        def meet(b):
            sub = [u for u in self.us(b) if u.id in used]          # the part of member b the job uses
            node = self.bodies[b].node
            if not any(u.id in mounts for u in sub):
                return self.router.time(lambda: compose(sub), node, task.a, self._sig(sub, 'row'))
            mod = [_mounted(u, mounts[u.id]) if u.id in mounts else u for u in sub]
            return (self.router.time(lambda: compose(sub), node, w.depot, self._sig(sub, 'row'))
                    + T_MOUNT * sum(_n_ops(mounts[u.id]) for u in sub if u.id in mounts)
                    + self.router.time(lambda: compose(mod), w.depot, task.a, self._sig(mod, 'row')))
        t_meet = max(meet(b) for b in members)
        if self.premerge and len(members) > 1 and latched and not mounts:
            # merge where a member stands, then drive to the pick node as one body (reaches what singles cannot)
            for m in {self.bodies[b].node for b in members}:
                gather = max(self.router.time(lambda: compose(sub), self.bodies[b].node, m, self._sig(sub, 'row'))
                             for b in members for sub in [[u for u in self.us(b) if u.id in used]])
                t_meet = min(t_meet, gather + self.router.time(lambda: compose(units, shape), m, task.a,
                                                               self._sig(units, shape)))
        if self.MOUNT_PREMERGE and self.premerge and len(members) > 1 and latched and mounts:
            # members meet at the depot station (mounting there), merge, and drive to the pick node as one body: without
            # this a merged body that needs a pool attachment could only be assembled at the pick node, so places only
            # merged bodies reach (a camera body behind a gap) were never served
            gather = max(self.router.time(lambda: compose(sub), self.bodies[b].node, w.depot, self._sig(sub, 'row'))
                         + T_MOUNT * sum(_n_ops(mounts[u.id]) for u in sub if u.id in mounts)
                         for b in members for sub in [[u for u in self.us(b) if u.id in used]])
            t_meet = min(t_meet, gather + self.router.time(lambda: compose(units, shape), w.depot, task.a,
                                                           self._sig(units, shape)))
        if not math.isfinite(t_meet):
            return None
        split_extra = sum(len(self.bodies[b].units) for b in members) > n
        t_build = (self.dock_time(members) if latched else 0.0) + (T_SPLIT if split_extra else 0.0)
        bb, db = None, 0.0
        if task.kind == 'move':
            it = Item(task.mass, None, 0.15, task.length, task.width)
            if task.divisible:
                kk = (sig, self._rnd(task.mass, 1), task.length, task.width)
                if kk not in TOTES:
                    body = compose(units, shape)
                    k = body.slots()
                    while k > 0:
                        bb = compose(units, shape)
                        slots = [c for c in bb.cells if c not in bb.stack]
                        for j in range(k):
                            bb.items.append(Item(task.mass, slots[j % len(slots)], 0.15, task.length, task.width))
                        if mech.tip_margin(bb) >= mech.TIP_MARGIN and mech.wheel_load_ok(bb):
                            break
                        k -= 1
                    TOTES[kk] = k
                k = min(rem, TOTES[kk])
                if k == 0:
                    return None

                def bb(k=k):                        # loaded body, built only when the router misses its cache
                    bb = compose(units, shape)
                    slots = list(bb.cells)
                    for j in range(k):
                        bb.items.append(Item(task.mass, slots[j % len(slots)], 0.15, task.length, task.width))
                    return bb
                t_work = k * T_LOAD_TOTE * 2
            else:
                bb = compose(units, shape)
                if not mech.carry_ok(bb, it):
                    return None
                bb.items.append(Item(task.mass, None, 0.15, task.length, task.width))
                k, t_work = 1, 2 * T_LOAD_RIGID
            t_go = self.router.time(bb, task.a, task.b, sig + (('load', k, self._rnd(task.mass, 1), task.length,
                                                                  task.width, task.divisible),))
        elif task.kind == 'reach':
            stack = sum('lifter' in u.att for u in units) >= 2 and n >= 3
            rk = (sig, self._rnd(task.mass * 2) / 2)
            if rk not in REACH:
                REACH[rk] = max(mech.lift_reach(compose(units, shape), task.mass),
                                self._stack_reach(units, task.mass) if stack else 0.0)
            reach = REACH[rk]
            if reach < task.height:
                return None
            k = 1
            t_work = 2 * task.height / 0.007 + T_GRASP

            def bb():
                bb = compose(units, shape)
                bb.items.append(Item(task.mass, None, 0.1))
                return bb
            t_go = self.router.time(bb, task.a, task.b, sig + (('reach', self._rnd(task.mass * 2) / 2),))
        elif task.kind == 'inspect':
            k, t_work, t_go, go = 1, T_INSPECT, 0.0, None
        elif task.kind == 'grasp':              # grasp-and-place with the arm at a standoff (NIST draft manipulation)
            bb = compose(units if isinstance(shape, tuple) else
                         [u for u in units if 'arm' not in u.att] + [u for u in units if 'arm' in u.att], shape)
            gk = (sig, self._rnd(task.standoff, 3), self._rnd(task.height, 3))
            if gk not in GRASP:
                from forge.cap import arm
                GRASP[gk] = arm.capacity(bb, task.standoff, task.height)
            if GRASP[gk] < task.mass:
                return None
            k = 1
            t_work = 2 * T_GRASP                # grasp at the pick, place at the destination
            bb.items.append(Item(task.mass, None, 0.1))
            go = (bb, task.a, task.b, sig + (('grasp', self._rnd(task.mass * 2) / 2),), 0.0, None, 1.0)
            t_go = self.router.time(*go)
        elif task.kind == 'drag':               # drag an object by a handle with grippers (NIST draft drag)
            db = MU_SLED * task.mass * mech.G
            if sum('gripper' in u.att for u in units) * 2 * MU_PAD * F_GRIP < db:
                return None
            bb = compose(units, shape)
            k, t_work = 1, T_HITCH
            go = (bb, task.a, task.b, sig + (('tow', self._rnd(db)),), db, None, 1.0)
            t_go = self.router.time(*go)
        else:                                   # tow
            bb = lambda: compose(units, shape)          # noqa: E731
            k = 1
            t_work = 30.0
            db = MU_SLED * task.mass * mech.G
            t_go = self.router.time(bb, task.a, task.b, sig + (('tow', self._rnd(db)),), drawbar=db)
        if not math.isfinite(t_go):
            return None
        if not self.home_ok(units, task.b):
            return None
        for b in members:
            rest = [u for u in self.us(b) if u.id not in used]
            if rest and not self.home_ok(rest, self.bodies[b].node):
                return None
        return t_meet, t_build, t_work, t_go, k, bb, db

    def _stack_reach(self, units, mass):
        """Ground row of n-1 bases with a lifter carrying one base that has its own lifter (two-stage lift)."""
        lifters = [u for u in units if 'lifter' in u.att]
        top, ground = lifters[0], [u for u in units if u is not lifters[0]]
        gb = compose(ground, 'block' if len(ground) >= 4 else 'row')
        c = next(c for c, a in gb.attach.items() if 'lifter' in a)
        sb = Body({(0, 0): top.key}, {(0, 0): ['lifter']})
        gb.stack[c] = (sb, 0.0)
        return mech.lift_reach(gb, 0.0) and self._top_reach(gb, c, sb, mass)

    def _top_reach(self, gb, c, sb, mass):
        from forge.spec.catalog_v2 import ATTACH
        L = ATTACH['lifter']
        best = 0.0
        if (sb.mass + mass) * mech.G > L.lift_force:         # (checked for every pose before; pose-independent)
            return best
        zg = gb.deck_z(c)                                    # pose-independent deck heights
        zt = Body(dict(sb.cells), {(0, 0): ['lifter']}).deck_z((0, 0))
        for l1 in np.linspace(L.lift_stroke, 0, 7):
            if zg + l1 + zt + L.lift_stroke <= best:          # no l2 <= stroke can beat best: same max (exact bound)
                continue
            for l2 in np.linspace(L.lift_stroke, 0, 7):
                top = Body(dict(sb.cells), {(0, 0): ['lifter']}, [Item(mass, (0, 0), l2 + 0.05)])
                g = Body(dict(gb.cells), gb.attach, [], {c: (top, l1)})
                if mech.tips_ok(g, 0.0, ((1, 0), (-1, 0), (0, 1), (0, -1)), mech.A_BRAKE):
                    best = max(best, g.deck_z(c) + l1 + top.deck_z((0, 0)) + l2)
                    break
        return best

    def _coalitions(self, task, cand, t):
        """Two member rows (each 1-3 latched bases, built from the nearest idle bodies) under the ends of one rigid
        item, unlatched from each other. frozen policies (coalition, menu) use whole idle bodies as members."""
        out = []
        it = Item(task.mass, None, 0.15, task.length, task.width)
        if self.policy in ('coalition', 'menu'):
            pairs = [([b1], [b2]) for i, b1 in enumerate(cand[:6]) for b2 in cand[i + 1:7]]
        else:
            pairs = []
            for m in (1, 2, 3):
                bs, got = [], 0
                for b in cand:
                    if got >= 2 * m:
                        break
                    bs.append(b)
                    got += len(self.bodies[b].units)
                if got >= 2 * m:
                    pairs.append(('flat', bs, m))
        for pr in pairs:
            if pr[0] == 'flat':
                _, bs, m = pr
                units = [u for b in bs for u in self.us(b)][:2 * m]
                ua, ub = units[:m], units[m:]
                members = bs
                t_build = (math.ceil(math.log2(m)) * T_DOCK_NOM / P_DOCK if m > 1 else 0.0)
                if sum(len(self.bodies[b].units) for b in bs) > 2 * m:
                    t_build += T_SPLIT
            else:
                members = pr[0] + pr[1]
                ua, ub = self.us(pr[0][0]), self.us(pr[1][0])
                t_build = 0.0
            cb = coalition_body(ua, ub, it)
            if mech.tip_margin(cb) < mech.TIP_MARGIN or not mech.wheel_load_ok(cb):
                continue
            mem = [compose(ua), compose(ub)]
            t0 = max(t, max(self.bodies[b].free for b in members))
            if self.PARALLEL_RELEASE and sum(len(self.bodies[b].units) for b in members) <= len(ua) + len(ub):
                t0 = max(t0, max(self.bodies[b].rel for b in members))
            t_meet = max(self.travel(b, task.a, t) for b in members)
            if self.premerge and pr[0] == 'flat':
                for nd in {self.bodies[b].node for b in members}:     # build the two rows at a member's node
                    gather = max(self.travel(b, nd, t) for b in members)
                    go = max(self.router.time(compose(r), nd, task.a, self._sig(r, 'row')) for r in (ua, ub))
                    t_meet = min(t_meet, gather + go)
            sig = ('coal', self._sig(ua, 'row'), self._sig(ub, 'row'), self._rnd(task.mass), task.length,
                   task.width)
            t_go = self.router.time(cb, task.a, task.b, sig, members=mem, speed_f=FORM_SPEED)
            if not (math.isfinite(t_meet) and math.isfinite(t_go)):
                continue
            if not (self.home_ok(ua, task.b) and self.home_ok(ub, task.b)):
                continue
            used = set(u.id for u in ua + ub)
            if any(not self.home_ok([u for u in self.us(b) if u.id not in used], self.bodies[b].node)
                   for b in members if any(u.id not in used for u in self.us(b))):
                continue
            t_end = t0 + t_meet + t_build + T_FORM + 2 * T_LOAD_RIGID + t_go
            if t_end > self.w.horizon:
                continue
            val = task.value_at(t_end)
            if self.feas is not None and self.feas.risk:
                val *= self.risk([(cb, task.a, task.b, sig, 0.0, mem, FORM_SPEED)]
                                 + [(compose(self.us(b)), self.bodies[b].node, task.a, sig_of(self.us(b), 'row'),
                                     0.0, None, 1.0) for b in members])
            if val > 0:
                job = Job(task.id, list(members), len(ua) + len(ub), 'coalition', t_end, 1, val,
                          split_extra=[u.id for u in ua + ub], groups=[[u.id for u in ua], [u.id for u in ub]])
                if self.fx is not None and not self.fx.plan_ok(
                        self, job, ua + ub, 'row', False, {}, (t0, t_meet, t_build + T_FORM, 2 * T_LOAD_RIGID, t_go),
                        cb, 0.0, groups=[ua, ub]):
                    continue
                out.append(job)
        return out

    # ---- commit
    def commit(self, job, t):
        if self.fx is not None:
            job = self.fx.before_commit(self, job, t)       # truth values, sampled docks, faults, energy, responses
            if job is None:
                return
        task = self.w.tasks[job.task]
        if self.sampled and self.fx is None and job.kind == 'latched' and len(job.members) > 1:
            extra = self.sample_docks(job.members) - self.dock_time(job.members)
            if extra:
                job.t_end += extra
                job.value = task.value_at(job.t_end) * job.items if job.t_end <= self.w.horizon else 0.0
        rec = self._replay_pre(job, t) if self.replay is not None else None
        for uid, a in job.mounts.items():
            u = self.units[uid]
            if a.startswith('-'):                           # unmount at the depot: back to the pool
                for x in a[1:].split('|'):
                    u.att.remove(x)
                    self.pool[x] += 1
                u.__dict__.pop('_d', None)                  # _udesc assumes attachment lists only grow
                continue
            u.att.append(a)
            self.pool[a] -= 1
            self.mounts += 1
        self.remaining[task.id] -= job.items
        self.value += job.value
        units = [u for b in job.members for u in self.bodies[b].units]
        dest = task.b
        if job.kind == 'latched':
            self.merges += len(job.members) - 1
        keep = set(job.split_extra)
        groups = job.groups or [self.bodies[b].units for b in job.members]
        # units not used by the job split off where their member body is now (no teleport), before it travels
        for b in job.members:
            s_b = self.bodies[b]
            rest = [u for u in s_b.units if u not in keep]
            if rest:
                self.splits += 1
                if self.PARALLEL_RELEASE:
                    t_r = max(t, s_b.free)
                    self.bodies[self.next_id] = BodyS(self.next_id, rest, s_b.node, free=t_r, rel=t_r + T_SPLIT)
                else:
                    self.bodies[self.next_id] = BodyS(self.next_id, rest, s_b.node, free=max(t, s_b.free) + T_SPLIT)
                self.next_id += 1
        for b in job.members:
            del self.bodies[b]
        keep = list(job.split_extra)
        if job.kind == 'coalition':
            for grp in groups:
                self.bodies[self.next_id] = BodyS(self.next_id, grp, dest, free=job.t_end)
                self.next_id += 1
        else:
            self.bodies[self.next_id] = BodyS(self.next_id, keep, dest, free=job.t_end)
            self.next_id += 1
        self.log.append((t, job.t_end, task.id, task.kind, job.kind, job.n, job.items, round(job.value, 2)))
        self.timeline.append((job.t_end, job.value))
        if rec is not None:
            self._replay_post(rec, job)
        if self.fx is not None:
            self.fx.after_commit(self, job, t)

    def _replay_body(self, b):
        s = self.bodies[b]
        return dict(id=b, node=s.node, free=s.free, rel=s.rel, units=[(u, self.units[u].key, list(self.units[u].att))
                                                                      for u in s.units])

    def _replay_pre(self, job, t):
        """Replay record of a commit, taken before the state changes (member bodies, the job as committed)."""
        return dict(ev='job', t=t, task=job.task, kind=job.kind, n=job.n, t_end=job.t_end, items=job.items,
                    value=job.value, members=[self._replay_body(b) for b in job.members], used=list(job.split_extra),
                    groups=[list(g) for g in job.groups], mounts=dict(job.mounts), shape=job.info.get('shape'),
                    before=set(self.bodies))

    def _replay_post(self, rec, job):
        before = rec.pop('before')
        new = [b for b in self.bodies if b not in before]
        rec['after'] = [self._replay_body(b) for b in new]
        rec['value_total'] = self.value
        self.replay.append(rec)

    def split_idle(self, t):
        """splitmerge: idle multi-base bodies split back into singles (parallelism), paying a release round."""
        for b in [b for b, s in self.bodies.items() if s.free <= t and len(s.units) > 1]:
            if self.replay is not None:
                self.replay.append(dict(ev='split_idle', t=t, body=self._replay_body(b)))
            s = self.bodies.pop(b)
            self.splits += 1
            for u in s.units:
                self.bodies[self.next_id] = BodyS(self.next_id, [u], s.node, free=t + T_SPLIT)
                self.next_id += 1

    def score_of(self, o, t):
        dt = max(o.t_end - t, 1.0)
        return o.value / (o.n * dt) if self.score == 'rate' else o.value - self.lam * o.n * dt

    def choose(self, opts, t):
        """Base policy: the option with the best greedy score (value rate, or value minus lam x base-seconds)."""
        best, score = None, 0.0
        for o in opts:
            sc = self.score_of(o, t)
            if sc > score:
                best, score = o, sc
        return best

    def loop(self, pending, known=math.inf, until=math.inf):
        """Event loop from the given event times. Tasks released after `known` are invisible (rollout clones)."""
        w = self.w
        while pending:
            t = pending.pop(0)
            if t > w.horizon or t > until:              # until: truncated rollout clones
                break
            if self.policy == 'splitmerge' and not self.lazy:
                self.split_idle(t)
            if self.fx is not None:
                self.fx.on_event(self, t)                   # fault responses, go-home for charging
            oc = {}                                         # task id -> (options, context, bodies read)
            seed = self.__dict__.pop('_oc_seed', None)
            if seed is not None and seed[0] == t:
                oc = seed[1]                                # rollout clone: the parent's lists at t (filtered)
            while True:
                idle = [b for b, s in self.bodies.items() if s.free <= t]
                open_ = [tk for tk in w.tasks if tk.release <= min(t, known) and self.remaining[tk.id] > 0]
                if not idle or not open_:
                    break
                if self.incremental and self.fx is None:
                    opts = self._options_inc(open_, idle, t, oc)
                    self._oc = oc
                else:
                    opts = [o for tk in open_ for o in self.options(tk, idle, t)]
                best = self.choose(opts, t)
                if best is None:
                    break
                gone = set(best.members)
                self.commit(best, t)
                for k in [k for k, c in oc.items() if not c[2].isdisjoint(gone)]:
                    del oc[k]
            nxt = sorted({s.free for s in self.bodies.values() if s.free > t}
                         | (self.fx.next_times(self, t) if self.fx is not None else set()))
            if nxt:
                pending = sorted(set(pending) | {nxt[0]})

    def _options_inc(self, open_, idle, t, oc):
        """Option lists of the open tasks at one event time, reusing those a commit cannot have changed. Within an
        event time a commit only removes its member bodies from the idle set (split-off rests and the job body are
        busy until later), changes the task's items left and possibly the attachment pool. An option list depends on
        the idle bodies only through the distance-sorted candidate prefix that options() read, on min(N_MAX, idle
        bases), on the items left and on the pool; when none of these changed it is what options() would return
        (the loop drops entries whose read bodies were committed). Exact by construction; incremental=False is the
        reference path."""
        n_idle = min(N_MAX, sum(len(self.bodies[b].units) for b in idle))
        pool = tuple(self.pool.values())
        opts = []
        for tk in open_:
            ctx = (self.remaining[tk.id], n_idle, pool)
            c = oc.get(tk.id)
            if c is None or c[1] != ctx:
                self._track, self._read = True, None
                try:
                    out = self.options(tk, idle, t)
                finally:
                    self._track = False
                read = self._read.read() if self._read is not None else set(idle)
                self._read = None
                c = oc[tk.id] = (out, ctx, read)
            opts += c[0]
        return opts

    def run(self):
        w = self.w
        self.loop(sorted({0.0} | {t.release for t in w.tasks}))
        worth = sum(tk.worth * (tk.n_items if tk.kind == 'move' and tk.divisible else 1) for tk in w.tasks)
        done = sum(1 for tk in w.tasks if self.remaining[tk.id] <= 0)
        r = dict(value=round(self.value, 2), worth=round(worth, 2), frac=round(self.value / worth, 4),
                 tasks_done=done, n_tasks=len(w.tasks), merges=self.merges, splits=self.splits,
                 docks_failed=self.docks_failed, mounts=self.mounts)
        return self.fx.result(self, r) if self.fx is not None else r

    def clone(self):
        c = copy.copy(self)
        c.bodies = {k: copy.copy(v) for k, v in self.bodies.items()}
        c.remaining = dict(self.remaining)
        c.pool = dict(self.pool)
        c.units = [Unit(u.id, u.key, list(u.att)) for u in self.units]
        c.log, c.timeline = [], []
        c.replay = None
        c.__dict__.pop('_oc', None)
        c.rng = np.random.default_rng(0)
        c.sampled = False
        if self.fx is not None:
            c.fx = self.fx.clone(c)
        return c


class Rollout(Fleet):
    """One-step lookahead: the candidates are the top-K options by greedy score and WAIT (dispatch nothing more at
    t). Each option is committed in a clone and the clone runs the greedy base policy to the horizon on the tasks
    known now (no future arrivals); WAIT's clone commits nothing and resumes at the next event (a body frees up, or
    a fault event). The candidate with the highest total value wins, WAIT only when strictly higher (Bertsekas
    rollout: the base policy's own choice, an option or WAIT, is always a candidate, so it is never worse than the
    base policy on the known tasks).
    H (seconds, decision-changing, None = to the horizon): truncated rollout, the clones dispatch only at event
    times up to t + H (jobs started by then count with their full value), for large fleets.
    WAIT (decision-changing, on since 2026-12-07; False = before: always commit one of the top-K, even where every
    greedy score is <= 0 and the base policy waits)."""
    WAIT = True

    def __init__(self, world, K=4, H=None, **kw):
        kw.setdefault('score', 'lam')
        kw.setdefault('lam', 0.01)
        super().__init__(world, 'splitmerge', **kw)
        self.K, self.H = K, H

    def choose(self, opts, t):
        if not opts:
            return None
        ranked = sorted(opts, key=lambda o: -self.score_of(o, t))[:self.K]
        best, bv = None, -math.inf
        until = math.inf if self.H is None else t + self.H
        oc = self.__dict__.get('_oc') if (self.incremental and self.fx is None and self.lazy) else None
        for o in ranked:
            c = self.clone()
            c.__class__ = Fleet
            c.commit(o, t)
            if oc is not None:                 # the clone starts from the parent's option lists o cannot change
                gone = set(o.members)
                c._oc_seed = (t, {k: v for k, v in oc.items() if v[2].isdisjoint(gone)})
            c.loop([t], known=t, until=until)
            # (base policy resumes at t: the other bodies idle now are dispatched too)
            if c.value > bv:
                best, bv = o, c.value
        if self.WAIT and self.wait_value(t, until) > bv:
            return None
        return best

    def wait_value(self, t, until=math.inf):
        """Total value of WAIT at t: a clone commits nothing at t and runs the base policy from the next event (the
        earliest time a body frees up or a fault event, as in the event loop) on the tasks known at t."""
        c = self.clone()
        c.__class__ = Fleet
        nxt = {s.free for s in c.bodies.values() if s.free > t}
        if c.fx is not None:
            nxt |= c.fx.next_times(c, t)
        if nxt:
            c.loop([min(nxt)], known=t, until=until)
        return c.value


def best_menu(world, n, sampled=False, seed=0):
    """Field practice: try every partition of n bases into fixed bodies; return the best (equal tuning)."""
    def parts(n, mx=None):
        mx = mx or n
        if n == 0:
            yield []
            return
        for k in range(min(n, mx), 0, -1):
            for rest in parts(n - k, k):
                yield [k] + rest
    best = None
    for p in parts(n):
        r = Fleet(world, 'menu', seed, sampled, menu=p).run()
        if best is None or r['value'] > best[1]['value']:
            best = (p, r)
    return best
