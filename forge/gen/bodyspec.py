"""BodySpec: the body format of the GEN programme (GEN/PLAN.md s1.1).

A BodySpec is one single-core body: unit 0 is the core, unit i > 0 hangs from an earlier unit through the tree mate
edges[i - 1] = (parent, parent port, child port, roll); mates that close a loop are listed in `loops`.  Types are the
type names of the SIMULATOR catalogue v1 (forge.sim.spec.catalog: the catalogue variants plus 'trackR', the mirrored
track unit, which is stocked as a 'track').

    BodySpec.from_morph(m)          any connected single-core Morph (unit ids kept in .uids)
    spec.to_morph()                 the Morph back; signature identical when the unit ids were kept
    spec.ordered()                  canonical construction order: breadth-first from the core, ports in catalogue order
    from_library_key(arm, base)     the body of an analytic library key ((codes, tool, mount) | None, BaseSpec tuple)
    library_keys(spec)              every library-grammar key whose body this is ([] = outside the grammar)
    LibraryIndex(L)                 the same against one Library object: (arm index, base index) <-> BodySpec
    validate(spec, ...)             V0 validity from scratch (the grammar masks enforce the same rules incrementally)

Geometry is the zero pose in the core frame (x forward, z up; the core centre stands DATUM above the ground).
Nothing here is a physics claim: counting and exact lattice geometry only.

Library coverage (measured by tests/gen/test_bodyspec.py, numbers in GEN/rep/data/libfull.json): the analytic grammar contains
bodies that have no catalogue-v1 Morph: twin shoulder (TWh / TWb), ladder link (LAD), boom on a rover (BOOM), side
outriggers on packs, a rear outrigger behind a caster.  The analytic tier scores them, but no arrangement of their
bill on the 100 mm lattice has the kinematics the analytic model assumes (two J-H modules cannot share an axis on one
hub; a pack has no lateral face; the boom strut is 0.5 m long and its anchor 0.2 m away).
    from_library_key(key)                  raises NotRealizable for them
    from_library_key(key, abstract=True)   returns an ABSTRACT BodySpec: the body as a typed graph with the template
                                           as a CLOSED LOOP (never a tree with a dangling joint), spec.abstract naming
                                           the templates and spec.lib the key.  An abstract body has no zero pose: it
                                           is refused by validate, the grammar, the checker and the compile check, and
                                           its to_morph() is a graph for classification only (a port named TW_FACE
                                           does not exist on the module).  It round-trips to its key."""
from __future__ import annotations
from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import itertools
import numpy as np
from forge.analytic.params import PARAMS_V1
from forge.sim import spec as S
from forge.sim.morph import Morph, mate_transform

DATUM = 0.100          # core centre above the ground at rest [m] (catalogue v1 ground datum)
EPS = 5e-4             # geometric tolerance [m]: lattice neighbours are 3 mm apart (2 x SHRINK), overlaps are >= 5 mm
LINE0 = 0.10           # winch line paid out at compile time (forge.sim.compile part_offsets default)
STOCK_TYPE = {'trackR': 'track'}       # simulator type -> inventory type it is drawn from
TW_FACE = 'tw'         # abstract bodies only: the face by which an element also sits on the second twin-shoulder joint


class NotRealizable(ValueError):
    """An analytic library key that has no catalogue-v1 Morph."""


# ====================================================================================================== catalogue
def _rotations():
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            R = np.zeros((3, 3), int)
            for i, (p, s) in enumerate(zip(perm, signs)):
                R[i, p] = s
            if round(np.linalg.det(R)) == 1:
                out.append(R)
    return out


ROTS = _rotations()                    # the 24 proper rotations of the cube
_AXV = {'x': (1, 0, 0), 'y': (0, 1, 0), 'z': (0, 0, 1)}


def _r(v, k=6):
    return tuple(round(float(x), k) + 0.0 for x in np.ravel(v))


def _shape_box(s, off):
    """(centre, half extents) of the axis-aligned bounding box of a collision shape in the module frame."""
    c = np.array(s.pos, float) + off
    if s.kind == 'box':
        h = np.array(s.size, float)
    elif s.kind == 'sphere':
        h = np.full(3, float(s.size[0]))
    else:
        a = np.array(_AXV[s.axis], float)
        r, hl = float(s.size[0]), float(s.size[1]) + (float(s.size[0]) if s.kind == 'capsule' else 0.0)
        h = r * (1 - a) + hl * a
    return c, h


@dataclass(frozen=True, eq=False)
class TypeInfo:
    """What the generator needs to know about a module type, derived from its ModuleSpec alone (no name tests), so a
    new variant passed as a ModuleSpec gets the same treatment."""
    name: str
    spec: object
    stock: str
    ports: tuple               # port names in catalogue order
    off: tuple                 # frame offset of every part at zero pose (non-zero only for the bob of a winch)
    bc: np.ndarray             # [k, 3] collision box centres, module frame, zero pose
    bh: np.ndarray             # [k, 3] half extents
    zmin: float
    sym: tuple                 # module symmetry group: rotations g with g(module) = module
    rolling: bool              # has a velocity drive: a wheel or a track (must stand on the datum, axle along y)
    axle: tuple                # its rolling axis in the module frame
    support: bool              # touches the ground on the datum when upright with its port at core height
    contacts: np.ndarray       # [c, 3] lowest points of the module (candidate ground contacts)
    needs_power: bool          # pointless or dead off the bus: actuators, sensors, packs, the core
    source_w: float            # W it can supply (packs)
    actuated: bool             # carries a powered position / force drive
    parts: tuple               # ((part, mass, com), ...)
    terminal: bool = False     # a single active face and nothing that needs the bus: what a winch line may carry
    line_ports: tuple = ()     # ports on a part that hangs on a line (the blank at the end of a winch line)

    def port(self, name):
        return self.spec.port(name)

    def pidx(self, name):
        return self.ports.index(name)


def _part_offsets(sp):
    off = [np.zeros(3) for _ in range(sp.nparts)]
    for i, d in enumerate(sp.drives):
        if d.kind == 'tendon':
            off[i + 1] = np.array(d.anchor, float) + LINE0 * np.array(d.axis, float)
    return off


def _symmetry(sp, off):
    """Rotations about the module origin that map the module onto itself: collision shapes, ports (position, normal,
    kind, part), inertia and drive axes.  A hinge whose axis is reversed is the same module when its range is
    symmetric; a camera pins the module."""
    if sp.camera:
        return (np.eye(3, dtype=int),)

    def sig(g):
        A = np.abs(g)
        sh = sorted((s.kind, _r(g @ c), _r(A @ h), s.part, s.mu, s.tag, round(s.mass, 9))
                    for s in sp.shapes for c, h in [_shape_box(s, off[s.part])])
        po = sorted((_r(g @ np.array(p.pos, float)), _r(g @ np.array(p.out, float)), p.kind, p.part, p.bend) for p in sp.ports)
        ine = sorted((k, round(m, 9), _r(g @ np.array(c, float)), _r(A @ np.array(d, float), 12)) for k, m, c, d in sp.inertial)
        dr = []
        for d in sp.drives:
            a = g @ np.array(d.axis, float)
            flip = tuple(a) != tuple(np.array(d.axis, float))
            if flip and tuple(-a) != tuple(np.array(d.axis, float)):
                return None
            if flip and not (d.mode == 'vel' or abs(d.lo + d.hi) < 1e-12):
                return None
            dr.append((d.kind, _r(g @ np.array(d.anchor, float))))
        return (sh, po, ine, dr)

    ref = sig(np.eye(3, dtype=int))
    return tuple(g for g in ROTS if sig(g) == ref)


def type_info(name, sp):
    off = _part_offsets(sp)
    boxes = [_shape_box(s, off[s.part]) for s in sp.shapes]
    bc, bh = np.array([b[0] for b in boxes]), np.array([b[1] for b in boxes])
    lo = bc[:, 2] - bh[:, 2]
    zmin = float(lo.min())
    low = np.flatnonzero(lo <= zmin + 1e-3)
    contacts = np.array([[bc[i, 0], bc[i, 1], zmin] for i in low])
    vel = [d for d in sp.drives if d.mode == 'vel']
    lim = dict(sp.limits)
    # a module stands on the datum when its lowest point is DATUM below a horizontal port
    horiz = [p for p in sp.ports if abs(p.out[2]) < 0.5 and p.kind == 'F100']
    support = bool(horiz) and any(abs((p.pos[2] - zmin) - DATUM) < 1e-3 for p in horiz)
    powered = any(d.mode in ('pos', 'vel', 'force') for d in sp.drives)
    source = float(lim.get('power_w', 0.0))
    sensing = 'fov_h_deg' in lim or (not sp.drives and any(p.bend is not None for p in sp.ports))   # V-sense, K-wrist
    needs = powered or sp.camera or source > 0 or sensing
    parts = []
    explicit = {k: (m, c) for k, m, c, _ in sp.inertial}
    for k in range(sp.nparts):
        if k in explicit:
            m, c = explicit[k]
            parts.append((k, float(m), tuple(np.array(c, float) + off[k])))
        else:
            sh = [s for s in sp.shapes if s.part == k and s.mass > 0]
            m = sum(s.mass for s in sh)
            c = sum((s.mass * (np.array(s.pos, float) + off[k]) for s in sh), np.zeros(3)) / m if m > 0 else off[k]
            parts.append((k, float(m), tuple(c)))
    return TypeInfo(name, sp, STOCK_TYPE.get(name, name), tuple(p.name for p in sp.ports), tuple(map(tuple, off)), bc, bh,
                    zmin, _symmetry(sp, off), bool(vel), tuple(vel[0].axis) if vel else (0, 0, 0), support, contacts,
                    bool(needs), source, any(d.mode in ('pos', 'force') for d in sp.drives), tuple(parts),
                    sum(p.kind == 'F100' for p in sp.ports) == 1 and not needs,
                    tuple(p.name for p in sp.ports if p.part > 0 and sp.drives[p.part - 1].kind == 'tendon'))


@lru_cache(maxsize=1)
def catalogue():
    """type -> ModuleSpec of the simulator catalogue v1 (independent of FORGE_CATALOG)."""
    return S.catalog(PARAMS_V1)


class Types:
    """A set of module types the generator may use: name -> TypeInfo, in a fixed order."""

    def __init__(self, specs=None):
        specs = catalogue() if specs is None else specs
        self.info = {k: type_info(k, sp) for k, sp in specs.items()}
        self.names = tuple(self.info)
        self.index = {k: i for i, k in enumerate(self.names)}

    def __getitem__(self, k):
        return self.info[k]

    def __contains__(self, k):
        return k in self.info

    def with_variants(self, extra):
        """A new type set with further ModuleSpecs (name -> spec) appended: new variants need no code change."""
        return Types({**{k: v.spec for k, v in self.info.items()}, **extra})


@lru_cache(maxsize=1)
def default_types():
    return Types()


# ====================================================================================================== BodySpec
@dataclass(frozen=True)
class BodySpec:
    types: tuple                                   # unit -> type; unit 0 is the core
    edges: tuple = ()                              # edges[i - 1] = (parent, parent port, child port, roll) of unit i
    loops: tuple = ()                              # ((a, port a, b, port b, roll), ...) mates outside the tree
    phi: tuple = field(default=(), compare=False)  # per unit ((name, value), ...): known unit parameters (self-test)
    uids: tuple = field(default=(), compare=False) # unit ids of the Morph it was read from
    abstract: tuple = ()                           # analytic templates without zero-pose geometry (see module docstring)
    lib: tuple = field(default=(), compare=False)  # (arm key, base key) of an abstract library body

    def __post_init__(self):
        assert len(self.edges) == len(self.types) - 1, 'one tree mate per unit after the core'
        assert all(0 <= e[0] < i + 1 for i, e in enumerate(self.edges)), 'a parent comes before its child'

    @property
    def n(self):
        return len(self.types)

    def uid(self, i):
        return self.uids[i] if self.uids else ('core' if i == 0 else f'u{i}')

    def mates(self):
        """Every mate as (a, port a, b, port b, roll), tree mates first (child = b)."""
        return [(e[0], e[1], i + 1, e[2], e[3]) for i, e in enumerate(self.edges)] + [tuple(l) for l in self.loops]

    def children(self):
        ch = [[] for _ in self.types]
        for i, e in enumerate(self.edges):
            ch[e[0]].append(i + 1)
        return ch

    def bill(self):
        out = {}
        for t in self.types:
            t = STOCK_TYPE.get(t, t)
            out[t] = out.get(t, 0) + 1
        return out

    # ---- Morph ---------------------------------------------------------------------------------------------
    def to_morph(self, prefix=''):
        m = Morph()
        for i, t in enumerate(self.types):
            m.add(prefix + self.uid(i), t)
        for a, pa, b, pb, roll in self.mates():
            m.attach(prefix + self.uid(a), pa, prefix + self.uid(b), pb, roll)
        return m

    @staticmethod
    def from_morph(m, root=None, types=None):
        """Read the assembly of `root` (default: the only core) from a Morph.  Units are numbered breadth-first from
        the root, ports in catalogue order; a mate that closes a loop goes to `loops`."""
        T = types or default_types()
        if root is None:
            cores = [u for u, t in m.units.items() if t == 'core']
            assert len(cores) == 1, f'need exactly one core or an explicit root, found {cores}'
            root = cores[0]
        adj = {u: {} for u in m.units}
        for mt in m.mates:
            adj[mt.a][mt.pa] = (mt.b, mt.pb, mt.roll, mt)
            adj[mt.b][mt.pb] = (mt.a, mt.pa, mt.roll, mt)
        idx, order, edges, loops, done = {root: 0}, [root], [], [], set()
        q = 0
        while q < len(order):
            u = order[q]; q += 1
            real = T[m.units[u]].ports if m.units[u] in T else ()
            for p in list(real) + sorted(x for x in adj[u] if x not in real):
                if p not in adj[u]:
                    continue
                v, pv, roll, mt = adj[u][p]
                if id(mt) in done:
                    continue
                done.add(id(mt))
                if v in idx:
                    loops.append((idx[u], p, idx[v], pv, roll))
                else:
                    idx[v] = len(order); order.append(v)
                    edges.append((idx[u], p, pv, roll))
        return BodySpec(tuple(m.units[u] for u in order), tuple(edges), tuple(sorted(loops)), uids=tuple(order))

    def ordered(self, types=None):
        """The same body in canonical construction order (labels unchanged; see forge.gen.canon for the canonical
        form up to module symmetry)."""
        b = BodySpec.from_morph(self.to_morph(), root=self.uid(0), types=types)
        back = {self.uid(i): i for i in range(self.n)}
        phi = tuple(self.phi[back[u]] for u in b.uids) if self.phi else ()
        return BodySpec(b.types, b.edges, b.loops, phi, tuple(self.uids[back[u]] for u in b.uids) if self.uids else (),
                        self.abstract, self.lib)

    # ---- serialisation -------------------------------------------------------------------------------------
    def to_dict(self):
        return dict(types=list(self.types), edges=[list(e) for e in self.edges], loops=[list(l) for l in self.loops],
                    phi=[[list(x) for x in p] for p in self.phi], uids=list(self.uids), abstract=list(self.abstract),
                    lib=_plain(self.lib))

    @staticmethod
    def from_dict(d):
        return BodySpec(tuple(d['types']), tuple(tuple(e) for e in d['edges']), tuple(tuple(l) for l in d.get('loops', ())),
                        tuple(tuple(tuple(x) for x in p) for p in d.get('phi', ())), tuple(d.get('uids', ())),
                        tuple(d.get('abstract', ())), _frozen(d.get('lib', ())))

    def signature(self):
        """Hash of this labelled construction (NOT canonical: use forge.gen.canon.key for the body identity)."""
        return hashlib.sha1(repr((self.types, self.edges, tuple(sorted(self.loops)), self.abstract)).encode()).hexdigest()[:12]


def _plain(x):
    return [_plain(y) for y in x] if isinstance(x, (tuple, list)) else x


def _frozen(x):
    return tuple(_frozen(y) for y in x) if isinstance(x, (tuple, list)) else x


# ====================================================================================================== geometry
def mate_pose(Ra, ta, ia, pa, ib, pb, roll):
    """Module frame (R, t) of a unit of type-info ib whose port pb is latched on port pa of a unit (ia) standing at
    (Ra, ta); zero pose.  Part offsets (the bob of a winch) follow forge.sim.compile."""
    A, B = ia.port(pa), ib.port(pb)
    R, t = mate_transform(A, B, roll)
    Rb = Ra @ R
    return np.rint(Rb).astype(int), ta + Ra @ (np.array(ia.off[A.part]) + t) - Rb @ np.array(ib.off[B.part])


def poses(spec, types=None):
    """Zero-pose module frames in the core frame: (R [n, 3, 3] int, t [n, 3])."""
    T = types or default_types()
    R = np.zeros((spec.n, 3, 3), int); t = np.zeros((spec.n, 3))
    R[0] = np.eye(3, dtype=int)
    for i, (par, pp, cp, roll) in enumerate(spec.edges):
        R[i + 1], t[i + 1] = mate_pose(R[par], t[par], T[spec.types[par]], pp, T[spec.types[i + 1]], cp, roll)
    return R, t


def port_world(info, R, t, port):
    """(position, outward normal) of a port of a unit standing at (R, t)."""
    p = info.port(port)
    return t + R @ (np.array(p.pos, float) + np.array(info.off[p.part])), R @ np.array(p.out, float)


def boxes_world(info, R, t):
    return t + info.bc @ R.T, info.bh @ np.abs(R).T


def boxes_overlap(c1, h1, c2, h2, eps=EPS):
    """Any box of set 1 penetrating any box of set 2 by more than eps on all three axes."""
    if len(c1) == 0 or len(c2) == 0:
        return False
    d = np.abs(c1[:, None, :] - c2[None, :, :]) - (h1[:, None, :] + h2[None, :, :])
    return bool((d < -eps).all(-1).any())


OVERLAP = 1e-3         # D0069: two units deeper inside each other than this, beyond the declared nesting, cannot be built


def nesting_allowed(type_a, port_a, type_b, port_b):
    """Depth [m] by which two units mated through these ports may sit inside each other BY DESIGN: the sum of the
    catalogue's declared nestings of the two ports (forge.spec.catalog_v1.nesting; 0 for plain faces).  The one
    function the validity rule, the grammar mask, the label service and the simulator's compile check all read."""
    from forge.spec.catalog_v1 import nesting
    return sum(n[0] for n in (nesting(type_a, port_a), nesting(type_b, port_b)) if n)


def box_depth(c1, h1, c2, h2):
    """Penetration depth [m] of two box sets: over the box pairs the largest of (the smallest overlap of the three
    axes); <= 0 when no pair interpenetrates."""
    if len(c1) == 0 or len(c2) == 0:
        return -np.inf
    d = (h1[:, None, :] + h2[None, :, :]) - np.abs(c1[:, None, :] - c2[None, :, :])
    return float(d.min(-1).max())


def overlaps(spec, tol=OVERLAP, types=None, RT=None):
    """D0069 on the lattice: [(i, j, type i, type j, depth m, allowed m, mated)] for every unit pair whose collision
    boxes sit deeper inside each other than the catalogue allows + tol.  Unmated pairs are allowed nothing; a mated
    pair is allowed the declared nesting of its ports (nesting_allowed).  [] = buildable as drawn."""
    T = types or default_types()
    R, t = RT or poses(spec, T)
    info = [T[ty] for ty in spec.types]
    allowed = {}
    for a, pa, b, pb, _ in spec.mates():
        k = (min(a, b), max(a, b))
        allowed[k] = allowed.get(k, 0.0) + nesting_allowed(spec.types[a], pa, spec.types[b], pb)
    bx = [boxes_world(info[i], R[i], t[i]) for i in range(spec.n)]
    out = []
    for i in range(spec.n):
        for j in range(i):
            d = box_depth(*bx[i], *bx[j])
            al = allowed.get((j, i))
            if d > (al or 0.0) + tol:
                out.append((j, i, spec.types[j], spec.types[i], d, al or 0.0, al is not None))
    return out


def roll_of(ia, pa, Ra, ib, pb, Rb):
    """The roll index of a mate from the two module orientations (None when the faces are not opposed)."""
    rel = Ra.T @ Rb
    for k in range(4):
        if np.array_equal(np.rint(mate_transform(ia.port(pa), ib.port(pb), k)[0]).astype(int), rel):
            return k
    return None


def dock_ok(ia, pa, ib, pb, P=None):
    """Mate legality (forge.analytic.dock): at least one side carries a latch.  A blank never does; under the typed
    dock ablation (P.TYPED_DOCK) only the faces of P.DOCK_ACTIVE types do."""
    from forge.analytic import dock
    P = PARAMS_V1 if P is None else P
    act = lambda info, p: info.port(p).kind == 'F100' and dock.is_active(info.stock, P)
    return act(ia, pa) or act(ib, pb)


def hull_area(xy):
    """Area of the convex hull of 2-D points."""
    h = hull(xy)
    if len(h) < 3:
        return 0.0
    x, y = h[:, 0], h[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def hull(xy):
    """Convex hull (counter-clockwise) of 2-D points, monotone chain."""
    pts = sorted({(round(float(a), 6), round(float(b), 6)) for a, b in np.reshape(xy, (-1, 2))})
    if len(pts) <= 2:
        return np.array(pts, float).reshape(-1, 2)
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 1e-12:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 1e-12:
            up.pop()
        up.append(p)
    return np.array(lo[:-1] + up[:-1], float)


def on_datum(info, R, t):
    """Upright with its lowest point on the ground plane."""
    return R[2, 2] == 1 and abs(t[2] + info.zmin + DATUM) < 1.5e-3


def support_points(spec, types=None, RT=None):
    """Ground contact points [k, 2] (core frame) of the units standing on the datum at zero pose."""
    T = types or default_types()
    R, t = RT if RT is not None else poses(spec, T)
    pts = []
    for i, ty in enumerate(spec.types):
        info = T[ty]
        if info.support and on_datum(info, R[i], t[i]):
            pts += [(t[i] + R[i] @ c)[:2] for c in info.contacts]
    return np.array(pts, float).reshape(-1, 2)


def powered_units(spec, types=None):
    """Units on the core's bus: reached from the core through mates of two active faces (a blank carries no bus)."""
    T = types or default_types()
    adj = [[] for _ in spec.types]
    for a, pa, b, pb, _ in spec.mates():
        if T[spec.types[a]].port(pa).kind == 'F100' and T[spec.types[b]].port(pb).kind == 'F100':
            adj[a].append(b); adj[b].append(a)
    on, todo = {0}, [0]
    while todo:
        for v in adj[todo.pop()]:
            if v not in on:
                on.add(v); todo.append(v)
    return on


# ====================================================================================================== V0 validity
MIN_SUPPORT_AREA = 1e-3      # m^2: three contacts that are not in line


def validate(spec, stock=None, complete=True, types=None, P=None, max_units=None):
    """V0 validity from scratch: the list of violated rules ([] = valid).  Exact geometry and counting only.

      core      unit 0 is the only core                         port      every port exists and is used once
      dock      every mate has a latch on one side              loop      a loop mate joins two coincident faces
      cell      no two unmated units overlap at zero pose; a mated pair nests no deeper than the catalogue declares (D0069)
      ground    nothing reaches below the ground plane
      datum     a wheel or track stands upright on the datum with its axle along y
      power     a unit that needs the bus is on the core's bus  stock     the bill fits `stock` (if given)
      line      a winch line end carries one terminal, which carries nothing
      cap       at most max_units units (if given)
    complete=True adds what STOP requires: a pack on the bus, two rolling units, a support polygon with area."""
    T = types or default_types()
    why = []
    if spec.abstract:
        return [f'abstract: {"/".join(spec.abstract)} has no catalogue-v1 Morph (analytic-only template)']
    if any(t not in T for t in spec.types):
        return [f'type: unknown {sorted(set(t for t in spec.types if t not in T))}']
    if spec.types[0] != 'core' or sum(T[t].stock == 'core' for t in spec.types) != 1:
        why.append('core: unit 0 must be the only core')
    used = set()
    for a, pa, b, pb, roll in spec.mates():
        for u, p in ((a, pa), (b, pb)):
            if p not in T[spec.types[u]].ports:
                return why + [f'port: {spec.types[u]} has no port {p}']
            if (u, p) in used:
                why.append(f'port: ({u}, {p}) used twice')
            used.add((u, p))
        if roll not in (0, 1, 2, 3):
            why.append(f'port: roll {roll}')
        if not dock_ok(T[spec.types[a]], pa, T[spec.types[b]], pb, P):
            why.append(f'dock: no latch between {spec.types[a]}:{pa} and {spec.types[b]}:{pb}')
    R, t = poses(spec, T)
    info = [T[ty] for ty in spec.types]
    hung = set()
    for a, pa, b, pb, roll in spec.mates():
        for (u, p), v in (((a, pa), b), ((b, pb), a)):
            if p in info[u].line_ports:
                hung.add(v)
                if not info[v].terminal:
                    why.append(f'line: unit {v} ({spec.types[v]}) on a winch line is not a terminal')
    for a, pa, b, pb, roll in spec.mates():
        for u, v in ((a, b), (b, a)):
            if u in hung and pa not in info[a].line_ports and pb not in info[b].line_ports:
                why.append(f'line: unit {u} hangs on a line and carries unit {v}')
    for a, pa, b, pb, roll in spec.loops:
        wa, na = port_world(info[a], R[a], t[a], pa)
        wb, nb = port_world(info[b], R[b], t[b], pb)
        if np.abs(wa - wb).max() > EPS or np.abs(na + nb).max() > 1e-6 or roll_of(info[a], pa, R[a], info[b], pb, R[b]) != roll:
            why.append(f'loop: ({a}, {pa}) and ({b}, {pb}) do not meet at roll {roll}')
    mated = {(min(a, b), max(a, b)) for a, _, b, _, _ in spec.mates()}
    bx = [boxes_world(info[i], R[i], t[i]) for i in range(spec.n)]
    for i in range(spec.n):
        if (bx[i][0][:, 2] - bx[i][1][:, 2]).min() < -DATUM - EPS:
            why.append(f'ground: unit {i} ({spec.types[i]}) reaches below the ground')
        if info[i].rolling and not (on_datum(info[i], R[i], t[i]) and abs((R[i] @ np.array(info[i].axle))[1]) == 1):
            why.append(f'datum: unit {i} ({spec.types[i]}) is not upright on the datum with its axle along y')
        for j in range(i):
            if (j, i) not in mated and boxes_overlap(*bx[i], *bx[j]):
                why.append(f'cell: units {j} ({spec.types[j]}) and {i} ({spec.types[i]}) overlap')
    for j, i, tj, ti, d, al, mt in overlaps(spec, types=T, RT=(R, t)):        # D0069: a mated pair nests only as far as the catalogue declares
        if mt:
            why.append(f'cell: mated units {j} ({tj}) and {i} ({ti}) are {1e3 * d:.1f} mm inside each other, the catalogue declares {1e3 * al:.1f} mm')
    on = powered_units(spec, T)
    for i in range(spec.n):
        if info[i].needs_power and i not in on:
            why.append(f'power: unit {i} ({spec.types[i]}) is off the bus')
    if stock is not None:
        for k, n in spec.bill().items():
            if n > stock.get(k, 0):
                why.append(f'stock: {n} x {k} > {stock.get(k, 0)}')
    if max_units is not None and spec.n > max_units:
        why.append(f'cap: {spec.n} units > {max_units}')
    if complete:
        if not any(info[i].source_w > 0 and i in on for i in range(spec.n)):
            why.append('complete: no pack on the bus')
        if sum(x.rolling for x in info) < 2:
            why.append('complete: fewer than two rolling units')
        if hull_area(support_points(spec, T, (R, t))) < MIN_SUPPORT_AREA:
            why.append('complete: no support polygon on the datum')
    return why


# ====================================================================================================== library keys
ELEM_TYPE = {'JH16': 'JH16', 'JH9': 'JH9', 'JH3': 'JH3', 'JLb': 'JLb', 'JLt': 'JLt', 'B200': 'B200', 'B300': 'B300',
             'B400': 'B400', 'LIN': 'lin', 'KW': 'wrist', 'HUBh': 'hubH', 'HUBb': 'hubB'}
TYPE_ELEM = {v: k for k, v in ELEM_TYPE.items()}
TOOL_TYPE = {'G': 'grip', 'Gs': 'gripS', 'HK': 'hook', 'FK': 'fork', 'BL': 'blade', 'FT': 'foot', 'CAM': 'cam',
             'WN': 'winch', 'WNH': 'winch'}
TYPE_TOOL = {'grip': 'G', 'gripS': 'Gs', 'hook': 'HK', 'fork': 'FK', 'blade': 'BL', 'foot': 'FT', 'cam': 'CAM'}
NO_MORPH = ('TWh', 'TWb', 'LAD', 'BOOM')      # analytic templates without a catalogue-v1 Morph (sim.assembly.plan too)
BEAM = {0.2: 'B200', 0.3: 'B300', 0.4: 'B400'}
BEAM_LEN = {v: k for k, v in BEAM.items()}
AXLE_SLOT = PARAMS_V1.AXLE_SLOT


class _Build:
    def __init__(self):
        self.types, self.edges, self.loops, self.marks = ['core'], [], [], []

    def add(self, type_, parent, pport, cport, roll=0):
        self.types.append(type_); self.edges.append((parent, pport, cport, roll))
        return len(self.types) - 1

    def spec(self, lib=()):
        return BodySpec(tuple(self.types), tuple(self.edges), tuple(self.loops), abstract=tuple(self.marks),
                        lib=lib if self.marks else ()).ordered()


def _base_spec(base_key):
    from forge.analytic.base import BaseSpec
    b = BaseSpec(*base_key)
    return b._replace(os=tuple(b.os))


def arm_realizable(arm_key):
    """None, or why the arm has no Morph."""
    if arm_key is None:
        return None
    bad = [c for c in arm_key[0] if c in NO_MORPH or c not in ELEM_TYPE]
    return f'arm element {bad[0]} has no catalogue-v1 Morph' if bad else None


def base_realizable(base_key):
    b = _base_spec(base_key)
    if b.nE + b.nP < 1:
        return 'no pack'
    if b.orr and b.drive == 'W2':
        return 'rear outrigger behind the caster: the caster has one face'
    if b.os and not b.ballast:
        return 'side outriggers need lateral faces: a pack has none'
    return None


def from_library_key(arm_key, base_key, check=True, abstract=False):
    """BodySpec of the analytic body (arm (codes, tool, mount) | None, BaseSpec tuple), laid out as the analytic tier
    assumes (forge.analytic.base, arm) and as forge.sim.assembly.plan builds it: drive on the core's lateral faces,
    rear stack behind the core (axle hub at slot AXLE_SLOT, caster last), appendage on the front ('F') or top ('T')
    face, auxiliary camera on the first pack's top face, outriggers = beam + pad foot.
    Raises NotRealizable when the key has no catalogue-v1 Morph, unless abstract=True: then the analytic-only
    templates are encoded as graphs (module docstring):
      TWh / TWb   root hub; JH16 on its y+ face, JH9 on its y- face; the NEXT unit sits on both joint faces: tree mate
                  on the JH16, loop mate from the JH9 to its face TW_FACE (the two joints are latched face to face when
                  nothing follows)
      LAD         B300 on each joint, both closed by the hub cap (y+ and y- faces); the chain goes on from its x+ face
      BOOM        hinge pivot on the base, hub, and the strut pivot - L-lin - pivot from the hub's top face back to the
                  core (loop mate on the core's free face), as forge.sim.bodies.boom; the chain goes on from the hub
      side outriggers on a pack: beams on the pack's (non-existent) y+ / y- faces; rear outrigger behind a caster:
      beam on the caster's blank."""
    b = _base_spec(base_key)
    if b.nE + b.nP < 1:
        raise NotRealizable('no pack')
    if b.of and arm_key is not None and arm_key[2] == 'F':
        raise NotRealizable('front outrigger and front-mounted appendage both need the core front face')
    why = arm_realizable(arm_key) or base_realizable(base_key)
    if why and not abstract:
        raise NotRealizable(why)
    B = _Build()
    if b.drive == 'T2':
        B.add('track', 0, 'y+', 'y-'); B.add('trackR', 0, 'y-', 'y+')
    else:
        B.add('wheel', 0, 'y+', 'y-'); B.add('wheel', 0, 'y-', 'y-')
    rear = ['packE'] * b.nE + ['packP'] * b.nP + (['hubB'] if b.ballast else [])
    axle = None
    if b.drive in ('W4h', 'W4b'):
        axle = min(AXLE_SLOT, len(rear))
        rear.insert(axle, 'hubH' if b.drive == 'W4h' else 'hubB')
    prev, first_pack, ballast = 0, None, None
    for k, t in enumerate(rear):
        prev = B.add(t, prev, 'x-', 'x+')
        if k == axle:
            B.add('wheel', prev, 'y+', 'y-'); B.add('wheel', prev, 'y-', 'y-')
        elif t == 'hubB':
            ballast = prev
        if first_pack is None and t.startswith('pack'):
            first_pack = prev
    if b.drive == 'W2':
        caster = B.add('caster', prev, 'x-', 'x-')
    if b.of:
        u = B.add(BEAM[b.of], 0, 'x+', 'x-'); B.add('foot', u, 'x+', 'x-')
    if b.orr:
        if b.drive == 'W2':
            u = B.add(BEAM[b.orr], caster, 'back', 'x+'); B.marks.append('ORR')
        else:
            u = B.add(BEAM[b.orr], prev, 'x-', 'x+')
        B.add('foot', u, 'x-', 'x-')
    if b.os and ballast is None:
        B.marks.append('OS')
    for L, side in zip(b.os, ('y+', 'y-')):
        u = B.add(BEAM[L], ballast if ballast is not None else first_pack, side, 'x-'); B.add('foot', u, 'x+', 'x-')
    if b.cam:
        B.add('cam', first_pack, 'z+', 'x-')
    if arm_key is not None:
        codes, tool, mount = arm_key
        prev, port = 0, ('x+' if mount == 'F' else 'z+')
        second = first = None                      # the two joints of a twin shoulder waiting for the next unit

        def sit(u):                                # unit u also sits on the second joint face
            nonlocal second
            if second is not None:
                B.loops.append((second, 'x+', u, TW_FACE, 0)); second = None
        for c in codes:
            if c in ('TWh', 'TWb'):
                th = B.add('hubH' if c == 'TWh' else 'hubB', prev, port, 'x-')
                first = B.add('JH16', th, 'y+', 'x-'); second = B.add('JH9', th, 'y-', 'x-')
                prev, port = first, 'x+'; B.marks.append(c)
            elif c == 'LAD':
                if second is None:
                    raise NotRealizable('a ladder link needs a twin shoulder before it')
                b0 = B.add('B300', prev, port, 'x-'); cap = B.add('hubH', b0, 'x+', 'y+')
                b1 = B.add('B300', second, 'x+', 'x-')
                B.loops.append((b1, 'x+', cap, 'y-', 0)); second = None
                prev, port = cap, 'x+'; B.marks.append(c)
            elif c == 'BOOM':
                pa = B.add('pivot', prev, port, 'x-'); hub = B.add('hubH', pa, 'x+', 'x-')
                pb = B.add('pivot', hub, 'z+', 'x-'); lin = B.add('lin', pb, 'x+', 'x-'); pc = B.add('pivot', lin, 'x+', 'x+')
                B.loops.append((pc, 'x-', 0, 'z+' if mount == 'F' else 'x+', 0))
                prev, port = hub, 'x+'; B.marks.append(c)
            else:
                prev = B.add(ELEM_TYPE[c], prev, port, 'x-'); port = 'x+'
                sit(prev)
        if tool not in ('NONE', 'CARRY'):
            prev = B.add(TOOL_TYPE[tool], prev, port, 'x-')
            sit(prev)
            if tool == 'WNH':
                B.add('hook', prev, 'line', 'x-', 2)        # hanging, the tooth points forward (forge.tasks.bodies 'jib')
        if second is not None:
            B.loops.append((second, 'x+', first, 'x+', 0))
    spec = B.spec((arm_key, tuple(base_key)))
    if check and not spec.abstract:
        why = validate(spec)
        if why:
            raise NotRealizable('; '.join(why))
    return spec


def _chain(spec, start):
    """Units of the serial chain that starts at `start` (None when it branches)."""
    ch = spec.children()
    out, u = [], start
    while True:
        out.append(u)
        if not ch[u]:
            return out
        if len(ch[u]) > 1:
            return None
        u = ch[u][0]


def _arm_guess(spec, start, mount):
    """Loose reading of the chain at `start` as an appendage key; the caller verifies it by regeneration."""
    units = _chain(spec, start)
    if units is None:
        return None
    ty = [spec.types[u] for u in units]
    tool = 'NONE'
    if len(ty) >= 2 and ty[-2:] == ['winch', 'hook']:
        ty, tool = ty[:-2], 'WNH'
    elif ty[-1] == 'winch':
        ty, tool = ty[:-1], 'WN'
    elif ty[-1] in TYPE_TOOL:
        tool, ty = TYPE_TOOL[ty[-1]], ty[:-1]
    if any(t not in TYPE_ELEM for t in ty):
        return None
    return (tuple(TYPE_ELEM[t] for t in ty), tool, mount)


def library_keys(spec, types=None):
    """Every key (arm key | None, base key) of the enumerated analytic grammar whose body is `spec` up to module
    symmetry; [] when the body is outside the grammar.  A body can have two keys: a front outrigger (beam + foot on
    the core's front face) is also a front-mounted beam with a foot as its tool.  Membership of a particular Library
    (pruning, caps, power) is LibraryIndex.index."""
    from forge.analytic.base import BaseSpec
    from . import canon
    T = types or default_types()
    if spec.abstract:
        if not spec.lib:
            return []
        try:
            again = from_library_key(spec.lib[0], spec.lib[1], abstract=True)
        except (NotRealizable, KeyError, TypeError):
            return []
        return [spec.lib] if again == spec.ordered(T) else []
    if spec.loops or spec.types[0] != 'core':
        return []
    spec = spec.ordered(T)
    ch = spec.children()
    at = {e[1]: i + 1 for i, e in enumerate(spec.edges) if e[0] == 0}        # core port -> child
    if 'z-' in at or 'y+' not in at or 'y-' not in at or 'x-' not in at:
        return []
    dl, dr = spec.types[at['y+']], spec.types[at['y-']]
    rear, todo = [], [at['x-']]
    while todo:
        u = todo.pop(); rear.append(u); todo += ch[u]
    _, t = poses(spec, T)
    rt = [spec.types[u] for u in rear]
    stack = sorted((u for u in rear if spec.types[u] in ('packE', 'packP', 'hubH', 'hubB') and abs(t[u][1]) < EPS
                    and abs(t[u][2]) < EPS), key=lambda u: -t[u][0])
    st = [spec.types[u] for u in stack]
    nwheel_rear = rt.count('wheel')
    if dl == 'track' and dr == 'trackR':
        drive = 'T2'
    elif dl == dr == 'wheel':
        axle = next((spec.types[u] for u in stack if sum(spec.types[c] == 'wheel' for c in ch[u]) == 2), None)
        drive = 'W2' if nwheel_rear == 0 else {'hubH': 'W4h', 'hubB': 'W4b'}.get(axle)
    else:
        return []
    if drive is None:
        return []
    beams = [u for u in rear if spec.types[u] in BEAM_LEN]
    orr = [BEAM_LEN[spec.types[u]] for u in beams if abs(t[u][1]) < EPS]
    os_ = [BEAM_LEN[spec.types[u]] for u in sorted(beams, key=lambda u: -t[u][1]) if abs(t[u][1]) >= EPS]
    base = dict(drive=drive, nE=st.count('packE'), nP=st.count('packP'),
                ballast=st.count('hubB') - (drive == 'W4b'), orr=orr[0] if len(orr) == 1 else 0.0,
                os=tuple(os_), cam=int('cam' in rt))
    if base['ballast'] not in (0, 1) or len(orr) > 1:
        return []
    guesses = []
    front, top = at.get('x+'), at.get('z+')
    fc = _chain(spec, front) if front else None
    f_out = fc is not None and len(fc) == 2 and spec.types[fc[0]] in BEAM_LEN and spec.types[fc[1]] == 'foot'
    if front and top:
        if f_out:
            guesses.append((_arm_guess(spec, top, 'T'), dict(base, of=BEAM_LEN[spec.types[fc[0]]])))
    elif front:
        guesses.append((_arm_guess(spec, front, 'F'), dict(base, of=0.0)))
        if f_out:
            guesses.append(('none', dict(base, of=BEAM_LEN[spec.types[fc[0]]])))
    elif top:
        guesses.append((_arm_guess(spec, top, 'T'), dict(base, of=0.0)))
    else:
        guesses.append(('none', dict(base, of=0.0)))
    want, out = canon.key(spec, T), []
    for arm, bd in guesses:
        if arm is None:
            continue
        arm = None if arm == 'none' else arm
        bk = tuple(BaseSpec(**bd))
        try:
            cand = from_library_key(arm, bk, check=False)
        except (NotRealizable, KeyError, TypeError):
            continue
        if cand.n == spec.n and canon.key(cand, T) == want:
            out.append((arm, bk))
    return out


class LibraryIndex:
    """BodySpec <-> (arm index, base index) of one forge.analytic.library.Library (the indices are only meaningful
    with that library: carry L.stamp() next to them, forge.analytic.plans)."""

    def __init__(self, L):
        from forge.analytic.plans import arm_key, base_key
        self.L = L
        self.arm_keys = [arm_key(a) for a in L.arms]
        self.base_keys = [base_key(b) for b in L.bases]
        self.ai = {k: i for i, k in enumerate(self.arm_keys)}
        self.bi = {k: i for i, k in enumerate(self.base_keys)}
        self.arm_why = [arm_realizable(k) for k in self.arm_keys]
        self.base_why = [base_realizable(k) for k in self.base_keys]

    def key(self, a, b):
        return self.arm_keys[a], self.base_keys[b]

    def spec(self, a, b, check=True, abstract=False):
        return from_library_key(self.arm_keys[a], self.base_keys[b], check, abstract)

    def index(self, spec, valid_only=True):
        """[(a, b), ...] of this library for the body ([] = out of library)."""
        out = []
        for ak, bk in library_keys(spec):
            a, b = self.ai.get(ak), self.bi.get(bk)
            if a is not None and b is not None and (self.L.valid[a, b] or not valid_only):
                out.append((a, b))
        return out

    def realizable(self):
        """Boolean [A, B]: library-valid bodies whose key passes the structural realizability rules (the geometric
        check of from_library_key is not included)."""
        ra = np.array([w is None for w in self.arm_why]); rb = np.array([w is None for w in self.base_why])
        mF = np.array([k is not None and k[2] == 'F' for k in self.arm_keys])
        of = np.array([k[4] > 0 for k in self.base_keys])
        return self.L.valid & ra[:, None] & rb[None, :] & ~(mF[:, None] & of[None, :])
