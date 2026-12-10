"""Attach / close / stop action space with validity masks (V0 of GEN/PLAN.md s1.1).

Actions
    ('attach', unit, port, type, child port, roll)   latch a new unit of `type` by its `child port` onto an open port
    ('close', unit, port)                            latch two open faces that already meet (a closed loop)
    ('stop',)
Index form for a policy: an attach is (p, ti, c) with p an index into State.ports (pointer over open ports), ti the
type index and c = child-port index * 4 + roll; legal() returns the mask [P, T, CP * 4].

Masks (every one exact geometry or counting at zero pose; no physics):
    port      the parent port is open; the child port exists
    cell      the new unit overlaps no unit but its parent (collision boxes of the simulator shapes), sits no deeper
              inside its parent than the catalogue declares for the two ports of the mate (D0069:
              forge.spec.catalog_v1.nesting through bodyspec.nesting_allowed, + 1 mm) and nothing reaches below
              the ground plane, DATUM under the core centre
    dock      one side of the mate carries a latch (forge.analytic.dock; blank-blank never; typed dock through P)
    line      the blank at the end of a winch line takes one terminal (a unit with a single active face) and that
              unit takes nothing more: what hangs on a line has no zero pose (catalogue: 'a passive blank that any
              terminal latches to')
    stock     the residual inventory holds the type ('trackR' is drawn from 'track')
    core      a body has one core: the root.  No core is ever attached  (TODO(REALITY s2): one core per body)
    power     a unit that needs the bus (actuator, sensor, pack) only hangs from a bus-carrying mate chain to the core
    datum     a rolling unit (wheel, track) only stands upright on the ground datum with its axle along y
    cap       at most max_units units
    stop      STOP needs a pack on the bus, two rolling units and a support polygon with area on the datum
    dedup     (option, on) of the child (port, roll) pairs that give the same placement up to the module's symmetry
              only the first is offered
    ordered   (option, off) ports must be filled in canonical order, so that a body has one construction sequence
The masks make every completed body pass forge.gen.bodyspec.validate (tests/gen/test_grammar.py checks both
directions on random states).  Tipping, joint and face loads are NOT masks: they are the V1 screen
(forge.gen.checker), which annotates and does not prune (D0048).

Module types enter a model as feature vectors (module_features), computed from the ModuleSpec alone; a new variant
is a new ModuleSpec passed through Types.with_variants and needs no new embedding row."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from forge.analytic.params import PARAMS_V1
from forge.sim.morph import mate_transform
from .bodyspec import (BodySpec, Types, default_types, DATUM, EPS, MIN_SUPPORT_AREA, OVERLAP, hull_area, nesting_allowed,
                       on_datum, poses, port_world)

CP = 6                 # most ports on a module
FLIP = np.diag([-1.0, 1.0, -1.0])
ROLLM = [np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float) for c, s in [(1, 0), (0, 1), (-1, 0), (0, -1)]]


# ====================================================================================================== stock
def inventory(name='medium', cores=1):
    """A catalogue inventory as a stock dict, with `cores` cores (a body has one)."""
    from forge.spec.catalog_v1 import CATALOG
    return dict(CATALOG.inventory(name), core=cores)


def body_cap():
    """The per-robot cap the research loop's analytic library was enumerated under (it mirrored the quarantined
    forge.analytic.params.BODY_CAP).  TODO(REALITY s2): the default stock of Grammar; callers should pass the stock
    explicitly.  Together with the 'core' mask (one core, the root) it encodes one core per body."""
    return dict(inventory('medium'), gripS=1, fork=1, blade=1)


# ====================================================================================================== type features
FEATURES = ('mass', 'env_x', 'env_y', 'env_z', 'n_face', 'n_blank', 'face_x-', 'face_x+', 'face_y-', 'face_y+',
            'face_z-', 'face_z+', 'n_parts', 'hinge_bend', 'hinge_twist', 'slide', 'roll', 'grip', 'line', 'free',
            'peak', 'cont', 'duty20', 'speed', 'lo', 'hi', 'continuous', 'spring', 'self_locking', 'peak_w',
            'radius', 'mu', 'support', 'ground_drop', 'source_w', 'energy_wh', 'camera', 'fov_h', 'face_bend',
            'payload', 'is_core')
# fixed scales (catalogue orders of magnitude, not fitted to data): feature / scale is O(1)
SCALE = dict(mass=1.0, env_x=0.1, env_y=0.1, env_z=0.1, n_face=6, n_blank=1, n_parts=2, peak=40.0, cont=40.0,
             duty20=40.0, speed=1.0, lo=1.57, hi=1.57, spring=170.0, peak_w=100.0, radius=0.1, ground_drop=0.1,
             source_w=1000.0, energy_wh=150.0, fov_h=360.0, face_bend=25.0, payload=5.0)
_DIR = {'x-': (-1, 0, 0), 'x+': (1, 0, 0), 'y-': (0, -1, 0), 'y+': (0, 1, 0), 'z-': (0, 0, -1), 'z+': (0, 0, 1)}


def module_features(info, override=()):
    """Feature vector (FEATURES order, raw SI values) of a module type from its TypeInfo.  Forces [N] and torques
    [N m] share the peak / cont / duty20 slots; the kind flags say which.  override: ((feature, value), ...) known
    per-unit parameters (BodySpec.phi)."""
    sp = info.spec
    lim = dict(sp.limits)
    f = dict.fromkeys(FEATURES, 0.0)
    f['mass'] = sp.mass
    env = sp.envelope or tuple(2 * (np.abs(info.bc) + info.bh).max(0))
    f['env_x'], f['env_y'], f['env_z'] = env
    f['n_face'] = sum(p.kind == 'F100' for p in sp.ports); f['n_blank'] = sum(p.kind != 'F100' for p in sp.ports)
    for k, v in _DIR.items():
        f['face_' + k] = float(any(p.kind == 'F100' and tuple(round(x) for x in p.out) == v for p in sp.ports))
    f['n_parts'] = sp.nparts
    d = next((d for d in sp.drives if d.mirror < 0 and d.kind != 'ball'), None)
    if d is not None:
        f['hinge_bend'] = float(d.kind == 'hinge' and d.mode != 'vel' and abs(d.axis[0]) < 0.5)
        f['hinge_twist'] = float(d.kind == 'hinge' and d.mode != 'vel' and abs(d.axis[0]) > 0.5)
        f['slide'] = float(d.kind == 'slide' and d.mode == 'pos'); f['roll'] = float(d.mode == 'vel')
        f['grip'] = float(d.mode == 'force'); f['line'] = float(d.kind == 'tendon'); f['free'] = float(d.mode == 'free')
        n = sum(1 for x in sp.drives if x.mode == 'vel') if d.mode == 'vel' else 1
        f['peak'], f['cont'], f['duty20'] = d.peak * n, d.cont * n, (d.duty20 or d.peak) * n
        f['speed'], f['lo'], f['hi'] = d.w0, d.lo, d.hi
        f['continuous'] = float(d.kind == 'hinge' and d.lo == d.hi)
        f['spring'], f['self_locking'], f['peak_w'], f['radius'] = d.spring, float(not d.backdrivable), d.peak_w, d.radius
    mus = [s.mu for s in sp.shapes if s.mu is not None]
    f['mu'] = max(mus) if mus else 0.0
    f['support'] = float(info.support); f['ground_drop'] = -info.zmin if info.support else 0.0
    f['source_w'] = info.source_w; f['energy_wh'] = float(lim.get('energy_wh', lim.get('buffer_wh', 0.0)))
    f['camera'] = float(sp.camera); f['fov_h'] = float(lim.get('fov_h_deg', lim.get('camera_fov_deg', 0.0)))
    f['face_bend'] = min([p.bend for p in sp.ports if p.bend is not None] or [PARAMS_V1.CONN_M])
    f['payload'] = float(lim.get('payload', 0.0)); f['is_core'] = float(info.stock == 'core')
    for k, v in override:
        assert k in f, k
        f[k] = float(v)
    return np.array([f[k] for k in FEATURES], float)


def scale_features(x):
    """Features / SCALE; a sliding drive's peak / cont / duty20 are forces [N] and take a further 1/100."""
    x = np.asarray(x, float) / np.array([SCALE.get(k, 1.0) for k in FEATURES])
    slide = x[..., FEATURES.index('slide')] > 0
    for k in ('peak', 'cont', 'duty20'):
        x[..., FEATURES.index(k)] = np.where(slide, x[..., FEATURES.index(k)] / 100.0, x[..., FEATURES.index(k)])
    return x


# ====================================================================================================== state
@dataclass
class OpenPort:
    unit: int
    name: str
    pidx: int
    W: np.ndarray            # port frame in the core frame (columns: normal, up, normal x up)
    w: np.ndarray            # port position
    active: bool             # carries a latch
    bus: bool                # an active face of a unit on the core's bus
    cc: np.ndarray           # [C, K, 3] candidate box centres in the core frame
    ch: np.ndarray           # [C, K, 3] half extents
    uc: np.ndarray           # [C, 3] bounding box of each candidate
    uh: np.ndarray
    ok: np.ndarray           # [C] static (ground, datum) and collision validity
    line: bool = False       # the blank at the end of a winch line


@dataclass
class State:
    types: list
    edges: list
    loops: list
    R: list
    t: list
    on: list                 # unit on the bus
    stock: dict
    ports: list
    box_c: np.ndarray
    box_h: np.ndarray
    box_u: np.ndarray
    last: tuple = (-1, -1)
    n_pack: int = 0
    n_roll: int = 0
    contacts: list = field(default_factory=list)
    done: bool = False


class Grammar:
    def __init__(self, types=None, stock=None, max_units=16, P=None, dedup=True, ordered=False, loops=True):
        """stock: type -> count available to this body (default body_cap(), the library's per-robot cap).
        P: analytic Params for the dock rule (default catalogue v1, genderless)."""
        from forge.analytic import dock
        self.T = types or default_types()
        self.P = PARAMS_V1 if P is None else P
        self.stock0 = dict(body_cap() if stock is None else stock)
        self.max_units, self.dedup, self.ordered, self.loops = max_units, dedup, ordered, loops
        names = self.T.names
        self.nT = len(names)
        self.names, self._nest_cache = names, {}
        assert max(len(self.T[k].ports) for k in names) <= CP
        self.features = np.stack([module_features(self.T[k]) for k in names])
        self.latch = {k: dock.is_active(self.T[k].stock, self.P) for k in names}
        K = max(len(self.T[k].bc) for k in names)
        cand, Q, q, bc, bh, rep = [], [], [], [], [], []
        for ti, k in enumerate(names):
            info = self.T[k]
            if info.stock == 'core':
                continue
            seen = {}
            for ci, pn in enumerate(info.ports):
                pb = info.port(pn)
                for r in range(4):
                    Qc = np.rint(FLIP @ ROLLM[r] @ pb.R.T).astype(int)
                    qc = -Qc @ (np.array(pb.pos, float) + np.array(info.off[pb.part]))
                    code = (min(tuple(np.ravel(Qc @ g)) for g in info.sym), tuple(np.round(qc, 6) + 0.0), pb.kind)
                    first = seen.setdefault(code, len(cand))
                    rep.append(first)
                    cand.append((ti, ci, r)); Q.append(Qc); q.append(qc)
                    c_ = qc + info.bc @ Qc.T; h_ = info.bh @ np.abs(Qc).T
                    pad = [0] * (K - len(c_))                      # pad with copies of the first box
                    c_ = np.concatenate([c_, c_[pad]]); h_ = np.concatenate([h_, h_[pad]])
                    bc.append(c_); bh.append(h_)
        self.cand = np.array(cand); self.Q = np.array(Q); self.q = np.array(q)
        self.cbc, self.cbh = np.array(bc), np.array(bh)
        lo, hi = (self.cbc - self.cbh).min(1), (self.cbc + self.cbh).max(1)
        self.cuc, self.cuh = (lo + hi) / 2, (hi - lo) / 2          # bounding box of each candidate (coarse test)
        self.c_multi = np.array([len(self.T[names[t]].bc) > 1 for t, _, _ in cand])
        self.pf = {k: {p.name: (np.rint(p.R).astype(int), np.array(p.pos, float) + np.array(self.T[k].off[p.part]),
                                p.kind == 'F100') for p in self.T[k].spec.ports} for k in names}
        self.rep = np.array(rep)                                   # first candidate with the same placement
        self.keep = self.rep == np.arange(len(cand)) if dedup else np.ones(len(cand), bool)
        ci = [self.T[names[t]] for t, _, _ in cand]
        cp = [i.port(i.ports[c]) for i, (_, c, _) in zip(ci, cand)]
        self.c_ti = self.cand[:, 0]
        self.c_sub = self.cand[:, 1] * 4 + self.cand[:, 2]
        self.c_f100 = np.array([p.kind == 'F100' for p in cp])
        self.c_latch = np.array([p.kind == 'F100' and self.latch[i.name] for i, p in zip(ci, cp)])
        self.c_needs = np.array([i.needs_power for i in ci])
        self.c_roll = np.array([i.rolling for i in ci])
        self.c_term = np.array([i.terminal for i in ci])
        self.c_z = self.Q[:, :, 2]                                 # child z axis in the port frame
        self.c_axle = np.einsum('cij,cj->ci', self.Q, np.array([i.axle for i in ci], float))
        self.stock_names = sorted({i.stock for i in ci})
        self.c_sidx = np.array([self.stock_names.index(i.stock) for i in ci])
        self.t_roll = np.array([self.T[k].rolling for k in names])
        self.t_pack = np.array([self.T[k].source_w > 0 for k in names])
        self.t_supp = np.array([self.T[k].support and not self.T[k].rolling for k in names])
        self.t_node = np.array([len(self.T[k].ports) >= 3 for k in names])

    # ---- construction --------------------------------------------------------------------------------------
    def reset(self, stock=None):
        core = self.T['core']
        s = State(['core'], [], [], [np.eye(3, dtype=int)], [np.zeros(3)], [True], dict(self.stock0 if stock is None else stock),
                  [], core.bc.copy(), core.bh.copy(), np.zeros(len(core.bc), int))
        s.stock['core'] = s.stock.get('core', 1) - 1
        for pn in core.ports:
            self._open(s, 0, pn)
        return s

    def _open(self, s, u, pn):
        info = self.T[s.types[u]]
        pR, ppos, f100 = self.pf[info.name][pn]
        W = s.R[u] @ pR
        w = s.t[u] + s.R[u] @ ppos
        A = np.abs(W).T
        cc = w + self.cbc @ W.T
        ch = self.cbh @ A
        uc, uh = w + self.cuc @ W.T, self.cuh @ A
        low = uc[:, 2] - uh[:, 2]
        ok = low >= -DATUM - EPS
        up = (self.c_z @ W[2]) == 1
        ay = np.abs(self.c_axle @ W[1]) == 1
        ok &= ~self.c_roll | (up & ay & (np.abs(low + DATUM) < 1.5e-3))
        other = s.box_u != u
        ok &= ~self._hit(cc, ch, uc, uh, s.box_c[other], s.box_h[other])
        own = ~other                                                 # the parent: only as deep as the catalogue declares (D0069)
        if own.any():
            d = (ch[:, :, None, :] + s.box_h[own][None, None, :, :]) - np.abs(cc[:, :, None, :] - s.box_c[own][None, None, :, :])
            d = d.min(-1).max((1, 2))                                # candidate boxes are padded with copies: every row is real
            ok &= d <= self._nest(info.name, pn) + OVERLAP
        line = pn in info.line_ports
        if line:
            ok &= self.c_term
        s.ports.append(OpenPort(u, pn, info.pidx(pn), W, w, f100 and self.latch[info.name], f100 and s.on[u], cc, ch, uc, uh, ok, line))

    def _nest(self, ptype, pport):
        """[C]: nesting the catalogue declares for a mate of each candidate (type, child port) on this parent port."""
        k = (ptype, pport)
        if k not in self._nest_cache:
            self._nest_cache[k] = np.array([nesting_allowed(ptype, pport, self.names[t], self.T[self.names[t]].ports[c]) for t, c, _ in self.cand])
        return self._nest_cache[k]

    def _hit(self, cc, ch, uc, uh, bc, bh):
        """[C]: candidate overlaps one of the boxes (bounding boxes first, the shapes of multi-shape modules after)."""
        if len(bc) == 0:
            return np.zeros(len(cc), bool)
        coarse = ((np.abs(uc[:, None, :] - bc[None, :, :]) - (uh[:, None, :] + bh[None, :, :])) < -EPS).all(-1)
        hit = coarse.any(1)
        fine = np.flatnonzero(hit & self.c_multi)
        if len(fine):
            d = np.abs(cc[fine][:, :, None, :] - bc[None, None, :, :]) - (ch[fine][:, :, None, :] + bh[None, None, :, :])
            hit[fine] = (d < -EPS).all(-1).any((1, 2))
        return hit

    def _attach_mask(self, s):
        """[P, C] over the compact candidate list."""
        P = len(s.ports)
        if s.done or P == 0 or len(s.types) >= self.max_units:
            return np.zeros((P, len(self.cand)), bool)
        have = np.array([s.stock.get(k, 0) > 0 for k in self.stock_names])
        base = self.keep & have[self.c_sidx]
        m = np.zeros((P, len(self.cand)), bool)
        for i, p in enumerate(s.ports):
            if self.ordered and (p.unit, p.pidx) < s.last:
                continue
            m[i] = base & p.ok & (p.active | self.c_latch) & (~self.c_needs | (p.bus & self.c_f100))
        return m

    def closures(self, s):
        """Pairs of open ports whose faces meet and may latch: [('close', unit, port), ...] (lower port named)."""
        out = []
        if not self.loops or s.done:
            return out
        for i, a in enumerate(s.ports):
            for b in s.ports[i + 1:]:
                if a.unit != b.unit and (a.active or b.active) and np.abs(a.w - b.w).max() < EPS \
                        and np.array_equal(a.W[:, 0], -b.W[:, 0]):
                    out.append(('close', a.unit, a.name))
        return out

    def stop_ok(self, s):
        return (not s.done and s.n_pack >= 1 and s.n_roll >= 2
                and hull_area(np.array(s.contacts).reshape(-1, 2)) >= MIN_SUPPORT_AREA)

    def legal(self, s):
        """(attach mask [P, T, CP * 4], close actions, stop legal)."""
        m = self._attach_mask(s)
        out = np.zeros((len(s.ports), self.nT, CP * 4), bool)
        pi, ci = np.nonzero(m)
        out[pi, self.c_ti[ci], self.c_sub[ci]] = True
        return out, self.closures(s), self.stop_ok(s)

    def actions(self, s):
        """Every legal action as a tuple."""
        att, close, stop = self.legal(s)
        out = [self.action(s, p, ti, c) for p, ti, c in np.argwhere(att)]
        return out + close + ([('stop',)] if stop else [])

    def action(self, s, p, ti, c):
        info = self.T[self.T.names[ti]]
        return ('attach', s.ports[p].unit, s.ports[p].name, info.name, info.ports[c // 4], int(c % 4))

    def index(self, s, a):
        """(p, ti, c) of an attach action."""
        _, u, pn, ty, cpn, roll = a
        p = next(i for i, x in enumerate(s.ports) if x.unit == u and x.name == pn)
        return p, self.T.index[ty], self.T[ty].pidx(cpn) * 4 + roll

    def is_legal(self, s, a):
        if a[0] == 'stop':
            return self.stop_ok(s)
        if a[0] == 'close':
            return a in self.closures(s)
        try:
            p, ti, c = self.index(s, a)
        except (StopIteration, ValueError, KeyError):
            return False
        return bool(self.legal(s)[0][p, ti, c])

    def step(self, s, a, check=True):
        """Apply an action in place (check=False applies an attach without the masks: tests only)."""
        assert not s.done
        if check:
            assert self.is_legal(s, a), f'illegal action {a}'
        if a[0] == 'stop':
            s.done = True
            return s
        if a[0] == 'close':
            i = next(k for k, x in enumerate(s.ports) if x.unit == a[1] and x.name == a[2])
            pa = s.ports[i]
            j = next(k for k, x in enumerate(s.ports) if k != i and x.unit != pa.unit and np.abs(x.w - pa.w).max() < EPS
                     and np.array_equal(x.W[:, 0], -pa.W[:, 0]))
            pb = s.ports[j]
            ia, ib = self.T[s.types[pa.unit]], self.T[s.types[pb.unit]]
            rel = s.R[pa.unit].T @ s.R[pb.unit]
            roll = next(k for k in range(4)
                        if np.array_equal(np.rint(mate_transform(ia.port(pa.name), ib.port(pb.name), k)[0]).astype(int), rel))
            s.loops.append((pa.unit, pa.name, pb.unit, pb.name, roll))
            for k in sorted((i, j), reverse=True):
                s.ports.pop(k)
            return s
        _, u, pn, ty, cpn, roll = a
        pi = next(i for i, x in enumerate(s.ports) if x.unit == u and x.name == pn)
        p = s.ports.pop(pi)
        info = self.T[ty]
        cR, cpos, cf100 = self.pf[ty][cpn]
        Qc = np.rint(FLIP @ ROLLM[roll] @ cR.T).astype(int)
        R = p.W @ Qc
        t = p.w - R @ cpos
        n = len(s.types)
        s.types.append(ty); s.edges.append((u, pn, cpn, roll)); s.R.append(R); s.t.append(t)
        s.on.append(bool(p.bus and cf100))
        s.stock[info.stock] = s.stock.get(info.stock, 0) - 1
        s.last = (u, p.pidx)
        bc, bh = t + info.bc @ R.T, info.bh @ np.abs(R).T
        for o in s.ports:
            if o.unit != n:
                o.ok &= ~self._hit(o.cc, o.ch, o.uc, o.uh, bc, bh)
        s.box_c = np.concatenate([s.box_c, bc]); s.box_h = np.concatenate([s.box_h, bh])
        s.box_u = np.concatenate([s.box_u, np.full(len(bc), n)])
        for name in info.ports:
            if name != cpn and not p.line:               # a unit on a line end takes nothing more
                self._open(s, n, name)
        s.n_pack += int(info.source_w > 0 and s.on[n]); s.n_roll += int(info.rolling)
        if info.support and on_datum(info, R, t):
            s.contacts += [tuple((t + R @ c)[:2]) for c in info.contacts]
        return s

    def spec(self, s):
        return BodySpec(tuple(s.types), tuple(s.edges), tuple(sorted(s.loops)))

    def needs(self, s):
        """What STOP still requires: dict(count = units still to add at least, types = bool [T] of the types that
        meet a requirement).  Used by the random sampler; not a mask."""
        types = np.zeros(self.nT, bool)
        count = 0
        if s.n_pack < 1:
            types |= self.t_pack; count += 1
        if s.n_roll < 2:
            types |= self.t_roll; count += 2 - s.n_roll
        if hull_area(np.array(s.contacts).reshape(-1, 2)) < MIN_SUPPORT_AREA:
            count += 1                                   # a third contact (two tracks bring it themselves)
            if s.n_roll >= 2:
                types |= self.t_supp | self.t_roll
        return dict(count=count, types=types)

    # ---- trajectories --------------------------------------------------------------------------------------
    def trajectory(self, spec, stop=True, stock=None):
        """A legal action sequence that builds `spec` (up to module symmetry), in canonical order: at every step the
        pending unit whose parent port comes first (unit, port index) is attached; loop mates are closed last.
        Raises ValueError when a step is masked (the body is outside this grammar: stock, cap, or invalid)."""
        T = self.T
        if spec.abstract:
            raise ValueError(f'abstract body ({"/".join(spec.abstract)}): outside the grammar (no zero-pose geometry)')
        R, t = poses(spec, T)
        s = self.reset(stock)
        placed = {0: 0}
        pending = list(range(1, spec.n))
        acts = []
        while pending:
            best = None
            for i in pending:
                par, pp, cp, roll = spec.edges[i - 1]
                if par not in placed:
                    continue
                w, nrm = port_world(T[spec.types[par]], R[par], t[par], pp)
                k = next((k for k, x in enumerate(s.ports) if x.unit == placed[par] and np.abs(x.w - w).max() < EPS
                          and np.abs(x.W[:, 0] - nrm).max() < 1e-6), None)
                if k is None:
                    raise ValueError(f'unit {i}: no open port at its parent face')
                o = s.ports[k]
                if best is None or (o.unit, o.pidx) < best[0]:
                    best = ((o.unit, o.pidx), i, k)
            _, i, k = best
            o = s.ports[k]
            info = T[spec.types[i]]
            ti = T.index[spec.types[i]]
            want = min(tuple(np.ravel(R[i] @ g)) for g in info.sym)
            m = self._attach_mask(s)[k]
            hit = None
            for c in np.flatnonzero(self.c_ti == ti):
                Rc = o.W @ self.Q[c]
                if np.abs(o.w + o.W @ self.q[c] - t[i]).max() < EPS and min(tuple(np.ravel(Rc @ g)) for g in info.sym) == want:
                    hit = c if m[c] else (hit if hit is not None else -1)
                    if m[c]:
                        break
            if hit is None or hit < 0:
                raise ValueError(f'unit {i} ({spec.types[i]}): ' + ('masked' if hit == -1 else 'no such placement'))
            a = self.action(s, k, ti, int(self.c_sub[hit]))
            self.step(s, a, check=False)
            acts.append(a); placed[i] = len(s.types) - 1; pending.remove(i)
        for a_, pa, b_, pb, roll in spec.loops:
            w, _ = port_world(T[spec.types[a_]], R[a_], t[a_], pa)
            a = next((c for c in self.closures(s) if np.abs(next(x.w for x in s.ports if x.unit == c[1] and x.name == c[2]) - w).max() < EPS), None)
            if a is None:
                raise ValueError(f'loop mate ({a_}, {pa})-({b_}, {pb}) cannot be closed')
            self.step(s, a); acts.append(a)
        if stop:
            if not self.stop_ok(s):
                raise ValueError('STOP is not legal: the body is incomplete')
            acts.append(('stop',))
        return acts

    def replay(self, actions, stock=None, check=True):
        s = self.reset(stock)
        for a in actions:
            self.step(s, a, check)
        return s
