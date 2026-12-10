"""Fixed-fleet baselines at equal resources: purpose-built (monolithic) robots designed offline from the same base
modules and attachments the modular fleet owns, then run by the best planners that do not reshape.

Why: the modular fleet pays for reconfigurability (connector face mass on every base, latch strength limits on every
mated face, dock time and dock failures). A fair fixed-fleet baseline must not pay any of it and must be designed for
the mission distribution it serves. This module gives it every advantage a purpose-built fleet really has:
  * monolithic bodies: no connector faces (each base is 6 x face_mass lighter), joints between bases are rigid frame at
    full strength (no latch limit on face loads, gap cantilevers or the arm root), no docking ever (bodies exist at t=0)
  * a designed composition: which bases form each robot, their order, the robot's footprint (row or 2-wide block) and
    where every lifter / camera / arm / gripper sits, chosen on training missions with the tuning budget the other
    methods get (`design_pool` + `forge.exec.baselines.tune`)
  * the best non-reshaping planners on top: SSI (forge.exec.baselines.SSIFleet) and the ALNS planner over frozen bodies
    (forge.plan.alns.ALNSFleet base='ssi'), with equal tuning.

Process-local switch. `activate()` sets the connector class of the process (mech.CONNECTOR) and patches the executor's
body builder and cache signatures so a designed body's footprint follows the design. Executor caches (EDGE_CAP, TOTES,
REACH, the _eval memo) are keyed by body signature, not connector class, so a process that has called `activate()` must
only run fixed fleets (scripts/bench_fixed.py runs the modular and fixed sides in separate processes). Without
`activate()` nothing in the executor changes.

Design encoding: a tuple of bodies, each (shape, ((base key, (attachments...)), ...)) in unit (cell) order.
"""

import itertools
import math

import numpy as np

from forge.cap import mech
from forge.exec import baselines as _bl
from forge.exec import fleet as _fl
from forge.exec.baselines import SSIFleet, partitions
from forge.exec.fleet import BASE_ORDER, FAST, MOUNTABLE, STRONG, BodyS, Fleet, Unit
from forge.spec.catalog_v2 import ATTACH, BASES, CONNECTORS, FACE_M, Connector

MONO = 'monolithic'
# A purpose-built robot's frame joins its drive modules rigidly: no coupling faces (face_mass 0) and no latch limit
# (strengths far above any load the capability layer computes, so face checks never bind). ASSUMED in the fixed fleet's
# favour; the arm root is then limited by the arm's own root bending (forge/cap/arm.py), as on a bolted mount.
MONO_CONNECTOR = Connector(MONO, 1e9, 1e9, 1e9, 1e9, 1e9, face_mass=0.0,
                           source='monolithic frame: no faces, rigid joints (A, in the fixed fleet\'s favour)')
# Equal-mass variant: the same rigid joints carrying the F-100 faces' mass as frame mass (fleet mass equal to the
# modular fleet's; the face mass is traction ballast on towing / dragging, which MONO drops)
MONO_M = 'monolithic-mass'
MONO_M_CONNECTOR = Connector(MONO_M, 1e9, 1e9, 1e9, 1e9, 1e9, face_mass=FACE_M,
                             source='monolithic frame with the F-100 face mass as frame mass (equal-mass variant)')
RIGID = (MONO, MONO_M)

SHAPES = {}                             # frozenset(unit ids) -> 'block' for the design applied last in this process
_ORIG = {}


def _shape(units, shape):
    if SHAPES:
        s = SHAPES.get(frozenset(u.id for u in units))
        if s is not None:
            return s
    return shape


def _compose(units, shape='row', items=(), stack_lifter=False):
    return _ORIG['compose'](units, _shape(units, shape), items, stack_lifter)


def _sig_exact(units, shape, extra=()):
    return _ORIG['sig_exact'](units, _shape(units, shape), extra)


def _sig_of(units, shape, extra=()):
    return _ORIG['sig_of'](units, _shape(units, shape), extra)


def _ekey(self, task, members, units, shape, t, latched, mounts):
    key = _ORIG['_ekey'](self, task, members, units, shape, t, latched, mounts)
    if key is None or not SHAPES:
        return key
    return key + tuple(SHAPES.get(frozenset(self.bodies[b].units), 'row') for b in members)


def register():
    """Add the MONO connector class to the catalogue's CONNECTORS (also used alone as the modular fleet's 'ideal
    connector' ablation: faces that weigh nothing and never limit a load)."""
    if MONO not in CONNECTORS:
        CONNECTORS[MONO] = MONO_CONNECTOR
    if MONO_M not in CONNECTORS:
        CONNECTORS[MONO_M] = MONO_M_CONNECTOR


# ------------------------------------------------------------------------------------------------ physical layer
# Under forge.exec.faults (sampled physical layer) a monolithic robot keeps everything that acts per base (energy and
# charging, unit variance and wear, wheel / module hazard on each base's operating clock) and drops what belongs to
# couplings: no dock stages (fixed fleets never merge, so dock rounds are already 0) and no latch faults (rigid joints:
# no loaded latched joints). A rigid robot cannot shed a failed base: the base stays in the robot for the rest of the
# mission as the fault layer's degraded variant (faults.degrade via FaultLayer.deg_key; the planner sees the degraded
# self-test estimate, the executor the degraded true base) and draws no further faults. A one-base robot that fails is
# out of service, exactly as a module. The modular fleet's broken base is detached and the rest carries on (faults.py).
_FX = {}


class _RigidBroken(set):
    """FaultLayer.broken for monolithic robots: add() of a base in a multi-base robot queues it for degradation, applied
    after the fault response is planned and committed (so the response itself derates the base once)."""
    layer = None

    def add(self, uid):
        ctx = getattr(self.layer, '_rigid_ctx', None)
        g = next((g for g in ctx['groups0'] if uid in g), [uid]) if ctx else [uid]
        if ctx is None or len(g) < 2:
            return set.add(self, uid)
        self.layer._rigid_q.append((uid, ctx))


def _rigid_flush(layer, fleet):
    q, layer._rigid_q = layer._rigid_q, []
    for uid, ctx in q:
        plan = dict(ctx, fu=uid)
        layer.true_key[uid] = layer.deg_key(fleet, plan, lambda i: layer.true_key[i])
        fleet.units[uid].key = layer.deg_key(fleet, plan, lambda i: fleet.units[i].key)
        layer.ttf[uid] = dict(wheel=math.inf, module=math.inf, latch=math.inf)
        layer.n_rigid += 1


def _rigid_keep(layer, fleet, resp, nid0, fu, g_fu, wh0):
    """FaultLayer.commit_response detaches the failed base at the destination after limp / support (and charges a
    split on unload): a rigid robot cannot. Put it back into the body formed from the rest of its robot, without the
    split time or count; its energy follows a robot mate's (same idle / shared-carry phases)."""
    from forge.exec import fleet as F
    new = [b for b in fleet.bodies if b >= nid0]
    if resp == 'unload':
        for b in new:
            if fu in fleet.bodies[b].units:
                fleet.bodies[b].free -= F.T_SPLIT
        return
    rest = [i for i in g_fu if i != fu]
    b = next((b for b in new if sorted(fleet.bodies[b].units) == sorted(rest)), None)
    if b is None:
        return
    s = fleet.bodies[b]
    s.units = list(g_fu)
    s.free -= F.T_SPLIT
    fleet.splits -= 1
    mate = rest[0]
    layer.wh[fu] = max(0.0, wh0[fu] - (wh0[mate] - layer.wh[mate]))
    layer.t_wh[fu] = layer.t_wh[mate]
    layer.n_rigid_kept = getattr(layer, 'n_rigid_kept', 0) + 1


def _fx_install():
    from forge.exec import faults as FX
    L = FX.FaultLayer
    _FX.update(init=L.__init__, latch=L._latch_share, resolve=L.resolve, respond=L.commit_response, result=L.result)

    def init(self, fleet, cfg):
        _FX['init'](self, fleet, cfg)
        self.broken = _RigidBroken(self.broken)
        self.broken.layer, self._rigid_q, self._rigid_ctx, self.n_rigid = self, [], None, 0

    def result(self, fleet, r):
        r = _FX['result'](self, fleet, r)
        r['degraded_kept'] = self.n_rigid                 # failed bases kept (degraded) in multi-base rigid robots
        return r

    def latch(self, job, uid):
        return 0.0

    def resolve(self, fleet, ev, t):
        job = ev['job']
        prev = self._rigid_ctx
        self._rigid_ctx = dict(fu=ev.get('uid'), mode=ev.get('mode'), gain=ev.get('gain'), shape=job.info.get('shape'),
                               groups0=[list(g) for g in job.groups] if job.groups else [list(ev['uids'])],
                               sp=FX.spec(fleet.w.tasks[job.task], job.items))
        try:
            _FX['resolve'](self, fleet, ev, t)
        finally:
            self._rigid_ctx = prev
        _rigid_flush(self, fleet)

    def respond(self, fleet, job, t):
        prev = self._rigid_ctx
        plan, resp = job.info['plan'], job.info['resp']
        self._rigid_ctx = plan if 'groups0' in plan else None
        fu = plan.get('fu')
        g_fu = next((list(g) for g in plan.get('groups', ()) if fu in g), None) if fu is not None else None
        rigid = g_fu is not None and len(g_fu) > 1 and resp in ('limp', 'support', 'unload')
        if rigid:                                         # energy synced to t first (idempotent), then snapshot
            owner = self.owner(fleet)
            self.sync(fleet, [i for i in g_fu if i in owner], t, owner)
            wh0 = dict(self.wh)
        nid0 = fleet.next_id
        try:
            _FX['respond'](self, fleet, job, t)
        finally:
            self._rigid_ctx = prev
        if rigid and fu not in self.broken:               # queued as degraded: the base stays in its rigid robot
            _rigid_keep(self, fleet, resp, nid0, fu, g_fu, wh0)
        _rigid_flush(self, fleet)

    L.__init__, L._latch_share, L.resolve, L.commit_response, L.result = init, latch, resolve, respond, result


def _fx_uninstall():
    if _FX:
        from forge.exec import faults as FX
        L = FX.FaultLayer
        L.__init__, L._latch_share, L.result = _FX['init'], _FX['latch'], _FX['result']
        L.resolve, L.commit_response = _FX['resolve'], _FX['respond']
        _FX.clear()


def activate(connector=MONO):
    """Switch this process to fixed-fleet runs: connector class (MONO = monolithic bodies) and design-aware bodies.
    With MONO the physical layer (forge.exec.faults) treats robots as rigid (see _RigidBroken)."""
    register()
    mech.CONNECTOR = connector
    if not _ORIG:
        _ORIG.update(compose=_fl.compose, sig_exact=_fl.sig_exact, sig_of=_fl.sig_of, _ekey=Fleet._ekey)
        _fl.compose = _bl.compose = _compose
        _fl.sig_exact = _sig_exact
        _fl.sig_of = _bl.sig_of = _sig_of
        Fleet._ekey = _ekey
    if connector in RIGID and not _FX:
        _fx_install()


def deactivate():
    """Undo activate() (tests). Executor caches filled meanwhile are cleared, since their keys carry no connector."""
    if _ORIG:
        _fl.compose = _bl.compose = _ORIG['compose']
        _fl.sig_exact = _ORIG['sig_exact']
        _fl.sig_of = _bl.sig_of = _ORIG['sig_of']
        Fleet._ekey = _ORIG['_ekey']
        _ORIG.clear()
    _fx_uninstall()
    SHAPES.clear()
    mech.CONNECTOR = 'f100_assumed'
    CONNECTORS.pop(MONO, None)
    CONNECTORS.pop(MONO_M, None)
    for c in (_fl.EDGE_CAP, _fl.EDGE_P, _fl.TOTES, _fl.REACH, _fl.GRASP, _fl.ROUTERS):
        c.clear()


# ------------------------------------------------------------------------------------------------ designs
def inventory_of(world, bonus=None):
    """(base keys in BASE_ORDER, {attachment: count}) the design may use: the world's inventory plus `bonus`
    ({key: extra count}, bases or attachments; equal-mass / equal-cost variants)."""
    inv = dict(world.inventory)
    for k, v in (bonus or {}).items():
        inv[k] = inv.get(k, 0) + v
    bases = [k for k in BASE_ORDER for _ in range(inv.get(k, 0))]
    att = {a: inv.get(a, 0) for a in MOUNTABLE if inv.get(a, 0)}
    return bases, att


def check(design, bases, att):
    used = sorted(k for _, us in design for k, _ in us)
    if used != sorted(bases):
        raise ValueError(f'design uses bases {used}, inventory has {sorted(bases)}')
    for a in MOUNTABLE:
        n = sum(x == a for _, us in design for _, at in us for x in at)
        if n > att.get(a, 0):
            raise ValueError(f'design mounts {n} x {a}, inventory has {att.get(a, 0)}')


def apply_design(f, design):
    """Replace the fleet's units and frozen bodies by `design` (call right after constructing a policy='menu' fleet;
    rollout / ALNS clones copy units and bodies). Attachments not in the design stay off the fleet (frozen fleets
    never mount)."""
    SHAPES.clear()
    # unit ids follow physical identity: the k-th base of key X in the design is the k-th X of the world's inventory
    # (the id the modular fleet gives it, Fleet: BASE_ORDER), so per-unit draws (forge.exec.faults: variance, pack,
    # fault clocks, drawn in unit-id order) pair base by base across fleets (common random numbers); bonus bases
    # (fMass / fCost) take the ids after the inventory's
    free = {}
    for u in f.units:
        free.setdefault(u.key, []).append(u.id)
    nxt = len(f.units)
    units, bodies = {}, {}
    for bi, (shape, members) in enumerate(design):
        ids = []
        for key, at in members:
            if free.get(key):
                uid = free[key].pop(0)
            else:
                uid, nxt = nxt, nxt + 1
            units[uid] = Unit(uid, key, list(at))
            ids.append(uid)
        bodies[bi] = BodyS(bi, ids, f.w.depot)
        if shape != 'row':
            SHAPES[frozenset(ids)] = shape
    if sorted(units) != list(range(len(units))):
        raise ValueError(f'design {label(design)} leaves inventory bases unused')
    f.units, f.bodies, f.next_id = [units[i] for i in range(len(units))], bodies, len(bodies)
    f.pool = {a: 0 for a in f.pool}
    if hasattr(f, 'partition'):
        f.partition = [len(m) for _, m in design]
    return f


def label(design):
    """Compact human-readable design: 'B[Bm117+lifter,Bbig]|Bm312+camera|...' (B = block)."""
    out = []
    for shape, us in design:
        s = ','.join(k + ''.join('+' + a for a in at) for k, at in us)
        out.append(('B[' + s + ']') if shape == 'block' else (('[' + s + ']') if len(us) > 1 else s))
    return '|'.join(out)


def fleet_mass(design, connector=MONO):
    """Total fleet mass [kg] of a design (bases + mounted attachments), faces at the connector class's face mass."""
    fm = CONNECTORS[connector].face_mass if connector in CONNECTORS else (0.0 if connector == MONO else FACE_M)
    m = 0.0
    for _, us in design:
        for k, at in us:
            b = BASES[k]
            m += b.mass + b.n_faces * (fm - FACE_M) + sum(ATTACH[a].mass for a in at)
    return m


def _fill(sizes, bases, how):
    """Bases into bodies of the given sizes. strong: strong-first, body by body (the menu policy's convention);
    fast: fast-first, body by body; deal: strong-first dealt round-robin over bodies with room (spreads strength)."""
    order = sorted(bases, key=lambda k: (STRONG if how != 'fast' else FAST).index(k))
    bodies = [[] for _ in sizes]
    if how in ('strong', 'fast'):
        it = iter(order)
        for i, n in enumerate(sizes):
            bodies[i] = [next(it) for _ in range(n)]
        return bodies
    i = 0
    for k in order:
        while len(bodies[i % len(sizes)]) >= sizes[i % len(sizes)]:
            i += 1
        bodies[i % len(sizes)].append(k)
        i += 1
    return bodies


def _place(bodies, att, how, arms=True):
    """Attachments onto units. Returns per-body lists of per-unit attachment lists.
    rr: round-robin over all units in order (the menu policy's convention); bodies: round-robin over bodies, largest
    first; stack: two lifters on the largest body of >= 3 bases (two-stage lift), the others one per body, cameras on
    the smallest bodies, arms and grippers on the largest; scout: one lifter per body largest first, cameras on the
    smallest, arms on mid-size bodies, grippers on the largest; pair: as scout, but the manipulators paired, both
    grippers on the largest body and both arms on the second largest (a drag needs the grip of two grippers on one
    robot, forge.exec.fleet NEED / F_GRIP). arms=False leaves arms in the depot."""
    A = [[[] for _ in b] for b in bodies]
    flat = [(i, j) for i, b in enumerate(bodies) for j in range(len(b))]
    nb = len(bodies)
    by_size = sorted(range(nb), key=lambda i: (-len(bodies[i]), i))
    small = by_size[::-1]

    def put(i, a):
        """a on body i's first unit without it (fewest attachments first)."""
        js = sorted(range(len(bodies[i])), key=lambda j: (a in A[i][j], len(A[i][j]), j))
        A[i][js[0]].append(a)

    items = [(a, att.get(a, 0)) for a in MOUNTABLE if att.get(a, 0) and (arms or a != 'arm')]
    if how == 'rr':
        k = 0
        for a, n in items:
            for _ in range(n):
                i, j = flat[k % len(flat)]
                A[i][j].append(a)
                k += 1
        return A
    for a, n in items:
        if how == 'bodies':
            seq = by_size
        elif how == 'stack':
            if a == 'lifter':
                big = by_size[0]
                seq = ([big, big] if len(bodies[big]) >= 3 else [big]) + by_size[1:]
            elif a == 'camera':
                seq = small
            else:
                seq = by_size
        elif how == 'pair':
            if a == 'camera':
                seq = small
            elif a == 'gripper':                     # paired on distinct units of one robot (needs >= 2 bases)
                seq = by_size[:1] if len(bodies[by_size[0]]) >= 2 else by_size
            elif a == 'arm':
                two = [i for i in by_size[1:2] + by_size[:1] if len(bodies[i]) >= 2]
                seq = two[:1] or by_size
            else:
                seq = by_size
        else:                                        # scout
            if a == 'camera':
                seq = small
            elif a == 'arm':
                mid = sorted(range(nb), key=lambda i: (abs(len(bodies[i]) - 2), i))
                seq = mid
            else:
                seq = by_size
        for k in range(n):
            put(seq[k % len(seq)], a)
    return A


def _design(sizes, bases, fill, place, shapes, att, arms=True):
    bodies = _fill(sizes, bases, fill)
    A = _place(bodies, att, place, arms)
    out = []
    for i, b in enumerate(bodies):
        shape = 'block' if (shapes == 'block' and len(b) >= 4) else 'row'
        out.append((shape, tuple((k, tuple(a)) for k, a in zip(b, A[i]))))
    return tuple(out)


def _canon(design):
    """Order-free key for de-duplication (bodies as a multiset)."""
    return tuple(sorted(design))


BIG_MAX_BODIES = 3                     # 'big' fleets: at most 3 robots, each of >= 2 bases (few large multipurpose robots)


def design_pool(bases, att, mode='designed', lams=(0.0, 0.005), cap=None, seed=0, rest_cap=None, world=None,
                kits=(None,), max_total=None):
    """Candidate (design, lam) configs. mode 'designed': every size pattern (partition of n) x base fill x attachment
    placement x footprint (rows; blocks for robots of >= 4 bases) x SSI lam; 'big': only patterns with at most
    BIG_MAX_BODIES robots of >= 2 bases each, every attachment mounted. The menu policy's compositions on SSI's
    partition family are always in the pool, so the designed space contains SSI's tuning grid: read from the policy's
    constructor (menu_design) when `world` is given (its inventory = bases + att), else rebuilt by convention (strong
    fill, round-robin attachments, rows). If the
    pool exceeds `cap`, a seeded uniform subsample of the rest is kept; with `rest_cap` the rest keeps
    max(rest_cap, cap - |must|) configs (the menu-convention set is kept whole, so widening `lams` grows the pool
    without crowding out other designs)."""
    n = len(bases)
    pats = [tuple(p) for p in partitions(n)]
    # SSI's partition family (bench_auction.menus): every partition up to 10 bases, k x m + singles above
    menu_pats = set(pats) if n <= 10 else {tuple([m] * k + [1] * (n - m * k)) for m in range(2, min(n, 10) + 1)
                                           for k in range(1, n // m + 1)}
    if mode == 'big':
        pats = [p for p in pats if len(p) <= BIG_MAX_BODIES and min(p) >= 2]
    places = ('rr', 'bodies', 'stack', 'scout', 'pair')
    arm_opts = (True, False) if (mode == 'designed' and att.get('arm')) else (True,)
    must, rest, seen = [], [], set()
    if world is not None:               # the menu policy's own compositions (its kit assignment) are the kept set
        for k in kits:                  # every frozen composition SSI tunes: kit rule, or (base order, kit) (COMPS)
            o, k = k if isinstance(k, tuple) else (None, k)
            for p in sorted(set(pats) & menu_pats, reverse=True):
                d = menu_design(world, p, k, o)
                if _canon(d) not in seen:
                    seen.add(_canon(d))
                    must += [dict(design=d, lam=lam) for lam in lams]
    for p in pats:
        for fill in ('strong', 'fast', 'deal'):
            for place in places:
                for shapes in (('row', 'block') if max(p) >= 4 else ('row',)):
                    for arms in arm_opts:
                        if not arms and place == 'rr':
                            continue
                        d = _design(p, bases, fill, place, shapes, att, arms)
                        ck = _canon(d)
                        if ck in seen:
                            continue
                        seen.add(ck)
                        menu_conv = (world is None and fill == 'strong' and place == 'rr' and shapes == 'row' and arms
                                     and p in menu_pats)
                        for lam in lams:
                            (must if menu_conv else rest).append(dict(design=d, lam=lam))
    if rest_cap is not None:                        # both given: the rest keeps max(rest_cap, cap - |must|) configs
        cap = len(must) + max(rest_cap, (cap or 0) - len(must))
    if max_total is not None and cap is not None:   # the menu set is never cut; the rest shrinks to fit max_total
        cap = min(cap, max(len(must), max_total))
    if cap is not None and len(must) + len(rest) > cap:
        rng = np.random.default_rng(seed)
        keep = max(0, cap - len(must))
        idx = sorted(rng.choice(len(rest), size=min(keep, len(rest)), replace=False)) if keep else []
        rest = [rest[i] for i in idx]
    return must + rest


# ------------------------------------------------------------------------------------------------ fleets
def _ctor_partition(world, design):
    """Partition to construct the fleet with before apply_design replaces its bodies: the design's own sizes, or
    singles over the world's bases when the design has bonus units the world's inventory lacks (fMass / fCost)."""
    sizes = [len(m) for _, m in design]
    n = len(inventory_of(world)[0])
    return sizes if sum(sizes) == n else [1] * n


def ssi(world, design, lam=0.0, seed=0, sampled=False):
    """SSI over the designed frozen bodies."""
    f = SSIFleet(world, partition=_ctor_partition(world, design), lam=lam, seed=seed, sampled=sampled)
    return apply_design(f, design)


def alns(world, design, lam=0.0, seed=0, rseed=0, **alns_kw):
    """ALNS (forge.plan.alns) over the designed frozen bodies, SSI as base policy (as alns-ssi-frozen)."""
    from forge.plan.alns import ALNSFleet
    f = ALNSFleet(world, **alns_kw, base='ssi', policy='menu', menu=_ctor_partition(world, design), lam=lam, seed=seed,
                  rseed=rseed)
    return apply_design(f, design)


def menu_design(world, partition, kit=None, order=None):
    """The design the menu policy builds for `partition`, read from the policy's own constructor (forge.exec.fleet:
    base-to-body `order` (None: Fleet.FROZEN_ORDER), its frozen kit rule `kit` (None: Fleet.FROZEN_KIT), rows), so it
    follows the frozen policies' composition."""
    f = Fleet(world, 'menu', 0, menu=list(partition), kit=kit, order=order)
    return tuple(('row', tuple((f.units[i].key, tuple(f.units[i].att)) for i in b.units)) for b in f.bodies.values())
