"""Realizability in the optimum (D0048 item 5, rulings D0063): the two-stage allocation with assembly capacity as a
stock constraint.

The abstract model (alloc.solve_mip with S = 2; same robot-free formulation as forge.methods.seqsolve.solve_seq2, which
the tests cross-check) lets every robot be built and rebuilt by nobody.  Here every transition must be performed by
something the fleet or its depot owns.  The assembly RULES are not restated: `Assembly` calls
forge.analytic.assembly.transition as a black box, once with the active parameters and once with a parking prop, and
reads self_real / rail_real.  A transition then needs

    NONE    nothing (self-realizable)            PROP   a parking prop          RAIL   a slot on the depot rail
    EITHER  a prop or a rail slot                BOTH   a prop and a rail slot  HELP   a helper robot
    (a capable helper can stand in for any of them: transition() calls every transition realizable with a second core).

Who can help (D0063 a).  A helper must lift the part at reach under the catalogue's continuous ratings.  The lift
capacity of a body is computed with the analytic statics (arm.Statics.cap and .overturn): the largest load its arm
holds at the tool point, over the ground-clear poses it can hold in which the tip is at least 0.05 m ahead of the
base's dock reach, limited by the joint and face ratings and by forward tipping.  Two pitch joints are only a
pre-filter.  A transition asks for the heaviest module type that differs between its two bodies (conservative: the
rules do not say which operation the helper performs).  Masses are cut into at most three levels; a helper of level
l serves transitions of level <= l.

Stock of assembly capacity
  rail, prop   depot counts (inputs).
  h[l]         dedicated helper robots of level l, chosen by the optimiser: each takes one core out of the fleet for
               the whole mission (it serves no task) and holds the cheapest body of that lift level out of the stock.
  peer         a robot that worked at stage 0, serves no task at stage 1 and keeps its body helps in the rebuild
               window at the level its body can lift.
  cap          transitions one unit serves per window (None = any number: units are reused one after the other; 1 =
               all robots are rebuilt at the same time).
Scenario (D0063 b)
  'pre'        helpers stand assembled when the clock starts: no build time, no bootstrap.
  'boot'       no initial helper: a helper is itself first-built in window 0 with the depot's fixtures only (prop and
               rail, never another helper), its build time is charged, and it serves in window 0 only when cap is
               None (after its own build); with cap = 1 it serves from window 1.
Windows: 0 = first builds before stage 0; 1 = rebuilds between the stages, first builds of robots first used at
stage 1, and strips.
No free stripping (D0063 c).  A robot that worked at stage 0 and idles at stage 1 either keeps its whole body or
takes its whole appendage off and keeps its base; the strip is the transition body -> (no arm, same base) and needs
whatever transition() says it needs (nothing when the rules let the robot stow the parts itself).  Other partial
strips are not offered.
The objective is the abstract one (execution, attach and detach times), minus the helpers' build time in 'boot', so
the drop from the abstract optimum is the price of capacity alone, not of slower real assembly.

Rebuild needs depend on the pair of bodies and cost ~7 ms each, so they are found lazily (`realizable_optimum`):
solve with unknown pairs assumed free (an upper bound), classify the pairs the solution uses and their neighbours,
repeat until the solution uses only classified pairs or a solve with unknown pairs set to HELP at the top level (a
lower bound) reaches the same value: then it is the exact optimum over the given columns.  If the iteration budget
runs out, the two solves bracket it.

Scope of 'optimum': over the column tables passed in (the full-bill frontiers).  A body off the frontier could be
easier to assemble, so the realizable value is a lower bound over the whole library and the drop an upper bound.

Value of a column (seconds objective): alloc.column_value(c) = c['v'], supplied by the mission model with the column
tables, minus the build / transition charges.  (It was the fixed worth PEN = 600 s minus ceil(t), a near-binary value;
that constant is gone.)  Known limitation kept from the source: each task is served by at most one column
(AddAtMostOne below), i.e. one robot per task -- see docs/REALITY.md s2."""
from __future__ import annotations
from dataclasses import replace, dataclass
from fractions import Fraction
import numpy as np
from .params import TYPES, TI, P3
from .alloc import attach_cost, column_value
from .assembly import transition, dock_reach

CORE = TI['core']
NONE, PROP, RAIL, EITHER, BOTH, HELP = range(6)
NEED = ('none', 'prop', 'rail', 'either', 'both', 'help')
OPTIONS = {PROP: ('prop', 'help'), RAIL: ('rail', 'help'), EITHER: ('prop', 'rail', 'help'), BOTH: ('both', 'help'),
           HELP: ('help',)}
FIXTURE = {NONE: (), PROP: ('prop',), RAIL: ('rail',), BOTH: ('prop', 'rail')}      # EITHER is handled where it is used
HELPER_MIN_JOINTS = 2      # pre-filter only (D0063 a): the lift check decides
KIT_SCAN = 4000            # cheapest helper-capable bodies examined when choosing a helper kit


# S3-PILOT noise estimate: CP-SAT random seed for every solve in this module.  None (default) = the parameter is never
# set, so every solve is bit-exact with the code before this option.  Set via set_random_seed() or FORGE_CPSAT_SEED.
RANDOM_SEED = None


def set_random_seed(seed):
    global RANDOM_SEED
    RANDOM_SEED = None if seed is None else int(seed)


def _solver():
    import os
    from ortools.sat.python import cp_model
    sol = cp_model.CpSolver()
    seed = RANDOM_SEED if RANDOM_SEED is not None else os.environ.get('FORGE_CPSAT_SEED')
    if seed not in (None, ''):
        sol.parameters.random_seed = int(seed)
    return sol


def need_code(tr, trp):
    """Capacity a transition needs, from transition() under the active rules (tr) and with a parking prop (trp)."""
    if tr['self_real']:
        return NONE
    if trp['self_real']:
        return EITHER if tr['rail_real'] else PROP
    if tr['rail_real']:
        return RAIL
    return BOTH if trp['rail_real'] else HELP


class Assembly:
    """Cached capacity needs of first builds, rebuilds and strips, lift levels and helper kits, for one library."""

    def __init__(self, L, P=P3, min_joints=HELPER_MIN_JOINTS):
        self.L, self.P, self.Pp = L, P, replace(P, PARK_PROP=True)
        self.min_joints = min_joints
        self._c, self._lift, self._arm, self._cand = {}, {}, {}, None
        self.calls = 0
        M = P.mass_table
        self.mass = np.array([0.0 if t == 'core' else float(M[t]) for t in TYPES])
        used = np.flatnonzero((L.abill.any(0) | L.bbill.any(0)) & (np.arange(len(TYPES)) != CORE))
        self.levels = np.unique(np.quantile(self.mass[used], [1 / 3, 2 / 3, 1.0], method='higher'))   # kg, ascending
        self.nj = np.array([0 if arm is None else arm.nj for arm in L.arms])

    # ---- what a transition needs
    def need(self, src, dst):
        """(need code, lift level) of src -> dst; src = None is the seed."""
        src = None if src is None else (int(src[0]), int(src[1])); dst = (int(dst[0]), int(dst[1]))
        if src == dst:
            return NONE, 0
        k = (src, dst)
        if k not in self._c:
            self.calls += 1
            c = need_code(transition(self.L, src, dst, n_cores=2, P=self.P), transition(self.L, src, dst, n_cores=2, P=self.Pp))
            d = self.L.body_bill(*dst).astype(int) - (self.L.body_bill(*src).astype(int) if src is not None else 0)
            moved = np.flatnonzero((d != 0) & (np.arange(len(TYPES)) != CORE))
            kg = float(self.mass[moved].max()) if moved.size else 0.0
            self._c[k] = (c, int(min(np.searchsorted(self.levels, kg - 1e-9), len(self.levels) - 1)))
        return self._c[k]

    def first(self, cols):
        r = [self.need(None, (a, b)) for a, b in zip(cols['a'], cols['b'])]
        return np.array([x[0] for x in r], int), np.array([x[1] for x in r], int)

    def strip(self, cols):
        """Per column: (need, level) of taking the whole appendage off, or None when there is nothing to take off or
        the armless body is not in the library."""
        out = []
        for a, b in zip(map(int, cols['a']), map(int, cols['b'])):
            out.append(self.need((a, b), (0, b)) if a != 0 and self.L.valid[0, b] else None)
        return out

    # ---- who can help
    def lift_kg(self, body):
        """Largest mass the body's arm holds at reach under continuous ratings without tipping (0 = cannot help)."""
        a, b = int(body[0]), int(body[1])
        if (a, b) in self._lift:
            return self._lift[a, b]
        kg = 0.0
        arm = self.L.arms[a]
        if arm is not None and arm.nj >= self.min_joints:
            B = self.L.bases[b]; P = self.P
            if a not in self._arm:
                g = arm.grid; h = np.flatnonzero(g['hold'])
                s = arm.at(h) if h.size else None
                self._arm[a] = None if s is None else (s, g['facex'][h].astype(float), s.cap(0.0, -1.0, rating='ct'))
            if self._arm[a] is not None:
                s, facex, cap = self._arm[a]
                bf = round(B['bf'], 3); supply = P.g * (B['m'] * bf - B['Sx'])
                o0 = s.overturn(bf); o1 = s.overturn(bf, Fz=-1.0)
                with np.errstate(divide='ignore', invalid='ignore'):
                    tip = np.where(o1 > o0 + 1e-12, (supply - o0) / (o1 - o0), np.inf)
                w = np.where(facex >= dock_reach(B, P) + 0.05, np.minimum(cap, np.clip(tip, 0, None)), 0.0)
                kg = float(w.max()) / P.g if w.size else 0.0
        self._lift[a, b] = kg
        return kg

    def helper_level(self, cols):
        """Highest transition level each column's body can serve as a helper (-1 = none)."""
        return np.array([int(np.searchsorted(self.levels, self.lift_kg((a, b)) + 1e-9, side='right')) - 1
                         for a, b in zip(cols['a'], cols['b'])], int)

    def _candidates(self):
        """Helper-capable bodies in order of attach charge, cheapest first: [(body, bill, level)]."""
        if self._cand is None:
            L = self.L; att = attach_cost(self.P)
            ok = L.valid & (self.nj >= self.min_joints)[:, None]
            cost = np.where(ok, (L.abill @ att)[:, None] + (L.bbill @ att)[None, :], np.inf).ravel()
            order = np.argsort(cost, kind='stable')[:KIT_SCAN]
            self._cand = []
            for i in order[np.isfinite(cost[order])]:
                a, b = divmod(int(i), L.valid.shape[1])
                lev = int(np.searchsorted(self.levels, self.lift_kg((a, b)) + 1e-9, side='right')) - 1
                if lev >= 0:
                    self._cand.append(((a, b), L.body_bill(a, b).astype(int), lev))
        return self._cand

    def kits(self, inv, scenario='pre', rail=0, prop=0):
        """Per level: the cheapest body that lifts that level and fits the inventory, as dict(body, bill, need), or
        None.  In 'boot' the body's own first build must be possible with the depot's fixtures alone."""
        out = [None] * len(self.levels)
        for body, bill, lev in self._candidates():
            if all(k is not None for k in out):
                break
            if (bill > inv).any():
                continue
            need = NONE
            if scenario == 'boot':
                need = self.need(None, body)[0]
                if need == HELP or (need in (PROP, BOTH) and not prop) or (need in (RAIL, BOTH) and not rail) \
                        or (need == EITHER and not (prop or rail)):
                    continue
            for l in range(lev + 1):
                if out[l] is None:
                    out[l] = dict(body=body, bill=bill, need=need)
        return out


def _values(tasks, live, sc, bills, att):
    """Integer column values of the seconds objective: round(sc x column value) - scaled build charge."""
    return {k: np.round(sc * column_value(tasks[k])).astype(np.int64) - bills[k] @ att for k in live}


def _scale(P):
    """Smallest integer that makes the attach and detach times whole (v1: 9)."""
    vals = [Fraction(float(x)).limit_denominator(1000) for x in list(attach_cost(P)) + [P.T_DETACH]]
    return int(np.lcm.reduce([v.denominator for v in vals]))


# ----------------------------------------------------------------------------------- reconfiguration-time / travel
RES = 100           # extra integer resolution of the objective when Reconf is active: 1 / (RES * _scale) s (v1: 1/900 s)
CRUISE = 0.6        # travel speed = CRUISE x no-load drive speed: the cruise factor tasks.py uses on approach legs (D_APP)
import os as _os
SYM_S = _os.environ.get('RECONF_SYM', '1') == '1'   # empty-stage symmetry cut in solve_real_S (S > 2, cap None)
SITE_SIDE = 20.0    # m, side of the square the default site generator draws task sites in (depot at its centre)


@dataclass(frozen=True, eq=False)
class Reconf:
    """Reconfiguration-time and travel parameters of the two-stage objective (seconds, same units as t).
      kappa   multiplier on every attach and detach time: first builds, rebuilds, strips and 'boot' helper kits
      setup   s charged once per rebuild = a robot that serves task a at stage 0 then task b at stage 1 with a
              different body (same arm and base index = no rebuild, no setup); strips are not charged setup
      dist    (K, K) m between task sites, or None (no travel between tasks)
      d0      (K,) m from the depot to each task site (each robot's first leg), or None (not charged)
      pace    per task: (n columns,) s/m = 1 / travel speed of the column's body (travel_for builds it)
    A robot that serves a (column j0) then b (column j1) pays dist[a, b] * max(pace[a][j0], pace[b][j1]): it travels
    with the slower of its two bodies, whichever site the rebuild happens at.  With d0, a robot whose first task is k
    (column j) pays d0[k] * pace[k][j].  No leg back to the depot.  Reconf() is the model without these terms,
    bit-exact.
      rebuild_at  'site' (default, as above) or 'depot' (S2 spec): a robot that changes body between a and b goes
              a -> depot -> b and pays d0[a] * pace[a][j0] + d0[b] * pace[b][j1] (old body out, new body back) instead
              of the direct leg; a robot that keeps its body still pays dist[a, b] * pace.  Needs dist and d0 (and,
              for the model to be sensible, dist[a, b] <= d0[a] + d0[b], true of Euclidean sites).
      window  (S2 spec v1.2 s3, gate 3) cap on the number of swaps a robot makes in the window before a stage:
              swaps(body a -> body b) = max(modules added, modules removed) over the non-core module types of the two
              body bills (columns may carry 'body_bill' when their 'bill' also holds passive field modules), and at
              least 1 whenever the body changes.  0 = no rebuild at all.  The cap holds at any kappa (kappa = 0 makes a
              swap take 0 s, it does not lift the cap).  None = no cap (bit-exact).
      t_swap  s charged per swap x kappa on the timeline of the time-in-g objective (GVal); unused otherwise."""
    kappa: float = 1.0
    setup: float = 0.0
    dist: object = None
    d0: object = None
    pace: object = None
    rebuild_at: str = 'site'
    window: object = None       # S2: swap-count cap per window (None = no cap, bit-exact); see the class notes
    t_swap: float = 57.2        # S2: s per swap (one detach 5 s + one attach 52.2 s); used only by time-in-g (GVal)

    def is_default(self):
        return self.kappa == 1 and self.setup == 0 and self.dist is None and self.d0 is None and self.window is None

    def __post_init__(self):
        if self.kappa < 0 or self.setup < 0:
            raise ValueError('kappa and setup must be >= 0')
        if (self.dist is not None or self.d0 is not None) and self.pace is None:
            raise ValueError('travel needs pace (per task, per column s/m): use travel_for()')
        if self.rebuild_at not in ('site', 'depot'):
            raise ValueError("rebuild_at is 'site' or 'depot'")
        if self.rebuild_at == 'depot' and (self.dist is None or self.d0 is None):
            raise ValueError("rebuild_at='depot' needs dist and d0")
        if self.window is not None and (int(self.window) != self.window or self.window < 0):
            raise ValueError('window is None or an integer >= 0')


def speed(L, b, P=P3):
    """Travel speed (m/s) of base index b: CRUISE * L.bv0[b], where bv0 = WHEEL_R * WHEEL_W0 for a wheel drive (W2,
    W4h, W4b), TRACK_V for tracks (T2), halved when the base carries outrigger feet (base.base_props, drag 0.5)."""
    return CRUISE * np.asarray(L.bv0, float)[np.asarray(b, int)]


def draw_sites(K, key, side=SITE_SIDE):
    """Seeded task sites: (xy (K, 2) m, depot (2,) m).  Uniform in a side x side square, depot at its centre.  key is
    a sequence of ints (e.g. [seed, stratum, mission]) of a stream of its own (it does not perturb the mission draw)."""
    r = np.random.default_rng(list(key))
    return r.random((K, 2)) * side, np.array([side / 2, side / 2])


def travel_for(L, tasks, xy, depot=None, kappa=1.0, setup=0.0, travel=1.0, rebuild_at='site'):
    """Reconf with Euclidean distances between the sites xy (K, 2) (and from the depot when given) times `travel` (a
    distance multiplier: 0 = no travel), and pace from each column's base (speed())."""
    xy = np.asarray(xy, float)
    D = travel * np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
    d0 = None if depot is None else travel * np.sqrt(((xy - np.asarray(depot, float)[None, :]) ** 2).sum(-1))
    pace = [1.0 / speed(L, c['b']) if len(c['t']) else np.zeros(0) for c in tasks]
    return Reconf(kappa=kappa, setup=setup, dist=D, d0=d0, pace=pace, rebuild_at=rebuild_at)


def required(scale):
    """The stock a ratio rho multiplies: the P3 s6 default inventory of the mission scale (params.INV[scale]).  The
    ALLOC / GENJ / Gate 0c stock levels x0.6, x1.0, x2.0 are rho = 0.6, 1.0, 2.0 of it."""
    from .params import INV, inv_vec
    return inv_vec(INV[scale]).astype(int)


def rho_inventory(rho, scale, r):
    """Inventory at stock ratio rho: rho * required(scale) with stochastic rounding from r (one r.random(n_types) draw),
    at least one core -- the rounding campaign_v2.draw_mission and genj.draw use, so with the same generator state it
    reproduces their inventories at rho = tightness.  Returns (inv, R = cores)."""
    x = required(scale).astype(float) * rho
    inv = (np.floor(x) + (r.random(len(x)) < x - np.floor(x))).astype(int)
    inv[CORE] = max(inv[CORE], 1)
    return inv, int(inv[CORE])


def reconf_cost(tasks, plan, pairs, rc, P=P3):
    """Independent evaluator of the Reconf terms of a solve_real plan: dict(travel s, setups count, setup s)."""
    col = {k: j for s, k, j in plan}                            # any number of stages: pairs are task pairs
    second = {b for _, b in pairs}
    body = lambda k, j: (int(tasks[k]['a'][j]), int(tasks[k]['b'][j]))
    tr = 0.0; ns = 0
    for k, j in col.items():
        if rc.d0 is not None and k not in second:
            tr += float(rc.d0[k]) * float(rc.pace[k][j])
    for a, b in pairs:
        j0, j1 = col[a], col[b]
        reb = body(a, j0) != body(b, j1)
        if rc.dist is not None:
            if reb and rc.rebuild_at == 'depot':
                tr += float(rc.d0[a]) * float(rc.pace[a][j0]) + float(rc.d0[b]) * float(rc.pace[b][j1])
            else:
                tr += float(rc.dist[a][b]) * max(float(rc.pace[a][j0]), float(rc.pace[b][j1]))
        ns += reb
    return dict(travel=tr, setups=ns, setup_s=ns * rc.setup)


# ----------------------------------------------------------------------------------- S2: time-in-g objective (GVal)
G_FLOOR = 0.3       # g at t_hard (S2 spec v1.2 s2): 1 to t_soft, linear to 0.3 at t_hard, 0 after
VRES = 1000         # value resolution of the time-in-g objective: 1 / VRES of a credit unit
TIE_W = 1000        # objective = TIE_W * value - modules used (spec s7 tie-break: highest V, then fewest modules)


def arm_reconf(rc, arm):
    """The S2 comparison arms (spec v1.2 s3) from a depot-rebuild Reconf with travel on:
    'nominal'      = rc unchanged (kappa 1, setup 0, travel 1, rebuild via the depot);
    'rebuild_free' = kappa 0 and no depot detour (rebuild_at 'site'), travel and body pace unchanged; the window cap
                     (a swap COUNT cap) still applies."""
    if arm == 'nominal':
        return rc
    if arm == 'rebuild_free':
        return replace(rc, kappa=0.0, setup=0.0, rebuild_at='site')
    raise ValueError(arm)


def swaps(bill0, bill1):
    """Swaps of a rebuild between two body bills (spec v1.2 s3: one swap = one detach + one attach):
    max(modules added, modules removed) over the non-core types (cores are not swapped)."""
    d = np.asarray(bill1, int) - np.asarray(bill0, int)
    d[CORE] = 0
    return int(max(np.clip(d, 0, None).sum(), np.clip(-d, 0, None).sum()))


@dataclass(frozen=True, eq=False)
class GVal:
    """Time-in-g scoring of the S2 spec v1.2 (s2 'How V is implemented', gate 2).  Passed as solve_real(_S)(gval=)
    / realizable_optimum(..., gval=); None = the seconds objective, bit-exact.

    Nodes are the solver's tasks (index k of `tasks`).  A node is one robot's share of a task (a team task has one
    node per member; a split task, e.g. MT-F F1 / F2, has one node per site).  Per node k and column j:
      off[k]      (n columns, n steps of node k) s from the node's work start W_k to the completion of each of its
                  steps; np.inf = the column does not do that step (partial column)
      tasks[k]['t'][j]  the robot's busy time at the node (>= its last step; may include field-op teardown)
    Value tasks (index i): task[i] = dict(release s, ts s, th s (from release), steps: n, terms: [(step, credit,
      item or None)], cap: credit cap or None (None = items rule, MT-D), items: n items (MT-D) or 0).
    node_steps[k] = (value task i, [step index of task i for each column of off[k]], option g).  Nodes with the same
           option g are one team (all served or none; a step they cover is done only if every member covering it does
           it); different options of a value task are alternatives (e.g. team size r = 1 or 2).
    excl   [[g, ...]]  at most one of these options is served
    sync   [[k, ...]]  same work start (members that work together from the start)
    after  [(k, i, step)]  node k starts its work after step `step` of task i is complete (MT-C reach after the lift)
    hold   [(k, i, step)]  node k stays busy until step `step` of task i is complete (MT-C brace hold)
    prec   [(a, b)]   node b needs node a: served(b) <= served(a), W_b >= F_a
    coldep [(k, cols, e, ecols)]  a column of k in cols needs node e served with a column in ecols, W_k >= F_e
           (MT-E crossing over built infrastructure)
    occupy [(e, X)]   X (n columns of e, n types): modules column j of e leaves in the field for the whole mission
           (MT-E infrastructure occupancy): counted against the inventory at every stage
    Timeline (one robot): first node k: W_k >= d0[k] x pace (from the depot at t = 0; first builds happen before the
    clock, window 0); W_k >= release; F_k >= W_k + busy; F_k >= completion of held steps.  A robot that serves a then b
    (any stage): W_b >= F_a + leg, leg = dist[a, b] x pace (body kept; max of the two columns' paces), or, when it
    rebuilds, d0[a] x pace_a + d0[b] x pace_b + swaps x t_swap x kappa (rebuild_at 'depot') / dist[a, b] x max pace +
    swaps x t_swap x kappa ('site').  Step completion C = max over the task's covering nodes of W + off.
    g(C - release) per spec; served (non-item task) = every step done with g > 0; an unserved task earns at most cap.
    Items rule: item m earns its terms only if all steps of its terms are done with g > 0.
    The seconds terms (column value, kappa x attach / detach, setup, travel seconds) are NOT in this objective."""
    task: list
    node_steps: list
    off: list
    excl: tuple = ()
    sync: tuple = ()
    after: tuple = ()
    hold: tuple = ()
    prec: tuple = ()
    coldep: tuple = ()
    occupy: tuple = ()
    release: object = None      # per node, s (default: its value task's release)


def _g_terms(m, gv, rc, tasks, live, nc, y, St, Q, inn, body):
    """Constraints and objective terms (integers) of the time-in-g objective; returns (obj terms, handles)."""
    K = len(tasks)
    kap = rc.kappa if rc is not None else 1.0
    yk = lambda k, j: sum(y[s, k, j] for s in St)
    sv = {k: sum(yk(k, j) for j in range(nc[k])) for k in live}
    rel = [float(gv.task[gv.node_steps[k][0]]['release']) if gv.release is None else float(gv.release[k]) for k in range(K)]
    busy = {k: np.ceil(np.asarray(tasks[k]['t'], float)).astype(np.int64) for k in live}
    pace = {k: (np.asarray(rc.pace[k], float) if (rc is not None and rc.pace is not None) else np.zeros(nc[k])) for k in live}
    D = None if (rc is None or rc.dist is None) else np.asarray(rc.dist, float)
    d0 = None if (rc is None or rc.d0 is None) else np.asarray(rc.d0, float)
    depot = rc is not None and rc.rebuild_at == 'depot'
    bb = {k: np.asarray(tasks[k].get('body_bill', tasks[k]['bill']), int) for k in live}
    tsw = float(rc.t_swap) * kap if rc is not None else 0.0
    # horizon (big-M of the timeline)
    leg_max = 0.0
    if D is not None:
        pm = max((float(pace[k].max()) for k in live if nc[k]), default=0.0)
        leg_max = pm * (float(D.max()) + (2 * float(d0.max()) if d0 is not None else 0.0))
    elif d0 is not None:
        leg_max = max((float(pace[k].max()) for k in live if nc[k]), default=0.0) * 2 * float(d0.max())
    nty = len(TYPES)
    sw_max = 2 * nty * 8
    H = int(np.ceil(max(rel, default=0.0) + sum(float(busy[k].max()) + leg_max + tsw * sw_max for k in live)
                    + max((float(np.nanmax(np.where(np.isfinite(gv.off[k]), gv.off[k], 0))) for k in live if nc[k]), default=0.0)
                    + max((float(t['th']) for t in gv.task), default=0.0))) + 10
    W = {k: m.NewIntVar(int(np.floor(rel[k])), H, f'W{k}') for k in live}
    F = {k: m.NewIntVar(0, H, f'F{k}') for k in live}
    for k in live:
        m.Add(F[k] >= W[k] + sum(int(busy[k][j]) * yk(k, j) for j in range(nc[k])))
        if d0 is not None:                                  # first node of a robot: from the depot at t = 0
            c = np.round(float(d0[k]) * pace[k]).astype(np.int64)
            if c.max() > 0:
                m.Add(W[k] >= sum(int(c[j]) * yk(k, j) for j in range(nc[k])) - H * inn[k])
    # rebuild indicator and swap count per linked pair
    handles = dict(W=W, F=F)
    reb = {}
    for (a, b), qv in Q.items():
        same = []
        for bd in set(body[a]) & set(body[b]):
            z = m.NewBoolVar('')
            m.Add(z <= sum(yk(a, j) for j in range(nc[a]) if body[a][j] == bd))
            m.Add(z <= sum(yk(b, j) for j in range(nc[b]) if body[b][j] == bd))
            same.append(z)
        rb = m.NewBoolVar(f'rb{a}_{b}')
        m.Add(rb >= qv - sum(same)); m.Add(rb <= qv)
        reb[a, b] = rb
        need_sw = tsw > 0 or (rc is not None and rc.window is not None)
        SW = None
        if need_sw:
            SW = m.NewIntVar(0, sw_max, f'sw{a}_{b}')
            m.Add(SW >= rb)
            add, rem = [], []
            for t in range(nty):
                if t == CORE:
                    continue
                na = sum(int(bb[a][j, t]) * yk(a, j) for j in range(nc[a]) if bb[a][j, t])
                nb = sum(int(bb[b][j, t]) * yk(b, j) for j in range(nc[b]) if bb[b][j, t])
                Mt = int(max(bb[a][:, t].max(), bb[b][:, t].max()))
                if Mt == 0:
                    continue
                xp = m.NewIntVar(0, Mt, ''); xm = m.NewIntVar(0, Mt, '')
                m.Add(xp >= nb - na - Mt * (1 - qv)); m.Add(xm >= na - nb - Mt * (1 - qv))
                add.append(xp); rem.append(xm)
            m.Add(SW >= sum(add)); m.Add(SW >= sum(rem))
            if rc is not None and rc.window is not None:
                m.Add(SW <= int(rc.window) + sw_max * (1 - qv))
        # timeline of the link
        tsw_i = int(round(tsw))
        if D is not None:
            c0 = np.round(D[a, b] * pace[a]).astype(np.int64); c1 = np.round(D[a, b] * pace[b]).astype(np.int64)
            off_direct = (1 - qv) + (rb if depot else 0)
            for c, k in ((c0, a), (c1, b)):
                m.Add(W[b] >= F[a] + sum(int(c[j]) * yk(k, j) for j in range(nc[k]))
                      + (tsw_i * SW if (SW is not None and not depot and tsw_i) else 0) - H * off_direct)
            if depot:
                e0 = np.round(float(d0[a]) * pace[a]).astype(np.int64); e1 = np.round(float(d0[b]) * pace[b]).astype(np.int64)
                m.Add(W[b] >= F[a] + sum(int(e0[j]) * yk(a, j) for j in range(nc[a])) + sum(int(e1[j]) * yk(b, j) for j in range(nc[b]))
                      + (tsw_i * SW if (SW is not None and tsw_i) else 0) - H * (1 - rb))
        else:
            m.Add(W[b] >= F[a] + (tsw_i * SW if (SW is not None and tsw_i) else 0) - H * (1 - qv))
    handles['reb'] = reb
    # teams, holds, precedence, column dependencies
    opt = {}
    for k in range(K):
        opt.setdefault(gv.node_steps[k][2], []).append(k)
    lead = {}
    for g, ks in opt.items():
        ks_live = [k for k in ks if k in sv]
        if len(ks_live) < len(ks):                          # a member without columns: the option is never served
            for k in ks_live:
                m.Add(sv[k] == 0)
            lead[g] = 0
            continue
        for k in ks_live[1:]:
            m.Add(sv[k] == sv[ks_live[0]])
        lead[g] = sv[ks_live[0]]
    for gs in gv.excl:
        m.Add(sum(lead[g] for g in gs if g in lead) <= 1)
    for grp in gv.sync:
        grp = [k for k in grp if k in sv]
        for k in grp[1:]:
            m.Add(W[k] - W[grp[0]] <= H * (1 - sv[k])); m.Add(W[grp[0]] - W[k] <= H * (1 - sv[k]))
    for a, b in gv.prec:
        if b in sv:
            m.Add(sv[b] <= (sv[a] if a in sv else 0))
            if a in sv:
                m.Add(W[b] >= F[a] - H * (1 - sv[b]))
    for k, cols, e, ecols in gv.coldep:
        if k not in sv:
            continue
        use = sum(yk(k, j) for j in cols)
        if e not in sv:
            m.Add(use == 0); continue
        m.Add(use <= sum(yk(e, j) for j in ecols))
        m.Add(W[k] >= F[e] - H * (1 - use))
    # step completion, g, value
    obj = []
    C = {}; done = {}
    cover = {}
    for k in live:
        i, steps = gv.node_steps[k][:2]
        off = np.asarray(gv.off[k], float)
        for c, st in enumerate(steps):
            key = (i, st)
            if key not in C:
                C[key] = m.NewIntVar(0, H + int(max(t['th'] for t in gv.task)) + 10, f'C{i}_{st}')
            fin = np.isfinite(off[:, c])
            o = np.where(fin, np.ceil(off[:, c]), 0).astype(np.int64)
            cov = sum(yk(k, j) for j in range(nc[k]) if fin[j])
            cover.setdefault(key, {}).setdefault(gv.node_steps[k][2], []).append(cov)
            m.Add(C[key] >= W[k] + sum(int(o[j]) * yk(k, j) for j in range(nc[k]) if fin[j]) - (H + 10 ** 5) * (1 - cov))
    for k, i, st in gv.hold:
        if k in F and (i, st) in C:
            m.Add(F[k] >= C[i, st] - (H + 10 ** 5) * (1 - sv[k]))
    for k, i, st in gv.after:
        if k in W:
            if (i, st) in C:
                m.Add(W[k] >= C[i, st] - (H + 10 ** 5) * (1 - sv[k]))
            else:
                m.Add(sv[k] == 0)
    handles['C'] = C
    on, late, gate = {}, {}, {}
    for key, cl in cover.items():
        i, st = key
        T = gv.task[i]; r0 = float(T['release'])
        TS, TH = int(np.floor(r0 + T['ts'])), int(np.floor(r0 + T['th']))
        BIGt = H + 10 ** 5
        on[key] = m.NewBoolVar(''); late[key] = m.NewBoolVar('')
        m.Add(C[key] <= TS + BIGt * (1 - on[key])); m.Add(C[key] <= TH + BIGt * (1 - late[key]))
        zs = []                                            # per option: every covering member must do the step
        for g, covs in cl.items():
            z = m.NewBoolVar('')
            for cov in covs:
                m.Add(z <= cov)
            zs.append(z)
        m.Add(on[key] + late[key] <= sum(zs))
        gate[key] = on[key] + late[key]
    handles['on'] = on; handles['late'] = late
    for i, T in enumerate(gv.task):
        r0 = float(T['release'])
        TS, TH = int(np.floor(r0 + T['ts'])), int(np.floor(r0 + T['th']))
        span = max(TH - TS, 1)
        BIGv = 10 * VRES * 8 * (span + H + 10 ** 5)
        steps = range(T['steps'])
        if any((i, st) not in gate for st in steps):
            okall = None                                   # some step is covered by no node: never served
        else:
            okall = m.NewBoolVar(f'sv{i}')
            for st in steps:
                m.Add(okall <= gate[i, st])
            m.Add(okall >= sum(gate[i, st] for st in steps) - (len(steps) - 1))   # served flag exact (all steps on/late)
        items = {}
        if T.get('cap') is None and T.get('items'):
            for it in range(T['items']):
                items[it] = m.NewBoolVar('')
        vs = []
        for st, cap, it in T['terms']:
            if (i, st) not in gate:
                continue
            capi = int(round(cap * VRES))
            if capi <= 0:
                continue
            v = m.NewIntVar(0, capi, '')
            m.Add(v <= capi * gate[i, st])
            m.Add(10 * span * v <= 10 * capi * span - 7 * capi * (C[i, st] - TS) + BIGv * (1 - late[i, st]))
            if it is not None:
                m.Add(v <= capi * items[it])
            vs.append(v)
        if items:
            for it, ib in items.items():                   # item m: all steps of its terms done with g > 0
                for st, cap, it2 in T['terms']:
                    if it2 == it:
                        if (i, st) in gate:
                            m.Add(ib <= gate[i, st])
                        else:
                            m.Add(ib == 0)
            u = m.NewIntVar(0, int(round(sum(c for _, c, _ in T['terms']) * VRES)) + 1, f'u{i}')
            m.Add(u <= (sum(vs) if vs else 0))
        else:
            u = m.NewIntVar(0, int(round(sum(c for _, c, _ in T['terms']) * VRES)) + 1, f'u{i}')
            m.Add(u <= (sum(vs) if vs else 0))
            capu = int(round(float(T['cap']) * VRES))
            m.Add(u <= capu + BIGv * (okall if okall is not None else 0))
        handles.setdefault('u', {})[i] = u
        handles.setdefault('served', {})[i] = okall
        obj.append(TIE_W * u)
    # tie-break: fewest modules (body bills + field modules)
    for k in live:
        nm = np.asarray(tasks[k]['bill'], int).sum(1)
        obj += [-int(nm[j]) * yk(k, j) for j in range(nc[k]) if nm[j]]
    return obj, handles


def _bool_of(m, expr):
    """A Boolean equal to a 0/1 linear expression."""
    b = m.NewBoolVar('')
    m.Add(expr == 1).OnlyEnforceIf(b); m.Add(expr == 0).OnlyEnforceIf(b.Not())
    return b


def _window_terms(m, rc, tasks, live, nc, yk, Q, body):
    """Swap-count window cap (Reconf.window) for the seconds objective: no link may need more than `window` swaps."""
    bb = {k: np.asarray(tasks[k].get('body_bill', tasks[k]['bill']), int) for k in live}
    w = int(rc.window)
    for (a, b), qv in Q.items():
        for j0 in range(nc[a]):
            for j1 in range(nc[b]):
                if body[a][j0] == body[b][j1]:
                    continue
                if max(swaps(bb[a][j0], bb[b][j1]), 1) > w:
                    m.Add(yk(a, j0) + yk(b, j1) + qv <= 2)


def _g_readout(sol, gh, gv):
    """Per value task: u (credit units), served flag, step completion times (s from release)."""
    u = [sol.Value(gh['u'][i]) / VRES for i in range(len(gv.task))]
    served = [bool(gh['served'][i] is not None and sol.Value(gh['served'][i])) for i in range(len(gv.task))]
    C = {f'{i}:{st}': sol.Value(v) - float(gv.task[i]['release']) for (i, st), v in gh['C'].items()
         if sol.Value(gh['on'][i, st]) or sol.Value(gh['late'][i, st])}
    W = {k: sol.Value(v) for k, v in gh['W'].items()}
    F = {k: sol.Value(v) for k, v in gh['F'].items()}
    reb = [(a, b) for (a, b), v in gh['reb'].items() if sol.Value(v)]
    return dict(u=u, served=served, C=C, W=W, F=F, rebuilds=reb)


def _reconf_terms(m, rc, tasks, live, nc, yk, q, inn, body, sc):
    """Objective terms (scaled integers) of the setup and travel charges; kappa is applied to att / det upstream.
    yk(k, j): 1 if task k is served with column j (any stage); q[a, b]: 1 if one robot serves a then b; inn[b]: 1 if
    b is served by a robot that served another task before."""
    obj = []
    if body is None:
        body = [list(zip(map(int, c['a']), map(int, c['b']))) if len(c['t']) else [] for c in tasks]
    depot = rc.rebuild_at == 'depot'
    reb = {}

    def rebuilt(a, b):
        """Bool >= q[a, b] unless the robot keeps its body (same (arm, base) at a and b)."""
        if (a, b) not in reb:
            qv = q[a, b]; same = []
            for bd in set(body[a]) & set(body[b]):
                z = m.NewBoolVar('')
                m.Add(z <= sum(yk(a, j) for j in range(nc[a]) if body[a][j] == bd))
                m.Add(z <= sum(yk(b, j) for j in range(nc[b]) if body[b][j] == bd))
                same.append(z)
            if same:
                rb = m.NewBoolVar(''); m.Add(rb >= qv - sum(same)); reb[a, b] = rb
            else:
                reb[a, b] = qv
        return reb[a, b]
    if rc.setup:
        su = int(round(rc.setup * sc))
        for (a, b) in q:
            obj.append(-su * rebuilt(a, b))
    if rc.dist is not None:
        D = np.asarray(rc.dist, float)
        for (a, b), qv in q.items():
            if depot:                                         # rebuild = via the depot: old body out, new body back
                rb = rebuilt(a, b)
                e0 = np.round(sc * float(rc.d0[a]) * np.asarray(rc.pace[a], float)).astype(np.int64)
                e1 = np.round(sc * float(rc.d0[b]) * np.asarray(rc.pace[b], float)).astype(np.int64)
                Me = int(e0.max() + e1.max())
                if Me:
                    td = m.NewIntVar(0, Me, '')
                    m.Add(td >= sum(int(e0[j]) * yk(a, j) for j in range(nc[a])) + sum(int(e1[j]) * yk(b, j) for j in range(nc[b]))
                          - Me * (1 - rb))
                    obj.append(-td)
            if D[a, b] <= 0:
                continue
            c0 = np.round(sc * D[a, b] * np.asarray(rc.pace[a], float)).astype(np.int64)
            c1 = np.round(sc * D[a, b] * np.asarray(rc.pace[b], float)).astype(np.int64)
            M = int(max(c0.max(), c1.max()))
            tr = m.NewIntVar(0, M, '')
            off = (1 - qv) + (rebuilt(a, b) if depot else 0)  # depot mode: the direct leg only when the body is kept
            m.Add(tr >= sum(int(c0[j]) * yk(a, j) for j in range(nc[a])) - M * off)
            m.Add(tr >= sum(int(c1[j]) * yk(b, j) for j in range(nc[b])) - M * off)
            obj.append(-tr)
    if rc.d0 is not None:
        for k in live:
            cd = np.round(sc * float(rc.d0[k]) * np.asarray(rc.pace[k], float)).astype(np.int64)
            obj += [-int(cd[j]) * yk(k, j) for j in range(nc[k]) if cd[j]]
            Mk = int(cd.max())
            if Mk:                                            # a linked stage-1 robot does not leave the depot again
                rf = m.NewIntVar(0, Mk, '')
                m.Add(rf <= sum(int(cd[j]) * yk(k, j) for j in range(nc[k]))); m.Add(rf <= Mk * inn[k])
                obj.append(rf)
    return obj


def solve_real(tasks, inv, R, first=None, flev=None, body=None, hlev=None, strip=None, known=None, default=NONE,
               rail=0, prop=0, cap=None, kits=None, scenario='pre', peer=True, nl=1, P=P3, time_limit=60.0,
               det_time=None, workers=2, reconf=None, stages=2, hint=None, cuts=True, gval=None):
    """Two-stage optimum with assembly capacity.  first=None switches every capacity constraint off (the abstract
    model).  Per task k and column j: first[k][j] need of the first build and flev[k][j] its lift level; body[k][j]
    hashable body id; hlev[k][j] helper level of the body (-1 none); strip[k][j] (need, level) of taking the
    appendage off, or None.  known: {(k0, j0, k1, j1): (need, level)} of classified rebuild pairs; default: need
    assumed for the others (NONE, or HELP at the top level).  kits: per level dict(bill, need) or None; nl levels.
    reconf: Reconf (kappa, setup, travel); None or Reconf() = the model above, bit-exact.
    stages: 2 = this code; any other S goes to solve_real_S (robots serve up to S tasks).
    cuts: solve_real_S only (redundant per-stage robot and objective cuts); ignored at stages = 2.
    hint: optional [(stage, task, column)] plan given to CP-SAT as a solution hint on the y variables (warm start only;
    SCARCITY amendment 1, F3).  None = no hint (bit-exact with the code before the keyword).
    gval: optional GVal (S2 time-in-g objective); given, the solve goes to solve_real_S (any S, incl. 2).
    Returns dict(value, plan [(stage, task, column)], pairs [(k0, k1)], helpers [per level], status, bound)."""
    if stages != 2 or gval is not None:
        return solve_real_S(tasks, inv, R, stages, first=first, flev=flev, body=body, hlev=hlev, strip=strip,
                            known=known, default=default, rail=rail, prop=prop, cap=cap, kits=kits, scenario=scenario,
                            peer=peer, nl=nl, P=P, time_limit=time_limit, det_time=det_time, workers=workers, reconf=reconf,
                            hint=hint, cuts=cuts, gval=gval)
    from ortools.sat.python import cp_model
    rc = reconf if (reconf is not None and not reconf.is_default()) else None
    sc = _scale(P) * (RES if rc is not None else 1)
    kap = rc.kappa if rc is not None else 1
    att = np.round(attach_cost(P) * kap * sc).astype(np.int64); det = int(round(P.T_DETACH * kap * sc))
    inv = np.asarray(inv).astype(int); K = len(tasks); known = known or {}
    live = [k for k in range(K) if len(tasks[k]['t'])]
    bills = {k: tasks[k]['bill'].astype(int) for k in live}
    nc = {k: len(tasks[k]['t']) for k in live}
    V = _values(tasks, live, sc, bills, att)
    m = cp_model.CpModel()
    y = {(s, k, j): m.NewBoolVar('') for k in live for s in (0, 1) for j in range(nc[k])}
    if not y:
        return dict(value=0.0, plan=[], pairs=[], helpers=[0] * nl, status='optimal', bound=0.0)
    for k in live:      # TODO(REALITY s2): at most one column (one robot) per task
        m.AddAtMostOne([y[s, k, j] for s in (0, 1) for j in range(nc[k])])
    served = {(s, k): sum(y[s, k, j] for j in range(nc[k])) for s in (0, 1) for k in live}
    q = {(a, b): m.NewBoolVar('') for a in live for b in live if a != b}
    out = {a: sum(q[a, b] for b in live if b != a) for a in live}
    inn = {b: sum(q[a, b] for a in live if a != b) for b in live}
    for a in live:
        m.Add(out[a] <= served[0, a]); m.Add(inn[a] <= served[1, a])
    constrained = first is not None
    kits = list(kits) if (constrained and kits) else [None] * nl
    h = [m.NewIntVar(0, max(int(R) - 1, 0) if kits[l] is not None else 0, '') for l in range(nl)]
    kb = [np.zeros(len(TYPES), int) if k is None else np.asarray(k['bill'], int) for k in kits]
    obj = [int(V[k][j]) * y[s, k, j] for (s, k, j) in y]
    if scenario == 'boot':
        obj += [-int(kb[l] @ att) * h[l] for l in range(nl)]
    if rc is not None:
        obj += _reconf_terms(m, rc, tasks, live, nc, lambda k, j: y[0, k, j] + y[1, k, j], q, inn, body, sc)
    mx = {k: bills[k].max(0) for k in live}
    arm = {}
    if constrained:                                           # the part of each body's bill that a strip takes off
        for k in live:                                        # tasks[k]['base'][j]: the bill that stays on the robot
            arm[k] = np.array([bills[k][j] - np.asarray(tasks[k]['base'][j], int) if strip[k][j] is not None
                               else np.zeros(len(TYPES), int) for j in range(nc[k])])
        sA = {a: m.NewBoolVar('') for a in live}
        for a in live:
            m.Add(sA[a] <= served[0, a] - out[a])
            bad = [y[0, a, j] for j in range(nc[a]) if strip[a][j] is None]
            if bad:
                m.Add(sA[a] + sum(bad) <= 1)
    for t in range(len(TYPES)):
        if t == CORE or not (any(mx[k][t] for k in live) or any(b[t] for b in kb)):
            continue
        n0 = {k: sum(int(bills[k][j, t]) * y[0, k, j] for j in range(nc[k]) if bills[k][j, t]) for k in live}
        n1 = {k: sum(int(bills[k][j, t]) * y[1, k, j] for j in range(nc[k]) if bills[k][j, t]) for k in live}
        keep_in = {k: [] for k in live}; hold = []
        for a in live:
            if not mx[a][t]:
                continue
            terms = []
            for b in live:
                ub = int(min(mx[a][t], mx[b][t])) if b != a else 0
                if ub:
                    kp = m.NewIntVar(0, ub, ''); m.Add(kp <= ub * q[a, b])
                    terms.append(kp); keep_in[b].append(kp); obj.append(int(att[t]) * kp)
            M = int(mx[a][t])
            ho = m.NewIntVar(0, M, ''); dd = m.NewIntVar(0, M, '')
            m.Add(ho <= M * (1 - out[a]))
            m.Add(sum(terms) + ho + dd == n0[a])
            obj.append(-det * dd); hold.append(ho)
            if constrained:                                   # an idle robot sheds its whole appendage or nothing
                an = sum(int(arm[a][j, t]) * y[0, a, j] for j in range(nc[a]) if arm[a][j, t])
                m.Add(dd <= M * (sA[a] + out[a]))
                m.Add(dd >= an - M * (1 - sA[a]))
                m.Add(dd <= an + M * out[a])
        for b in live:
            if keep_in[b]:
                m.Add(sum(keep_in[b]) <= n1[b])
        kit_t = sum(int(kb[l][t]) * h[l] for l in range(nl))
        m.Add(sum(n0.values()) + kit_t <= int(inv[t]))
        m.Add(sum(n1.values()) + sum(hold) + kit_t <= int(inv[t]))
    m.Add(sum(served.values()) - sum(q.values()) + sum(h) <= int(R))
    if constrained:
        big = 2 * K + int(R) if cap is None else int(cap)
        top = nl - 1
        N = {}                                               # (window, need, level) -> terms counting such transitions

        def count(w, c, l, term):
            if c != NONE:
                N.setdefault((w, c, int(l)), []).append(term)
        for k in live:
            for c, l in sorted({(int(first[k][j]), int(flev[k][j])) for j in range(nc[k])}):
                if c == NONE:
                    continue
                js = [j for j in range(nc[k]) if first[k][j] == c and flev[k][j] == l]
                count(0, c, l, sum(y[0, k, j] for j in js))
                f = m.NewBoolVar(''); m.Add(f >= sum(y[1, k, j] for j in js) - inn[k]); count(1, c, l, f)   # fresh at stage 1
            for c, l in sorted({strip[k][j] for j in range(nc[k]) if strip[k][j] is not None}):
                if c != NONE:
                    st = m.NewBoolVar('')
                    m.Add(st >= sA[k] + sum(y[0, k, j] for j in range(nc[k]) if strip[k][j] == (c, l)) - 1); count(1, c, l, st)
        g = {}

        def gvar(a, b, c, l):
            if (a, b, c, l) not in g:
                g[a, b, c, l] = m.NewBoolVar(''); count(1, c, l, g[a, b, c, l])
            return g[a, b, c, l]
        exempt = {}
        for (a, j0, b, j1), (c, l) in known.items():
            if c != NONE:
                m.Add(gvar(a, b, c, l) >= y[0, a, j0] + y[1, b, j1] + q[a, b] - 2)
            if default == HELP and (c, l) != (HELP, top):
                z = m.NewBoolVar(''); m.Add(z <= y[0, a, j0]); m.Add(z <= y[1, b, j1]); exempt.setdefault((a, b), []).append(z)
        if default == HELP:
            for a, b in q:
                for bd in set(body[a]) & set(body[b]):           # the robot keeps its body: no transition
                    z = m.NewBoolVar('')
                    m.Add(z <= sum(y[0, a, j] for j in range(nc[a]) if body[a][j] == bd))
                    m.Add(z <= sum(y[1, b, j] for j in range(nc[b]) if body[b][j] == bd))
                    exempt.setdefault((a, b), []).append(z)
                m.Add(gvar(a, b, HELP, top) >= q[a, b] - sum(exempt.get((a, b), [])))
        peers = {l: [] for l in range(nl)}
        if peer:
            for a in live:
                if max(hlev[a]) < 0:
                    continue
                p = m.NewBoolVar(''); m.Add(p <= served[0, a] - out[a]); m.Add(p + sA[a] <= 1)
                for l in range(nl):
                    js = [j for j in range(nc[a]) if hlev[a][j] >= l]
                    if js:
                        pl = m.NewBoolVar(''); m.Add(pl <= p); m.Add(pl <= sum(y[0, a, j] for j in js)); peers[l].append(pl)
        for w in (0, 1):
            use = dict(prop=[], rail=[]); helped = {l: [] for l in range(nl)}
            for (ww, c, l), terms in N.items():
                if ww != w:
                    continue
                u = {o: m.NewIntVar(0, 2 * K, '') for o in OPTIONS[c]}
                m.Add(sum(u.values()) == sum(terms))
                for o, var in u.items():
                    if o == 'help':
                        helped[l].append(var)
                    else:
                        for res in (('prop', 'rail') if o == 'both' else (o,)):
                            use[res].append(var)
            if w == 0 and scenario == 'boot':                 # a helper's own first build: fixtures only
                for l in range(nl):
                    need = kits[l]['need'] if kits[l] is not None else NONE
                    if need == EITHER:
                        e = m.NewIntVar(0, int(R), ''); use['prop'].append(e); use['rail'].append(h[l] - e); m.Add(e <= h[l])
                    else:
                        for res in FIXTURE[need]:
                            use[res].append(h[l])
            m.Add(sum(use['prop']) <= big * int(prop)); m.Add(sum(use['rail']) <= big * int(rail))
            serves = 0 if (w == 0 and scenario == 'boot' and cap is not None) else 1
            for l in range(nl):                               # helpers of level >= l cover transitions of level >= l
                m.Add(sum(v for ll in range(l, nl) for v in helped[ll])
                      <= big * (serves * sum(h[l:]) + (sum(peers[l]) if w else 0)))
    if hint is not None:                                      # warm start (SCARCITY amendment 1): y only
        hs = {tuple(map(int, x)) for x in hint}
        for key, var in y.items():
            m.AddHint(var, int(key in hs))
    m.Maximize(sum(obj))
    sol = _solver()
    sol.parameters.max_time_in_seconds = time_limit
    if det_time:
        sol.parameters.max_deterministic_time = det_time
    sol.parameters.num_workers = workers
    st = sol.Solve(m)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return dict(value=0.0, plan=[], pairs=[], helpers=[0] * nl, status='none', bound=float('inf'))
    return dict(value=sol.ObjectiveValue() / sc, plan=[key for key, var in y.items() if sol.Value(var)],
                pairs=[key for key, var in q.items() if sol.Value(var)], helpers=[int(sol.Value(v)) for v in h],
                status='optimal' if st == cp_model.OPTIMAL else 'feasible', bound=sol.BestObjectiveBound() / sc)


def solve_real_S(tasks, inv, R, S, first=None, flev=None, body=None, hlev=None, strip=None, known=None, default=NONE,
                 rail=0, prop=0, cap=None, kits=None, scenario='pre', peer=True, nl=1, P=P3, time_limit=60.0,
                 det_time=None, workers=2, reconf=None, hint=None, cuts=True, gval=None):
    """solve_real over S >= 1 stages (RECONF): a robot serves a run of consecutive stages (one task per stage) and is
    rebuilt in the window before each; links q[s, a, b] join task a at stage s to task b at stage s + 1.  Window 0 =
    first builds before stage 0; window w >= 1 = rebuilds into stage w, first builds of robots first used at stage w,
    and strips of robots whose last task was at stage w - 1.  A robot that has finished keeps its body (counted in the
    stock of every later stage; it helps as a peer in every later window) or strips its whole appendage in the window
    after its last task.  Robots = sum served - links + helpers <= R (a robot does not idle between two of its tasks:
    model definition).  Inputs and charges as solve_real (rebuild pairs `known` are keyed by task pair, any stage).
    S = 2 has the same optimum as solve_real (tests); solve_real itself stays the 2-stage reference code.
    gval (S2): GVal = time-in-g objective (sum of V, linear-seconds terms off; see GVal); returns also 'g' (per value
    task: value, served, step completion times) and 'value' = sum of V in credit units.  rc.window (any objective) caps
    the swaps of every link.  None / Reconf() = the code below, bit-exact.
    Returns solve_real's dict; pairs = [(a, b)] task pairs, links = [(s, a, b)]."""
    from ortools.sat.python import cp_model
    rc = reconf if (reconf is not None and not reconf.is_default()) else None
    sc = _scale(P) * (RES if rc is not None else 1)
    kap = rc.kappa if rc is not None else 1
    att = np.round(attach_cost(P) * kap * sc).astype(np.int64); det = int(round(P.T_DETACH * kap * sc))
    inv = np.asarray(inv).astype(int); K = len(tasks); known = known or {}
    St = range(S)
    live = [k for k in range(K) if len(tasks[k]['t'])]
    bills = {k: tasks[k]['bill'].astype(int) for k in live}
    nc = {k: len(tasks[k]['t']) for k in live}
    V = None if gval is not None else _values(tasks, live, sc, bills, att)     # the time-in-g objective has no V
    m = cp_model.CpModel()
    y = {(s, k, j): m.NewBoolVar('') for k in live for s in St for j in range(nc[k])}
    if not y:
        return dict(value=0.0, plan=[], pairs=[], links=[], helpers=[0] * nl, status='optimal', bound=0.0)
    for k in live:      # TODO(REALITY s2): at most one column (one robot) per task
        m.AddAtMostOne([y[s, k, j] for s in St for j in range(nc[k])])
    yk = lambda k, j: sum(y[s, k, j] for s in St)
    served = {(s, k): sum(y[s, k, j] for j in range(nc[k])) for s in St for k in live}
    sv = {k: sum(served[s, k] for s in St) for k in live}
    E = {(k, w): sum(served[s, k] for s in range(w)) for k in live for w in St}       # k was served before stage w
    ql = {(s, a, b): m.NewBoolVar('') for s in range(S - 1) for a in live for b in live if a != b}
    Q = {(a, b): sum(ql[s, a, b] for s in range(S - 1)) for a in live for b in live if a != b}
    for s in range(S - 1):
        for a in live:
            m.Add(sum(ql[s, a, b] for b in live if b != a) <= served[s, a])
            m.Add(sum(ql[s, b, a] for b in live if b != a) <= served[s + 1, a])
    out = {a: sum(Q[a, b] for b in live if b != a) for a in live}
    inn = {b: sum(Q[a, b] for a in live if a != b) for b in live}
    qin = {(w, b): sum(ql[w - 1, a, b] for a in live if a != b) for w in range(1, S) for b in live}
    constrained = first is not None
    kits = list(kits) if (constrained and kits) else [None] * nl
    h = [m.NewIntVar(0, max(int(R) - 1, 0) if kits[l] is not None else 0, '') for l in range(nl)]
    kb = [np.zeros(len(TYPES), int) if k is None else np.asarray(k['bill'], int) for k in kits]
    G = gval is not None
    obj = [] if G else [int(V[k][j]) * y[s, k, j] for (s, k, j) in y]
    if scenario == 'boot' and not G:
        obj += [-int(kb[l] @ att) * h[l] for l in range(nl)]
    if rc is not None and not G:
        obj += _reconf_terms(m, rc, tasks, live, nc, yk, Q, inn, body, sc)
    if body is None:
        body = [list(zip(map(int, c['a']), map(int, c['b']))) if len(c['t']) else [] for c in tasks]
    gh = None
    if G:
        g_obj, gh = _g_terms(m, gval, rc, tasks, live, nc, y, St, Q, inn, body)
        obj += g_obj
    elif rc is not None and rc.window is not None:
        _window_terms(m, rc, tasks, live, nc, yk, Q, body)
    occ = {}                                                  # MT-E: field modules left for the whole mission
    if G:
        for e, X in gval.occupy:
            if e in nc:
                X = np.asarray(X, int)
                for t in np.flatnonzero(X.any(0)):
                    occ.setdefault(int(t), []).extend(int(X[j, t]) * yk(e, j) for j in range(nc[e]) if X[j, t])
    mx = {k: bills[k].max(0) for k in live}
    arm = {}
    if constrained:
        for k in live:
            arm[k] = np.array([bills[k][j] - np.asarray(tasks[k]['base'][j], int) if strip[k][j] is not None
                               else np.zeros(len(TYPES), int) for j in range(nc[k])])
        sA = {a: m.NewBoolVar('') for a in live}
        for a in live:                                        # a strip needs a window after the robot's last task
            m.Add(sA[a] <= sum(served[s, a] for s in range(S - 1)) - out[a])
            bad = [yk(a, j) for j in range(nc[a]) if strip[a][j] is None]
            if bad:
                m.Add(sA[a] + sum(bad) <= 1)
    for t in range(len(TYPES)):
        if t == CORE or not (any(mx[k][t] for k in live) or any(b[t] for b in kb) or t in occ):
            continue
        ns = {(s, k): sum(int(bills[k][j, t]) * y[s, k, j] for j in range(nc[k]) if bills[k][j, t]) for s in St for k in live}
        n = {k: sum(ns[s, k] for s in St) for k in live}
        keep_in = {k: [] for k in live}; hold = {s: [] for s in St}
        for a in live:
            if not mx[a][t]:
                continue
            terms = []
            for b in live:
                ub = int(min(mx[a][t], mx[b][t])) if b != a else 0
                if ub:
                    kp = m.NewIntVar(0, ub, ''); m.Add(kp <= ub * Q[a, b])
                    terms.append(kp); keep_in[b].append(kp)
                    if not G:
                        obj.append(int(att[t]) * kp)
            M = int(mx[a][t])
            ho = m.NewIntVar(0, M, ''); dd = m.NewIntVar(0, M, '')
            m.Add(ho <= M * (1 - out[a]))
            m.Add(sum(terms) + ho + dd == n[a])
            if not G:
                obj.append(-det * dd)
            for w in range(1, S):                             # held from the stage after the robot's last task on
                hs = m.NewIntVar(0, M, ''); m.Add(hs >= ho - M * (1 - E[a, w])); hold[w].append(hs)
            if constrained:
                an = sum(int(arm[a][j, t]) * yk(a, j) for j in range(nc[a]) if arm[a][j, t])
                m.Add(dd <= M * (sA[a] + out[a]))
                m.Add(dd >= an - M * (1 - sA[a]))
                m.Add(dd <= an + M * out[a])
        for b in live:
            if keep_in[b]:
                m.Add(sum(keep_in[b]) <= n[b])
        kit_t = sum(int(kb[l][t]) * h[l] for l in range(nl))
        for s in St:
            if t in occ:
                m.Add(sum(ns[s, k] for k in live) + sum(hold[s]) + kit_t + sum(occ[t]) <= int(inv[t]))
            else:
                m.Add(sum(ns[s, k] for k in live) + sum(hold[s]) + kit_t <= int(inv[t]))
    m.Add(sum(sv.values()) - sum(Q.values()) + sum(h) <= int(R))
    if cuts and not G:                                                # redundant: at most R - helpers robots work at a stage
        for s in St:
            m.Add(sum(served[s, k] for k in live) + sum(h) <= int(R))
    if cap is None and S > 2 and SYM_S:                       # no idle stage before a working one: an empty stage s
        for s in range(1, S):                                 # splits the plan and can be cut out (no window cap)
            m.Add(sum(served[s, k] for k in live) <= len(live) * sum(served[s - 1, k] for k in live))
    if constrained:
        big = S * K + int(R) if cap is None else int(cap)
        top = nl - 1
        N = {}

        def count(w, c, l, term):
            if c != NONE:
                N.setdefault((w, c, int(l)), []).append(term)
        for k in live:
            for c, l in sorted({(int(first[k][j]), int(flev[k][j])) for j in range(nc[k])}):
                if c == NONE:
                    continue
                js = [j for j in range(nc[k]) if first[k][j] == c and flev[k][j] == l]
                count(0, c, l, sum(y[0, k, j] for j in js))
                for w in range(1, S):
                    f = m.NewBoolVar(''); m.Add(f >= sum(y[w, k, j] for j in js) - qin[w, k]); count(w, c, l, f)
            for c, l in sorted({strip[k][j] for j in range(nc[k]) if strip[k][j] is not None}):
                if c != NONE:
                    for w in range(1, S):
                        st = m.NewBoolVar('')
                        m.Add(st >= sA[k] + sum(y[w - 1, k, j] for j in range(nc[k]) if strip[k][j] == (c, l)) - 1)
                        count(w, c, l, st)
        g = {}

        def gvar(w, a, b, c, l):
            if (w, a, b, c, l) not in g:
                g[w, a, b, c, l] = m.NewBoolVar(''); count(w, c, l, g[w, a, b, c, l])
            return g[w, a, b, c, l]
        exempt = {}
        for (a, j0, b, j1), (c, l) in known.items():
            if c != NONE:
                for w in range(1, S):
                    m.Add(gvar(w, a, b, c, l) >= y[w - 1, a, j0] + y[w, b, j1] + ql[w - 1, a, b] - 2)
            if default == HELP and (c, l) != (HELP, top):
                z = m.NewBoolVar(''); m.Add(z <= yk(a, j0)); m.Add(z <= yk(b, j1)); exempt.setdefault((a, b), []).append(z)
        if default == HELP:
            for a, b in Q:
                for bd in set(body[a]) & set(body[b]):
                    z = m.NewBoolVar('')
                    m.Add(z <= sum(yk(a, j) for j in range(nc[a]) if body[a][j] == bd))
                    m.Add(z <= sum(yk(b, j) for j in range(nc[b]) if body[b][j] == bd))
                    exempt.setdefault((a, b), []).append(z)
                for w in range(1, S):
                    m.Add(gvar(w, a, b, HELP, top) >= ql[w - 1, a, b] - sum(exempt.get((a, b), [])))
        peers = {(w, l): [] for w in St for l in range(nl)}
        if peer:
            for a in live:
                if max(hlev[a]) < 0:
                    continue
                p = m.NewBoolVar(''); m.Add(p <= sv[a] - out[a]); m.Add(p + sA[a] <= 1)
                for l in range(nl):
                    js = [j for j in range(nc[a]) if hlev[a][j] >= l]
                    if js:
                        pl = m.NewBoolVar(''); m.Add(pl <= p); m.Add(pl <= sum(yk(a, j) for j in js))
                        for w in range(1, S):                 # available once its last task is done
                            pw = m.NewBoolVar(''); m.Add(pw <= pl); m.Add(pw <= E[a, w]); peers[w, l].append(pw)
        for w in St:
            use = dict(prop=[], rail=[]); helped = {l: [] for l in range(nl)}
            for (ww, c, l), terms in N.items():
                if ww != w:
                    continue
                u = {o: m.NewIntVar(0, 2 * K, '') for o in OPTIONS[c]}
                m.Add(sum(u.values()) == sum(terms))
                for o, var in u.items():
                    if o == 'help':
                        helped[l].append(var)
                    else:
                        for res in (('prop', 'rail') if o == 'both' else (o,)):
                            use[res].append(var)
            if w == 0 and scenario == 'boot':
                for l in range(nl):
                    need = kits[l]['need'] if kits[l] is not None else NONE
                    if need == EITHER:
                        e = m.NewIntVar(0, int(R), ''); use['prop'].append(e); use['rail'].append(h[l] - e); m.Add(e <= h[l])
                    else:
                        for res in FIXTURE[need]:
                            use[res].append(h[l])
            m.Add(sum(use['prop']) <= big * int(prop)); m.Add(sum(use['rail']) <= big * int(rail))
            serves = 0 if (w == 0 and scenario == 'boot' and cap is not None) else 1
            for l in range(nl):
                m.Add(sum(v for ll in range(l, nl) for v in helped[ll])
                      <= big * (serves * sum(h[l:]) + sum(peers[w, l])))
    if cuts and not G:                                                # redundant: a served task nets at most its value
        cmax = {k: int(np.round(sc * column_value(tasks[k])).astype(np.int64).max()) for k in live}
        m.Add(sum(obj) <= sum(max(cmax[k], 0) * sv[k] for k in live))   # (refunds never exceed the task's own build)
    if hint is not None:                                      # warm start (SCARCITY amendment 1): y only
        hs = {tuple(map(int, x)) for x in hint}
        for key, var in y.items():
            m.AddHint(var, int(key in hs))
    m.Maximize(sum(obj))
    sol = _solver()
    sol.parameters.max_time_in_seconds = time_limit
    if det_time:
        sol.parameters.max_deterministic_time = det_time
    sol.parameters.num_workers = workers
    st = sol.Solve(m)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return dict(value=0.0, plan=[], pairs=[], links=[], helpers=[0] * nl, status='none', bound=float('inf'))
    links = [key for key, var in ql.items() if sol.Value(var)]
    out = dict(value=sol.ObjectiveValue() / sc, plan=[key for key, var in y.items() if sol.Value(var)],
               pairs=[(a, b) for _, a, b in links], links=links, helpers=[int(sol.Value(v)) for v in h],
               status='optimal' if st == cp_model.OPTIMAL else 'feasible', bound=sol.BestObjectiveBound() / sc)
    if G:                                                     # value / bound in credit units (bound: tie-break rounded up)
        out['g'] = _g_readout(sol, gh, gval)
        # objective = TIE_W x sum(u) - modules (modules < TIE_W): sum(u) <= floor((bound + TIE_W - 1) / TIE_W)
        out['value'] = sum(out['g']['u'])
        out['bound'] = float(np.floor((sol.BestObjectiveBound() + TIE_W - 1) / TIE_W + 1e-9)) / VRES
        out['objective'] = sol.ObjectiveValue()
    return out


def _most_valuable(c, P, kap, n):
    """Indices of the n most valuable columns of c (value - kappa x build charge; the time-in-g objective, which has
    no column value, orders by busy time + build charge as before)."""
    if not len(c['t']):
        return np.zeros(0, int)
    cost = c['bill'].astype(float) @ (attach_cost(P) * kap)
    key = -(column_value(c) - cost) if 'v' in c else np.asarray(c['t'], float) + cost
    return np.argsort(key, kind='stable')[:n]


def realizable_optimum(asm, tasks, inv, R, rail=1, prop=0, cap=None, scenario='pre', helpers=True, peer=True, known=None,
                       max_iter=60, row_cap=150, P=P3, lazy=None, budget=600.0, floor=None, **kw):
    """Lazy pair classification around solve_real.  known is updated in place (share it between depot settings).
    Each round classifies the rebuild pairs the relaxation used and, for each, the same source body against the
    row_cap most valuable columns of the target task and the reverse.  It stops when the relaxation uses only
    classified pairs, or when a solve with every unknown pair set to HELP (tried at rounds 1, 2, 4, ...) reaches the
    relaxation's value.  Returns dict(lo, hi, exact, helpers, kits, iters, plan, pairs, status): lo <= optimum <= hi.
    lazy: None = 'v1' (this loop) at stages = 2 and 'v2' (_lazy_v2: continues on unproven solves, bound bookkeeping,
    warm starts; budget = total deterministic seconds, floor = a known realizable plan) at any other stages."""
    if (lazy or ('v1' if kw.get('stages', 2) == 2 else 'v2')) == 'v2':
        return _lazy_v2(asm, tasks, inv, R, rail=rail, prop=prop, cap=cap, scenario=scenario, helpers=helpers, peer=peer,
                        known=known, max_iter=max_iter, row_cap=row_cap, P=P, budget=budget, floor=floor, **kw)
    known = {} if known is None else known
    nl = len(asm.levels)
    tasks = [dict(c, base=asm.L.bbill[np.asarray(c['b'], int)].astype(int)) if len(c['t']) else c for c in tasks]
    fl = [asm.first(c) for c in tasks]
    body = [list(zip(map(int, c['a']), map(int, c['b']))) for c in tasks]
    kits = asm.kits(inv, scenario, rail, prop) if helpers else [None] * nl
    args = dict(first=[x[0] for x in fl], flev=[x[1] for x in fl], body=body, hlev=[asm.helper_level(c) for c in tasks],
                strip=[asm.strip(c) for c in tasks], known=known, rail=rail, prop=prop, cap=cap, kits=kits,
                scenario=scenario, peer=peer, nl=nl, P=P, **kw)
    kap = kw['reconf'].kappa if kw.get('reconf') is not None else 1.0
    top = [_most_valuable(c, P, kap, row_cap) for c in tasks]
    kb = [None if k is None else k['body'] for k in kits]

    def classify(a, j0, b, j1):
        if (a, j0, b, j1) not in known and body[a][j0] != body[b][j1]:
            known[a, j0, b, j1] = asm.need(body[a][j0], body[b][j1])
    hi = float('inf'); lo = None; it = 0
    for it in range(1, max_iter + 1):
        res = solve_real(tasks, inv, R, default=NONE, **args)
        hi = min(hi, res['bound'])
        if res['status'] != 'optimal':
            break
        col = {k: j for s, k, j in res['plan']}                # a task is served at one stage at most
        new = [(a, col[a], b, col[b]) for a, b in res['pairs'] if (a, col[a], b, col[b]) not in known
               and body[a][col[a]] != body[b][col[b]]]
        for a, j0, b, j1 in new:
            classify(a, j0, b, j1)
        if all(known[key][0] == NONE for key in new):         # the relaxation's assumptions hold for its own solution
            out = dict(lo=hi, hi=hi, exact=True, helpers=res['helpers'], kits=kb, iters=it, plan=res['plan'],
                       pairs=res['pairs'], status='optimal')
            if 'g' in res:                                      # time-in-g: lo = the solution's own value
                out.update(lo=res['value'], g=res['g'])
            return out
        for a, j0, b, j1 in new:
            for j in top[b]:
                classify(a, j0, b, int(j))
            for j in top[a]:
                classify(a, int(j), b, j1)
        if it & (it - 1) == 0:
            lo = solve_real(tasks, inv, R, default=HELP, **args)
            if lo['status'] == 'optimal' and lo['value'] >= hi - 1e-6:
                break
    if lo is None or it & (it - 1):
        lo = solve_real(tasks, inv, R, default=HELP, **args)
    out = dict(lo=lo['value'], hi=max(hi, lo['value']), exact=lo['status'] == 'optimal' and lo['value'] >= hi - 1e-6,
               helpers=lo['helpers'], kits=kb, iters=it, plan=lo['plan'], pairs=lo['pairs'], status=lo['status'])
    if 'g' in lo:
        out['g'] = lo['g']
    return out




def chain_bound(tasks, inv, R, S, P=P3, reconf=None, det_time=60.0, workers=2, hint=None):
    """Upper bound on the S-stage optimum (RECONF v2): the abstract S-stage model with the stages and the per-stage
    stock dropped.  A plan is a set of robot chains (paths over tasks: in/out degree <= 1, acyclic by order variables,
    at most S tasks each), robots = served - links <= R; every charge of solve_real_S is kept (build, kept-part
    refunds per type, detach, Reconf setup and travel).  Every realizable S-stage plan is feasible here at the same
    value, so the CP-SAT bound is valid.  Returns dict(bound, value, status)."""
    from ortools.sat.python import cp_model
    rc = reconf if (reconf is not None and not reconf.is_default()) else None
    sc = _scale(P) * (RES if rc is not None else 1)
    kap = rc.kappa if rc is not None else 1
    att = np.round(attach_cost(P) * kap * sc).astype(np.int64); det = int(round(P.T_DETACH * kap * sc))
    live = [k for k in range(len(tasks)) if len(tasks[k]['t'])]
    if not live:
        return dict(bound=0.0, value=0.0, status='optimal')
    bills = {k: tasks[k]['bill'].astype(int) for k in live}; nc = {k: len(tasks[k]['t']) for k in live}
    V = _values(tasks, live, sc, bills, att)
    m = cp_model.CpModel()
    y = {(k, j): m.NewBoolVar('') for k in live for j in range(nc[k])}
    for k in live:      # TODO(REALITY s2): at most one column (one robot) per task
        m.AddAtMostOne([y[k, j] for j in range(nc[k])])
    yk = lambda k, j: y[k, j]
    sv = {k: sum(y[k, j] for j in range(nc[k])) for k in live}
    Q = {(a, b): m.NewBoolVar('') for a in live for b in live if a != b}
    out = {a: sum(Q[a, b] for b in live if b != a) for a in live}
    inn = {b: sum(Q[a, b] for a in live if a != b) for b in live}
    u = {k: m.NewIntVar(0, max(S - 1, 0), '') for k in live}  # position in the chain: acyclic, length <= S
    for a in live:
        m.Add(out[a] <= sv[a]); m.Add(inn[a] <= sv[a])
    for (a, b), qv in Q.items():
        m.Add(u[b] >= u[a] + 1).OnlyEnforceIf(qv)
    m.Add(sum(sv.values()) - sum(Q.values()) <= int(R))
    obj = [int(V[k][j]) * y[k, j] for (k, j) in y]
    if rc is not None:
        body = [list(zip(map(int, c['a']), map(int, c['b']))) if len(c['t']) else [] for c in tasks]
        obj += _reconf_terms(m, rc, tasks, live, nc, yk, Q, inn, body, sc)
    mx = {k: bills[k].max(0) for k in live}
    for t in range(len(TYPES)):
        if t == CORE or not any(mx[k][t] for k in live):
            continue
        n = {k: sum(int(bills[k][j, t]) * y[k, j] for j in range(nc[k]) if bills[k][j, t]) for k in live}
        keep_in = {k: [] for k in live}
        for a in live:
            if not mx[a][t]:
                continue
            terms = []
            for b in live:
                ub = int(min(mx[a][t], mx[b][t])) if b != a else 0
                if ub:
                    kp = m.NewIntVar(0, ub, ''); m.Add(kp <= ub * Q[a, b]); m.Add(kp <= n[a])
                    terms.append(kp); keep_in[b].append(kp); obj.append(int(att[t]) * kp)
            M = int(mx[a][t]); dd = m.NewIntVar(0, M, '')
            m.Add(dd >= n[a] - sum(terms) - M * (1 - out[a]))     # a linked robot sheds what it does not keep
            obj.append(-det * dd)
        for b in live:
            if keep_in[b]:
                m.Add(sum(keep_in[b]) <= n[b])
    m.Maximize(sum(obj))
    if hint is not None:
        hs = {(int(k), int(j)) for _, k, j in hint}
        for key, var in y.items():
            m.AddHint(var, int(key in hs))
    sol = _solver()
    sol.parameters.max_deterministic_time = det_time; sol.parameters.num_workers = workers
    st = sol.Solve(m)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return dict(bound=float('inf'), value=0.0, status='none')
    return dict(bound=sol.BestObjectiveBound() / sc, value=sol.ObjectiveValue() / sc,
                status='optimal' if st == cp_model.OPTIMAL else 'feasible')


def path_bound(tasks, R, S, P=P3, reconf=None):
    """Upper bound on the S-stage optimum (RECONF v2), cheap and exact to solve.  Each task gets the best value it
    could have as the first task of a robot (f[b] = max_j v_j - kappa build - depot leg) or right after task a
    on the same robot (g[a,b] = max over columns j1 of b and j0 of a of v_j1 - the exact transition charge
    j0 -> j1: kappa (attach of the parts j1 adds + detach of the parts j0 sheds) + setup if the body changes + the
    travel leg), choosing j0 per link independently of a's own column (a relaxation).  Then the best set of at most R
    chains of at most S tasks (acyclic, in/out degree <= 1) over these values, solved exactly.  Stock, assembly
    capacity and helpers are dropped; every other charge of solve_real_S is a lower bound here, so the value is valid.
    Returns dict(bound, status)."""
    from ortools.sat.python import cp_model
    rc = reconf if (reconf is not None and not reconf.is_default()) else None
    kap = rc.kappa if rc is not None else 1.0
    att = attach_cost(P) * kap; det = P.T_DETACH * kap
    nocore = np.arange(len(TYPES)) != CORE
    live = [k for k in range(len(tasks)) if len(tasks[k]['t'])]
    if not live:
        return dict(bound=0.0, status='optimal')
    val = {k: column_value(tasks[k]) for k in live}
    bill = {k: np.asarray(tasks[k]['bill'], float)[:, nocore] for k in live}
    a_, d_ = att[nocore], det
    pace = {k: (np.asarray(rc.pace[k], float) if (rc is not None and rc.pace is not None) else None) for k in live}
    f = {}
    for k in live:
        v = val[k] - bill[k] @ a_
        if rc is not None and rc.d0 is not None:
            v = v - float(rc.d0[k]) * pace[k]
        f[k] = float(v.max())
    g = {}
    for a in live:
        ba = np.asarray(tasks[a]['a']); bb = np.asarray(tasks[a]['b'])
        for b in live:
            if a == b:
                continue
            best = -np.inf
            for c0 in range(0, len(val[b]), 256):              # chunks of b's columns x all of a's columns
                j1 = slice(c0, c0 + 256)
                dlt = bill[b][None, j1, :] - bill[a][:, None, :]
                cost = np.clip(dlt, 0, None) @ a_ + d_ * np.clip(-dlt, 0, None).sum(2)      # [a col, b col]
                same = (ba[:, None] == np.asarray(tasks[b]['a'])[None, j1]) & (bb[:, None] == np.asarray(tasks[b]['b'])[None, j1])
                if rc is not None:
                    cost = cost + rc.setup * ~same
                    if rc.dist is not None:
                        leg = float(rc.dist[a][b]) * np.maximum(pace[a][:, None], pace[b][None, j1])
                        if rc.rebuild_at == 'depot':
                            dep = float(rc.d0[a]) * pace[a][:, None] + float(rc.d0[b]) * pace[b][None, j1]
                            leg = np.where(same, leg, dep)
                        cost = cost + leg
                best = max(best, float((val[b][None, j1] - cost).max()))
            g[a, b] = best
    m = cp_model.CpModel(); SC = 1000
    fs = {k: m.NewBoolVar('') for k in live}
    q = {(a, b): m.NewBoolVar('') for a in live for b in live if a != b}
    u = {k: m.NewIntVar(0, max(S - 1, 0), '') for k in live}
    for k in live:
        inn = sum(q[a, k] for a in live if a != k)
        m.Add(fs[k] + inn <= 1)
        m.Add(sum(q[k, b] for b in live if b != k) <= fs[k] + inn)      # only a served task has a successor
        m.Add(sum(q[k, b] for b in live if b != k) <= 1)
    for (a, b), qv in q.items():
        m.Add(u[b] >= u[a] + 1).OnlyEnforceIf(qv)
    m.Add(sum(fs.values()) <= int(R))
    m.Maximize(sum(int(np.floor(SC * f[k])) * fs[k] for k in live) + sum(int(np.floor(SC * g[k])) * v for k, v in q.items()))
    sol = _solver(); sol.parameters.num_workers = 2; sol.parameters.max_time_in_seconds = 60
    st = sol.Solve(m)
    if st != cp_model.OPTIMAL:
        return dict(bound=float('inf'), status='none')
    return dict(bound=(sol.ObjectiveValue() + len(live) + 1) / SC + 1e-9, status='optimal')

def _lazy_v2(asm, tasks, inv, R, rail=1, prop=0, cap=None, scenario='pre', helpers=True, peer=True, known=None,
             max_iter=60, row_cap=150, P=P3, budget=600.0, floor=None, warm_s2=True, det_time=20.0, abstract_det=60.0,
             chain_det=0.0, lo_cols=60, lo_det=60.0, **kw):
    """realizable_optimum for S stages (RECONF v2).  Bounds:
      hi  min over rounds of the relaxation's CP-SAT bound (unknown rebuild pairs free: a relaxation of the true
          model, so any of its bounds is valid, proven or not), capped by sum_k max(0, max_j v_kj);
      lo  best value of a plan known to be realizable: a relaxation incumbent whose rebuild pairs are all classified
          (every need it uses was enforced), a solve with unknown pairs at HELP-top (conservative), the floor, and
          with warm_s2 the stages = 2 optimum (an S = 2 plan is an S-stage plan with stages 2.. empty), and a
          solve with unknown pairs at HELP-top over the lo_cols most valuable columns of each task (a column subset);
      hi  also the CP-SAT bound of the abstract S-stage model (first=None: no capacity rule; every realizable plan is
          feasible in it at no higher value), solved once for abstract_det deterministic seconds, and of
          chain_bound (robot chains without stages or stock, every charge kept), chain_det seconds (off by default:
          its LP is the trivial cap at real column counts), and path_bound (always; milliseconds).
    Rounds go on after unproven solves: the incumbent's pairs are classified as in v1; a round that classifies
    nothing doubles the relaxation's deterministic time (it resumes from a hint of its incumbent).  Stops at
    lo >= hi - 1e-6 (exact), at max_iter, or when the deterministic seconds spent reach `budget`.
    Returns realizable_optimum's dict plus spent (det seconds requested), cls_s (pair classification cpu s)."""
    import time
    kw.pop('hint', None)                                     # v2 sets its own warm starts
    known = {} if known is None else known
    S = kw.get('stages', 2)
    nl = len(asm.levels)
    raw = tasks
    tasks = [dict(c, base=asm.L.bbill[np.asarray(c['b'], int)].astype(int)) if len(c['t']) else c for c in tasks]
    fl = [asm.first(c) for c in tasks]
    body = [list(zip(map(int, c['a']), map(int, c['b']))) for c in tasks]
    kits = asm.kits(inv, scenario, rail, prop) if helpers else [None] * nl
    args = dict(first=[x[0] for x in fl], flev=[x[1] for x in fl], body=body, hlev=[asm.helper_level(c) for c in tasks],
                strip=[asm.strip(c) for c in tasks], known=known, rail=rail, prop=prop, cap=cap, kits=kits,
                scenario=scenario, peer=peer, nl=nl, P=P, **kw)
    kap = kw['reconf'].kappa if kw.get('reconf') is not None else 1.0
    top = [_most_valuable(c, P, kap, row_cap) for c in tasks]
    kb = [None if k is None else k['body'] for k in kits]
    hi = float(sum(max(0.0, float(column_value(c).max())) for c in tasks if len(c['t'])))
    best = dict(value=0.0, plan=[], pairs=[], helpers=[0] * nl)    # serving nothing is always realizable
    spent = 0.0; cls = 0.0

    def offer(r):
        if r is not None and r.get('status') in ('optimal', 'feasible') and r['value'] > best['value'] + 1e-9:
            best.update(value=r['value'], plan=list(r['plan']), pairs=list(r['pairs']), helpers=list(r['helpers']))
    if floor is not None:
        offer(dict(floor, status='feasible'))
    if warm_s2 and S > 2:
        kw2 = {k: v for k, v in kw.items() if k != 'stages'}
        r2 = realizable_optimum(asm, raw, inv, R, rail=rail, prop=prop, cap=cap, scenario=scenario, helpers=helpers,
                                peer=peer, known=known, max_iter=40, row_cap=row_cap, P=P, lazy='v1', det_time=det_time,
                                stages=2, **kw2)
        spent += det_time * r2['iters']                       # approximate: one relaxation per round
        offer(dict(value=r2['lo'], plan=r2['plan'], pairs=r2['pairs'], helpers=r2['helpers'], status='feasible'))

    if best['value'] < hi - 1e-6:                             # best chains over per-link optimistic values
        hi = min(hi, path_bound(raw, R, S, P=P, reconf=kw.get('reconf'))['bound'])
    if chain_det and best['value'] < hi - 1e-6:               # chains without stages / stock bound J from above
        d = min(float(chain_det), max(budget - spent, 1.0))
        cb = chain_bound(raw, inv, R, S, P=P, reconf=kw.get('reconf'), det_time=d, hint=best['plan'] or None)
        spent += d
        hi = min(hi, cb['bound'])
    if abstract_det and best['value'] < hi - 1e-6:            # the abstract model (no capacity) bounds J from above
        d = min(float(abstract_det), max(budget - spent, 1.0))
        ab = solve_real(raw, inv, R, det_time=d, hint=best['plan'] or None,
                        **{k: v for k, v in kw.items() if k not in ('first', 'known')})
        spent += d
        if ab['status'] != 'none':
            hi = min(hi, ab['bound'])

    if lo_cols and best['value'] < hi - 1e-6:                 # a realizable plan over the top columns of each task
        rcx = kw.get('reconf')
        idx = []
        for k, c in enumerate(tasks):
            if not len(c['t']):
                idx.append(np.zeros(0, int)); continue
            v = column_value(c) - c['bill'].astype(float) @ (attach_cost(P) * kap)
            if rcx is not None and rcx.d0 is not None and rcx.pace is not None:
                v = v - float(rcx.d0[k]) * np.asarray(rcx.pace[k], float)
            idx.append(np.sort(np.argsort(-v, kind='stable')[:lo_cols]))
        pos = [{int(j): i for i, j in enumerate(ix)} for ix in idx]
        sub = [dict({x: np.broadcast_to(np.asarray(c[x]), np.shape(c['t']))[ix] if x == 'v' else c[x][ix]
                     for x in ('bill', 't', 'v', 'a', 'b', 'base') if x in c}) if len(c['t']) else c
               for c, ix in zip(tasks, idx)]
        sargs = dict(args, first=[np.asarray(f)[ix] for f, ix in zip(args['first'], idx)],
                     flev=[np.asarray(f)[ix] for f, ix in zip(args['flev'], idx)],
                     body=[[b[j] for j in ix] for b, ix in zip(body, idx)],
                     hlev=[np.asarray(h)[ix] for h, ix in zip(args['hlev'], idx)],
                     strip=[[st[j] for j in ix] for st, ix in zip(args['strip'], idx)],
                     known={(a, pos[a][j0], b, pos[b][j1]): v for (a, j0, b, j1), v in known.items()
                            if j0 in pos[a] and j1 in pos[b]})
        if sargs.get('reconf') is not None and sargs['reconf'].pace is not None:
            from dataclasses import replace as _rep
            sargs['reconf'] = _rep(sargs['reconf'], pace=[np.asarray(pc)[ix] if len(ix) else pc
                                                          for pc, ix in zip(sargs['reconf'].pace, idx)])
        d = min(float(lo_det), max(budget - spent, 1.0))
        sl = solve_real(sub, inv, R, default=HELP, det_time=d, **sargs)
        spent += d
        if sl['status'] in ('optimal', 'feasible'):
            offer(dict(sl, plan=[(st, k, int(idx[k][j])) for st, k, j in sl['plan']]))

    def classify(a, j0, b, j1):
        if (a, j0, b, j1) not in known and body[a][j0] != body[b][j1]:
            known[a, j0, b, j1] = asm.need(body[a][j0], body[b][j1])
    det = float(det_time); it = 0; last = None; help_det = float(det_time)
    for it in range(1, max_iter + 1):
        if best['value'] >= hi - 1e-6 or spent >= budget:
            break
        d = min(det, max(budget - spent, 1.0))
        res = solve_real(tasks, inv, R, default=NONE, det_time=d, hint=(last or best)['plan'] or None, **args)
        spent += d
        if res['status'] == 'none':
            det *= 2; continue
        hi = min(hi, res['bound'])
        last = res
        t0 = time.process_time()
        col = {k: j for s, k, j in res['plan']}
        new = [(a, col[a], b, col[b]) for a, b in res['pairs'] if (a, col[a], b, col[b]) not in known
               and body[a][col[a]] != body[b][col[b]]]
        for a, j0, b, j1 in new:
            classify(a, j0, b, j1)
        if all(known[key][0] == NONE for key in new):         # every pair it uses is enforced or free: realizable
            offer(res)
            if res['status'] == 'optimal':
                hi = min(hi, res['value'])
            if not new:
                det *= 2                                      # nothing learnt: give the relaxation more time
        else:
            for a, j0, b, j1 in new:
                for j in top[b]:
                    classify(a, j0, b, int(j))
                for j in top[a]:
                    classify(a, int(j), b, j1)
        cls += time.process_time() - t0
        if best['value'] < hi - 1e-6 and (it & (it - 1) == 0) and spent < budget:
            d = min(help_det, max(budget - spent, 1.0))
            lo = solve_real(tasks, inv, R, default=HELP, det_time=d, hint=best['plan'] or None, **args)
            spent += d; help_det *= 2
            offer(lo)
    exact = best['value'] >= hi - 1e-6
    return dict(lo=best['value'], hi=max(hi, best['value']), exact=exact, helpers=best['helpers'], kits=kb, iters=it,
                plan=best['plan'], pairs=best['pairs'], status='optimal' if exact else 'feasible', spent=spent, cls_s=cls)

def robot_seqs(tasks, plan, pairs, helpers=(), kits=()):
    """{robot: [(arm index, base index), ...]} of a solve_real plan, in the layout forge.analytic.plans stores.
    Dedicated helpers are robots 'helper0', ... holding their kit body."""
    nxt = dict(pairs); second = set(nxt.values())
    col = {(s, k): (int(tasks[k]['a'][j]), int(tasks[k]['b'][j])) for s, k, j in plan}
    byk = {k: v for (s, k), v in col.items()}
    seqs = {}
    for (s, k) in sorted(col):                                # chains in order of their first (stage, task)
        if k not in second:
            seq = [byk[k]]
            while k in nxt:
                k = nxt[k]; seq.append(byk[k])
            seqs[len(seqs)] = seq
    i = 0
    for n, kit in zip(helpers, kits):
        for _ in range(n if kit is not None else 0):
            seqs[f'helper{i}'] = [tuple(kit)]; i += 1
    return seqs
