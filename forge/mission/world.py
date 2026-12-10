"""Mission worlds: a site graph whose edges carry the terrain that decides what a body can traverse, and tasks that
arrive during the mission with graded, deadline-dependent value.

Edges: length, slope (rad, signed in the a->b direction), width and height clearance, gap width, surface mu.
Tasks:
  move    carry items (mass, footprint) from a to b; value per item delivered (graded); one body or a coalition
  reach   pick an item at height h at node a and deliver it to b (lifter, possibly stacked)
  inspect visit node a with a camera (often behind a narrow passage or low ceiling)
  tow     drag a sled of mass m (NIST E2830) from a to b: needs traction
  grasp   (opt-in, manip=) pick an object of mass m standing `standoff` m beyond the body's edge at height h (bench,
          bin behind a barrier) with an arm and place it at b (NIST draft grasp-and-place): forge/cap/arm.py
  drag    (opt-in, manip=) drag an object of mass m by a handle from a to b (NIST draft drag): grippers + traction
"""

import math
from dataclasses import dataclass, field

import numpy as np

# PU mecanum roller on concrete: dry 0.31-0.75 (load-dependent), wet 0.15-0.32 (Sonawane 2015, S); dusty ASSUMED
MU = {'dry': 0.60, 'wet': 0.25, 'dusty': 0.45}


@dataclass
class Edge:
    a: int
    b: int
    length: float
    slope: float = 0.0               # rad, climbing from a to b
    width: float = 5.0               # m clearance
    height: float = 5.0
    gap: float = 0.0                 # m gap to bridge
    surface: str = 'dry'
    step: float = 0.0                # m step obstacle crossed both ways (E2802 hurdle / E2828 step field; R14)


@dataclass
class Task:
    id: int
    kind: str                        # move | reach | inspect | tow
    a: int
    b: int
    worth: float                     # value per item (move) or per task
    n_items: int = 1
    mass: float = 0.0                # kg per item
    length: float = 0.3
    width: float = 0.2
    height: float = 0.0              # pick height (reach)
    release: float = 0.0             # s, arrival time
    deadline: float = 600.0          # s after release at which value starts to decay
    grace: float = 600.0             # s of linear decay to zero after the deadline
    divisible: bool = True           # items are separate (False: one rigid object)
    standoff: float = 0.0            # m from the body's edge to the object (grasp)

    def value_at(self, t):
        late = t - (self.release + self.deadline)
        return self.worth * (1.0 if late <= 0 else max(0.0, 1.0 - late / self.grace))


@dataclass
class World:
    xy: np.ndarray                   # node coordinates [n, 2]
    edges: list
    depot: int
    tasks: list
    horizon: float = 3600.0
    inventory: dict = field(default_factory=dict)      # base key -> count; attachment key -> count
    name: str = ''

    def adj(self):
        out = {i: [] for i in range(len(self.xy))}
        for k, e in enumerate(self.edges):
            out[e.a].append((e.b, k, +1))
            out[e.b].append((e.a, k, -1))
        return out


# ------------------------------------------------------------------------------------------------ generator
BASE_MIX = (('Bm435', 0.25), ('Bm312', 0.45), ('Bm117', 0.20), ('Bbig', 0.10))   # heterogeneous fleet (A, swept)


def inventory(n_bases, n_lifters=None, n_cameras=None, n_big=None, n_arms=0, n_grippers=0):
    """Heterogeneous base mix by largest remainder; big-wheel bases only from 10 bases up; attachments ~ n/3, n/4.
    n_big (opt-in) fixes the number of Bbig bases; the rest follow the mecanum mix. Arms and grippers (opt-in) are
    added only when > 0, so the default inventory dict is unchanged."""
    if n_arms or n_grippers:
        cnt = inventory(n_bases, n_lifters, n_cameras, n_big)
        for k, v in (('arm', n_arms), ('gripper', n_grippers)):
            if v:
                cnt[k] = v
        return cnt
    if n_big is not None:
        if n_bases - n_big >= 10:
            raise ValueError('n_big is meant for fleets that would otherwise get no Bbig (< 10 mecanum bases)')
        cnt = inventory(n_bases - n_big, n_lifters if n_lifters is not None else max(2, round(n_bases / 3)),
                        n_cameras if n_cameras is not None else max(2, round(n_bases / 4)))
        cnt['Bbig'] = n_big
        return cnt
    mix = [(k, p) for k, p in BASE_MIX if k != 'Bbig' or n_bases >= 10]
    tot = sum(p for _, p in mix)
    raw = [(k, n_bases * p / tot) for k, p in mix]
    cnt = {k: int(v) for k, v in raw}
    for k, v in sorted(raw, key=lambda kv: -(kv[1] - int(kv[1])))[:n_bases - sum(cnt.values())]:
        cnt[k] += 1
    cnt['lifter'] = n_lifters if n_lifters is not None else max(2, round(n_bases / 3))
    cnt['camera'] = n_cameras if n_cameras is not None else max(2, round(n_bases / 4))
    return cnt


ITEMS_CAP = 12                       # totes per task when items='warehouse' (order lines above p90 = 8 are capped)
_WDAYS = []


def _warehouse_days():
    if not _WDAYS:
        import json
        import os
        with open(os.path.join(os.path.dirname(__file__), 'warehouse_days.json')) as f:
            _WDAYS.extend(json.load(f)['days'])
    return _WDAYS


# opt-in manipulation family (generate(..., manip=MANIP) or manip=True): own random stream [seed, 104]; tasks are
# added on top of the n_tasks of the mix (ids continue), so every other draw and task is unchanged.
#   share       manipulation tasks per mix task (0.15 x the mix count, rounded)
#   p_grasp     share of grasp-and-place among them (the rest are drags)
#   mass        kg of grasped objects (A, spans the thresholds of cap.arm): one base with the arm tips at 0.25 m
#               standoff above 1.4 kg, two bases hold 4.0 kg there (then the arm's root bending binds); over 100 v2
#               missions 44 % of grasps fit one base, 53 % need a merged body, 3 % exceed the arm itself
#   standoff    m beyond the body's edge (bench depth, barrier) (A)
#   height      m above the floor of the object (floor bin to bench top; A)
#   drag_mass   kg dragged by a handle at MU_SLED: one gripper holds 2 x 0.5 x 170 N = 170 N -> 49.5 kg, so the top
#               of the range needs two grippers; 26.5 N drawbar per mecanum base -> 2-8 bases (A, as tow_mass v2)
#   arms, grippers  inventory: max(1, round(n_bases / 4)) each when None
MANIP = dict(share=0.15, p_grasp=0.6, mass=(0.5, 3.0), standoff=(0.05, 0.40), height=(0.1, 0.8), drag_mass=(10, 60),
             arms=None, grippers=None)

V2_0 = dict(arrivals='warehouse', items='warehouse', wet_slope=(3, 7), reach_levels=(0.5, (0.3, 0.54), (0.54, 1.05)),
            tow_mass=(10, 60), crate_mass=(30, 90))                       # first v2 (615713fa), kept for comparison
# W-a (missions that need merging): the second rubble gap capped at what a body of the fleet bridges (0.36 m < 0.37 m,
# R6 with the F-100 faces of R8), so rubble 2 is never a wall for every body; half the equipment crates go into or out
# of the rubble zone, so their route needs power/traction (R3/R10 on the dusty ramp) and length (R6) on top of the
# wheel rating; demand phases (the mix tilts x4 toward one cluster per third of the arrival window, REALITY s1 "missions
# change during execution", as drift but on its own stream) so a fixed partition cannot follow the mission. Report
# phases=None alongside (results/dev/wa: phases are where frozen designs lose most).
# W-b (NIST apparatus): step obstacles in the rubble zone (R14), a step field on the narrow detour and a hurdle at the
# rubble 2-3 gap, 5-12.5 mm (ADA 2010 §303.2 / §404.2.5 level changes; spans one mecanum base 6.9 mm, latched rows
# 9.2-9.9 mm, Bbig 22.6 mm on dusty ground). Report steps=None alongside.
# paper-world-v1 freeze (2026-12-07 ~00:00Z): phases at the data level (off) — the warehouse data shows a real but weak
# within-day mix shift (strength ~0.1-0.2, scripts/data/phase_check.py), far below W-a's 3.0, which stays as the
# demand-shift condition V2_PHASES; manip on (arms and grippers are in the owner's module set; arm tip law R-arm).
V2 = dict(V2_0, rubble_gaps=((0.15, 0.35), (0.1, 0.36)), heavy_site=(0.25, 0.25), phases=None,
          steps=(0.005, 0.0125), manip=True)
V2_PHASES = dict(V2, phases=(3.0, 3))          # demand-shift condition (assumed strength)


def generate_v2(seed, n_bases=8, **kw):
    """Dev world v2: v1's site with data-grounded demand (warehouse arrivals and order sizes) and task ranges that
    span the 1-vs-n-body thresholds of the composition rules (SOURCES 'dev world v2'); one Bbig below 10 bases so
    mixed drive appears; rubble gaps every body of some size bridges, crates whose route crosses the rubble zone and
    demand phases (W-a). Keyword arguments override V2 (generate_v2(s, **V2_0, rubble_gaps=None, heavy_site=None,
    phases=None) is the first v2; phases=None is the phases-off ablation)."""
    cfg = dict(V2, n_big=1 if n_bases < 10 else None)
    ws, ds = kw.pop('worth_scale', None), kw.pop('deadline_scale', None)
    cfg.update(kw)
    w = generate(seed, n_bases=n_bases, **cfg)
    if ws or ds:            # F9 sensitivity (review 12-07): family worths and deadline slack are ASSUMED, so swept;
        for t in w.tasks:   # applied after generation, so the random stream and the task set are unchanged
            if ws:
                t.worth *= ws.get('heavy' if t.kind == 'move' and not t.divisible else
                                  'tote' if t.kind == 'move' else t.kind, 1.0)
            if ds:
                t.deadline *= ds            # Task.deadline is relative to release
    return w


def generate(seed, n_bases=8, n_lifters=None, n_cameras=None, n_tasks=None, horizon=2400.0, arrival_share=0.5,
             mix=None, name='', load=3.0, scale=1.0, drift=0.0, n_regimes=3,
             wet_slope=(5, 12), reach_h=(0.5, 1.4), tow_mass=(40, 160), crate_mass=(25, 45), n_big=None,
             arrivals='uniform', items='uniform', reach_levels=None, rubble_gaps=None, heavy_obj=None,
             heavy_site=None, phases=None, manip=None, steps=None):
    """load = tasks per base over the horizon; scale multiplies every distance (site size).
    drift > 0 makes demand non-stationary (REALITY s1: the best plan keeps changing shape): the arrival window is cut
    into n_regimes regimes; each regime tilts the mix toward one demand cluster (big: rigid items and tows; parallel:
    totes and inspections; reach: shelves), weight x (1 + drift) on its cluster, in a per-seed random order. Tasks
    known at t = 0 belong to the first regime. drift = 0 reproduces the stationary generator exactly.
    Opt-in mission-validation knobs (defaults reproduce the dev generator draw for draw; results/dev/attrib_*):
      wet_slope  deg range of the wet rubble ramp. Mecanum rows climb it up to 10.0 deg but descend (braking at
                 A_BRAKE) only up to 7.1 (R10), so the default (5, 12) traps rubble 1-2 in 11/12 dev seeds.
      reach_h    m range of shelf pick heights. One lifter reaches 0.54 m, a 2-stage stack 1.08 m (R11b; the
                 executor builds at most 2 stages), so the default (0.5, 1.4) makes 29 % of reach tasks impossible.
      tow_mass   kg range of E2830 sleds. ~26.5 N drawbar per mecanum base at any gear (R5/R10) -> 7.7 kg of sled
                 per base at mu_sled 0.35; the default (40, 160) needs 6-21 bases (2/39 feasible at 8 bases).
      crate_mass kg range of crates. A base carries 53.6 kg by wheel rating, so the default (25, 45) never needs
                 a merge; a range across 53.6 makes the crate a real 1-vs-2-base decision.
      n_big      number of big-wheel bases (otherwise none below 10 bases), so mixed drive (R10) appears.
    Data-grounded options (separate random streams, so every other draw is unchanged):
      arrivals='warehouse'  release times resampled from one real day of the footwear-warehouse orders
                 (warehouse_days.json): bursty waves, same-minute batches, start/end-of-day peaks; the day's span
                 maps onto the arrival window. Tasks at the day's first minute are known at t = 0.
      items='warehouse'     totes per move_small task = lines of a real order of that day (median 1, p90 8;
                 capped at ITEMS_CAP).
      reach_levels=(p1, (lo1, hi1), (lo2, hi2))  pick heights by level: level 1 with probability p1.
    Merge/split demand options (W-a; separate random streams or same-count draws, so every other draw is unchanged):
      rubble_gaps=((lo1, hi1), (lo2, hi2))  ranges of the two rubble gaps (v1 (0.15, 0.35), (0.1, 0.45)); same main-
                 stream draws, only the range changes.
      heavy_obj=(p_litter, p_pallet, p_crate)  object shares of rigid heavy items (v1 uniform); stream [seed, 106]
                 (the v1 draws, incl. both masses, are still made, so the main stream is unchanged).
      heavy_site=(p_extract, p_supply)  share of equipment crates that start in the rubble zone and go to the depot
                 (extraction) or go from the depot into it (supply delivery) instead of floor -> depot; stream
                 [seed, 107]. The route then carries the rubble zone's dusty ramp (R3/R10: power and traction), gaps
                 (R6: length) and wet slope, so the body a crate needs changes along its route. Pallets (warehouse
                 loads) and litters keep their v1 places.
      phases=(strength, n)  phased demand on the given release times: the arrival window is cut into n phases and
                 each tilts the mix by (1 + strength) toward one cluster (big: rigid items and tows; parallel: totes
                 and inspections; reach), cluster order random per seed; stream [seed, 105] draws the kinds (as
                 drift does, but drift draws from the main stream). Releases and everything else stay.
      manip=True | dict  opt-in manipulation tasks (grasp-and-place, drag) added on top of the mix, from their own
                 stream [seed, 104], with arms and grippers in the inventory (MANIP; a dict overrides its keys).
      steps=(lo, hi)        m range of step obstacles (R14) in the rubble zone, own stream [seed, 108]: an E2828-style
                 step field (dusty) on the narrow detour around the first gap, the route single bases take into the
                 rubble, and an E2802-style hurdle on the gap crossing from rubble 2 to rubble 3. Crossed both ways.
                 V2 uses (0.005, 0.0125): built-floor level changes, ADA 2010 Standards §303.2 (vertical <= 6.4 mm)
                 and §404.2.5 (door thresholds <= 12.7 mm), modelled as vertical edges; it spans R14's dusty
                 thresholds (one mecanum base 6.9 mm, latched rows 9.2-9.9 mm, Bbig 22.6 mm). NIST E2828 step fields
                 (small scale: 50 mm units, half-cubic 25 mm; Jacoff et al., PerMIS 2008) and E2802 hurdles are
                 taller than any mecanum body climbs (25 mm needs a Bbig-led row; 50 mm >= a 100 mm wheel's axle):
                 opt-in ranges only."""
    from forge import blocks as _blocks
    _blocks.world_ok(seed)                # reserved seeds only through a guarded runner (audit 12-07)
    """A mixed site: depot hub, open warehouse floor, a rubble zone behind gaps and ramps, a narrow-passage zone,
    and high shelves. The task mix is chosen so the best plan keeps changing shape (REALITY s1)."""
    rng = np.random.default_rng(seed)
    n_tasks = n_tasks or int(round(load * n_bases))
    mix = mix or {'move_small': 0.40, 'move_heavy': 0.20, 'reach': 0.15, 'inspect': 0.15, 'tow': 0.10}
    xy, edges = [], []

    def node(x, y):
        xy.append((x * scale, y * scale))
        return len(xy) - 1

    def link(a, b, **kw):
        L = float(np.hypot(*(np.array(xy[a]) - xy[b])))
        edges.append(Edge(a, b, max(L, 1.0), **kw))

    depot = node(0.0, 0.0)
    # warehouse floor: a 3x3 grid of open aisles
    floor = [[node(10 + 8 * i, -8 + 8 * j) for j in range(3)] for i in range(3)]
    for i in range(3):
        for j in range(3):
            if i < 2:
                link(floor[i][j], floor[i + 1][j])
            if j < 2:
                link(floor[i][j], floor[i][j + 1])
    link(depot, floor[0][1])
    # shelves: high pick points off the floor
    shelves = [node(10 + 8 * i, 14) for i in range(3)]
    for i, s in enumerate(shelves):
        link(floor[i][2], s, width=1.2)
    # rubble zone: behind a gap and a ramp, with wet patches
    r_in = node(-10, 0)
    link(depot, r_in, slope=math.radians(rng.uniform(8, 15)), surface='dusty')
    rubble = [node(-18 - 6 * k, rng.uniform(-6, 6)) for k in range(3)]
    g1, g2 = rubble_gaps if rubble_gaps is not None else ((0.15, 0.35), (0.1, 0.45))
    link(r_in, rubble[0], gap=float(rng.uniform(*g1)), surface='dusty')
    link(rubble[0], rubble[1], slope=math.radians(rng.uniform(*wet_slope)), surface='wet')
    link(rubble[1], rubble[2], gap=float(rng.uniform(*g2)), surface='dusty')
    k_hurdle = len(edges) - 1
    # detour around the first gap: long, and narrow
    det = node(-14, 10)
    link(r_in, det, width=0.45)
    link(det, rubble[0], width=0.45)
    if steps is not None:                 # own stream: every other draw is unchanged
        rs = np.random.default_rng([seed, 108])
        edges[-2].step = float(rs.uniform(*steps))          # E2828-style step field on the detour (r_in -> det)
        edges[k_hurdle].step = float(rs.uniform(*steps))    # E2802-style hurdle: rubble 2 -> rubble 3 (with its gap)
        edges[-2].surface = 'dusty'                         # rubble ground, as the other rubble edges
    # narrow-passage zone: low ceilings and slots that only small bodies fit
    n_in = node(0, -12)
    link(depot, n_in)
    narrow = [node(6 * k, -18 - 4 * k) for k in range(3)]
    link(n_in, narrow[0], width=float(rng.uniform(0.38, 0.5)), height=float(rng.uniform(0.3, 0.45)))
    link(narrow[0], narrow[1], width=float(rng.uniform(0.38, 0.6)))
    link(narrow[1], narrow[2], height=float(rng.uniform(0.25, 0.4)))
    for e in edges:
        if e.length <= 0:
            e.length = float(np.hypot(*(np.array(xy[e.a]) - xy[e.b])))

    floor_nodes = [n for row in floor for n in row]
    wrel = witems = None
    if arrivals == 'warehouse' or items == 'warehouse':
        day = _warehouse_days()[int(np.random.default_rng([seed, 101]).integers(len(_warehouse_days())))]
        idx = np.random.default_rng([seed, 102]).integers(len(day['f']), size=n_tasks)
        if arrivals == 'warehouse':
            wrel = [float(day['f'][i]) * 0.6 * horizon for i in idx]
        if items == 'warehouse':
            witems = [min(int(day['lines'][i]), ITEMS_CAP) for i in idx]
    rlev = np.random.default_rng([seed, 103]) if reach_levels is not None else None
    if drift > 0:
        clusters = [('move_heavy', 'tow'), ('move_small', 'inspect'), ('reach',)]
        order = rng.permutation(len(clusters))
        window = 0.6 * horizon
        rels, kinds = [], []
        for _ in range(n_tasks):
            rel = 0.0 if rng.random() > arrival_share else float(rng.uniform(0, window))
            if wrel is not None:
                rel = wrel[len(rels)]
            reg = min(int(rel / window * n_regimes), n_regimes - 1)
            tilt = clusters[order[reg % len(clusters)]]
            w = np.array([v * (1 + drift * (kk in tilt)) for kk, v in mix.items()])
            rels.append(rel)
            kinds.append(rng.choice(list(mix), p=w / w.sum()))
    else:
        rels = None
        kinds = rng.choice(list(mix), size=n_tasks, p=np.array(list(mix.values())) / sum(mix.values()))
        if phases is not None:
            strength, n_ph = phases
            prng = np.random.default_rng([seed, 105])
            clusters = [('move_heavy', 'tow'), ('move_small', 'inspect'), ('reach',)]
            order = prng.permutation(len(clusters))
            window = 0.6 * horizon
            if wrel is None:
                raise ValueError("phases needs release times known before the kinds (arrivals='warehouse')")
            kinds = list(kinds)
            for k in range(n_tasks):
                ph = min(int(wrel[k] / window * n_ph), n_ph - 1)
                tilt = clusters[order[ph % len(clusters)]]
                w = np.array([v * (1 + strength * (kk in tilt)) for kk, v in mix.items()])
                kinds[k] = str(prng.choice(list(mix), p=w / w.sum()))
    hobj = np.random.default_rng([seed, 106]) if heavy_obj is not None else None
    hsite = np.random.default_rng([seed, 107]) if heavy_site is not None else None
    tasks = []
    for k, kind in enumerate(kinds):
        if rels is None:
            rel = 0.0 if rng.random() > arrival_share else float(rng.uniform(0, 0.6 * horizon))
            if wrel is not None:
                rel = wrel[k]
        else:
            rel = rels[k]
        dl = float(rng.uniform(300, 1200))
        if kind == 'move_small':          # totes: many small parallel items
            a, b = rng.choice(floor_nodes + shelves[:1], 2, replace=False)
            t = Task(k, 'move', int(a), int(b), worth=float(rng.uniform(5, 15)), n_items=int(rng.integers(2, 7)),
                     mass=float(rng.uniform(2, 12)), length=0.4, width=0.3)
            if witems is not None:
                t.n_items = witems[k]
        elif kind == 'move_heavy':        # casualty on a litter / pallet / equipment crate: one rigid object
            obj = rng.choice(['litter', 'pallet', 'crate'])
            if hobj is not None:
                obj = ('litter', 'pallet', 'crate')[int(hobj.choice(3, p=np.array(heavy_obj) / sum(heavy_obj)))]
            m, L, W = {'litter': (80.0, 2.0, 0.55), 'pallet': (float(rng.uniform(60, 150)), 1.2, 0.8),
                       'crate': (float(rng.uniform(*crate_mass)), 0.6, 0.4)}[obj]
            a = int(rng.choice(rubble)) if obj == 'litter' else int(rng.choice(floor_nodes))
            b = depot
            if hsite is not None and obj == 'crate':
                u, r = hsite.random(), int(hsite.choice(rubble))
                if u < heavy_site[0]:
                    a = r
                elif u < heavy_site[0] + heavy_site[1]:
                    a, b = depot, r
            t = Task(k, 'move', a, b, worth=float(rng.uniform(60, 120)), mass=m, length=L, width=W,
                     divisible=False)
        elif kind == 'reach':
            s = int(rng.choice(shelves))
            t = Task(k, 'reach', s, depot, worth=float(rng.uniform(20, 40)), mass=float(rng.uniform(1, 8)),
                     height=float(rng.uniform(*reach_h)))
            if rlev is not None:
                p1, l1, l2 = reach_levels
                t.height = float(rlev.uniform(*(l1 if rlev.random() < p1 else l2)))
        elif kind == 'inspect':
            a = int(rng.choice(narrow + rubble))
            t = Task(k, 'inspect', a, a, worth=float(rng.uniform(15, 35)))
        else:                             # tow: NIST E2830 sled
            a, b = rng.choice(floor_nodes, 2, replace=False)
            t = Task(k, 'tow', int(a), int(b), worth=float(rng.uniform(20, 40)), mass=float(rng.uniform(*tow_mass)))
        t.release, t.deadline = rel, dl
        tasks.append(t)
    mc = None
    if manip:
        mc = dict(MANIP, **(manip if isinstance(manip, dict) else {}))
        tasks += manip_tasks(seed, mc, len(tasks), n_tasks, horizon, arrival_share, floor_nodes, rubble, depot,
                             wrel_day=(day if arrivals == 'warehouse' else None))
    inv = inventory(n_bases, n_lifters, n_cameras, n_big,
                    n_arms=0 if mc is None else (mc['arms'] if mc['arms'] is not None else max(1, round(n_bases / 4))),
                    n_grippers=0 if mc is None else (mc['grippers'] if mc['grippers'] is not None
                                                     else max(1, round(n_bases / 4))))
    knobs = [(k, v) for k, v, d in (('w', wet_slope, (5, 12)), ('h', reach_h, (0.5, 1.4)), ('t', tow_mass, (40, 160)),
                                    ('c', crate_mass, (25, 45)), ('b', n_big, None))
             if (tuple(v) if isinstance(v, (tuple, list)) else v) != d]
    knobs += [(k, v) for k, v in (('A', arrivals[:2]), ('I', items[:2])) if v not in ('un',)]
    if reach_levels is not None:
        knobs.append(('R', (reach_levels[0], *reach_levels[1], *reach_levels[2])))
    if rubble_gaps is not None:
        knobs.append(('G', (*rubble_gaps[0], *rubble_gaps[1])))
    for kk, v in (('O', heavy_obj), ('S', heavy_site), ('P', phases)):
        if v is not None:
            knobs.append((kk, tuple(v)))
    if steps is not None:
        knobs.append(('H', tuple(round(1000 * x, 3) for x in steps)))
    if mc is not None:
        knobs.append(('M', (mc['share'],)))
    tag = ''.join(f'-{k}' + ('_'.join(f'{x:g}' for x in v) if isinstance(v, (tuple, list)) else f'{v}') for k, v in knobs)
    return World(np.array(xy, float), edges, depot, tasks, horizon, inv,
                 name or f'mixed-s{seed}-n{n_bases}-L{load:g}-x{scale:g}' + (f'-d{drift:g}a{arrival_share:g}' if drift else '')
                 + tag)


def manip_tasks(seed, mc, id0, n_tasks, horizon, arrival_share, floor_nodes, rubble, depot, wrel_day=None):
    """Opt-in manipulation tasks from their own stream (REALITY s4 NIST draft manipulation test methods):
    grasp-and-place at a standoff (an arm, forge/cap/arm.py: chain statics and the body's tip margin under the arm
    load) and drag by a handle (grippers' hold force and the body's drawbar). Release times follow the mission's
    arrival model (resampled from the same warehouse day when arrivals='warehouse')."""
    rng = np.random.default_rng([seed, 104])
    out = []
    for j in range(int(round(mc['share'] * n_tasks))):
        if wrel_day is not None:
            rel = float(wrel_day['f'][int(rng.integers(len(wrel_day['f'])))]) * 0.6 * horizon
        else:
            rel = 0.0 if rng.random() > arrival_share else float(rng.uniform(0, 0.6 * horizon))
        dl = float(rng.uniform(300, 1200))
        if rng.random() < mc['p_grasp']:
            a = int(rng.choice(floor_nodes + rubble))
            b = int(rng.choice([n for n in floor_nodes if n != a] + [depot]))
            t = Task(id0 + j, 'grasp', a, b, worth=float(rng.uniform(20, 40)), mass=float(rng.uniform(*mc['mass'])),
                     height=float(rng.uniform(*mc['height'])), standoff=float(rng.uniform(*mc['standoff'])))
        else:
            a, b = rng.choice(floor_nodes + rubble[:1], 2, replace=False)
            t = Task(id0 + j, 'drag', int(a), int(b), worth=float(rng.uniform(20, 40)),
                     mass=float(rng.uniform(*mc['drag_mass'])), divisible=False)
        t.release, t.deadline = rel, dl
        out.append(t)
    return out
