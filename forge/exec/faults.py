"""Faults, wear, unit variance and energy for the mission executor (REALITY s1; SYSTEM s4, s6).

Owner: "Compare limping home, unloading, using a temporary support, and swapping in a spare." and "Faults and wear:
model all of them (dock failures, drive/module faults, battery and charging, wear and unit variance)".

Off by default: `Fleet(..., faults=None)` is the executor bit for bit (tests/exec/test_faults.py checks it against
golden values). `Fleet(..., faults=FaultConfig(...))` or `attach(fleet, FaultConfig(...))` adds, through hooks in
forge/exec/fleet.py and forge/exec/baselines.py:

1. Unit variance and wear. At mission start every base draws true values from catalog_v1.UnitVariance: mass,
   actuator peak (a worn share derated), tread mu spread and wear, pack capacity spread and fade (pack='assumed':
   catalogue +-3 % uniform; pack='pcoe': the spread and fade-rate spread measured on the NASA PCoE ALT packs and
   mapped to the 3S4P pack, PARAMS pack_*, pack_spread(); own random stream). Each unit then
   carries its *self-test estimate* key (true + measurement noise). The planner (options, rollouts) runs on the
   estimates; in sampled mode the executor re-evaluates every committed job on the *true* key. Predicted vs
   observed (duration, dock time, Wh, parameters) is logged per job in `self.pvo` (the hook for #24).
2. Energy. Wh per unit: drive power on the gearmotor lines (mech.power plus drawbar) under the job's load for the
   job's travel times, idle draw while waiting and handling, charging at the depot on the Samsung 35E standard
   CC-CV charge. Options that would leave a unit under the reserve after the job *and* its trip home are rejected;
   an idle unit away from the depot under SOC_HOME goes home (and charges there).
3. Mid-mission faults per base operating hour, on per-unit operating-time clocks drawn at mission start (common
   random numbers: the same unit fails after the same operating time under every method). Kinds: wheel drive
   faults in CRANE's mecanum-kernel modes (weak g / coast / locked), whole-module failure, latch break under load.
   Onset before the load is moved: detected at the pickup self-check, the job aborts there. Onset mid-carry: the
   body stops at the fault point (a node inserted on the edge; nothing teleports) and the planner chooses among
   explicit responses with the dispatch value logic (greedy score, or rollouts for Rollout):
     limp     carry on to the destination on the degraded body (faulty wheel derated in forge/cap mechanics)
     unload   drop the item where it is; the task reopens with the item at the fault point
     support  another body travels there, docks (or forms a coalition) under the load, and they carry on
     swap     a spare base travels there (depot first), docks in, the faulty base detaches; carry on
   (latch break: re-dock the halves, or unload.) The faulty unit is out of service for the rest of the mission.
4. Docking: capture -> latch -> verify failure split (#17b) with per-stage time lost, retries, abort after
   DOCK_MAX_ATTEMPTS.

Every parameter is in PARAMS (value, range, source or ASSUMED) for docs/SOURCES.md.

Known limits: responses themselves are not exposed to further faults; energy uses flat-floor power (slopes only
through time); job durations (not faults) are revealed to the planner at commit, as in the base executor; the
unload drop time is charged to the faulty body only, and other bodies may start toward the item at once.
"""

import copy
import heapq
import math
import zlib
from contextlib import contextmanager
from dataclasses import dataclass, field, replace

import numpy as np

from forge.cap import mech
from forge.cap.body import Item
from forge.exec import fleet as F
from forge.spec.catalog_v1 import CATALOG
from forge.spec.catalog_v2 import BASES

INF = math.inf
UV = CATALOG.variance                       # catalog_v1.UnitVariance (SOURCES 'Unit variance and wear', all A)


@dataclass(frozen=True)
class Param:
    value: object
    lo: object
    hi: object
    unit: str
    source: str
    status: str                             # S sourced / D derived / A ASSUMED (swept or to sweep)


PARAMS = {
    # ---- mid-mission faults
    'hazard': Param(0.2, 0.05, 1.0, '1/(base operating h)',
                    'wheel-drive faults per base operating hour. ASSUMED; anchor: field UGV MTBF 6-24 h (Carlson & '
                    'Murphy, "How UGVs physically fail in the field", IEEE T-RO 21(3):423, 2005 (m)) = 0.04-0.17 '
                    'per robot-hour. bench_faults sweeps 0.05 / 0.2 / 1.0', 'A'),
    'module_share': Param(0.3, 0.1, 0.5, 'x hazard', 'whole-base failure (controller, pack, bus)', 'A'),
    'latch_share': Param(0.3, 0.1, 1.0, 'x hazard per loaded latched joint-hour', 'latch break under load', 'A'),
    'mode_split': Param((0.5, 0.3, 0.2), (0.2, 0.1, 0.1), (0.7, 0.5, 0.4), 'share weak / coast / locked',
                        "modes of CRANE's mecanum kernel (~/crane_ml/engine/kernels/mecanum.py); split ASSUMED", 'A'),
    'weak_gain': Param((0.3, 0.8), 0.2, 0.9, 'x stall torque and no-load speed (uniform)', 'ASSUMED', 'A'),
    'tau_backdrive': Param(0.05, 0.02, 0.15, 'x stall torque',
                           'back-drive torque of an unpowered goBILDA 5203 planetary (coast; module failure = 4 '
                           'coasting wheels). No source found', 'A'),
    'mu_locked': Param(0.6, 0.31, 0.75, '-', 'a locked mecanum wheel slides along its roller axis: drag mu N / sqrt2 '
                       'with the dry roller mu (Sonawane 2015, SOURCES)', 'S'),
    # ---- docking (#17b)
    'dock_fail_split': Param((0.5, 0.2, 0.3), (0.2, 0.1, 0.1), (0.7, 0.4, 0.6), 'share capture / latch / verify of failed attempts',
                             'ARCHES 9/183 failed, mostly software (lit_2026-12 s6); split ASSUMED', 'A'),
    'dock_fail_frac': Param((0.6, 0.85, 1.0), (0.4, 0.7, 1.0), (0.8, 0.95, 1.0),
                            'x T_DOCK_NOM spent before a capture / latch / verify failure is detected', 'ASSUMED', 'A'),
    't_backoff': Param(5.0, 3.0, 10.0, 's', 'back off and re-approach after a failed attempt', 'A'),
    'dock_max_attempts': Param(3, 2, 5, 'attempts', 'then the merge is aborted (independent attempts at P_DOCK)', 'A'),
    # ---- energy
    'charge_cell_a': Param(1.7, 1.7, 2.0, 'A per cell',
                           'Samsung SDI INR18650-35E spec v1.1 s3.4-3.7, s7.1: standard charge CC-CV 1,700 mA (0.5C) '
                           'to 4.2 V, 68 mA cut-off, 4 h; max charge 2,000 mA. '
                           'https://www.orbtronic.com/content/samsung-35e-datasheet-inr18650-35e.pdf', 'S'),
    'charge_w': Param(4 * 1.7 * 3 * 3.6, 4 * 1.7 * 3 * 3.6, 4 * 2.0 * 3 * 3.6, 'W into the pack (CC phase)',
                      'D: 3S4P pack, 4 x 1.7 A x 3 x 3.6 V nominal', 'D'),
    'soc_cv': Param(0.8, 0.7, 0.85, 'SoC', 'CC -> CV switch; CV tail exponential, full in 2.9 h (spec: <= 4 h)', 'A'),
    'soc0': Param((0.3, 1.0), (0.10, 0.45), (1.0, 1.0), 'SoC (uniform)',
                  'start-of-mission charge (units come from earlier use); bench_faults lowsoc = U(0.10, 0.45)',
                  'A'),
    'soc_reserve': Param(0.15, 0.10, 0.25, 'SoC', 'no option may end (after the trip home) below it', 'A'),
    'soc_home': Param(0.25, 0.20, 0.40, 'SoC', 'an idle unit away from the depot below it goes home to charge', 'A'),
    't_tick': Param(120.0, 60.0, 300.0, 's', 're-plan tick while energy-blocked units charge at the depot', 'A'),
    # ---- unit variance and wear (spreads themselves: catalog_v1.UnitVariance, SOURCES 'Unit variance and wear')
    'selftest_noise': Param((0.02, 0.02, 0.005), (0.0, 0.0, 0.0), (0.05, 0.05, 0.02),
                            'sd of the self-test estimate: actuator peak (rel), tread mu (abs), mass (rel)',
                            'ASSUMED (UnitVariance.selftest_s = 5 s self-test at mission start)', 'A'),
    'pack_age': Param((0, 500), (0, 0), (0, 1000), 'cycles (uniform)',
                      'capacity fades linearly to UnitVariance.pack_fade = 0.80 at 500 cycles (35E spec: >= 60 % '
                      'after 500)', 'A'),
    'tread_life': Param((0.0, 1.0), (0.0, 0.0), (0.0, 1.0), 'share of tread life used (uniform)',
                        'mu loss = share x UnitVariance.tread_wear_max (0.25 of 0.9 -> relative 0.28)', 'A'),
    't_unhitch': Param(15.0, 5.0, 30.0, 's', 'unhitch or rehitch a tow sled (half the 30 s tow handling)', 'A'),
    # ---- measured pack variance (FaultConfig(pack='pcoe'); scripts/data/battery_stats.py -> results/data/battery_stats.json)
    'pack_cv': Param(0.00252, 0.00252, 0.0075, 'relative sd of new 3S4P pack capacity (normal)',
                     'D from NASA PCoE ALT (Fricke, Nascimento, Viana 2023; 23 fresh 2S 18650 packs, 2.5 A reference '
                     'discharges): CV_2S 0.556 % -> CV_cell = CV_2S / sqrt(1 - 1/pi) = 0.674 % -> 3S4P = weakest of 3 '
                     'groups of 4: d3 CV_cell / 2 (d3 = 0.748); hi = 3x for cells from mixed lots', 'D'),
    'pack_mean_rel': Param(0.99715, 0.99715, 1.0, 'x pack_wh, mean new 3S4P capacity',
                           'D: the series string delivers its weakest group, 1 - e3 CV_cell / 2 (e3 = 0.846)', 'D'),
    'pack_fade_sd': Param(0.0672, 0.0672, 0.2, 'relative sd of the fade rate between packs (normal)',
                          'D from the same dataset: per-pack linear fade per equivalent full cycle, sd about the mean of '
                          'packs at the same load condition (22 packs, 7 conditions). The mean fade keeps the cell-spec '
                          'anchor (UnitVariance.pack_fade 0.80 at 500 cycles = 4 %/100; ALT gentlest 3.7C: 3.4 %/100 EFC)',
                          'D'),
}
P = {k: v.value for k, v in PARAMS.items()}
MODES = ('weak', 'coast', 'locked')
RESPONSES = ('limp', 'unload', 'support', 'swap')


@dataclass
class FaultConfig:
    variance: bool = True                   # unit variance + wear (planner sees self-test estimates)
    energy: bool = True                     # Wh budget, reserve, charging, go-home
    dock: bool = True                       # capture/latch/verify split with retries and abort
    hazard: float = P['hazard']             # wheel faults per base operating hour; 0 = no mid-mission faults
    module_share: float = P['module_share']
    latch_share: float = P['latch_share']
    soc0: tuple = P['soc0']
    reserve: float = P['soc_reserve']
    soc_home: float = P['soc_home']
    seed: int = 0
    pack: str = 'assumed'                   # 'assumed': UnitVariance +-3 % uniform capacity spread (catalogue v1);
                                            # 'pcoe': measured spread and fade-rate spread (PARAMS pack_*), drawn from
                                            # their own stream so every other draw is unchanged


def attach(fleet, cfg):
    """Give `fleet` a fault layer. The world is copied (fault points add nodes; reopened items add tasks)."""
    if cfg is None:
        return fleet
    fleet.w = copy.deepcopy(fleet.w)
    fleet.router = F.Router(fleet.w, getattr(fleet, 'feas', None))
    fleet.fx = FaultLayer(fleet, cfg)
    return fleet


CONDITIONS = ('off', 'on', 'on-h0', 'h0.05', 'h1.0', 'lowsoc')


def named(name, seed):
    """The benches' named physical-layer conditions (measured PCoE pack spread in every one); None for 'off'."""
    pk = dict(seed=seed, pack='pcoe')
    return {'off': None, 'on': FaultConfig(**pk), 'on-h0': FaultConfig(hazard=0.0, **pk),
            'h0.05': FaultConfig(hazard=0.05, **pk), 'h1.0': FaultConfig(hazard=1.0, **pk),
            'lowsoc': FaultConfig(soc0=(0.10, 0.45), **pk)}[name]


# ------------------------------------------------------------------------------------------------ unit variants
def variant(key, peak=1.0, mu=1.0, mass=1.0):
    """A registered BaseVariant key with the actuator peak, tread mu and mass scaled (rounded to 0.1 %)."""
    peak, mu, mass = round(peak, 3), round(mu, 3), round(mass, 3)
    if peak == 1.0 and mu == 1.0 and mass == 1.0:
        return key
    tag = f'{key}~p{peak:.3f}u{mu:.3f}m{mass:.3f}'
    if tag not in BASES:
        b = BASES[key]
        BASES[tag] = replace(b, key=tag, motor=replace(b.motor, key=b.motor.key + tag[len(key):],
                                                       tau_stall=b.motor.tau_stall * peak),
                             wheel=replace(b.wheel, mu_scale=b.wheel.mu_scale * mu),
                             m_frame=b.m_frame + (mass - 1.0) * b.mass)
    return tag


def degrade(key, mode, x):
    """Base variant with one faulty wheel (CRANE kernel modes), as the equivalent 4-motor base on mech's summed
    speed-torque lines: weak(g) scales that wheel's stall torque and no-load speed by g -> both by (3+g)/4;
    coast / locked remove its drive and add a drag torque x tau_stall (back-drive, or mu N r / sqrt2 sliding) ->
    stall (3-x)/4, no-load speed (3-x)/3 (same slope as 3 healthy wheels), traction 3/4; dead = 4 coasting
    wheels, no drive, no traction. The registry tag carries x exactly (repr): a rounded tag returned the variant of
    whichever x registered it first in the process, so results depended on run history."""
    tag = f'{key}|{mode}{x!r}'
    if tag in BASES:
        return tag
    b = BASES[key]
    m = b.motor
    ts = m.tau_stall
    if mode == 'weak':
        f = (3.0 + x) / 4.0
        mot, mus = replace(m, tau_stall=ts * f, w_nl=m.w_nl * f), 1.0
    elif mode in ('coast', 'locked'):
        x = min(x, 2.9)
        mot, mus = replace(m, tau_stall=ts * (3.0 - x) / 4.0, w_nl=m.w_nl * (3.0 - x) / 3.0), 0.75
    elif mode == 'dead':
        mot, mus = replace(m, tau_stall=-x * ts, w_nl=1e9), 0.0
    else:
        raise ValueError(mode)
    BASES[tag] = replace(b, key=tag, motor=replace(mot, key=m.key + '|' + mode),
                         wheel=replace(b.wheel, mu_scale=b.wheel.mu_scale * mus))
    return tag


# ------------------------------------------------------------------------------------------------ energy helpers
def p_drive(body, drawbar=0.0):
    """Electrical power (W) on the flat at the body's flat-floor speed: mech.power (duty-aware operating point on
    the speed-torque line, drawbar included) plus idle of every core."""
    v = mech.speed(body, 0.0, drawbar=drawbar)
    return mech.power(body, max(v, 0.0), drawbar=drawbar)


MIN_NORMAL = {1: (0.0, 1.0), 2: (1 / math.sqrt(math.pi), math.sqrt(1 - 1 / math.pi)),
              3: (1.5 / math.sqrt(math.pi), math.sqrt(1 + math.sqrt(3) / (2 * math.pi) - 9 / (4 * math.pi)))}


def pack_spread(cv_series_pack, n_meas=2, n_series=3, n_parallel=4):
    """(mean / nominal, CV) of a pack's capacity from the measured CV of n_meas-series packs (whose capacity is their
    weakest cell's): iid normal cells, min of k has mean mu - e_k sd and sd d_k sd (MIN_NORMAL, exact for k <= 3).
    CV_cell = CV_meas / d_{n_meas}; a parallel group of n_parallel sums its cells (CV / sqrt(n_parallel)); the series
    string delivers its weakest group. First order in CV (CV << 1). 3S4P from the PCoE 2S packs: PARAMS pack_*."""
    e_s, d_s = MIN_NORMAL[n_series]
    cv_cell = cv_series_pack / MIN_NORMAL[n_meas][1]
    cv_g = cv_cell / math.sqrt(n_parallel)
    return 1.0 - e_s * cv_g, d_s * cv_g


def charge(wh, cap, dt):
    """Pack energy after dt seconds on the dock charger: CC at charge_w to soc_cv, then an exponential CV tail."""
    Pc, e_cv = P['charge_w'], P['soc_cv'] * cap
    if wh < e_cv:
        t_cc = (e_cv - wh) * 3600.0 / Pc
        if dt <= t_cc:
            return wh + Pc * dt / 3600.0
        dt -= t_cc
        wh = e_cv
    tau = (1.0 - P['soc_cv']) * cap * 3600.0 / Pc
    return cap - (cap - wh) * math.exp(-dt / tau)


def spec(task, k):
    return dict(kind=task.kind, mass=task.mass, L=task.length, W=task.width, div=task.divisible, k=k,
                drawbar=F.MU_SLED * task.mass * mech.G if task.kind in ('tow', 'drag') else 0.0)


def dest_work(task, k):
    """Handling left at the destination once the load arrives (half of the executor's t_work)."""
    if task.kind == 'move':
        return k * F.T_LOAD_TOTE if task.divisible else F.T_LOAD_RIGID
    return P['t_unhitch'] if task.kind in ('tow', 'drag') else 0.0


def drop_time(task, k):
    return F.T_LOAD_TOTE if task.kind in ('reach', 'grasp') else dest_work(task, k)


# ------------------------------------------------------------------------------------------------ the layer
class FaultLayer:
    def __init__(self, fleet, cfg):
        self.cfg = cfg
        seed = zlib.crc32(fleet.w.name.encode()) ^ (7919 * cfg.seed)
        rng = np.random.default_rng([seed, 1])
        self.rng = np.random.default_rng([seed, 2])           # dock outcomes, redrawn latch clocks
        if cfg.pack not in ('assumed', 'pcoe'):
            raise ValueError(cfg.pack)
        rng_pack = np.random.default_rng([seed, 3]) if cfg.pack == 'pcoe' else None
        self.true_key, self.vt, self.ve = {}, {}, {}
        self.cap, self.wh, self.t_wh = {}, {}, {}
        self.ttf, self.clock, self.fmode = {}, {}, {}
        sd = P['selftest_noise']
        for u in fleet.units:
            # fixed draw order per unit, whatever is switched on (switches never shift the streams)
            d = rng.uniform(-1.0, 1.0, 3)
            worn = rng.random() < UV.worn_share
            wear = rng.uniform(*P['tread_life'])
            age = rng.uniform(*P['pack_age'])
            capd = rng.uniform(-1.0, 1.0)
            noise = rng.normal(size=3)
            s0 = rng.random()
            ttf = rng.exponential(size=3)
            mr, g = rng.random(), rng.random()
            base = u.key
            peak = (1.0 + UV.actuator_peak * d[0]) * (1.0 - UV.worn_derate * worn)
            mu = (1.0 + UV.wheel_mu * d[1] / BASES[base].wheel.mu) * (1.0 - wear * UV.tread_wear_max / 0.9)
            mass = 1.0 + UV.mass * d[2]
            if rng_pack is None:
                cap = BASES[base].pack_wh * (1.0 + UV.pack_capacity * capd) * (
                    1.0 - (1.0 - UV.pack_fade[0]) * age / UV.pack_fade[1])
            else:
                zc, zf = rng_pack.standard_normal(2)
                cap = BASES[base].pack_wh * (P['pack_mean_rel'] + P['pack_cv'] * zc) * (
                    1.0 - (1.0 - UV.pack_fade[0]) * age / UV.pack_fade[1] * max(0.0, 1.0 + P['pack_fade_sd'] * zf))
            est = (peak * (1.0 + sd[0] * noise[0]), mu + sd[1] * noise[1] / BASES[base].wheel.mu,
                   mass * (1.0 + sd[2] * noise[2]))
            if cfg.variance:
                self.true_key[u.id] = variant(base, peak, mu, mass)
                u.key = variant(base, *est)
                self.vt[u.id], self.ve[u.id] = (peak, mu, mass), est
                self.cap[u.id] = cap
            else:
                self.true_key[u.id] = base
                self.vt[u.id] = self.ve[u.id] = (1.0, 1.0, 1.0)
                self.cap[u.id] = BASES[base].pack_wh
            lo, hi = cfg.soc0
            self.wh[u.id] = (lo + (hi - lo) * s0 if cfg.energy else 1.0) * self.cap[u.id]
            self.t_wh[u.id] = 0.0
            self.ttf[u.id] = dict(wheel=ttf[0], module=ttf[1], latch=ttf[2])
            self.clock[u.id] = [0.0, 0.0]                      # operating s, loaded-latched joint s
            ms = np.cumsum(P['mode_split'])
            lo_g, hi_g = P['weak_gain']
            self.fmode[u.id] = (MODES[int(np.searchsorted(ms, mr * ms[-1]))], lo_g + (hi_g - lo_g) * g)
        if cfg.variance:
            for s in fleet.bodies.values():
                s.free = max(s.free, UV.selftest_s)
        self.broken, self.pending, self.short = set(), [], set()
        self.events, self.pvo = [], []
        self.blocked = self.in_truth = self.is_clone = False
        self._new = None
        self.dock_fail = [0, 0, 0]
        self.dock_aborts = self.n_home = self.e_reject = 0
        self._pe, self._leg = {}, {}

    def clone(self, c):
        n = copy.copy(self)
        n.wh, n.t_wh, n.broken = dict(self.wh), dict(self.t_wh), set(self.broken)
        n.clock = {k: list(v) for k, v in self.clock.items()}
        n.ttf = {k: dict(v) for k, v in self.ttf.items()}
        n.pending, n.events, n.pvo = [], [], []
        n.dock_fail = list(self.dock_fail)
        n.is_clone, n.blocked, n._new = True, False, None
        return n

    # ---------------------------------------------------------------------------------------- energy state
    @staticmethod
    def owner(fleet):
        return {uid: b for b, s in fleet.bodies.items() for uid in s.units}

    def soc(self, fleet, uid, t, owner):
        """Wh of a unit at t: idle drain away from the depot, charging at the depot, since its last update."""
        wh, tl = self.wh[uid], self.t_wh[uid]
        b = owner.get(uid)
        if b is None:
            return wh
        s = fleet.bodies[b]
        st = max(tl, s.free)
        if t > st:
            if s.node == fleet.w.depot:
                return charge(wh, self.cap[uid], t - st)
            return max(0.0, wh - BASES[fleet.units[uid].key].p_idle * (t - st) / 3600.0)
        return wh

    def sync(self, fleet, uids, t, owner):
        for uid in uids:
            self.wh[uid] = self.soc(fleet, uid, t, owner)
            self.t_wh[uid] = max(t, self.t_wh[uid])

    def p_empty(self, u):
        k = (u.key, tuple(u.att))
        if k not in self._pe:
            self._pe[k] = p_drive(F.compose([u]))
        return self._pe[k]

    def e_home(self, fleet, u, node):
        if node == fleet.w.depot:
            return 0.0
        tt = fleet.router.time(F.compose([u]), node, fleet.w.depot, fleet._sig([u], 'row'))
        return tt * self.p_empty(u) / 3600.0

    def job_energy(self, units, phases, bb, drawbar, t_wait=0.0):
        """Wh per unit: empty travel at its own power, idle while docking and handling, an equal share of the loaded
        body's power while carrying."""
        _, tm, tb, tw, tg = phases
        PL = p_drive(bb, drawbar) / len(units) if (bb is not None and tg > 0) else None
        out = []
        for u in units:
            pi = BASES[u.key].p_idle
            out.append((self.p_empty(u) * tm + pi * (tb + tw + t_wait) + (PL if PL is not None else pi) * tg)
                       / 3600.0)
        return out

    def _block(self, fleet, members):
        self.e_reject += 1
        for b in members:
            s = fleet.bodies.get(b)
            if s is not None and s.node == fleet.w.depot:
                self.blocked = True

    # ---------------------------------------------------------------------------------------- planning hooks
    def plan_ok(self, fleet, job, units, shape, latched, mounts, phases, bb, drawbar, groups=None):
        """Called by Fleet._eval / _coalitions for every option: records what execution needs and rejects options
        that are infeasible on energy (the unit must keep the reserve after the job and the trip home)."""
        used = {u.id for u in units}
        job.info = dict(units=[(u.id, list(u.att)) for u in units], shape=shape, latched=latched,
                        mounts=dict(mounts), phases=phases, drawbar=drawbar, bb=bb,
                        groups=[[u.id for u in g] for g in groups] if groups else None,
                        msets=[[i for i in fleet.bodies[b].units if i in used] for b in job.members])
        if self.in_truth or min(job.members) < 0:
            return True
        task = fleet.w.tasks[job.task]
        if (tuple(sorted(used)), task.id) in self.short:      # executed and fell short before: learned infeasible
            return False
        if not self.cfg.energy:
            return True
        e = self.job_energy(units, phases, bb, drawbar)
        owner = self.owner(fleet)
        for u, eu in zip(units, e):
            if (self.soc(fleet, u.id, phases[0], owner) - eu - self.e_home(fleet, u, task.b)
                    < self.cfg.reserve * self.cap[u.id]):
                self._block(fleet, job.members)
                return False
        job.info['e'] = e
        return True

    def _leg_energy(self, fleet, st, j, k):
        """(carry seconds, loaded power W) of one frozen-body leg (SSI chains), cached."""
        key = (st['sig'], j, k)
        if key not in self._leg:
            tk = fleet.w.tasks[j]
            units = st['units']
            tg, PL = 0.0, 0.0
            if tk.kind != 'inspect':
                sp = spec(tk, k)
                tg = self.carry_time(fleet, [units], 'row', sp, tk.a, tk.b)
                r = self.loaded([units], 'row', sp)
                PL = p_drive(r[0], sp['drawbar']) if r is not None else 0.0
                tg = tg if math.isfinite(tg) else 0.0
            self._leg[key] = (tg, PL)
        return self._leg[key]

    def _chain_E(self, fleet, st, tail):
        units = st['units']
        pe = sum(self.p_empty(u) for u in units)
        pi = sum(BASES[u.key].p_idle for u in units)
        node, E = st['node'], 0.0
        for j, k, core in tail:
            tk = fleet.w.tasks[j]
            tt = fleet.tt(st, node, tk.a)
            tg, PL = self._leg_energy(fleet, st, j, k)
            E += pe * tt + PL * tg + pi * max(core - tg, 0.0)
            node = tk.b
        return E / 3600.0, node

    def _units_ok(self, fleet, units, t, E_body, node, members):
        owner = self.owner(fleet)
        for u in units:
            if (self.soc(fleet, u.id, t, owner) - E_body / len(units) - self.e_home(fleet, u, node)
                    < self.cfg.reserve * self.cap[u.id]):
                self._block(fleet, members)
                return False
        return True

    def chain_ok(self, fleet, st, tail):
        """SSI / ITAGS hook: a frozen body's tentative leg chain must keep its units above the reserve."""
        if not self.cfg.energy:
            return True
        E, node = self._chain_E(fleet, st, tail)
        b = next(b for b, s in fleet.bodies.items() if s.units == [u.id for u in st['units']])
        return self._units_ok(fleet, st['units'], st['t'], E, node, [b])

    def pair_ok(self, fleet, s1, s2, task, core):
        if not self.cfg.energy:
            return True
        sp = spec(task, 1)
        g = [s1['units'], s2['units']]
        tg = self.carry_time(fleet, g, 'row', sp, task.a, task.b)
        r = self.loaded(g, 'row', sp)
        PL = p_drive(r[0]) if r is not None else 0.0
        n = len(g[0]) + len(g[1])
        for st in (s1, s2):
            E, node = self._chain_E(fleet, st, st['tail'])
            tt = fleet.tt(st, node, task.a)
            share = len(st['units']) / n
            E += (sum(self.p_empty(u) for u in st['units']) * tt + share * PL * (tg if math.isfinite(tg) else 0.0)
                  + sum(BASES[u.key].p_idle for u in st['units']) * max(core - tg, 0.0)) / 3600.0
            b = next(b for b, s in fleet.bodies.items() if s.units == [u.id for u in st['units']])
            if not self._units_ok(fleet, st['units'], st['t'], E, task.b, [b]):
                return False
        return True

    # ---------------------------------------------------------------------------------------- truth
    @contextmanager
    def truth(self, fleet, task):
        saved = (fleet.units, fleet.w.horizon, fleet.home)
        fleet.units = [F.Unit(u.id, self.true_key[u.id], list(u.att)) for u in fleet.units]
        fleet.w.horizon, fleet.home = INF, False
        task.value_at = lambda tt, _w=task.worth: _w          # instance override: execution is not value-gated
        self.in_truth = True
        try:
            yield
        finally:
            fleet.units, fleet.w.horizon, fleet.home = saved
            del task.value_at
            self.in_truth = False

    def truth_eval(self, fleet, job, t):
        info, task = job.info, fleet.w.tasks[job.task]
        with self.truth(fleet, task):
            if job.kind == 'coalition':
                want = sorted(map(tuple, job.groups))
                return next((j for j in fleet._coalitions(task, list(job.members), t)
                             if sorted(map(tuple, j.groups)) == want), None)
            tu = [F.Unit(uid, self.true_key[uid], att) for uid, att in info['units']]
            return fleet._eval(task, list(job.members), tu, info['shape'], t, info['latched'], info['mounts'])

    def sample_dock(self, rounds):
        """Seconds for `rounds` sequential dock rounds and whether one was aborted. Each attempt succeeds with
        P_DOCK; a failure is a capture / latch / verify failure, detected after its share of the attempt, plus a
        back-off; after DOCK_MAX_ATTEMPTS the merge is aborted."""
        tot = 0.0
        for _ in range(rounds):
            if not self.cfg.dock:                               # base executor's model: retry until success
                tot += self.rng.geometric(F.P_DOCK) * F.T_DOCK_NOM
                continue
            for _ in range(P['dock_max_attempts']):
                if self.rng.random() < F.P_DOCK:
                    tot += F.T_DOCK_NOM
                    break
                st = int(self.rng.choice(3, p=P['dock_fail_split']))
                self.dock_fail[st] += 1
                tot += P['dock_fail_frac'][st] * F.T_DOCK_NOM + P['t_backoff']
            else:
                self.dock_aborts += 1
                return tot, True
        return tot, False

    def dock_rounds(self, fleet, job):
        if job.kind == 'latched' and len(job.members) > 1:
            return math.ceil(math.log2(len(job.members)))
        if job.kind == 'coalition' and fleet.policy not in ('coalition', 'menu') and len(job.groups[0]) > 1:
            return math.ceil(math.log2(len(job.groups[0])))
        return 0

    # ---------------------------------------------------------------------------------------- commit hooks
    def before_commit(self, fleet, job, t):
        if job.kind == 'resp':
            self.commit_response(fleet, job, t)
            return None
        info, task = job.info, fleet.w.tasks[job.task]
        owner = self.owner(fleet)
        self.sync(fleet, [i for b in job.members for i in fleet.bodies[b].units], t, owner)
        uids = [uid for uid, _ in info['units']]
        if not fleet.sampled:
            if self.cfg.energy and 'e' in info:
                for uid, e in zip(uids, info['e']):
                    self.wh[uid] -= e
                    self.t_wh[uid] = job.t_end
            return job
        # ---- sampled: execute on the true unit values, sampled docks and fault clocks
        tj = self.truth_eval(fleet, job, t) if self.cfg.variance else job
        ph = info['phases']
        rec = dict(t=t, task=task.kind, kind=job.kind, n=job.n, pred_dur=job.t_end - t,
                   pred_dock=self.dock_rounds(fleet, job) * F.T_DOCK_NOM / F.P_DOCK,
                   pred_wh=sum(info.get('e', [])), fault='')
        for nm, i in (('peak', 0), ('mu', 1), ('mass', 2)):
            rec[nm + '_est'] = float(np.mean([self.ve[u][i] for u in uids]))
            rec[nm + '_true'] = float(np.mean([self.vt[u][i] for u in uids]))
        ev = None
        if tj is None:                                          # true capability short of the estimate
            self.short.add((tuple(sorted(uids)), task.id))
            t_ev = ph[0] + ph[1] + ph[2] + ph[3] / 2
            ev = dict(type='shortfall', t=t_ev)
            tph, t_end, items, bb_t = ph, job.t_end, job.items, info['bb']
            rec.update(obs_dur=INF, obs_dock=rec['pred_dock'], fault='shortfall')
        else:
            tph = tj.info['phases']
            rounds = self.dock_rounds(fleet, job)
            dock_s, aborted = self.sample_dock(rounds) if rounds else (0.0, False)
            tph = (tph[0], tph[1], tph[2] - rounds * F.T_DOCK_NOM / F.P_DOCK + dock_s, tph[3], tph[4])
            t_end = sum(tph)
            items, bb_t = min(job.items, tj.items), tj.info['bb']
            rec.update(obs_dur=t_end - t, obs_dock=dock_s)
            if aborted:
                ev = dict(type='dockabort', t=tph[0] + tph[1] + dock_s)
                rec['fault'] = 'dockabort'
            elif self.cfg.hazard > 0:
                ev = self.sample_fault(fleet, job, uids, tph, t_end)
                if ev:
                    rec['fault'] = ev['type'] + '-' + ev['sub']
        job.t_end, job.items = t_end, items
        job.value = task.value_at(t_end) * items if t_end <= fleet.w.horizon else 0.0
        tu = [F.Unit(uid, self.true_key[uid], att) for uid, att in info['units']]
        e = self.job_energy(tu, tph, bb_t, info['drawbar'], t_wait=tph[0] - t)
        rec['obs_wh'] = sum(e)
        t_stop = ev['t'] if ev else t_end
        for uid, eu in zip(uids, e):
            self.wh[uid] = max(0.0, self.wh[uid] - eu)
            self.t_wh[uid] = t_end
            c = self.clock[uid]
            c[0] += max(0.0, min(t_end, t_stop) - tph[0])
            c[1] += self._latch_share(job, uid) * max(0.0, min(t_end, t_stop) - (tph[0] + sum(tph[1:4])))
        if ev:
            ev.update(job=job, uids=uids, e=e, t_start=t, phases=tph)
            self._new = ev
        if not self.is_clone:
            self.pvo.append(rec)
        return job

    def _latch_share(self, job, uid):
        """Loaded latched joints carried per unit (spanning tree of each latched group, shared equally)."""
        if job.kind == 'latched' or (job.n > 1 and not job.groups):   # a docked body (persisting or frozen) carries
            n = job.n                                                   # its latches too (review 12-07)
            return (n - 1) / n if n > 1 else 0.0
        for g in job.groups or ():
            if uid in g and len(g) > 1:
                return (len(g) - 1) / len(g)
        return 0.0

    def sample_fault(self, fleet, job, uids, ph, t_end):
        """Earliest fault onset in the job from the units' operating-time clocks (exponential, drawn at start)."""
        h = self.cfg.hazard / 3600.0
        t0 = ph[0]
        carry0 = t0 + ph[1] + ph[2] + ph[3]
        best = None
        for uid in uids:
            op, lt = self.clock[uid]
            for sub, rate in (('wheel', h), ('module', h * self.cfg.module_share)):
                if rate > 0:
                    on = t0 + self.ttf[uid][sub] / rate - op
                    if on < t_end and (best is None or on < best[0]):
                        best = (on, sub, uid)
            sh = self._latch_share(job, uid)
            if sh > 0 and ph[4] > 0 and self.cfg.latch_share > 0:
                on = max(carry0, carry0 + (self.ttf[uid]['latch'] / (h * self.cfg.latch_share) - lt) / sh)
                if on < t_end and (best is None or on < best[0]):
                    best = (on, 'latch', uid)
        if best is None:
            return None
        on, sub, uid = best
        mode, g = self.fmode[uid] if sub == 'wheel' else ('dead', 0.0)
        if sub == 'latch':
            self.ttf[uid]['latch'] += self.rng.exponential()   # the latch is re-made; its clock restarts
            mode, uid_f = 'latch', None
        else:
            uid_f = uid
        if on < carry0 or ph[4] <= 0:                          # before the load moves: found at the pickup check
            return dict(type='abort', sub=sub, uid=uid_f, mode=mode, gain=g, t=max(on, t0 + ph[1] + ph[2]))
        return dict(type='carry', sub=sub, uid=uid_f, mode=mode, gain=g, t=on, tau=on - carry0)

    def after_commit(self, fleet, job, t):
        if self._new is None:
            return
        ev, self._new = self._new, None
        keep = set(job.split_extra)
        ev['bodies'] = sorted(b for b, s in fleet.bodies.items() if keep & set(s.units))
        self.pending.append(ev)

    # ---------------------------------------------------------------------------------------- events
    def next_times(self, fleet, t):
        out = {e['t'] for e in self.pending if e['t'] > t}
        if self.blocked and t + P['t_tick'] <= fleet.w.horizon:
            out.add(t + P['t_tick'])
        return out

    def on_event(self, fleet, t):
        self.blocked = False
        while True:
            due = [e for e in self.pending if e['t'] <= t + 1e-9]
            if not due:
                break
            ev = min(due, key=lambda e: e['t'])
            self.pending.remove(ev)
            self.resolve(fleet, ev, t)
        if self.cfg.energy:
            self.send_home(fleet, t)

    def send_home(self, fleet, t):
        owner = self.owner(fleet)
        for b, s in list(fleet.bodies.items()):
            if s.free > t or s.node == fleet.w.depot:
                continue
            if any(self.soc(fleet, u, t, owner) < self.cfg.soc_home * self.cap[u] for u in s.units):
                us = fleet.us(b)
                tt = fleet.router.time(F.compose(us), s.node, fleet.w.depot, fleet._sig(us, 'row'))
                if math.isfinite(tt):
                    fleet.commit(F.Job(-1, [b], len(us), 'resp', t + tt, 0, 0.0,
                                       info=dict(resp='home', plan=dict(resp='home', bid=b))), t)

    def resolve(self, fleet, ev, t):
        job = ev['job']
        task = fleet.w.tasks[job.task]
        if any(b not in fleet.bodies for b in ev['bodies']):
            return
        fleet.value -= job.value                                 # credited at commit; the job did not finish
        fleet.log.append((t, t, task.id, task.kind, 'fault-' + ev['type'], job.n, -job.items, -round(job.value, 2)))
        fleet.timeline.append((t, -job.value))
        span = max(job.t_end - ev['t_start'], 1e-9)
        for uid, e in zip(ev['uids'], ev['e']):                  # energy of the part not driven
            self.wh[uid] += e * max(0.0, job.t_end - t) / span
            self.t_wh[uid] = t
        for b in ev['bodies']:
            del fleet.bodies[b]
        rec = dict(t=t, type=ev['type'], sub=ev.get('sub', ''), mode=ev.get('mode', ''), task=task.kind,
                   job_kind=job.kind, n=job.n, planned=job.value, resp='', child=None, n_opts=0)
        fu = ev.get('uid')
        if ev['type'] in ('abort', 'dockabort', 'shortfall'):
            fleet.remaining[task.id] += job.items
            if fu is not None:
                self.broken.add(fu)
            groups = job.info['msets'] if ev['type'] == 'dockabort' else (job.groups or [ev['uids']])
            for g in groups:
                g = [i for i in g if i not in self.broken]
                if g:
                    self._body(fleet, g, task.a, t)
            if not self.is_clone:
                self.events.append(rec)
            return
        # ---- mid-carry: stop at the fault point, the item waits on the body; the planner chooses a response
        x = self.fault_node(fleet, ev, job, task)
        child = self.child_task(fleet, task, x, job.items, t)
        bid = self._body(fleet, list(ev['uids']), x, t)
        opts = self.responses(fleet, ev, job, task, bid, child, x, t)
        best = self.choose_response(fleet, opts, t)
        rec.update(resp=best.info['resp'], child=child.id, n_opts=len(opts), est=best.info.get('est'),
                   opts=' '.join(sorted({o.info['resp'] for o in opts})))
        if not self.is_clone:
            self.events.append(rec)
        fleet.commit(best, t)

    def _body(self, fleet, uids, node, free):
        bid = fleet.next_id
        fleet.bodies[bid] = F.BodyS(bid, list(uids), node, free=free)
        fleet.next_id += 1
        return bid

    def child_task(self, fleet, task, x, k, t):
        """The carried item, reopened at the fault point (held on the faulty body until a response drops it)."""
        w = fleet.w
        cid = len(w.tasks)
        if task.kind in ('reach', 'grasp'):                     # once off the shelf / bench it is a floor pick
            c = replace(task, id=cid, kind='move', a=x, n_items=1, length=0.3, width=0.2, divisible=True,
                        height=0.0)
        else:
            c = replace(task, id=cid, a=x, n_items=k if (task.kind == 'move' and task.divisible) else 1)
        c.release, c.deadline = t, task.release + task.deadline - t
        c.parent = getattr(task, 'parent', task.id)
        w.tasks.append(c)
        fleet.remaining[cid] = 0
        return c

    # ---------------------------------------------------------------------------------------- geometry of a fault
    def loaded(self, groups, shape, sp):
        """(body, coalition members, speed factor) carrying the load, or None if it cannot hold it."""
        it = Item(sp['mass'], None, 0.15, sp['L'], sp['W'])
        if len(groups) == 2:
            if not groups[0] or not groups[1]:
                return None
            cb = F.coalition_body(groups[0], groups[1], it)
            if mech.tip_margin(cb) < mech.TIP_MARGIN or not mech.wheel_load_ok(cb):
                return None
            return cb, [F.compose(groups[0]), F.compose(groups[1])], F.FORM_SPEED
        units = groups[0]
        if not units:
            return None
        bb = F.compose(units, shape if len(units) > 1 else 'row')
        if sp['kind'] == 'move' and sp['div']:
            slots = list(bb.cells)
            for j in range(sp['k']):
                bb.items.append(Item(sp['mass'], slots[j % len(slots)], 0.15, sp['L'], sp['W']))
            if mech.tip_margin(bb) < mech.TIP_MARGIN or not mech.wheel_load_ok(bb):
                return None
        elif sp['kind'] == 'move':
            if not mech.carry_ok(bb, it):
                return None
            bb.items.append(it)
        elif sp['kind'] in ('reach', 'grasp'):
            bb.items.append(Item(sp['mass'], None, 0.1))
        return bb, None, 1.0

    def carry_time(self, fleet, groups, shape, sp, a, b):
        r = self.loaded(groups, shape, sp)
        if r is None:
            return INF
        body, members, sf = r
        sig = ('fx', tuple(fleet._sig(g, shape) for g in groups), sp['kind'], sp['k'], fleet._rnd(sp['mass'], 1),
               sp['L'], sp['W'], sp['div'], fleet._rnd(sp['drawbar'], 1))
        return fleet.router.time(body, a, b, sig, sp['drawbar'], members, sf)

    def path(self, fleet, body, a, b, sig, drawbar, members, sf):
        R = fleet.router
        return R.search(body, a, b, lambda k, sgn: R.edge_time(body, R.w.edges[k], sgn, drawbar, members, sf, sig))[1]

    def fault_node(self, fleet, ev, job, task):
        """Where the body is at the onset: a node inserted on the edge it is driving (same terrain on both parts;
        a gap stays on the part not yet crossed)."""
        sp = spec(task, job.items)
        shape = job.info['shape']
        gid = job.groups or [ev['uids']]
        groups = [[F.Unit(i, self.true_key[i], list(fleet.units[i].att)) for i in g] for g in gid]
        r = self.loaded(groups, shape, sp)
        if r is None:
            return task.a
        body, members, sf = r
        sig = ('fxp', tuple(fleet._sig(g, shape) for g in groups), sp['kind'], sp['k'], fleet._rnd(sp['mass'], 1),
               sp['L'], sp['W'], sp['div'], fleet._rnd(sp['drawbar'], 1))
        route = self.path(fleet, body, task.a, task.b, sig, sp['drawbar'], members, sf)
        tot = sum(s[4] for s in route)
        if not route or tot <= 0:
            return task.a
        tau = ev['tau'] * tot / max(ev['phases'][4], 1e-9)
        cum = 0.0
        for u, v, k, sgn, te in route:
            if cum + te >= tau:
                f = (tau - cum) / te
                if f < 0.02:
                    return u
                if f > 0.98:
                    return v
                return self.split_edge(fleet, k, sgn, f)
            cum += te
        return task.b

    def split_edge(self, fleet, k, sgn, f):
        w = fleet.w
        e = w.edges[k]
        fa = f if sgn > 0 else 1.0 - f                          # fraction from e.a
        x = len(w.xy)
        w.xy = np.vstack([w.xy, (w.xy[e.a] + fa * (w.xy[e.b] - w.xy[e.a]))[None]])
        e2 = replace(e, a=x, length=max(e.length * (1.0 - fa), 1e-3))
        e.b, e.length = x, max(e.length * fa, 1e-3)
        if e2.gap > 0:
            ahead, behind = (e2, e) if sgn > 0 else (e, e2)
            (behind if f < 0.5 else ahead).gap = 0.0
        if getattr(e2, 'step', 0.0) > 0:                         # a step obstacle stays on one part, like a gap
            ahead, behind = (e2, e) if sgn > 0 else (e, e2)
            (behind if f < 0.5 else ahead).step = 0.0
        w.edges.append(e2)
        fleet.router.adj = w.adj()
        fleet.router.tcache.clear()                              # edge k now ends at the new node
        return x

    # ---------------------------------------------------------------------------------------- responses
    def deg_key(self, fleet, plan, keyf):
        fu, mode = plan['fu'], plan['mode']
        if fu is None:
            return None
        k = keyf(fu)
        if mode == 'weak':
            return degrade(k, 'weak', plan['gain'])
        if mode in ('coast', 'dead'):
            return degrade(k, mode, P['tau_backdrive'])
        # locked: the wheel slides along its roller axis under its share of the loaded group's weight
        g = next(g for g in plan['groups0'] if fu in g)
        us = [F.Unit(i, keyf(i), list(fleet.units[i].att)) for i in g]
        r = self.loaded([us], plan['shape'], plan['sp']) if len(plan['groups0']) == 1 else None
        M = r[0].mass if r is not None else sum(BASES[u.key].mass for u in us) + plan['sp']['mass'] / 2
        Nw = M * mech.G / (4 * len(g))
        b = BASES[k]
        return degrade(k, 'locked', P['mu_locked'] * Nw * b.wheel.radius / math.sqrt(2) / b.motor.tau_stall)

    def plan_time(self, fleet, plan, keyf, dock=None):
        """Seconds of a response from now: helpers' travel, docking / forming / transfer, carry on the resulting
        body (the faulty wheel derated) to the destination, handling there."""
        hel = 0.0
        for hb, uids, split, node, free in plan['helpers']:       # a busy helper comes after its own job
            us = [F.Unit(i, keyf(i), list(fleet.units[i].att)) for i in uids]
            hel = max(hel, max(free - plan['t'], 0.0) + (F.T_SPLIT if split else 0.0)
                      + fleet.router.time(F.compose(us), node, plan['x'], fleet._sig(us, 'row')))
        dk = plan['n_docks'] * F.T_DOCK_NOM / F.P_DOCK if dock is None else dock
        dkey = self.deg_key(fleet, plan, keyf)
        groups = [[F.Unit(i, dkey if i == plan['fu'] else keyf(i), list(fleet.units[i].att)) for i in g]
                  for g in plan['groups']]
        tc = self.carry_time(fleet, groups, plan['shape'], plan['sp'], plan['x'], plan['dest'])
        return dict(hel=hel, dock=dk, tc=tc, total=hel + plan['prep'] + dk + tc + plan['dw'])

    def responses(self, fleet, ev, job, task, bid, child, x, t):
        keyf = lambda i: fleet.units[i].key                     # noqa: E731 (planner view: self-test estimates)
        fu, sub = ev['uid'], ev['sub']
        k = job.items
        groups0 = [list(g) for g in job.groups] if job.groups else [list(ev['uids'])]
        sp = spec(task, k)
        base = dict(bid=bid, fu=fu, mode=ev['mode'], gain=ev['gain'], x=x, dest=task.b, sp=sp,
                    dw=dest_work(task, k), drop=drop_time(task, k), child=child.id, items=k,
                    shape=job.info['shape'], groups0=groups0, helpers=[], n_docks=0, prep=0.0, t=t)
        can_latch = fleet.policy == 'splitmerge'
        can_coal = fleet.policy in ('coalition', 'menu', 'splitmerge')
        opts = []

        def add(resp, **kw):
            plan = dict(base, resp=resp, **kw)
            pt = self.plan_time(fleet, plan, keyf)
            if not math.isfinite(pt['total']) or t + pt['total'] > fleet.w.horizon:
                return
            if self.cfg.energy and plan['helpers'] and not self._helpers_ok(fleet, plan, pt, t):
                return
            n = sum(len(g) for g in plan['groups'])
            t_end = t + pt['total']
            opts.append(F.Job(child.id, [bid] + [h[0] for h in plan['helpers']], n, 'resp', t_end, k,
                              child.value_at(t_end) * k, info=dict(resp=resp, plan=plan)))

        units_b = list(ev['uids'])
        opts.append(F.Job(child.id, [bid], len(units_b), 'resp', t + base['drop'], k, 0.0,
                          info=dict(resp='unload', plan=dict(base, resp='unload', groups=groups0))))
        if sub == 'latch':
            add('support', groups=groups0, n_docks=1)              # the halves re-dock and carry on
            return opts
        add('limp', groups=groups0)
        g_fu = next(g for g in groups0 if fu in g)
        # helpers: idle bodies, or busy ones after their current job (the planner keeps no reserve)
        idle = [b for b in fleet.bodies if b != bid]
        trav = {b: max(fleet.bodies[b].free - t, 0.0) + fleet.travel(b, x, t) for b in idle}
        near = sorted((b for b in idle if math.isfinite(trav[b])), key=lambda b: trav[b])[:3]
        for hb in near:                                          # temporary support under the load
            s = fleet.bodies[hb]
            sets = ([(s.units, False)] if len(s.units) <= 2 else [(s.units[:2], True)])
            if len(s.units) > 1:
                sets.append((s.units[:1], True))
            for hu, split in sets:
                if not can_latch and split:
                    continue
                if can_latch:
                    groups = [g + list(hu) if g is g_fu else g for g in groups0]
                    add('support', groups=groups, helpers=[(hb, list(hu), split, s.node, s.free)], n_docks=1)
                elif can_coal and len(groups0) == 1 and task.kind == 'move' and not task.divisible:
                    add('support', groups=[groups0[0], list(hu)], helpers=[(hb, list(hu), False, s.node, s.free)],
                        prep=F.T_FORM)
        spares = sorted((b for b in idle if math.isfinite(trav[b])),
                        key=lambda b: (fleet.bodies[b].node != fleet.w.depot, trav[b]))[:3]
        for hb in spares:                                        # swap in a spare (from the depot first)
            s = fleet.bodies[hb]
            if len(s.units) > 1 and not can_latch:
                continue
            sid = s.units[0]
            groups = [[sid if i == fu else i for i in g] for g in groups0]
            if len(g_fu) == 1:
                prep = F.T_FORM if len(groups0) == 2 else 2 * base['drop']     # re-form / transfer the load
                add('swap', groups=groups, helpers=[(hb, [sid], len(s.units) > 1, s.node, s.free)], prep=prep)
            elif can_latch:
                add('swap', groups=groups, helpers=[(hb, [sid], len(s.units) > 1, s.node, s.free)], n_docks=1,
                    prep=F.T_SPLIT)
        return opts

    def _helpers_ok(self, fleet, plan, pt, t):
        owner = self.owner(fleet)
        n = sum(len(g) for g in plan['groups'])
        for hb, uids, split, node, free in plan['helpers']:
            for i in uids:
                u = fleet.units[i]
                e = (self.p_empty(u) * pt['hel'] + BASES[u.key].p_idle * (plan['prep'] + pt['dock'] + plan['dw'])
                     + 1.5 * self.p_empty(u) * pt['tc'] * max(1, len(uids)) / max(n, 1)) / 3600.0
                if self.soc(fleet, i, t, owner) - e - self.e_home(fleet, u, plan['dest']) < \
                        self.cfg.reserve * self.cap[i]:
                    return False
        return True

    def future(self, fleet, o, t, lam):
        """Greedy value of an unload: the best dispatch option for the reopened item from the other idle bodies."""
        plan = o.info['plan']
        cid = plan['child']
        fleet.remaining[cid] = plan['items']
        try:
            idle = [b for b, s in fleet.bodies.items() if s.free <= t and b != plan['bid']]
            opts = fleet.options(fleet.w.tasks[cid], idle, t) if idle else []
        finally:
            fleet.remaining[cid] = 0
        return max([op.value - lam * op.n * max(op.t_end - t, 1.0) for op in opts], default=0.0)

    def choose_response(self, fleet, opts, t):
        """The dispatch value logic: Rollout rolls every response out with its base policy (no top-K cut, responses
        are rare); greedy / auction policies score value - lam x bases x seconds, an unload by the best follow-up
        option for the dropped item."""
        if isinstance(fleet, F.Rollout):
            best, bv = None, -INF
            for o in opts:
                c = fleet.clone()
                c.__class__ = F.Fleet
                c.commit(o, t)
                c.loop([t], known=t)           # resume at t: bodies idle now are dispatched too
                o.info['est'] = c.value - fleet.value
                if c.value > bv:
                    best, bv = o, c.value
            return best
        lam = fleet.lam if (fleet.score == 'lam' or hasattr(fleet, 'bid_score')) else 0.0
        best, bs = None, -INF
        for o in opts:
            if o.info['resp'] == 'unload':
                sc = self.future(fleet, o, t, lam)
            else:
                sc = o.value - lam * o.n * max(o.t_end - t, 1.0)
            o.info['est'] = sc
            if sc > bs:
                best, bs = o, sc
        return best

    def commit_response(self, fleet, job, t):
        plan, resp = job.info['plan'], job.info['resp']
        owner = self.owner(fleet)
        bid = plan['bid']
        inv = [bid] + [h[0] for h in plan.get('helpers', [])]
        self.sync(fleet, [i for b in inv if b in fleet.bodies for i in fleet.bodies[b].units], t, owner)
        tru = (lambda i: self.true_key[i]) if fleet.sampled else (lambda i: fleet.units[i].key)
        B = fleet.bodies.pop(bid)
        if resp == 'home':
            us = [F.Unit(i, tru(i), list(fleet.units[i].att)) for i in B.units]
            tt = fleet.router.time(F.compose(us), B.node, fleet.w.depot, fleet._sig(us, 'row'))
            tt = tt if math.isfinite(tt) else job.t_end - t
            self._body(fleet, B.units, fleet.w.depot, t + tt)
            for u in us:
                self.wh[u.id] = max(0.0, self.wh[u.id] - self.p_empty(u) * tt / 3600.0)
                self.t_wh[u.id] = t + tt
            fleet.log.append((t, t + tt, -1, 'home', 'resp-home', len(us), 0, 0.0))
            if not self.is_clone:
                self.n_home += 1
            return
        fu = plan['fu']
        if fu is not None:
            self.broken.add(fu)
        cid = plan['child']
        child = fleet.w.tasks[cid]
        if resp == 'unload':
            fleet.remaining[cid] = plan['items']
            t_free = t + plan['drop'] + (F.T_SPLIT if fu is not None and len(B.units) > 1 else 0.0)
            groups = [[i for i in g if i not in self.broken] for g in plan['groups']]
            if fu is None and len(groups) == 1 and len(groups[0]) > 1:      # latch break: two halves
                g = groups[0]
                groups = [g[:(len(g) + 1) // 2], g[(len(g) + 1) // 2:]]
            for g in groups:
                if g:
                    self._body(fleet, g, plan['x'], t_free)
                    for i in g:
                        self.wh[i] = max(0.0, self.wh[i] - BASES[tru(i)].p_idle * (t_free - t) / 3600.0)
                        self.t_wh[i] = t_free
            fleet.log.append((t, t_free, cid, child.kind, 'resp-unload', len(B.units), 0, 0.0))
            return
        doomed = [e['t'] for e in self.pending for h in plan['helpers'] if h[0] in e['bodies']]
        if doomed:
            # executor truth: a helper's own job will fault before it can come; the item is dropped when that
            # becomes known (the planner and its rollouts never see pending faults)
            t_fail = min(doomed)
            fleet.remaining[cid] = plan['items']
            for g in plan['groups0']:
                g = [i for i in g if i not in self.broken]
                if g:
                    self._body(fleet, g, plan['x'], t_fail + plan['drop'])
            fleet.log.append((t, t_fail + plan['drop'], cid, child.kind, 'resp-failed', job.n, 0, 0.0))
            if self.events:
                self.events[-1]['failed'] = True
            return
        for hb, uids, split, node, free in plan['helpers']:
            s = fleet.bodies.pop(hb)
            rest = [i for i in s.units if i not in uids]
            if rest:
                fleet.splits += 1
                self._body(fleet, rest, s.node, max(t, s.free) + F.T_SPLIT)
        dock_s, aborted = (self.sample_dock(plan['n_docks']) if (fleet.sampled and plan['n_docks'])
                           else (None, False))
        pt = self.plan_time(fleet, plan, tru, dock=dock_s)
        if aborted or not math.isfinite(pt['total']):
            # the support / spare could not dock (or the true body cannot carry): the item is dropped here
            t_free = t + pt['hel'] + (dock_s or 0.0)
            fleet.remaining[cid] = plan['items']
            for g in plan['groups']:
                g = [i for i in g if i not in self.broken]
                if g:
                    self._body(fleet, g, plan['x'], t_free)
            fleet.log.append((t, t_free, cid, child.kind, 'resp-failed', job.n, 0, 0.0))
            return
        t_end = t + pt['total']
        val = child.value_at(t_end) * plan['items'] if t_end <= fleet.w.horizon else 0.0
        fleet.value += val
        fleet.merges += plan['n_docks']
        fleet.log.append((t, t_end, cid, child.kind, 'resp-' + resp, job.n, plan['items'], round(val, 2)))
        fleet.timeline.append((t_end, val))
        hel_ids = {i for h in plan['helpers'] for i in h[1]}
        final = []
        for g in plan['groups']:
            g2 = [i for i in g if i != fu]
            if g2:
                final += g2
                if fu in g:
                    fleet.splits += 1
                self._body(fleet, g2, plan['dest'], t_end + (F.T_SPLIT if fu in g else 0.0))
        # energy: helpers drive out empty; everyone idles while docking / handling and shares the carry
        r = self.loaded([[F.Unit(i, tru(i), list(fleet.units[i].att)) for i in g if i != fu]
                         for g in plan['groups']], plan['shape'], plan['sp'])
        PL = p_drive(r[0], plan['sp']['drawbar']) / max(len(final), 1) if r is not None else None
        for i in final:
            u = F.Unit(i, tru(i), list(fleet.units[i].att))
            e = (self.p_empty(u) * (pt['hel'] if i in hel_ids else 0.0)
                 + BASES[u.key].p_idle * (plan['prep'] + pt['dock'] + plan['dw'])
                 + (PL if PL is not None else 1.5 * self.p_empty(u)) * pt['tc']) / 3600.0
            self.wh[i] = max(0.0, self.wh[i] - e)
            self.t_wh[i] = t_end

    # ---------------------------------------------------------------------------------------- results
    def result(self, fleet, r):
        w = fleet.w
        orig = [tk for tk in w.tasks if getattr(tk, 'parent', None) is None]
        kids = {}
        for tk in w.tasks:
            if getattr(tk, 'parent', None) is not None:
                kids.setdefault(tk.parent, []).append(tk.id)
        worth = sum(tk.worth * (tk.n_items if tk.kind == 'move' and tk.divisible else 1) for tk in orig)
        done = sum(1 for tk in orig if fleet.remaining[tk.id] <= 0
                   and all(fleet.remaining[c] <= 0 for c in kids.get(tk.id, [])))
        r.update(worth=round(worth, 2), frac=round(fleet.value / worth, 4), tasks_done=done, n_tasks=len(orig))
        if fleet.sampled:
            r['docks_failed'] = sum(self.dock_fail)
        got = {}
        for l in fleet.log:
            got[l[2]] = got.get(l[2], 0.0) + l[7]
        for e in self.events:
            e['recovered'] = round(got.get(e['child'], 0.0), 2) if e.get('child') is not None else 0.0
        ev = self.events
        r.update(
            faults=sum(e['type'] == 'carry' for e in ev), aborts=sum(e['type'] == 'abort' for e in ev),
            dock_aborts=self.dock_aborts, shortfalls=sum(e['type'] == 'shortfall' for e in ev),
            dock_fail_capture=self.dock_fail[0], dock_fail_latch=self.dock_fail[1],
            dock_fail_verify=self.dock_fail[2], broken=len(self.broken), home_trips=self.n_home,
            energy_rejects=self.e_reject,
            soc_min=round(min(self.wh[u] / self.cap[u] for u in self.wh), 3),
            **{f'resp_{k}': sum(e['resp'] == k for e in ev) for k in RESPONSES})
        return r
