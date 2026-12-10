"""Electrical power and energy plug-in (D0023, critic F6): bus connectivity, 480 W per face, source limits, pack energy.

WHAT IT ENFORCES
  bus       : the units of a scene and their mated ACTIVE faces (both ports 'F100'; a blank carries no bus) form a
              graph.  A bus component is alive when it holds a source with energy left (pack, core buffer, or a unit
              named in `external`, e.g. the powered depot rail) AND a controller (a core, or an external unit).
              Drives on a dead bus have zero authority (actuator force range (0, 0): a backdrivable joint goes limp,
              the L-lin stays self-locked, a non-backdrivable gripper keeps the force it had).
  limits    : every mated face passes at most DockSpec.current x bus_v (20 A x 24 V = 480 W); a source delivers at most its rating
              (E pack 384 W, P pack 960 W, core buffer CORE_W).  The bus is an ideal router: any flow pattern inside
              those limits is allowed (max-flow), which is the upper bound of what real droop-shared packs deliver.
              So a P pack reaches 960 W only through two loaded faces.
  brownout  : when the demand of a component cannot be routed, every drive of that component gets a common derating
              factor lam in [0, 1) on its power ceiling (the electrical power it would draw at full force at its
              present speed): a drive asking less than lam x ceiling is untouched, the others are force-limited to
              the force that draws lam x ceiling.  This is a bus-voltage sag.  Electronics (core, sensors, drive
              idle) are served first.  lam is the largest value that routes (bisection on max-flow).
  energy    : every source has an energy store [J]; the electrical power actually drawn (computed from the forces the
              simulator applied) depletes it.  Packs supply first, in proportion to their ratings; a core buffer
              covers only what the packs cannot.  An empty source leaves the bus; a bus with none left is dead.

ELECTRICAL POWER OF A DRIVE (bus side)
  dc    : P = [ max(F v, 0) / eta + P_stall (F / F_stall)^2 ] / conv            (no regeneration)
          the copper loss of a DC motor on a linear torque-speed line, scaled so that the stall draw equals the
          datasheet stall power `peak_w` of the catalogue (JH 108 W, XM540 53 W, track 60 W, gripper 10 W), and the
          same factor eta = min(1, F_stall w0 / peak_w) on the mechanical term (gear and driver loss: 0.55 J-H,
          0.63 J-L, 0.76 wheel).  conv = 0.92 for the 12 V modules (catalogue s1), 1 otherwise.
  screw : (self-locking L-lin)  P = [ P0 (moving) + (peak_w - P0) clip((|F| - hold) / (F_sat - hold), 0, 1) ] / conv
          holding inside the screw's friction costs nothing; running unloaded costs P0; full rated push costs peak_w.
  A non-backdrivable drive without a simulated lock (gripper) draws nothing while it does not move.
  Fixed loads: core CORE_HOTEL_W, sensor SENSE_W, each powered drive module IDLE_W.

ASSUMED VALUES are in PowerParams, each with its sensitivity in docs/experiments/PW1/REPORT.md.

PLUG-IN INTERFACE (for the episode loop)
  p = PowerModel(...); p.attach(compiled)             # again after every recompile: energy is kept by unit id
  events = p.step(model, data)                        # once per step AFTER mj_step; cheap, solves every `every` steps
  p.can_latch(a, pa, b, pb) / p.can_release(a, b)     # one side must be a powered active face
  p.charge(uid, joules)                               # latch actuation, draw-in work
  p.detach()                                          # restores the model's actuator force ranges
As a hook of forge.sim.episode.Episode the same object works unchanged: rebind(ep) = attach(ep.c, ep.overrides),
post(ep) = step and ep.log of every event.
The plug-in changes the force range of drives (and nothing else) and never writes the model itself: every change goes
through forge.sim.episode.Overrides (the episode's own `ep.overrides` as a hook, a private one stand-alone), owner
'power', so it is journalled, reversible and seen by the audit as sanctioned (S3E)."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import mujoco

FACE_W_DEFAULT = 480.0


@dataclass(frozen=True)
class PowerParams:
    face_w: float | None = None     # W per mated face; None -> catalogue DockSpec.current x bus_v (480)
    core_w: float = 60.0            # W the core's 20 Wh buffer can deliver (A: 3C; P3 '20 min of base driving')
    core_hotel_w: float = 15.0      # W controller + radio + IMU + camera (A; = forge.analytic.mech.PEAK_W['core'])
    sense_w: float = 3.0            # W per V-sense (A; D435 about 1.5-3.5 W, RPLIDAR A1 about 2.5 W)
    idle_w: float = 1.0             # W electronics of each powered drive module (A; servo standby 0.5-2 W)
    conv_eff: float = 0.92          # 12 V converter (catalogue s1, A)
    lin_noload_w: float = 12.0      # W L-lin running unloaded (A: about 1 A at 12 V)
    v_eps: float = 1e-4             # rad/s or m/s below which a drive counts as not moving
    require_core: bool = True       # drives need a controller on their bus
    sat_frac: float = 0.98          # a capped drive within this fraction of its cap is taken to want its ceiling
    lam_tol: float = 1e-3           # bisection tolerance on the derating factor


def _catalog_act(type_):
    """(peak_w, native_v, backdrivable) of a module type from catalogue v1, or None."""
    try:
        from forge.spec.catalog_v1 import CATALOG
        for key in (type_, type_[:-1] if type_.endswith('R') else type_):
            try:
                var = CATALOG.variant(key)
            except Exception:
                continue
            if var.act:
                a = var.act[0]
                return a.peak_w, a.native_v, a.backdrivable
    except Exception:
        pass
    return None


def _face_w(p):
    if p.face_w is not None:
        return p.face_w
    try:
        from forge.spec.catalog_v1 import CATALOG
        d = CATALOG.dock
        return float(d.current * d.bus_v)
    except Exception:
        return FACE_W_DEFAULT


def _maxflow(cap, s, t):
    """Edmonds-Karp on a dict-of-dicts residual graph (modified in place). Returns the flow value."""
    total = 0.0
    while True:
        prev = {s: None}
        q = [s]
        for u in q:
            if u == t:
                break
            for v, c in cap[u].items():
                if c > 1e-9 and v not in prev:
                    prev[v] = u
                    q.append(v)
        if t not in prev:
            return total
        b, v = float('inf'), t
        while prev[v] is not None:
            b = min(b, cap[prev[v]][v]); v = prev[v]
        v = t
        while prev[v] is not None:
            u = prev[v]
            cap[u][v] -= b
            cap[v][u] = cap[v].get(u, 0.0) + b
            v = u
        total += b


class _Bus:
    """One bus component: units, face edges, sources, the drives on it."""

    def __init__(self, units):
        self.units = list(units)
        self.ix = {u: i for i, u in enumerate(self.units)}
        self.edges = []            # (i, j, mate key)
        self.sources = []          # uids
        self.controller = False
        self.fixed = np.zeros(len(self.units))
        self.acts = np.zeros(0, int)       # indices into the model-wide drive arrays
        self.act_unit = np.zeros(0, int)   # local unit index of each drive
        self.alive = False
        self.why = ''
        self.safe = False          # worst-case demand routes: no solve ever needed
        self.guar = None           # a routable unit-demand vector (fast path: D <= guar)
        self.lam = 1.0
        self.memo = None           # (demand key, lam) of the last brownout solve


def rail_plates(scene, watts):
    """{uid: W} of the powered depot service rail (catalogue v1 AssemblySpec.rail_plates; D0062 ruling 3): every hub
    bolted to the world (Scene.fixed) whose assembly holds no core is a rail dock plate and supplies one face rating.
    The same rule as forge.sim.assembly.sim.rail_supply, here so that every caller of PowerModel() gets it."""
    mo, out = scene.morph, {}
    for comp in mo.components():
        if any(mo.units[u] == 'core' for u in comp):
            continue
        for u in comp:
            if u in scene.fixed and str(mo.units[u]).startswith('hub'):
                out[u] = float(watts)
    return out


class PowerModel:
    def __init__(self, params: PowerParams = None, every: int = 5, energy_wh: dict | None = None, soc: float = 1.0,
                 external: dict | None = None):
        """every: electrical update period in sim steps (5 x 2 ms = 10 ms, a bus-capacitor time scale).
        energy_wh: uid -> initial energy override [Wh] (state of charge, unit variance).  soc: scale on the rest.
        external: uid -> W of an outside supply entering at that unit (depot rail); also counts as a controller.
        None (the default) = the rail plates of the scene, one face rating each (`rail_plates`; D0062 ruling 3: the
        service rail is a powered supply by default); {} = no outside supply."""
        self.p = params or PowerParams()
        self.every = max(1, int(every))
        self._e0 = dict(energy_wh or {})
        self.soc = soc
        self._external = None if external is None else dict(external)
        self.external = dict(external or {})
        self.energy = {}           # uid -> J left (sources), kept across attach()
        self.capacity = {}         # uid -> J when full
        self.used_J = 0.0          # electrical energy drawn so far, all buses
        self.c = None
        self.k = 0

    def identity(self):
        """The settings that change outcomes, for Episode.identity / Episode.hash (D0056 (3), SIME.md s5.3): every
        PowerParams field, the update period, the initial stores and the outside supplies."""
        from dataclasses import asdict
        return dict(params=sorted(asdict(self.p).items()), every=self.every, soc=float(self.soc),
                    energy_wh=sorted(self._e0.items()), rail='scene rail plates' if self._external is None else sorted(self._external.items()))

    # ------------------------------------------------------------------------------------------------ set-up
    def attach(self, c, overrides=None):
        """overrides: the forge.sim.episode.Overrides of this model (an Episode passes its own); None = a private one."""
        if self.c is not None and self.c is not c:
            self._restore()
        if overrides is None:
            from .episode import Overrides
            overrides = self.ov if getattr(self, 'ov', None) is not None and self.ov.model is c.model else Overrides(c.model)
        self.ov = overrides
        self.c, m, p = c, c.model, self.p
        self.face_w = _face_w(p)
        if self._external is None:
            self.external = rail_plates(c.scene, self.face_w)
        morph = c.scene.morph
        spec = {u: c.spec(u) for u in morph.units}
        # --- bus graph
        par = {u: u for u in morph.units}

        def find(u):
            while par[u] != u:
                par[u] = par[par[u]]; u = par[u]
            return u
        live = []
        for mt in morph.mates:
            if spec[mt.a].port(mt.pa).kind == 'F100' and spec[mt.b].port(mt.pb).kind == 'F100':
                live.append(mt)
                par[find(mt.a)] = find(mt.b)
        groups = {}
        for u in morph.units:
            groups.setdefault(find(u), []).append(u)
        self.buses = [_Bus(us) for us in groups.values()]
        self.bus_of = {u: b for b in self.buses for u in b.units}
        for mt in live:
            b = self.bus_of[mt.a]
            b.edges.append((b.ix[mt.a], b.ix[mt.b], mt.key()))
        # --- sources and fixed loads
        self.rating = {}
        for u, sp in spec.items():
            b = self.bus_of[u]
            lim = dict(sp.limits)
            wh = w = None
            if u in self.external:
                wh, w = float('inf'), float(self.external[u]); b.controller = True
            elif sp.family == 'P-pack' or 'energy_wh' in lim:
                wh, w = lim.get('energy_wh', {'packE': 146.0, 'packP': 108.0}.get(sp.type, 146.0)), \
                    lim.get('power_w', {'packE': 384.0, 'packP': 960.0}.get(sp.type, 384.0))
            elif sp.family == 'X-core' or sp.type == 'core':
                wh, w = lim.get('buffer_wh', 20.0), p.core_w
            if sp.family == 'X-core' or sp.type == 'core':
                b.controller = True
                b.fixed[b.ix[u]] += p.core_hotel_w
            elif sp.family == 'V-sense' or sp.type in ('cam', 'lidar'):
                b.fixed[b.ix[u]] += p.sense_w
            if wh is not None:
                self.rating[u] = w
                if u not in self.energy:
                    e = self._e0[u] * 3600.0 if u in self._e0 else wh * 3600.0 * self.soc
                    self.energy[u] = e
                    self.capacity[u] = wh * 3600.0
                b.sources.append(u)
        # --- drives
        ids, unit, kind, pkw, fmax, eta, conv, hold, p0, w0, holdfree, owner = ([] for _ in range(12))
        for (u, k), (aid, sign, mode) in c.acts.items():
            if aid is None:
                continue
            sp, b = spec[u], self.bus_of[u]
            d = sp.drives[k]
            n = sum(1 for (uu, kk), a in c.acts.items() if uu == u and a[0] is not None)
            cat = _catalog_act(sp.type)
            fm = d.sat if d.sat > 0 else d.peak
            w0d = d.w0 if d.w0 > 0 else 1.0
            if cat is None or cat[0] <= 0:
                pw, nat, back = fm * w0d, 24.0, True
            else:
                pw, nat, back = cat[0] / n, cat[1], cat[2]
            ids.append(aid); unit.append((b, b.ix[u])); owner.append(u)
            kind.append(1 if d.lock else 0)
            pkw.append(pw); fmax.append(fm); w0.append(w0d)
            eta.append(min(1.0, fm * w0d / pw) if not d.lock else 1.0)
            conv.append(p.conv_eff if abs(nat - 12.0) < 0.5 else 1.0)
            hold.append(d.frictionloss if d.lock else 0.0)
            p0.append(min(p.lin_noload_w, pw) if d.lock else 0.0)
            holdfree.append((not back) and not d.lock)
        A = lambda x, t=float: np.array(x, t)
        self.aid, self.kind, self.pkw, self.fmax, self.eta = A(ids, int), A(kind, int), A(pkw), A(fmax), A(eta)
        self.conv, self.hold, self.p0, self.w0, self.holdfree = A(conv), A(hold), A(p0), A(w0), A(holdfree, bool)
        self.owner = owner
        self.inv_eta, self.inv_conv = 1.0 / np.maximum(self.eta, 1e-9), 1.0 / np.maximum(self.conv, 1e-9)
        self.kq = self.pkw / np.maximum(self.fmax, 1e-9) ** 2
        self.any_sc, self.any_hf = bool((self.kind == 1).any()), bool(self.holdfree.any())
        self.sl = slice(ids[0], ids[-1] + 1) if ids and ids == list(range(ids[0], ids[-1] + 1)) else self.aid
        self.nat_lim = self.ov.native_array('actuator_forcelimited')[self.aid] if len(ids) else np.zeros(0, bool)
        self.nat_rng = self.ov.native_array('actuator_forcerange')[self.aid] if len(ids) else np.zeros((0, 2))
        self.cap = np.full(len(ids), np.inf)       # present force cap of each drive
        self.P = np.zeros(len(ids))                # present electrical power of each drive [W]
        self.act_bus = [bu[0] for bu in unit]
        seen = set()
        for i, (b, iu) in enumerate(unit):
            b.acts = np.append(b.acts, i); b.act_unit = np.append(b.act_unit, iu)
            if (id(b), iu) not in seen:
                seen.add((id(b), iu)); b.fixed[iu] += p.idle_w
        self.draw = {id(b): 0.0 for b in self.buses}       # W actually drawn, per bus
        self.k = 0
        self._events = []
        for b in self.buses:
            b.whole = len(b.acts) == len(ids)          # the usual case: one bus carries every drive
            b.fixed_sum = float(b.fixed.sum())
            self._refresh(b, None)
        return self

    def _graph(self, b, D):
        n = len(b.units)
        S, T = n, n + 1
        cap = [dict() for _ in range(n + 2)]
        for i, j, _ in b.edges:
            cap[i][j] = cap[i].get(j, 0.0) + self.face_w
            cap[j][i] = cap[j].get(i, 0.0) + self.face_w
        for u in b.sources:
            if self.energy[u] > 0:
                cap[S][b.ix[u]] = self.rating[u]
        for i in range(n):
            if D[i] > 0:
                cap[i][T] = float(D[i])
        return cap, S, T

    def _routes(self, b, D):
        cap, S, T = self._graph(b, D)
        tot = float(D.sum())
        return _maxflow(cap, S, T) >= tot * (1 - 1e-9) - 1e-9

    def _ceil0(self):
        """Worst-case electrical power of every drive (stall draw + full mechanical power)."""
        return np.where(self.kind == 1, self.pkw, 2.0 * self.pkw) / self.conv

    def _refresh(self, b, d):
        """(Re)classify a bus after a topology or source change; apply or lift the dead state."""
        was = b.alive
        has_src = any(self.energy[u] > 0 for u in b.sources)
        ctrl = b.controller or not self.p.require_core
        b.alive = has_src and ctrl
        b.why = '' if b.alive else ('no source' if not has_src else 'no controller')
        b.memo = None
        packs = [u for u in b.sources if self.energy[u] > 0 and not self._is_core(u)]
        b.single = packs[0] if len(packs) == 1 else None
        if not b.alive:
            for i in b.acts:
                f = float(d.actuator_force[self.aid[i]]) if (d is not None and self.holdfree[i]) else 0.0
                self._set(i, 0.0, hold=f)
            b.lam = 0.0
            self.P[b.acts] = 0.0
            self.draw[id(b)] = 0.0
            if was:
                self._events.append(('power_dead', tuple(b.units), b.why))
            return
        worst = b.fixed + np.bincount(b.act_unit, self._ceil0()[b.acts], len(b.units))
        b.safe = self._routes(b, worst)
        if b.safe:
            b.guar = worst
        else:
            lam = self._bisect(b, lambda l: b.fixed + l * (worst - b.fixed))
            b.guar = b.fixed + lam * (worst - b.fixed)
        # per-drive power that always routes (fast path of step): the worst case scaled by the same factor
        b.g_act = self._ceil0()[b.acts] * (1.0 if b.safe else lam) * (1 - 1e-9)
        b.lam = 1.0
        for i in b.acts:
            self._set(i, np.inf)

    def _bisect(self, b, D_of):
        if not self._routes(b, D_of(0.0)):
            return 0.0
        lo, hi = 0.0, 1.0
        while hi - lo > self.p.lam_tol:
            mid = 0.5 * (lo + hi)
            if self._routes(b, D_of(mid)):
                lo = mid
            else:
                hi = mid
        return lo

    def _set(self, i, cap, hold=None):
        """Force cap of drive i (inf = native limits)."""
        ov, a = self.ov, self.aid[i]
        self.cap[i] = cap
        if hold is not None and hold != 0.0:
            ov.set('actuator_forcelimited', a, 1, 'power'); ov.set('actuator_forcerange', a, (hold, hold), 'power')
        elif not np.isfinite(cap):
            ov.reset('actuator_forcelimited', a, 'power'); ov.reset('actuator_forcerange', a, 'power')
        else:
            lo, hi = (-cap, cap)
            if self.nat_lim[i]:
                lo, hi = max(lo, min(self.nat_rng[i, 0], 0.0)), min(hi, max(self.nat_rng[i, 1], 0.0))
            ov.set('actuator_forcelimited', a, 1, 'power'); ov.set('actuator_forcerange', a, (lo, hi), 'power')

    def _restore(self):
        if getattr(self, 'ov', None) is not None:
            self.ov.restore('power')

    def detach(self):
        if self.c is not None:
            self._restore()
        self.c = None

    # ------------------------------------------------------------------------------------------------ drive laws
    def elec(self, F, v):
        """Bus-side electrical power [W] of every drive at actuator force F and actuator velocity v (arrays)."""
        P = np.maximum(F * v, 0.0) * self.inv_eta + self.kq * F * F
        if self.any_hf or self.any_sc:
            moving = np.abs(v) > self.p.v_eps
            if self.any_hf:
                P[self.holdfree & ~moving] = 0.0
            if self.any_sc:
                den = np.maximum(self.fmax - self.hold, 1e-9)
                sc = self.p0 * moving + (self.pkw - self.p0) * np.clip((np.abs(F) - self.hold) / den, 0.0, 1.0)
                P = np.where(self.kind == 1, sc, P)
        return P * self.inv_conv

    def ceiling(self, F, v):
        """Electrical power each drive would draw at full force at its present speed (on its torque-speed line)."""
        s = np.where(F * v >= 0, 1.0, -1.0)
        Fl = self.fmax * np.clip(1.0 - s * np.abs(v) / self.w0, 0.0, 1.0)
        dc = np.maximum(s, 0.0) * Fl * np.abs(v) / self.eta + self.pkw * (Fl / self.fmax) ** 2
        return np.where(self.kind == 1, self.pkw, np.maximum(dc, 1e-6)) / self.conv

    def force_for(self, P, F, v):
        """Largest |force| each drive may apply to draw at most P [W] at its present speed."""
        Pm = np.maximum(P, 0.0) * self.conv
        a = self.pkw / self.fmax ** 2
        bq = np.where(F * v >= 0, np.abs(v), 0.0) / self.eta
        dc = (-bq + np.sqrt(bq * bq + 4 * a * Pm)) / (2 * a)
        den = np.maximum(self.pkw - self.p0, 1e-9)
        sc = np.where(Pm < self.p0, 0.0, self.hold + (Pm - self.p0) / den * (self.fmax - self.hold))
        return np.minimum(np.where(self.kind == 1, sc, dc), self.fmax)

    # ------------------------------------------------------------------------------------------------ per step
    def step(self, model, data):
        """Call after mj_step. Returns a list of events (kind, subject, value): 'brownout' (units, lam),
        'brownout_end' (units, 1.0), 'depleted' (uid, 0.0), 'power_dead' (units, reason)."""
        self.k += 1
        if self.k % self.every or self.c is None:
            return []
        ev, self._events = self._events, []
        if not len(self.buses):
            return ev
        dt = model.opt.timestep * self.every
        if len(self.aid):
            F, v = data.actuator_force[self.sl], data.actuator_velocity[self.sl]
            Pm = self.elec(F, v)
            self.P = Pm
            ceil_all = None
        for b in self.buses:
            if not b.alive:
                continue
            n = len(b.units)
            if len(b.acts):
                ia = b.acts
                Pa = Pm if b.whole else Pm[ia]
                draw = b.fixed_sum + float(Pa.sum())
                if not b.safe and not (b.lam >= 1.0 and (Pa <= b.g_act).all()):
                    if ceil_all is None:
                        ceil_all = self.ceiling(F, v)
                    Fa, ceil = F[ia], ceil_all[ia]
                    sat = np.isfinite(self.cap[ia]) & (np.abs(Fa) >= self.p.sat_frac * self.cap[ia])
                    dem = np.where(sat, np.maximum(ceil, Pa), Pa)
                    D = b.fixed + np.bincount(b.act_unit, dem, n)
                    key = np.concatenate([dem, ceil])
                    hit = b.memo is not None and len(b.memo[0]) == len(key) and \
                        np.allclose(key, b.memo[0], rtol=1e-3, atol=1e-3)
                    if hit:
                        lam = b.memo[1]                           # same demand as at the last solve (steady stall)
                    elif np.all(D <= b.guar + 1e-9) or self._routes(b, D):
                        lam = 1.0
                    else:
                        D_of = lambda l: b.fixed + np.bincount(b.act_unit, np.minimum(dem, l * ceil), n)
                        h = b.lam                                 # warm start: the factor rarely moves much in 10 ms
                        if 0.0 < h < 1.0 and self._routes(b, D_of(h)) and \
                                not self._routes(b, D_of(min(1.0, h + self.p.lam_tol))):
                            lam = h
                        else:
                            lam = self._bisect(b, D_of)
                    if not hit:                                   # (a hit keeps its reference: no slow drift)
                        b.memo = (key, lam) if lam < 1.0 else None
                    if lam < 1.0:
                        if not (hit and b.lam == lam):            # caps already in place otherwise
                            caps = self.force_for(lam * ceil_all, F, v)
                            for i in ia:
                                self._set(i, float(caps[i]))
                        if b.lam >= 1.0:
                            ev.append(('brownout', tuple(b.units), lam))
                    elif b.lam < 1.0:
                        for i in ia:
                            self._set(i, np.inf)
                        ev.append(('brownout_end', tuple(b.units), 1.0))
                    b.lam = lam
            else:
                draw = b.fixed_sum
            self.draw[id(b)] = draw
            if self._drain(b, draw * dt):
                self._refresh(b, data)
                ev += self._events; self._events = []
        return ev

    def _drain(self, b, E):
        """Take E joules from the sources of bus b: packs first in proportion to rating, then core buffers.
        Returns True when a source ran empty."""
        self.used_J += E
        if b.single is not None and self.energy[b.single] > E:      # the usual case: one pack, far from empty
            self.energy[b.single] -= E
            return False
        emptied = False
        for tier in (0, 1):
            src = [u for u in b.sources if self.energy[u] > 0 and (self._is_core(u) == bool(tier))]
            while E > 1e-12 and src:
                tot = sum(self.rating[u] for u in src)
                left = 0.0
                for u in list(src):
                    take = E * self.rating[u] / tot
                    if take >= self.energy[u]:
                        left += take - self.energy[u]
                        self.energy[u] = 0.0
                        src.remove(u); emptied = True
                        self._events.append(('depleted', u, 0.0))
                    else:
                        self.energy[u] -= take
                E = left
        return emptied

    def _is_core(self, u):
        sp = self.c.spec(u)
        return (sp.family == 'X-core' or sp.type == 'core') and u not in self.external

    def charge(self, uid, joules):
        """Bill a one-off energy (latch actuation 1 J, draw-in work) to the bus of `uid`. False if that bus is dead."""
        b = self.bus_of[uid]
        if not b.alive:
            return False
        if self._drain(b, float(joules)):
            self._refresh(b, None)
        return True

    # ------------------------------------------------------------------------------------------------ Episode hook
    def rebind(self, ep):
        self.attach(ep.c, ep.overrides)

    def post(self, ep):
        for kind, key, val in self.step(ep.c.model, ep.d):
            ep.log(kind, key, value=val)

    # ------------------------------------------------------------------------------------------------ queries
    def powered(self, uid):
        """True when the unit sits on a live bus (source with energy and a controller)."""
        b = self.bus_of.get(uid)
        return bool(b and b.alive)

    def why_dead(self, uid):
        return self.bus_of[uid].why

    def can_latch(self, a, pa, b, pb):
        """One side must be a powered active face (catalogue s2: 'either powered side operates it')."""
        c = self.c
        return any(c.spec(u).port(p).kind == 'F100' and self.powered(u) for u, p in ((a, pa), (b, pb)))

    def can_release(self, a, b):
        c = self.c
        for mt in c.scene.morph.mates:
            if {mt.a, mt.b} == {a, b}:
                return self.can_latch(mt.a, mt.pa, mt.b, mt.pb)
        return False

    def unit_power(self):
        """uid -> W drawn now (fixed loads + drives) on live buses."""
        out = {}
        for b in self.buses:
            if not b.alive:
                continue
            w = b.fixed + (np.bincount(b.act_unit, self.P[b.acts], len(b.units)) if len(b.acts) else 0.0)
            out.update({u: float(w[i]) for u, i in b.ix.items()})
        return out

    def bus_power(self, uid):
        """W drawn now by the whole bus of `uid`."""
        return self.draw.get(id(self.bus_of[uid]), 0.0)

    def derating(self, uid):
        return self.bus_of[uid].lam

    def face_power(self, uid=None):
        """Mate key -> W through that face for one routing of the present draw (max-flow; not unique when the bus
        has loops or several sources).  Every value is <= face_w by construction."""
        out = {}
        up = self.unit_power()
        for b in self.buses:
            if not b.alive or (uid is not None and self.bus_of[uid] is not b):
                continue
            D = np.array([up[u] for u in b.units])
            cap, S, T = self._graph(b, D)
            late = {b.ix[u]: cap[S].pop(b.ix[u]) for u in b.sources if self._is_core(u) and b.ix[u] in cap[S]}
            _maxflow(cap, S, T)                      # packs first,
            cap[S].update(late)
            _maxflow(cap, S, T)                      # then the core buffers for what is left
            for i, j, key in b.edges:
                out[key] = abs(cap[i].get(j, 0.0) - cap[j].get(i, 0.0)) / 2.0
        return out

    def stored_wh(self, uid=None):
        if uid is not None:
            return self.energy[uid] / 3600.0
        return {u: e / 3600.0 for u, e in self.energy.items()}

    def endurance_s(self, uid):
        """Time the bus of `uid` lasts at its present draw [s]."""
        b = self.bus_of[uid]
        P = self.draw.get(id(b), 0.0)
        E = sum(self.energy[u] for u in b.sources)
        return float('inf') if P <= 0 else E / P


def run(c, d, n, plugins=(), control=None, on_event=None):
    """Minimal stepping loop used until the enforcing episode loop lands: control -> mj_step -> plug-ins.
    Returns the list of (time, event)."""
    m, log = c.model, []
    for _ in range(int(n)):
        if control:
            control(c, d)
        mujoco.mj_step(m, d)
        for p in plugins:
            for e in p.step(m, d):
                log.append((d.time, e))
                if on_event:
                    on_event(d.time, e)
    return log
