"""Episode wrapper for assembly operations: one object owns the compiled scene, the state and every per-step guard.

Every step is a step of forge.sim.episode.Episode (AS2): the sanctioned loop with its contact-model hooks (joint
stiction, gripper pad stiction, grasp monitor) and every catalogue limit rule (face break, winding temperature,
L-lin hold, pin shear, hub moment, gripper payload and grip-force band).  `Sim` is itself a hook of that episode: it
books the audit (forge.validate.audit.Audit, with the episode's Overrides, so a sanctioned setting is not a
mutation) and the read-only meters below.  Nothing in here writes the model; a caller that has to change a setting
uses the episode's API (`sim.ep.set_authority`, `set_ctrlrange`, `set_gain`, `set_contact`), which is journalled and
reported in `meters()['overrides']`.  Topology changes go through Episode.edit, and only from a seated latch
(`latch`) or a load-limited release (`release`, Episode.release: the catalogue's 2 s opening time included).

Meters
  time        d.time; every primitive reports the sim time it took
  energy      mechanical: actuator work from the audit; electrical: per dcmotor  tau w + (tau / K)^2 R  (K = V / w0,
              R = K V / tau_stall), clipped at zero (no regeneration); latch: the metered draw-in work
  ghost       distance a loose part (an assembly with no core) travelled while nothing touched it and no latch
              acted on it.  A carried part is part of the carrier's tree, so any 'ghost' path is a free flight
  latch log   per latch: state, time, work, peak force, how far and how high the lighter side moved during draw-in
  breaks      faces the episode's rules opened (filtered utilisation > 1, hub moment, pin, rod)
  trips       drives the episode's rules cut (thermal, L-lin overload, gripper payload)
  loads       peak filtered face utilisation, peak |torque| / continuous rating and / peak rating per drive
  hooks       net work of the joint and pad stiction hooks (booked as external work in the energy audit)
  power       bus energy drawn (PowerModel.used_J), energy left per source, latch / release actuation billed, latches
              refused, dead units, brownouts

Power, energy and sensing (D0056 item 4, G1 pre-review finding 4).  The episode carries a forge.sim.power.PowerModel
and a forge.sim.sense.SenseModel in front of this object: a bus without a source and a core has no drive authority,
packs deplete, and `latch` asks both models before it starts (state 'refused', nothing moves) and bills the
actuation energy (catalogue: 1 J) plus the draw-in work to the bus of one of the two units afterwards.  `release`
goes through Episode.release, which asks and bills the same hooks.  The depot service rail is powered (catalogue v1,
AssemblySpec.rail_plates): every rail plate (`rail_supply`) is an outside supply of one face rating and counts as a
controller, so a body parked on it is fed from the rail.  A rack cradle is passive geometry and supplies nothing.
power=False / sense=False build the episode without the models (A/B measurements only, not evidence)."""
from __future__ import annotations
import numpy as np
import mujoco
from ..compile import Scene, build
from ..connector import live_latches, mate_wrenches, utilisation
from ..episode import Episode
from .. import limits as _limits
from ..power import PowerModel, FACE_W_DEFAULT
from ..sense import SenseModel
from ..topology import best_roll, dock_error
from ..spec import V_BUS, latch_spec
from forge.validate.audit import Audit
from dataclasses import replace

BREAK_EVENTS = ('break', 'hub_moment', 'pin_shear', 'rod_side')
TRIP_EVENTS = ('thermal_trip', 'lin_overload', 'payload', 'line_blocked')
EVERY = 5                  # control period of the scripted controllers, in steps of the batch tier (2 ms)
CONTROL_DT = 0.01          # s, the same period as a time: the controllers (base yaw PI, arm servo increments) are written
                           # for it, so at a finer timestep they run every CONTROL_DT / dt steps, not every EVERY steps
                           # (at 0.5 ms the base docked 9-52 mm off line when paced by step count; SIM-C)


def unpowered(morph, fixed=()):
    """Units with no bus: every assembly without a core (rack stock, a released part).  Their drives are compiled
    torque-off, so a joint module in a cradle is a free hinge and a wheel on a rack does not hold its hub."""
    off = set()
    for comp in morph.components():
        if not any(morph.units[u] == 'core' for u in comp):
            off.update(comp)
    return off


def rail_supply(scene, watts=None):
    """{uid: W} of the powered depot service rail: every hub bolted to the world (Scene.fixed; Depot.plate makes
    them) whose assembly holds no core.  One face rating per plate (catalogue: 20 A x 24 V)."""
    if watts is None:
        try:
            from forge.spec.catalog_v1 import CATALOG
            watts = float(CATALOG.dock.current * CATALOG.dock.bus_v)
        except Exception:
            watts = FACE_W_DEFAULT
    mo, out = scene.morph, {}
    for comp in mo.components():
        if any(mo.units[u] == 'core' for u in comp):
            continue
        for u in comp:
            if u in scene.fixed and mo.units[u].startswith('hub'):
                out[u] = watts
    return out


class Sim:
    def __init__(self, scene: Scene, energy=True, contact=True, q0=None, power=True, sense=True, external=None):
        """contact=False: the bare episode loop without the stiction hooks (A/B measurements only, not evidence).
        q0: {(uid, drive): joint value} the scene starts in (initial condition at t = 0, with the matching position
        command: a body that arrives with its arm folded); nothing writes the state after that.
        power: True = PowerModel(external=external), or a PowerModel instance, or False (A/B only, not evidence).
        sense: True = SenseModel(power=that model), or a SenseModel instance, or False.
        external: {uid: W} of an outside supply entering at that unit; None = the rail plates of the scene
        (rail_supply), {} = none."""
        scene = replace(scene, off=frozenset(unpowered(scene.morph, scene.fixed)))
        c = build(scene)
        d = mujoco.MjData(c.model)
        for (uid, k), v in (q0 or {}).items():
            c.set_q(d, uid, float(v), k)
            if c.acts.get((uid, k), (None,))[0] is not None:
                c.ctrl(d, uid, float(v), k)
        mujoco.mj_forward(c.model, d)
        self._energy = energy
        self.audit = None
        self.sanct = []            # live list of sanctioned applied-force sources: a running Latch, a test Load
        self.e_elec = 0.0
        self.e_latch = 0.0
        self.ghost = {}            # root uid -> metres travelled with no contact and no latch force
        self.latches = []
        self.peak_util = 0.0
        self.peak_cont = {}        # (uid, k) -> max |tau| / continuous rating
        self.on_step = []          # read-only observers f(sim), e.g. frame capture
        self.n = 0
        self._mon = None
        self.ep = None
        if external is None:
            external = rail_supply(scene)
        self.power = PowerModel(external=external) if power is True else (power or None)
        self.sense = (SenseModel(power=self.power) if sense is True else (sense or None))
        if self.sense is not None and self.sense.power is None:
            self.sense.power = self.power
        self.e_act = 0.0           # latch actuation + draw-in energy billed to a bus [J]
        self.refused = []          # latches a hook refused: dict(pair, by, why, t)
        self._lam = 1.0
        hooks = [h for h in (self.power, self.sense) if h is not None]
        self.ep = Episode(c, d, hooks=hooks + [self], contact=contact)      # calls rebind(ep) of each

    c = property(lambda self: self.ep.c)
    d = property(lambda self: self.ep.d)
    mon = property(lambda self: self.ep.mon)

    @property
    def breaks(self):
        return [dict(t=e['t'], mate=e.get('face', e['key']), kind=e['kind']) for e in self.ep.events if e['kind'] in BREAK_EVENTS]

    @property
    def trips(self):
        return [dict(t=e['t'], unit=e['key'], kind=e['kind']) for e in self.ep.events if e['kind'] in TRIP_EVENTS]

    # ------------------------------------------------------------------ hook of the episode
    def rebind(self, ep):
        """Called by the episode at construction and after every recompile (ep.c and ep.d are new objects)."""
        self.ep = ep
        self._retire()
        self._src = [h for h in ep.contact_hooks if hasattr(h, '_x') or hasattr(h, '_q')]
        if self.audit is None:
            self.audit = Audit(ep.c.model, ep.d, energy=self._energy, overrides=ep.overrides)
        else:
            self.audit.rebind(ep.c.model, ep.d, overrides=ep.overrides)
        self._qp = None
        self._w = self._hook_work()
        self._bind()

    def _hook_work(self):
        return sum(float(getattr(h, 'work', 0.0)) for h in self._src)

    def pre(self, ep):
        self._qp, self._qv = ep.d.qpos.copy(), ep.d.qvel.copy()
        self.audit.sanctioned = self.sanct + self._src

    def post(self, ep):
        m, d = ep.c.model, ep.d
        self.n += 1
        if self._qp is not None and self.audit.m is m and len(self._qp) == m.nq:      # not a step that recompiled
            # the contact hooks ran `post` before this one and have taken their forces out of the arrays again: their
            # work is booked from their own meters (forge.validate.scenes.AuditHook does the same)
            self.audit.post(d, self._qp, self._qv)
            w = self._hook_work()
            if self.audit.energy_on:
                self.audit.w_ext += w - self._w
            self._w = w
            if len(self._aid):
                tau = d.actuator_force[self._aid]; wv = d.actuator_velocity[self._aid]
                self.e_elec += float(np.clip(tau * wv + (tau / self._K) ** 2 * self._R, 0, None).sum()) * m.opt.timestep
                self._pk = np.maximum(self._pk, np.abs(tau) / self._cont)
            if self.power is not None and self.n % self.power.every == 0:
                self._lam = min([self._lam] + [b.lam for b in self.power.buses if b.alive])
            if self.loose and self.n % 4 == 0:
                self._ghost(4 * m.opt.timestep)
            if self.static_keys and self.n % 50 == 0:
                for k in self.static_keys:
                    self.peak_util = max(self.peak_util, float(utilisation(self.static_wrench(k), bend=ep.c.mates[k]['bend'])))
        for f in self.on_step:
            f(self)

    # ------------------------------------------------------------------ binding to a (re)compiled model
    def _bind(self):
        c, m = self.c, self.c.model
        mo = c.scene.morph
        # A tree bolted rigidly to the world (Scene.fixed without Scene.mount) has no root joint; its mate sensors are
        # undefined when one of its parts touches static geometry.  The episode does not break faces on such a
        # reading; `util` reads those mates by statics (static_wrench).  Depot.plate mounts its plate, so the rail
        # of the depot is not such a tree.
        fixed_units = set()
        for comp in mo.components():
            if any(u in c.scene.fixed and u not in c.scene.mount for u in comp):
                fixed_units.update(comp)
        self.static_keys = [k for k in c.mates if k[0][0] in fixed_units]
        self._mon = self.ep.mon
        self.comp = {}                       # uid -> component index
        self.comps = mo.components()
        for i, comp in enumerate(self.comps):
            for u in comp:
                self.comp[u] = i
        self.cores = {i: next((u for u in comp if mo.units[u] == 'core'), None) for i, comp in enumerate(self.comps)}
        self.loose = {}                      # root body id -> root uid, for assemblies without a core and not fixed
        for i, comp in enumerate(self.comps):
            if self.cores[i] is None and not any(u in c.scene.fixed for u in comp):
                b = m.body(f'{comp[0]}/p0').id
                r = int(m.body_rootid[b])
                self.loose[r] = m.body(r).name.split('/')[0]
        el = []
        for (uid, k), (aid, sign, mode) in c.acts.items():
            dr = c.spec(uid).drives[k]
            if aid is None or mode not in ('pos', 'vel') or dr.kind == 'tendon' or not dr.w0:
                continue
            K = V_BUS / dr.w0
            el.append((aid, K, K * V_BUS / dr.peak, dr.cont or 0.0, dr.peak, uid, k))
        self._el = el
        self._aid = np.array([e[0] for e in el], int)
        self._K = np.array([e[1] for e in el]); self._R = np.array([e[2] for e in el])
        self._cont = np.array([e[3] if e[3] > 0 else np.inf for e in el])
        self._pk = np.zeros(len(el))

    def _retire(self):
        if self._mon is None:
            return
        for e, p in zip(self._el, self._pk):
            key = (e[5], e[6])
            self.peak_cont[key] = max(self.peak_cont.get(key, 0.0), float(p))
        if len(self._mon.peak_filt):
            u = self._mon.peak_filt[self._mon.peak_filt < 1e6]          # an undefined load (blocked contact) is not a load
            if len(u):
                self.peak_util = max(self.peak_util, float(u.max()))

    def _power(self):
        """Keep the bus rule after any recompile: an assembly without a core is torque-off, and so is every drive a
        limit rule has cut.  (A face the episode broke, or released, leaves the separated part compiled as it was.)"""
        want = unpowered(self.c.scene.morph, self.c.scene.fixed) | set(self.ep.cuts)
        if want != set(self.c.scene.off):
            self.ep.edit(lambda mo: None, off=want)

    # ------------------------------------------------------------------ stepping
    def step(self, n=1):
        ep = self.ep
        for _ in range(n):
            c0 = ep.c
            ep.step()
            if ep.c is not c0:
                self._power()

    def _ghost(self, dt):
        m, d = self.c.model, self.d
        touched = set()
        if d.ncon:
            g = d.contact.geom[:d.ncon]
            touched = set(m.body_rootid[m.geom_bodyid[g]].ravel().tolist())
        for b, uid in self.loose.items():
            v = float(np.linalg.norm(d.cvel[b][3:]))
            if v > 2e-3 and b not in touched and not any(
                    getattr(s, '_x', np.zeros((0, 6))).shape[0] == m.nbody and np.abs(s._x[m.body_rootid == b]).max() > 0
                    for s in self.sanct + live_latches(d)):
                self.ghost[uid] = self.ghost.get(uid, 0.0) + v * dt

    def every(self, every=None):
        """Control period in steps: CONTROL_DT at this scene's timestep (5 at 2 ms), unless given."""
        return int(every) if every else max(1, int(round(CONTROL_DT / self.c.model.opt.timestep)))

    def run(self, T, control=None, every=None, until=None):
        """Step for T seconds; `control(sim)` every `every` steps; stop early when `until(sim)` is true."""
        every = self.every(every)
        n = int(round(T / self.c.model.opt.timestep))
        for i in range(0, n, every):
            if control:
                control(self)
            self.step(min(every, n - i))
            if until and until(self):
                return True
        return False

    def _paced(self, control, every=None):
        """control(sim) as an Episode control (called every step by the episode): run it every `every` steps."""
        if control is None:
            return None
        st = dict(i=0)
        every = self.every(every)

        def f(ep):
            if st['i'] % every == 0:
                control(self)
            st['i'] += 1
        return f

    # ------------------------------------------------------------------ topology
    def retopo(self, edit, off=None):
        if off is None:
            mo = self.c.scene.morph.copy(); edit(mo)
            off = unpowered(mo, self.c.scene.fixed) | set(self.ep.cuts)
        self.ep.edit(edit, off=off)

    def can_latch(self, a, pa, b, pb):
        """(ok, hook class that refused, its reason): every episode hook with `can_latch` is asked, as in
        Episode.latch (the power model: one side must be a powered active face; the sense model: a fiducial of one
        face in view of a working camera of the other body, D0025)."""
        for h in self.ep.hooks:
            f = getattr(h, 'can_latch', None)
            if h is not self and f is not None and f(a, pa, b, pb) is False:
                why = getattr(h, 'why', '') or ('no powered active face' if h is self.power else '')
                return False, type(h).__name__, why
        return True, None, ''

    def _bill(self, uids, joules):
        """Charge a one-off energy to the bus of the first of `uids` that is alive (Episode._bill). Returns J billed."""
        got = 0.0
        for h in self.ep.hooks:
            f = getattr(h, 'charge', None)
            if f is not None and any(f(u, joules) for u in uids) and h is not self:
                got = float(joules)
        return got

    def charge(self, uid, joules):
        """Hook of the episode (Episode._bill asks every hook, after the power model): keeps the books of what was
        billed for latch and release actuation (meters()['power']['e_act']).  Takes no energy itself."""
        if self.power is None or not self.power.powered(uid):
            return False
        self.e_act += float(joules)
        return True

    def latch(self, a, pa, b, pb, roll=None, control=None, every=None):
        """Capture -> draw-in -> seat between two ports of different assemblies, then the rigid merge.  Returns the
        log entry (state 'seated' | 'failed' | 'out' | 'refused').  `control(sim)` keeps running during the episode.

        The draw-in itself is Episode.latch (SIME s5.2: one path): the hooks are asked there (a refused latch applies
        no force and merges nothing), the limit rules stay enforced, a recompile under the latch (a break, a trip)
        ends the attempt and the episode takes the latch's carried wrench out again, the actuation energy and the
        draw-in work are billed whether or not the face seated (the actuator ran), and the seat is Episode.edit with
        the bus rule of this module (`unpowered`).  This method adds the log: dock error at the start, how far and how
        high the lighter side moved, the refusal list."""
        c, d = self.c, self.d
        roll = best_roll(c, d, a, pa, b, pb) if roll is None else roll
        info = dict(pair=f'{a}:{pa}-{b}:{pb}', roll=int(roll), t0=float(d.time), err0=dock_error(c, d, a, pa, b, pb, roll))
        m = c.model
        ba, bb = m.body(f'{a}/p0').id, m.body(f'{b}/p0').id
        ra, rb = int(m.body_rootid[ba]), int(m.body_rootid[bb])
        light = bb if m.body_subtreemass[rb] <= m.body_subtreemass[ra] else ba
        name = m.body(light).name
        p0 = d.xpos[light].copy()
        r = self.ep.latch(a, pa, b, pb, roll, control=self._paced(control, every),
                          off=lambda mo: unpowered(mo, self.c.scene.fixed) | set(self.ep.cuts))
        st = r['state']
        if st == 'refused':
            info.update(state=st, by=r['by'], why=r['why'], work=0.0, t=0.0, billed=0.0)
            self.refused.append(dict(pair=info['pair'], by=r['by'], why=r['why'], t=float(d.time)))
            self.latches.append(info)
            return info
        if st == 'out' and 'peak_f' not in r:                    # outside the capture zone: nothing ran
            info.update(state=st, work=0.0, t=0.0)
            self.latches.append(info)
            return info
        if st != 'seated' and self.c is not c:
            self._power()                                        # a break or a trip under the latch: keep the bus rule
        dp = self.d.xpos[self.c.model.body(name).id] - p0
        info.update(state=st, work=float(r['work']), work_net=float(r['work_net']), t=float(self.d.time - info['t0']),
                    peak_f=float(r['peak_f']), moved=float(np.linalg.norm(dp)), lifted=float(dp[2]),
                    light=name.split('/')[0], billed=float(r['billed']))
        self.e_latch += float(r['work'])
        self.latches.append(info)
        return info

    def static_wrench(self, key):
        """Wrench through a mate of a world-fixed tree, from statics: minus the gravity and contact load on the side
        of the mate away from the fixed unit, about the port, in the connector frame (x = face normal)."""
        c, m, d = self.c, self.c.model, self.d
        mo = c.scene.morph
        adj = {u: [] for u in mo.units}
        for mt in mo.mates:
            if mt.key() != key:
                adj[mt.a].append(mt.b); adj[mt.b].append(mt.a)
        side = None
        for start in (key[0][0], key[1][0]):
            seen, stack = {start}, [start]
            while stack:
                for y in adj[stack.pop()]:
                    if y not in seen:
                        seen.add(y); stack.append(y)
            if not any(u in c.scene.fixed for u in seen):
                side = (start, seen)
        if side is None:
            return np.zeros(6)
        start, units = side
        port = key[0][1] if key[0][0] == start else key[1][1]
        p, R = self.site(f'{start}:{port}')
        bodies = np.array([m.body(i).name.split('/')[0] in units for i in range(m.nbody)])
        F, M = np.zeros(3), np.zeros(3)
        for i in np.where(bodies)[0]:
            f = m.body_mass[i] * m.opt.gravity
            F += f; M += np.cross(d.xipos[i] - p, f)
        f6 = np.zeros(6)
        for i in range(d.ncon):
            k = d.contact[i]
            b1, b2 = bodies[m.geom_bodyid[k.geom1]], bodies[m.geom_bodyid[k.geom2]]
            if b1 == b2:
                continue
            mujoco.mj_contactForce(m, d, i, f6)
            if not np.all(np.abs(f6[:3]) < 1e4):
                continue           # a contact between two immovable bodies has no defined force: left out, so the
                                   # reading is the hanging case (all of the weight on the plate) whenever the
                                   # ground contacts of the parked body are indeterminate
            f = k.frame.reshape(3, 3).T @ f6[:3]          # force on geom2, world frame
            if b1:
                f = -f
            F += f; M += np.cross(k.pos - p, f)
        return np.r_[-(R.T @ F), -(R.T @ M)]

    def util(self, a, b):
        key = next((k for k in self.c.mates if {k[0][0], k[1][0]} == {a, b}), None)
        if key is None:
            return None
        if key in self.static_keys:
            return float(utilisation(self.static_wrench(key), bend=self.c.mates[key]['bend']))
        return float(utilisation(mate_wrenches(self.c, self.d)[key], bend=self.c.mates[key]['bend']))

    def _e_actuation(self):
        if not self.c.v1:
            return 0.0
        from forge.spec.catalog_v1 import CATALOG
        return float(CATALOG.dock.e_actuation)

    def _t_release(self):
        if not self.c.v1:
            return 0.0
        from forge.spec.catalog_v1 import CATALOG
        return float(CATALOG.dock.t_release)

    def release(self, a, b, control=None):
        """Load-limited release (catalogue v1: only below half the rating) through Episode.release: the face takes
        the catalogue release time (2 s) to open, `control(sim)` keeps running, and the load is judged again at the
        end.  Returns (ok, utilisation before opening)."""
        u = self.util(a, b)
        if u is None:
            return False, None
        if u > latch_spec(1 if self.c.v1 else 0).release_util:
            return False, u
        key = next(k for k in self.c.mates if {k[0][0], k[1][0]} == {a, b})
        if key in self.static_keys:         # undefined sensors: judged by statics above, opened without a second reading
            self.ep.run(self._t_release(), self._paced(control))
            was = set(self.static_keys)
            ok = bool(self.ep.release(a, b, force=True))
            # The episode carries the low-pass state of every surviving face over a recompile.  On a tree that was
            # bolted to the world that state is the undefined reading (1e15); as it decays through the window
            # between 1 and UNDEFINED_U the break rule would open the wheel faces of the body that just left the
            # rail (seen: both wheels of a W2 dropped 0.5 s after the release).  The filter of those faces restarts
            # from zero here; this touches monitor data, not the model (AS2 core request 2).
            mon = self.ep.mon
            for i, k in enumerate(mon.keys):
                if k in was:
                    mon.filt[i] = 0.0
        else:
            ok = bool(self.ep.release(a, b, control=self._paced(control)))
        self._power()
        return ok, u

    # ------------------------------------------------------------------ read-outs
    def body(self, uid):
        return self.c.model.body(f'{uid}/p0').id

    def pose2(self, uid):
        """(x, y, yaw, pitch, roll) of a unit's module frame."""
        b = self.body(uid)
        R = self.d.xmat[b].reshape(3, 3)
        return (float(self.d.xpos[b][0]), float(self.d.xpos[b][1]), float(np.arctan2(R[1, 0], R[0, 0])),
                float(np.arcsin(-R[2, 0])), float(np.arctan2(R[2, 1], R[2, 2])))

    def site(self, name):
        i = self.c.model.site(name).id
        return self.d.site_xpos[i].copy(), self.d.site_xmat[i].reshape(3, 3).copy()

    def members(self, uid):
        return self.comps[self.comp[uid]]

    def power_meters(self):
        P = self.power
        if P is None:
            return None
        kinds = [e['kind'] for e in self.ep.events]
        return dict(used_J=float(P.used_J), stored_wh={u: float(v) for u, v in P.stored_wh().items()},
                    e_act=self.e_act, latch_refused=list(self.refused), release_refused=kinds.count('release_refused'),
                    dead_units=sorted(u for b in P.buses if not b.alive for u in b.units),
                    brownouts=kinds.count('brownout'), depleted=kinds.count('depleted'), lam_min=float(self._lam))

    def meters(self):
        self._retire()
        s = self.audit.summary(self.d)
        e = s.get('energy', {})
        ep = self.ep
        hooks = dict(joint_stiction=float(getattr(ep.joint_stiction, 'work', 0.0)), pad_stiction=float(getattr(ep.pad_stiction, 'work', 0.0)),
                     on=bool(ep.contact_hooks))
        return dict(t=float(self.d.time), e_mech=e.get('w_act_positive', 0.0), e_elec=self.e_elec, e_latch=self.e_latch,
                    residual_max=e.get('residual_max'), gain_max=e.get('gain_max'), topo_dE=e.get('topo_dE', []),
                    unsanctioned=s['forces']['unsanctioned_xfrc_steps'] + s['forces']['unsanctioned_qfrc_steps'],
                    mutations=len(s['mutations']), warnings=s['solver']['warnings'],
                    invalid=self.audit.invalid(),       # non-empty: the episode is INVALID, not to be scored (L-WINCH, D0092)
                    ghost=dict(self.ghost), breaks=[dict(t=b['t'], mate=str(b['mate']), kind=b['kind']) for b in self.breaks],
                    trips=[dict(t=b['t'], unit=str(b['unit']), kind=b['kind']) for b in self.trips], hooks=hooks,
                    winch_cuts=_limits.winch_cuts(ep),       # winches switched off, by reason (D0093)
                    overrides=dict(s['overrides']), power=self.power_meters(),
                    peak_util=self.peak_util, peak_cont=max(self.peak_cont.values(), default=0.0))
