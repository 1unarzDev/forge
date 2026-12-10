"""Task = one instance of a family, built for one body, inside an enforcing Episode with its guards attached.

A reference controller is plain blocking code: it calls task.run(T, control, until), which steps the episode and
raises Stop the moment a terminal guard trips or the family's fixed horizon T_h is reached.  evaluate() then makes
the settled read (G3) and applies the family's success predicate, which reads MuJoCo state only.

G2: everything, the settled read included, has to happen inside T_h.  The read is made as soon as the scene has been
quiet for 2 s (it is not delayed to T_h): with the robot stopped and the objects at rest the state at T_h is the same
state; a mechanism with a closer is a `hold` task and is read while the body holds still."""
from __future__ import annotations
from dataclasses import dataclass, field
import math
import time
import numpy as np
import mujoco
from forge.sim.compile import Scene, build, T1, T2
from forge.sim.episode import Episode
from forge.sim import limits as _limits
from forge.sim.power import PowerModel
from forge.sim.sense import SenseModel
from forge.validate.scenes import Ctx
from . import splits
from .guards import Guard, Operability, AuditGuard, Settle
from . import claims as _claims

I4 = (1.0, 0.0, 0.0, 0.0)
_CTX = {}


def ctx():
    """Catalogue context of the active catalogue (FORGE_CATALOG). Tasks are specified on v1."""
    from forge.analytic import params
    key = params.CATALOG_VERSION
    if key not in _CTX:
        _CTX[key] = Ctx()
    return _CTX[key]


class Stop(Exception):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


@dataclass
class Task:
    inst: splits.Instance
    body: str
    ep: Episode
    T_h: float
    guards: list
    settle: Settle
    success: object                 # f(task) -> (ok, detail dict); reads MuJoCo state only
    meta: dict = field(default_factory=dict)
    tier: str = 'T1'
    steps: int = 0
    notes: list = field(default_factory=list)
    power: object = None            # the episode's PowerModel (None: built with power=False, an A/B run, not evidence)
    sense: object = None            # the episode's SenseModel
    lam_min: float = 1.0            # lowest brownout derating factor of a live bus so far (1 = never browned out)

    def power_report(self):
        """What the electrical model did in this episode (None when the task was built without it)."""
        P = self.power
        if P is None:
            return None
        kinds = [e['kind'] for e in self.ep.events]
        dead = sorted(u for b in P.buses if not b.alive for u in b.units)
        return dict(used_J=float(P.used_J), stored_wh={u: float(v) for u, v in P.stored_wh().items()},
                    dead_units=dead, why_dead=sorted({b.why for b in P.buses if not b.alive}),
                    brownouts=kinds.count('brownout'), depleted=kinds.count('depleted'),
                    lam_min=float(min([self.lam_min] + [b.lam for b in P.buses if b.alive])),
                    latch_refused=kinds.count('latch_refused'), release_refused=kinds.count('release_refused'))


    @property
    def c(self):
        return self.ep.c

    @property
    def d(self):
        return self.ep.d

    @property
    def t(self):
        return float(self.ep.d.time)

    def body_id(self, name):
        return self.ep.c.model.body(name).id

    def pos(self, name):
        return self.ep.d.xpos[self.body_id(name)].copy()

    def violated(self):
        return next((g.bad for g in self.guards if g.terminal and g.bad is not None), None)

    def run(self, T, control=None, until=None, every=1):
        """Step for T seconds of simulated time. control() is called every `every` steps, until() after each such
        block. Returns True when until() fired. Raises Stop on a tripped terminal guard or at the horizon."""
        t1 = self.ep.d.time + T
        dt = self.ep.c.model.opt.timestep
        while self.ep.d.time < t1 - 1e-9:
            if control:
                control()
            for _ in range(every):
                self.ep.step()
                self.steps += 1
                if self.ep.d.time >= self.T_h - 0.5 * dt:
                    raise Stop('horizon')
            if self.violated():
                raise Stop('guard')
            if until and until():
                return True
        return False


def make_task(inst, body, scene, *, T_h, objects=(), joints=(), hold=False, success, guards=(), support=None, meta=None,
              audit=True, energy=False, hooks=(), g1=True, power=True, sense=True):
    """Compile `scene`, wrap it in an Episode with the global guards (G1 operability, G5 audit) plus the family's,
    and return the Task.

    Power, energy and sensing are part of every task episode (D0056 item 4, G1 pre-review finding 4): the episode
    carries a forge.sim.power.PowerModel and a forge.sim.sense.SenseModel in front of every other caller hook.
      power   True: PowerModel() with catalogue values and full stores; a PowerModel instance: that one (state of
              charge, depot supply, a PowerParams sweep); False: no electrical model (A/B measurement, not evidence).
      sense   True: SenseModel(power=the power model); a SenseModel instance: that one, bound to the power model if it
              has none; False: none.  A SenseModel found in `hooks` (F8 passes the one it scores with) is used as the
              episode's: there is one sense model per episode, and its sensors work on a live bus only.
    A body with no powered path to a core has no drive authority, packs deplete, Episode.latch / release ask both
    models and bill the actuation.  What the controller may read is not gated: PW1 defines sensing as the latch rule
    and the viewpoint read-out only."""
    splits.require_open(inst)
    c = build(scene)
    d = mujoco.MjData(c.model)
    mujoco.mj_forward(c.model, d)
    gs = (([Operability(support=support), _claims.ParkMeter()] if g1 else []) + list(guards)        # ParkMeter: R1 (claims.py)
          + ([AuditGuard(energy=energy)] if audit else []))
    st = Settle(objects, joints, hold=hold)
    hooks = list(hooks)
    pm = PowerModel() if power is True else (power or None)
    sm = next((h for h in hooks if isinstance(h, SenseModel)), None)
    if sm is None and sense:
        sm = SenseModel() if sense is True else sense
        hooks.insert(0, sm)
    if sm is not None and sm.power is None:
        sm.power = pm
    lam = _LamMin(pm) if pm is not None else None
    # power first: its caps are in the model before any other hook of the same step reads them, and a sensor asked
    # in `post` sees the bus state of this step
    ep = Episode(c, d, hooks=([pm, lam] if pm is not None else []) + hooks + gs + [st])
    tier = 'T2' if scene.opts.dt <= T2.dt else 'T1'
    task = Task(inst, body, ep, T_h, gs, st, success, dict(meta or {}), tier, power=pm, sense=sm)
    if lam is not None:
        lam.task = task
    return task


class _LamMin:
    """Read-only: the lowest brownout derating factor of any live bus during the episode."""

    def __init__(self, pm):
        self.pm, self.task = pm, None

    def post(self, ep):
        if self.task is not None and self.pm.k % self.pm.every == 0:
            for b in self.pm.buses:
                if b.alive and b.lam < self.task.lam_min:
                    self.task.lam_min = b.lam


STATUSES = ('pass', 'fail', 'invalid')


def status_of(o):
    """'pass' | 'fail' | 'invalid' of an outcome of evaluate() or of a record made from one.  An INVALID episode ran
    into a known simulator limitation (the audit's invalid(), D0092): it is neither a pass nor a fail, its `success`
    is None, and nobody counts it in a success rate.  Records written before `status` existed read by `success`."""
    s = o.get('status')
    if s in STATUSES:
        return s
    return 'invalid' if o.get('success') is None else ('pass' if o['success'] else 'fail')


def word(o):
    return status_of(o).upper()


def tally(rows):
    """Counts over outcomes / records: invalid ones leave the denominator and are counted on their own.
    rate = passed / valid (None when nothing is valid)."""
    st = [status_of(r) for r in rows]
    n_pass, n_fail, n_inv = st.count('pass'), st.count('fail'), st.count('invalid')
    return dict(n=len(st), valid=n_pass + n_fail, passed=n_pass, failed=n_fail, invalid=n_inv,
                rate=None if not n_pass + n_fail else n_pass / (n_pass + n_fail))


def evaluate(task, controller, full_horizon=False):
    """Run a controller on a task and return the outcome dict (also stored on task.outcome)."""
    w0 = time.time()
    reason = 'done'
    try:
        controller(task)
    except Stop as s:
        reason = s.reason
    settled = False
    if reason != 'guard':
        try:
            settled = task.run(task.T_h, until=lambda: task.settle.settled(task.ep) and not full_horizon)
        except Stop as s:
            settled = task.settle.settled(task.ep)
            reason = s.reason if s.reason == 'guard' else ('done' if settled and reason == 'done' else 'horizon')
    bad = task.violated()
    ok, detail = False, {}
    if bad is None and settled:
        ok, detail = task.success(task)
    elif bad is None:
        _, detail = task.success(task)
    out = dict(family=task.inst.family, subtype=task.inst.subtype, instance=task.inst.id, body=task.body,
               success=bool(ok and bad is None and settled),
               reason=('guard:' + bad['guard'] + ':' + bad['kind']) if bad else (('horizon' if reason == 'horizon' else 'not_settled') if not settled else
                                                                              ('success' if ok else 'predicate_false')),
               stopped_by=reason, settled=bool(settled), t_read=task.t, T_h=task.T_h, tier=task.tier,
               sim_s=task.t, wall_s=time.time() - w0, steps=task.steps, detail=detail, violation=bad,
               guards=[g.report() for g in task.guards], events=[dict(e, key=str(e['key'])) for e in task.ep.events][:20],
               cuts={k: v for k, v in task.ep.cuts.items()}, winch_cuts=_limits.winch_cuts(task.ep), params=dict(task.inst.params), split=dict(task.inst.split),
               notes=list(task.notes), power=task.power_report())
    late = next((g for g in out['guards'] if not g['ok']), None)      # a guard that only reports at the end (G5 mutation)
    if late is not None and out['success']:
        out.update(success=False, reason=f"guard:{late['name']}:{late['bad'].get('kind', 'bad')}", violation=late['bad'])
    meta = getattr(task, 'meta', None) or {}
    out['meta'] = {k: meta[k] for k in ('resistance', 'tier_floor_waived', 'hold') if k in meta}
    from .guards import episode_invalid
    out['invalid'] = episode_invalid(out)
    out['tier_rules'] = _claims.tier_reasons(out)      # R1 / R2 (claims.py): not counted -> the D0092 third state
    out['invalid'] += [x for x in out['tier_rules'] if x not in out['invalid']]
    out['headline'], out['headline_notes'] = _claims.headline(out)     # R3: no T1 threshold here, so a step claim is non-headline
    if out['invalid']:               # a third state (D0092): `success` is None, never False; `reason_valid` is what it would have read
        out.update(status='invalid', success=None, reason_valid=out['reason'], reason='invalid_episode')
    else:
        out['status'] = 'pass' if out['success'] else 'fail'
    task.outcome = out
    return out


def brief(o):
    g1 = next((g for g in o['guards'] if g['name'] == 'G1_operability'), None)
    return (f"{o['family']}{'.' + o['subtype'] if o['subtype'] else ''} {o['body']:<22s} {word(o)} "
            f"{o['reason']:<34s} t={o['t_read']:.1f}/{o['T_h']:.0f}s wall={o['wall_s']:.1f}s "
            f"pitch={g1['stats'].get('pitch_deg', 0):.1f} {o['detail']}")


# ----------------------------------------------------------------------------------------------- small helpers
def yaw_of(R):
    return math.atan2(R[1, 0], R[0, 0])


def tilt_between(Ra, Rb):
    """Angle [deg] between two rotations."""
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return math.degrees(math.acos(float(np.clip(c, -1, 1))))


def opts_for(tier):
    return T2 if tier == 'T2' else T1
