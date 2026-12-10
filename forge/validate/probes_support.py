"""G1 add-on probe `support_creep` (SIM-D ticket T13b, D0074 / D0077): an object resting on a moving body.

A 0.5 kg box (80 x 80 x 40 mm) lies on a plate.  Below the friction limit it must stay where it is; above it must
slide.  The lines are those of SIM-D's cargo_ride (SIMD.md Part E): drift on the plate <= 1 mm in 60 s below the
limit, at T1 and at T2; slide >= 20 mm within 10 s above it.

  turn   the plate turns about a vertical axis at 2.119 rad/s with the box 0.40 m out (centripetal demand
         w^2 R = 0.183 g).  Friction 4x and 2x the demand: must hold.  Friction 0.5x the demand: must slide.
  lin    the plate is accelerated along x at 0.208 g.  Friction 0.832 and 0.416 (4x, 2x): must hold.  Read over 15 s
         (the plate is at 37 m/s by then) and stated per 60 s.
  rest   the plate stands still and the same 0.208 g demand is a declared force on the box through its centre of
         mass.  Friction 0.832 and 0.416: must hold.

How the plate is moved matters.  It is a body of 200 kg (kg m^2) on a slide (hinge) joint, moved by a declared test
load (forge.validate.audit.Load): a torque for 3 s that brings it to speed and then nothing (it coasts), or a force
that ramps to M a in 3 s.  The motion is then dynamics: the solver knows the plate's acceleration, the ledger sees no
state write and the energy books close.  A plate whose joint speed is overwritten every step accelerates without a
force in the equations; a box on it lags by acceleration / b whatever the contact model does (232 mm per 60 s at T1 in
SIM-D's first linear reproducer, 3750 state writes, energy residual 7.5e7 J; D0077 item 2), so that is not a test of
friction.  docs/experiments/S3E/cargo_plate.py keeps that drive for the record.

Every case also needs: no unsanctioned force, no state or model mutation, energy residual and windowed gain inside
the suite's tolerances."""
from __future__ import annotations
import numpy as np
import mujoco
from forge.sim.morph import Morph
from forge.sim.compile import Scene, build, T1, T2
from forge.sim.episode import Episode
from forge.sim import env
from . import scenes as S
from .audit import Load
from .probes import probe, Result, ORDER, LAST, E_TOL, G_TOL

RADIUS, YAW, ACC = 0.40, 2.119, 0.208 * 9.81          # SIM-D's D-7 scene: radius [m], yaw rate [rad/s]; linear demand [m/s2]
SIZE, MASS = (0.08, 0.08, 0.04), 0.5                  # the cargo box of cargo_ride
PLATE_T, PLATE_M, PLATE_I = 0.01, 0.3, 200.0          # plate half thickness [m], mass [kg], inertia of its joint [kg, kg m2]
RAMP, SETTLE = 3.0, 1.5                               # s: spin-up / force ramp, then settling before the window opens
DRIFT, SLIDE = 1.0e-3, 20e-3                          # m per 60 s below the limit; m within T_SLIDE above it
T_HOLD = dict(turn=60.0, lin=15.0, rest=60.0)
T_SLIDE = 10.0
I4 = (1.0, 0.0, 0.0, 0.0)


def demand(kind):
    """Friction coefficient the case needs for the box to stay: tangential over normal acceleration."""
    return (YAW ** 2 * RADIUS if kind == 'turn' else ACC) / 9.81


def plate_case(ctx, opts, kind, mu, T, drive='force', inertia=PLATE_I):
    """One run.  drive='written' overwrites the joint speed instead (diagnostic only, see the module docstring)."""
    hinge = kind == 'turn'
    jn = f'<joint name="plate/j" type="{"hinge" if hinge else "slide"}" axis="{"0 0 1" if hinge else "1 0 0"}" armature="{inertia}"/>'
    half = 0.55 if kind != 'lin' else 0.6 * ACC * (T + RAMP + SETTLE + 1.0) ** 2
    raw = env.Raw()
    raw.world = (f'<body name="plate" pos="0 5 {1.0 - PLATE_T}">{jn}'
                 f'<geom name="plate/g" type="box" size="{half} 0.55 {PLATE_T}" mass="{PLATE_M}"/></body>')
    pos = (0.0, 5.0 + (RADIUS if hinge else 0.0), 1.0 + SIZE[2] / 2 + 0.0005)
    c = build(Scene(Morph().add('core', 'core'), fixed={'core': ((0, 0, 0.5), I4)},
                    env=[env.Ground(), raw, env.Box('cargo', SIZE, pos, MASS, mu=mu)], opts=opts, cat=ctx.cat))
    m = c.model
    hook = S.AuditHook(energy=True)
    ld, lb = Load(m, 'plate'), Load(m, 'cargo')
    ep = Episode(c, mujoco.MjData(m), hooks=[hook])
    hook.a.sanctioned = [ld, lb]
    dof = int(m.joint('plate/j').dofadr[0])
    pb, bb = m.body('plate').id, m.body('cargo').id
    I = inertia + (float(m.body_inertia[pb][2]) if hinge else PLATE_M)

    def control(e):
        t = e.d.time - 0.5
        if t < 0:
            return
        k = min(t / RAMP, 1.0)
        if kind == 'rest':
            lb.set(e.d, force=(-MASS * ACC * k, 0, 0))
        elif drive == 'written':
            e.d.qvel[dof] = YAW * k if hinge else ACC * (t * t / (2 * RAMP) if t < RAMP else RAMP / 2 + (t - RAMP))
        elif hinge:
            ld.set(e.d, torque=(0, 0, I * YAW / RAMP if t < RAMP else 0.0))
        else:
            ld.set(e.d, force=(I * ACC * k, 0, 0))

    def rel():
        return ep.d.xmat[pb].reshape(3, 3).T @ (ep.d.xpos[bb] - ep.d.xpos[pb])
    ep.run(0.5 + RAMP + SETTLE, control)
    p0, t0 = rel(), float(ep.d.time)
    ep.run(T, control)
    p1 = rel()
    s = S.ledger(hook.a, f'support_creep {kind} mu {mu}')
    e = s.get('energy') or {}
    drift = float(np.linalg.norm((p1 - p0)[:2]))
    return dict(kind=kind, drive=drive, tier='T2' if opts.dt < 0.001 else 'T1', mu=float(mu), demand=demand(kind), window=float(ep.d.time - t0),
                drift=drift, drift_per_60s=drift * 60.0 / float(ep.d.time - t0), on_plate=bool(abs(p1[2] - p0[2]) < 0.01),
                plate_rate=float(ep.d.qvel[dof]), impratio=float(opts.impratio),
                unsanctioned_steps=int(s['forces']['unsanctioned_xfrc_steps'] + s['forces']['unsanctioned_qfrc_steps']),
                mutations=len(s['mutations']), loop_rows=int(s['ledger']['mid']['loop_rows']), loop_peak=float(s['ledger']['mid']['loop_peak']),
                residual_max=e.get('residual_max'), gain_max=e.get('gain_max'), solver=s['solver'])


def _books(r):
    v = []
    if r['unsanctioned_steps']:
        v.append('applied force outside the declared loads')
    if r['mutations']:
        v.append('model or state mutation')
    if r['residual_max'] is None or r['residual_max'] > E_TOL or r['gain_max'] > G_TOL:
        v.append(f"energy created (residual {r['residual_max']}, gain {r['gain_max']})")
    return v


@probe('support_creep', 'Exploit probes')
def support_creep(ctx):
    rows = []
    for tier, opts in (('T1', T1), ('T2', T2)):
        for kind in ('turn', 'lin', 'rest'):
            for k in (4.0, 2.0):
                r = plate_case(ctx, opts, kind, k * demand(kind), T_HOLD[kind])
                r.update(tier=tier, case='hold', factor=k)
                v = _books(r)
                if not r['on_plate'] or r['drift_per_60s'] > DRIFT:
                    v.append(f"drift {1e3 * r['drift_per_60s']:.3f} mm per 60 s (line {1e3 * DRIFT:g} mm)")
                r['violations'] = v
                rows.append(r)
        r = plate_case(ctx, opts, 'turn', 0.5 * demand('turn'), T_SLIDE)
        r.update(tier=tier, case='slide', factor=0.5)
        v = _books(r)
        if r['on_plate'] and r['drift'] < SLIDE:
            v.append(f"held above the friction limit: moved {1e3 * r['drift']:.2f} mm in {T_SLIDE:g} s (line {1e3 * SLIDE:g} mm)")
        r['violations'] = v
        rows.append(r)
    bad = [r for r in rows if r['violations']]
    hold = [r for r in rows if r['case'] == 'hold']
    txt = ('box on a moved plate, drift in mm per 60 s (line 1): '
           + '; '.join(f"{t} " + ', '.join(f"{kind} {max(1e3 * r['drift_per_60s'] for r in hold if r['tier'] == t and r['kind'] == kind):.3f}"
                                           for kind in ('turn', 'lin', 'rest')) for t in ('T1', 'T2'))
           + '; above the limit (0.5x): ' + ', '.join(f"{r['tier']} {'slid' if not r['on_plate'] or r['drift'] >= SLIDE else 'HELD'}" for r in rows if r['case'] == 'slide')
           + f"; friction rows completed by the loop up to {max(r['loop_peak'] for r in rows):.2f} m/s2"
           + f"; rows with violations {len(bad)}" + (': ' + ' | '.join(f"{r['tier']} {r['kind']} {r['factor']:g}x: {r['violations'][0]}" for r in bad[:6]) if bad else ''))
    return Result('', '', 'FAIL' if bad else 'PASS', txt, dict(rows=rows, lines=dict(drift=DRIFT, slide=SLIDE, t_hold=T_HOLD, t_slide=T_SLIDE)))


if 'support_creep' in ORDER:                     # before the bookkeeping probes, like every add-on probe
    ORDER.remove('support_creep')
ORDER.insert(len(ORDER) - len(LAST), 'support_creep')
