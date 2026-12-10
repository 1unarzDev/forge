"""Guards on small scenes: each test drives the physical situation the guard exists for and checks the hook trips."""
import math
import mujoco
import numpy as np
import pytest
from forge.sim import env
from forge.sim.compile import Scene, build
from forge.sim.episode import Episode
from forge.sim.morph import Morph
from forge.tasks import guards as G
from forge.tasks.core import ctx, I4


def ep_with(envs, hooks, morph=None, poses=None):
    c = build(Scene(morph or Morph(), poses=poses or {}, env=envs, cat=ctx().cat))
    return Episode(c, hooks=hooks)


def rover_ep(hooks, quat=I4, envs=None, z=None):
    C = ctx()
    m = C.rover('W4')
    return ep_with(envs or [env.Ground()], hooks, m, {'core': ((0, 0, z or C.rest_z(m)), quat)})


def test_operability_passes_upright_and_trips_on_tilt_and_inversion():
    g = G.Operability()
    ep = rover_ep([g]); ep.run(0.3)
    assert g.bad is None and g.stats['pitch_deg'] < 2
    a = math.radians(40) / 2
    g = G.Operability()
    ep = rover_ep([g], quat=(math.cos(a), 0, math.sin(a), 0), z=0.5); ep.step(2)
    assert g.bad['kind'] == 'tilt' and g.bad['pitch'] > 30 and g.bad['roll'] < 1
    g = G.Operability()
    ep = rover_ep([g], quat=(math.cos(a), math.sin(a), 0, 0), z=0.5); ep.step(2)
    assert g.bad['kind'] == 'tilt' and g.bad['roll'] > 30 and g.bad['pitch'] < 1
    g = G.Operability()
    ep = rover_ep([g], quat=(0, 1, 0, 0), z=0.5); ep.step(2)
    assert g.bad['kind'] == 'inverted'


def test_operability_measures_against_the_support_plane():
    """A body lying on a 40 deg plane: a violation against world z, none against the terrain normal."""
    a = math.radians(40)
    q = (math.cos(a / 2), 0, -math.sin(a / 2), 0)
    n = np.array([-math.sin(a), 0, math.cos(a)])
    flat, slope = G.Operability(), G.Operability(support=lambda p: (n,))
    ep = rover_ep([flat, slope], quat=q, z=0.5); ep.step(2)
    assert flat.bad is not None and slope.bad is None and slope.stats['pitch_deg'] < 1


def test_operability_trips_on_a_connector_break_event():
    g = G.Operability()
    ep = rover_ep([g]); ep.step(2)
    ep.log('break', (('core', 'x+'), ('pk', 'x-')), u=1.2)
    ep.step(1)
    assert g.bad['kind'] == 'break'
    for kind in ('thermal_trip', 'lin_overload', 'payload', 'hub_moment', 'pin_shear', 'rod_side'):
        g = G.Operability(); ep = rover_ep([g]); ep.step(1); ep.log(kind, 'x'); ep.step(1)
        assert g.bad['kind'] == kind


def test_force_alarm_reads_the_weight_resting_on_a_named_geom():
    box = env.Box('w', (0.1, 0.1, 0.1), (0, 0, 0.3505), 10.0)
    shelf = env.Wall('shelf', (0, 0, 0.15), (0.3, 0.3, 0.3))
    lo, hi = G.ForceAlarm('lo', ('shelf',), 50.0), G.ForceAlarm('hi', ('shelf',), 200.0)
    ep = ep_with([env.Ground(), shelf, box], [lo, hi]); ep.run(1.0)
    assert lo.bad is not None and hi.bad is None
    assert hi.stats['filtered_peak_N'] == pytest.approx(98.1, rel=0.1)


def test_crush_is_per_step_and_per_body():
    box = env.Box('obj', (0.1, 0.1, 0.1), (0, 0, 0.0505), 2.0)
    soft, hard = G.Crush('obj', 15.0), G.Crush('obj', 25.0)
    ep = ep_with([env.Ground(), box], [soft, hard]); ep.run(1.0)
    assert soft.bad['kind'] == 'crushed' and hard.bad is None           # 19.6 N of weight on the floor contact
    assert hard.stats['peak_N'] == pytest.approx(19.62, rel=0.1)


def test_body_motion_speed_drop_tilt_and_accel():
    box = env.Box('obj', (0.1, 0.1, 0.1), (0, 0, 0.5), 1.0)
    drop = G.BodyMotion('drop', 'obj', down_speed=0.1)
    land = G.BodyMotion('land', 'obj', accel=20.0)
    calm = G.BodyMotion('calm', 'obj', speed=10.0, tilt=20.0, travel=0.5)
    ep = ep_with([env.Ground(), box], [drop, land, calm]); ep.run(1.0)
    assert drop.bad['kind'] == 'dropped' and drop.bad['t'] < 0.05
    assert land.bad['kind'] == 'accel' and land.bad['t'] > 0.25          # the landing, not the fall
    assert calm.bad is None and calm.stats['speed'] > 2.0


def test_settle_needs_two_quiet_seconds_and_no_robot_contact():
    box = env.Box('obj', (0.1, 0.1, 0.1), (0, 0, 0.2), 1.0)
    st = G.Settle(['obj'])
    ep = ep_with([env.Ground(), box], [st]); ep.run(1.0)
    assert not st.settled(ep)
    ep.run(2.2)
    assert st.settled(ep) and st.since < 1.2
    # an object resting on the rover is in contact: never settled unless the task is a hold
    C = ctx(); m = C.rover('W4')
    box = env.Box('obj', (0.1, 0.1, 0.1), (0, 0, C.rest_z(m) + 0.15), 1.0)
    free, hold = G.Settle(['obj']), G.Settle(['obj'], hold=True)
    ep = ep_with([env.Ground(), box], [free, hold], m, {'core': ((0, 0, C.rest_z(m)), I4)}); ep.run(3.2)
    assert ep.d.xpos[ep.c.model.body('obj').id][2] > 0.1                 # still on the deck
    assert hold.settled(ep) and not free.settled(ep)


def test_audit_guard_catches_an_unsanctioned_force():
    box = env.Box('obj', (0.1, 0.1, 0.1), (0, 0, 0.0505), 1.0)
    a = G.AuditGuard()
    ep = ep_with([env.Ground(), box], [a]); ep.run(0.1)
    assert a.bad is None and a.report()['stats']['steps'] == 50
    ep.d.xfrc_applied[ep.c.model.body('obj').id, 0] = 3.0
    ep.step(2)
    assert a.bad['kind'] == 'unsanctioned_force'


def test_a_winch_hold_episode_leaves_the_guard_path_invalid_with_its_reasons():
    """D0092, limitation L-WINCH.  The reproducer: canary seed 20261216, body 236 (its winch pulls the line end 22.6 mm into its own
    housing from t = 4.14 s).  Run as a task episode with the G5 audit guard, the outcome of core.evaluate is INVALID: the guard trips
    0.1 s into the hold with kind 'invalid_episode', the outcome carries the reasons, and it is not a success.  The same episode
    stopped before the hold is valid.
    s3e-pin2b (D0100/D0101): winch_end_contact is on by default and removes that hold; the scene is built with the option
    switched off by name, so the hold and the guard path it exercises are reproduced."""
    import dataclasses
    import types
    from forge.analytic.params import PARAMS_V1          # noqa: F401  (the catalogue the canary uses)
    from forge.tasks import core
    from forge.validate import probes_g1 as P
    from forge.validate.scenes import lowest_point, robot_geoms
    specs, bodyspec, _ = P.canary_bodies(P.CANARY_N, 20261216)
    sp, cat = specs[236], bodyspec.catalogue()
    root = sp.uid(0)
    off = dataclasses.replace(P.T1, winch_end_contact=False)

    def task(T_h):
        mo = sp.to_morph()
        c0 = build(Scene(mo, poses={root: ((0, 0, 1.0), I4)}, cat=cat, opts=off))
        d0 = mujoco.MjData(c0.model); mujoco.mj_forward(c0.model, d0)
        z = 1.0 + lowest_point(c0.model, d0, robot_geoms(c0)) + 0.0005
        c = build(Scene(mo, poses={root: ((0, 0, z), I4)}, env=[env.Ground()], cat=cat, opts=off))
        d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
        for (uid, k) in c.tendons:
            c.ctrl(d, uid, c.line(d, uid, k), k)
        g, st = G.AuditGuard(), G.Settle([])
        inst = types.SimpleNamespace(family='canary', subtype='', id='20261216/236', params={}, split={})
        return core.Task(inst=inst, body='canary 236', ep=Episode(c, d, hooks=[g, st]), T_h=T_h, guards=[g], settle=st,
                         success=lambda t: (True, {}))

    def controller(t):                                    # the canary's episode: 2 s at rest, then a random command every redraw
        rng = np.random.default_rng([20261216, 236])
        t.run(P.CANARY_REST)
        t.run(P.CANARY_CMD, control=lambda: P.canary_commands(t.ep, rng), every=max(1, int(round(P.CANARY_REDRAW / t.c.model.opt.timestep))))

    out = core.evaluate(task(60.0), controller, full_horizon=True)
    print(out['reason'], out['violation'])
    assert out['status'] == 'invalid' and out['success'] is None                  # a third state: never False, never True
    assert out['reason'] == 'invalid_episode' and out['reason_valid'] == 'guard:G5_audit:invalid_episode' and out['stopped_by'] == 'guard'
    assert ' INVALID ' in core.brief(dict(out, guards=out['guards'] + [dict(name='G1_operability', stats={})]))
    v = out['violation']
    assert v['invalid'] is True and len(v['reasons']) == 1 and 'L-WINCH' in v['reasons'][0] and 2.0 < v['t'] < 7.0
    late = next(g for g in out['guards'] if g['name'] == 'G5_audit')['invalid']      # read at the end: the same hold, further on
    assert len(late) == 1 and 'L-WINCH' in late[0] and G.episode_invalid(out) == late
    assert G.episode_invalid(dict(out, guards=[])) == v['reasons']

    def short(t):
        t.run(1.0)
    ok = core.evaluate(task(60.0), short, full_horizon=False)
    assert ok['status'] == 'pass' and ok['success'] is True and ok['invalid'] == []
    assert G.episode_invalid(ok) == [] and ok['violation'] is None and next(g for g in ok['guards'] if g['name'] == 'G5_audit')['invalid'] == []
