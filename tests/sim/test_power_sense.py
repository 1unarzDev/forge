"""Consequence tests for the power / energy / visibility plug-ins (D0023, critic F6, reproducer p07).

Every test steps the simulator with the plug-ins in a minimal loop (forge.sim.power.run: control -> mj_step ->
plug-in.step) and asserts on what the body then does (distance, joint angle, stall torque, joules), with the
expected number computed independently in the test.  Scenes are in tests/sim/pw_common.py."""
import math
import os
import sys

import numpy as np
import mujoco
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from forge.sim import spec as S_                                             # noqa: E402

import pw_common as W                                                        # noqa: E402
from forge.sim.power import PowerModel, PowerParams, run, _maxflow           # noqa: E402
from forge.sim.sense import SenseModel                                       # noqa: E402
from forge.sim.compile import Scene, build                                   # noqa: E402
from forge.sim.morph import Morph                                            # noqa: E402
from forge.sim.bodies import rover, drive, ride_height                       # noqa: E402
from forge.sim import env                                                    # noqa: E402
from forge.sim.topology import retopo                                        # noqa: E402

I4 = W.I4
JH_STALL_W, JH_STALL, IDLE, HOTEL, CORE_W, FACE = 108.0, 38.0, 1.0, 15.0, 60.0, 480.0


@pytest.fixture(autouse=True)
def _catalogue_v1(monkeypatch):
    """Pin the simulator default to catalogue v1, so the file passes under FORGE_CATALOG=v0 and =v1 alike."""
    monkeypatch.setattr(S_, 'DEFAULT', 'v1')


def _x(c, d, uid):
    return float(d.xpos[c.model.body(f'{uid}/p0').id][0])


def _rover_run(morph, root, plug, n=2500, **kw):
    c = build(Scene(morph, poses={root: ((0, 0, ride_height()), I4)}, env=[env.Ground()]))
    d = mujoco.MjData(c.model)
    P = PowerModel(**kw).attach(c) if plug else None

    def control(c, d):
        drive(c, d, 0.3)
        for u in ('j', 'a0'):
            if (u, 0) in c.acts:
                c.ctrl(d, u, 0.6)
    log = run(c, d, n, [P] if plug else [], control)
    return c, d, P, log


# ------------------------------------------------------------------------------------------------ max-flow kernel
def test_maxflow_kernel():
    cap = [{1: 3.0, 2: 2.0}, {2: 5.0, 3: 2.0}, {3: 3.0}, {}]
    assert _maxflow(cap, 0, 3) == pytest.approx(5.0)


# ------------------------------------------------------------------------------------------------ p07 (a)
def test_p07a_body_without_core_and_pack_cannot_move():
    """Critic p07 (a): hub + 2 wheels + caster + J-H arm drove 1.49 m in 5 s and raised its arm.  With the power
    plug-in it has no source: the wheels deliver no torque and the arm cannot rise."""
    m = W.headless_rover()
    c0, d0, _, _ = _rover_run(m, 'hub', plug=False)
    assert _x(c0, d0, 'hub') > 1.0 and c0.q(d0, 'j') > 0.5            # the exploit exists without the plug-in
    c = build(Scene(m, poses={'hub': ((0, 0, ride_height()), I4)}, env=[env.Ground()]))
    d = mujoco.MjData(c.model)
    P = PowerModel().attach(c)
    assert not P.powered('wl') and P.why_dead('wl') == 'no source'
    f_max, x_max = 0.0, 0.0
    for k in range(2500):
        drive(c, d, 0.3); c.ctrl(d, 'j', 0.6)
        run(c, d, 1, [P])
        f_max = max(f_max, float(np.abs(d.actuator_force).max()))
        x_max = max(x_max, abs(_x(c, d, 'hub')))
    assert f_max == 0.0                                               # no drive ever produced a force
    assert x_max < 0.35                                               # it only rolls a little as the limp arm falls
    assert P.used_J == 0.0


def test_pack_without_core_has_no_controller_and_core_alone_drives():
    wp = W.catalog()['wheel'].ports[0].name

    def body(root_type, pack):
        m = Morph().add('core', root_type)
        if pack:
            m.add('pk', 'packE', to=('core', 'x-', 'x+'))
            m.add('cs', 'caster', to=('pk', 'x-', 'x-'))
        else:
            m.add('bk', 'B100', to=('core', 'x-', 'x+')).add('cs', 'caster', to=('bk', 'x-', 'x-'))
        m.add('wl', 'wheel', to=('core', 'y+', wp)).add('wr', 'wheel', to=('core', 'y-', wp))
        return m
    c, d, P, _ = _rover_run(body('hubH', True), 'core', True)         # pack but no core
    assert P.why_dead('wl') == 'no controller' and abs(_x(c, d, 'core')) < 0.02
    c, d, P, _ = _rover_run(body('hubH', True), 'core', True, params=PowerParams(require_core=False))
    assert _x(c, d, 'core') > 1.2                                     # the rule, not the wiring, stopped it
    c, d, P, _ = _rover_run(body('core', False), 'core', True)        # core alone: 20 Wh buffer, 60 W
    assert _x(c, d, 'core') > 1.2 and P.stored_wh('core') < 20.0
    c, d, P, _ = _rover_run(body('core', True), 'core', True)         # core + pack: the pack pays, the buffer rests
    assert _x(c, d, 'core') > 1.2 and P.stored_wh('core') == 20.0 and P.stored_wh('pk') < 146.0


# ------------------------------------------------------------------------------------------------ 480 W per face
def _stall(pack, two_face=False, n=5, steps=400, **kw):
    c, d, P, arms = W.stall_star(pack, two_face, n, **kw)
    log = run(c, d, steps, [P])
    tq = W.torques(c, d, arms)
    drives_w = float(np.sum(JH_STALL_W * (tq / JH_STALL) ** 2))       # independent of the plug-in's own read-out
    return c, d, P, tq, drives_w, log


def test_one_face_passes_480_w_measured_at_stall():
    """Five stalled J-H r16 behind one face ask 5 x (108 + 1) = 545 W.  The face passes 480 W: the measured stall
    torque of every joint drops from 38 N m to 38 sqrt((480 - 5) / 540) = 35.64 N m."""
    c, d, P, tq, drives_w, log = _stall('packP')
    assert drives_w + 5 * IDLE == pytest.approx(FACE, rel=0.005)
    assert tq == pytest.approx(JH_STALL * math.sqrt((FACE - 5 * IDLE) / (5 * JH_STALL_W)), rel=0.005)
    fp = P.face_power()
    assert max(fp.values()) <= FACE + 1e-6
    assert fp[(('core', 'x+'), ('hA', 'x-'))] == pytest.approx(FACE, rel=0.005)
    assert any(e[0] == 'brownout' for _, e in log)
    # four joints (4 x 109 = 436 W) fit through the face: full stall torque, no brownout
    c, d, P, tq, drives_w, log = _stall('packP', n=4)
    assert tq == pytest.approx(JH_STALL, rel=1e-3) and P.derating('core') == 1.0
    # lifting the face limit lifts the cap (the 480 W is what binds, not the source)
    c, d, P, tq, drives_w, log = _stall('packP', params=PowerParams(face_w=2000.0))
    assert tq == pytest.approx(JH_STALL, rel=1e-3)


def test_source_rating_binds_e_pack_384_w():
    """Same body on an E pack: 384 W from the pack + (60 - 15) W spare from the core buffer = 429 W for the hub."""
    c, d, P, tq, drives_w, log = _stall('packE')
    assert drives_w + 5 * IDLE == pytest.approx(384.0 + CORE_W - HOTEL, rel=0.005)
    assert P.bus_power('core') == pytest.approx(384.0 + CORE_W, rel=0.005)


def test_p_pack_delivers_960_w_only_through_two_loaded_faces():
    c1, d1, P1, tq1, w1, _ = _stall('packP', two_face=False)
    c2, d2, P2, tq2, w2, _ = _stall('packP', two_face=True)
    assert w1 + 5 * IDLE == pytest.approx(480.0, rel=0.005)           # one loaded face
    assert w2 + 10 * IDLE == pytest.approx(960.0, rel=0.005)          # two loaded faces: the pack's full rating
    fp = P2.face_power()
    assert fp[(('hA', 'x-'), ('pk', 'x+'))] == pytest.approx(480.0, rel=0.005)
    assert fp[(('hB', 'x+'), ('pk', 'x-'))] == pytest.approx(480.0, rel=0.005)
    # the E pack in the same two-face body is source-limited: 384 + 45 W
    c3, d3, P3, tq3, w3, _ = _stall('packE', two_face=True)
    assert w3 + 10 * IDLE == pytest.approx(384.0 + CORE_W - HOTEL, rel=0.005)
    assert tq2.mean() > 1.45 * tq3.mean()


def test_brownout_lifts_when_the_demand_goes():
    c, d, P, arms = W.stall_star('packP')
    run(c, d, 200, [P])
    assert P.derating('core') < 1.0 and c.model.actuator_forcelimited[c.acts[(arms[0], 0)][0]] == 1
    for a in arms[:3]:
        c.ctrl(d, a, 0.0)
    log = run(c, d, 300, [P])
    assert P.derating('core') == 1.0 and any(e[0] == 'brownout_end' for _, e in log)
    assert W.torques(c, d, arms)[3:] == pytest.approx(JH_STALL, rel=1e-3)
    P.detach()
    assert not c.model.actuator_forcelimited[c.acts[(arms[0], 0)][0]]


def test_two_robots_have_separate_buses():
    """Two bodies in one scene, one stalled J-H each: the one on its core buffer browns out (45 W spare of 60 W for a
    109 W joint), the one with a pack does not, and neither pays for the other."""
    cat = {**W.catalog(), 'W': W.weight(0.2)}
    m, welds = Morph(), ''
    for p, pack in (('A', 'hubH'), ('B', 'packE')):
        m.add(p + 'core', 'core').add(p + 'pk', pack, to=(p + 'core', 'x-', 'x+'))
        m.add(p + 'j', 'JH16', to=(p + 'core', 'x+', 'x-')).add(p + 'w', 'W', to=(p + 'j', 'x+', 'x-'))
        welds += f'<weld body1="{p}w/p0" solref="0.004 1"/>'
    c = build(Scene(m, fixed={'Acore': ((0, 0, 1), I4), 'Bcore': ((0, 1, 1), I4)}, cat=cat, opts=W.ZERO_G,
                    env=[env.Raw(equality=welds)]))
    d = mujoco.MjData(c.model)
    P = PowerModel().attach(c)
    c.ctrl(d, 'Aj', 1.2); c.ctrl(d, 'Bj', 1.2)
    run(c, d, 400, [P])
    tq = W.torques(c, d, ['Aj', 'Bj'])
    assert tq[1] == pytest.approx(JH_STALL, rel=1e-3) and P.derating('Bj') == 1.0
    assert tq[0] == pytest.approx(JH_STALL * math.sqrt((CORE_W - HOTEL - IDLE) / JH_STALL_W), rel=0.01)
    assert P.bus_power('Aj') == pytest.approx(CORE_W, rel=0.01)
    assert P.bus_power('Bj') == pytest.approx(HOTEL + IDLE + JH_STALL_W, rel=0.01)
    assert P.stored_wh('Bcore') == 20.0 and P.stored_wh('Acore') < 20.0 and P.stored_wh('Bpk') < 146.0


# ------------------------------------------------------------------------------------------------ energy
def test_energy_depletes_at_the_computed_rate():
    # (1) idle rover: core 15 W + two wheel modules 1 W each, for 2 s, all from the pack
    c = build(Scene(rover('W2'), poses={'core': ((0, 0, ride_height()), I4)}, env=[env.Ground()]))
    d = mujoco.MjData(c.model)
    P = PowerModel(every=1).attach(c)
    run(c, d, 1000, [P])
    used = 146.0 * 3600.0 - P.energy['pk']
    assert used == pytest.approx((HOTEL + 2 * IDLE) * 2.0, rel=0.02)   # + the copper loss of holding still (small)
    assert P.energy['core'] == 20.0 * 3600.0
    assert P.used_J == pytest.approx(used)
    # (2) one stalled J-H: 15 + 1 + 108 W; energy drawn over 1 s after the transient
    c, d, P, arms = W.stall_star('packE', n=1)
    run(c, d, 250, [P])
    e0, t0 = P.energy['pk'], d.time
    run(c, d, 500, [P])
    assert (e0 - P.energy['pk']) / (d.time - t0) == pytest.approx(HOTEL + IDLE + JH_STALL_W, rel=0.005)
    assert P.endurance_s('core') == pytest.approx((P.energy['pk'] + P.energy['core']) / 124.0, rel=0.005)


def test_empty_pack_then_empty_buffer_stops_the_rover():
    m = rover('W2')
    c, d, P, log = _rover_run(m, 'core', True, n=5000, energy_wh={'pk': 0.02, 'core': 0.01})
    ev = [(round(t, 2), e[0], e[1]) for t, e in log]
    t_pk = next(t for t, k, u in ev if k == 'depleted' and u == 'pk')
    t_core = next(t for t, k, u in ev if k == 'depleted' and u == 'core')
    t_dead = next(t for t, k, u in ev if k == 'power_dead')
    assert t_pk < t_core == t_dead
    # 72 J in the pack and 36 J in the buffer at a cruise draw of 17 to 25 W
    assert 72.0 / 25.0 < t_pk < 72.0 / 17.0 and 36.0 / 25.0 < t_core - t_pk < 36.0 / 17.0
    assert P.used_J == pytest.approx(108.0, abs=0.3)
    x_dead = _x(c, d, 'core')
    assert not P.powered('wl') and np.all(d.actuator_force == 0.0)
    assert P.bus_power('core') == 0.0
    c2, d2, P2, _ = _rover_run(m, 'core', True, n=5000)
    b = c.model.body('core/p0').id
    # dead at 6.2 s of 10 s: it coasts on free wheels (0.05 m/s^2 from the caster) and falls behind the live rover
    assert _x(c2, d2, 'core') > x_dead + 0.3 and d.cvel[b][3] < 0.15 < 0.29 < d2.cvel[b][3]


def test_energy_survives_a_recompile_and_latch_energy_is_billed():
    c = build(Scene(rover('W2'), poses={'core': ((0, 0, ride_height()), I4)}, env=[env.Ground()]))
    d = mujoco.MjData(c.model)
    P = PowerModel().attach(c)
    run(c, d, 500, [P])
    e = P.energy['pk']
    assert P.charge('core', 1.21) and P.energy['pk'] == pytest.approx(e - 1.21)
    c2, d2 = retopo(c, d, lambda m: m.detach('pk', 'cs'))              # the caster drops off
    P.attach(c2)
    assert P.energy['pk'] == pytest.approx(e - 1.21) and P.powered('wl') and not P.powered('cs')


def test_self_locking_and_torque_laws():
    """L-lin: holding costs nothing, running unloaded costs the no-load power, a dead bus leaves it locked.
    Gripper (non-backdrivable): squeezing at rest costs nothing; on a dead bus it keeps its force."""
    m = Morph().add('core', 'core').add('pk', 'packE', to=('core', 'x-', 'x+'))
    m.add('l', 'lin', to=('core', 'z+', 'x-')).add('g', 'grip', to=('l', 'x+', 'x-'))
    c = build(Scene(m, fixed={'core': ((0, 0, 1.0), I4)}))
    d = mujoco.MjData(c.model)
    P = PowerModel(every=1, energy_wh={'core': 1e-4}).attach(c)
    run(c, d, 500, [P])
    up = P.unit_power()
    assert up['l'] == pytest.approx(IDLE, abs=1e-6)                    # at rest, holding the gripper's weight
    c.ctrl(d, 'l', 0.05)
    run(c, d, 500, [P])
    assert 12.0 / 0.92 < P.unit_power()['l'] - IDLE < 30.0             # moving 0.72 kg up: a little over no-load
    q_mid = c.q(d, 'l')
    assert 0.007 < q_mid < 0.0095                                      # 9.4 mm/s x 1 s minus the start
    c.ctrl(d, 'g', 50.0); c.ctrl(d, 'g', 50.0, 1)
    run(c, d, 500, [P])
    assert P.unit_power()['g'] > IDLE + 1.0                            # fingers closing at 11 mm/s
    run(c, d, 3000, [P])
    assert P.unit_power()['g'] == pytest.approx(IDLE, abs=1e-6)        # fingers closed and still
    P.energy['pk'] = 1e-9                                              # the pack dies, the (tiny) buffer follows
    log = run(c, d, 50, [P])
    assert any(e[0] == 'power_dead' for _, e in log)
    q0 = c.q(d, 'l')
    c.ctrl(d, 'g', 0.0); c.ctrl(d, 'g', 0.0, 1); c.ctrl(d, 'l', 0.0)
    run(c, d, 500, [P])
    assert c.q(d, 'l') == pytest.approx(q0, abs=2e-4)                  # self-locked where it was, not driven back
    a = c.acts[('g', 0)][0]
    assert abs(d.actuator_force[a]) == pytest.approx(50.0, rel=1e-6)   # the gripper still holds 50 N


# ------------------------------------------------------------------------------------------------ p07 (d)
def test_p07d_pack_now_changes_the_motion():
    """Critic p07 (d): E pack, P pack and a hub in the pack position gave bit-identical motion of a two-J-H arm.
    Now the hub body runs on the core's 60 W buffer.  Unloaded, the arm needs little power and is only derated
    briefly; with 1.5 kg at the tip the pack body raises it and the buffer body cannot.  E and P stay alike HERE
    because this arm peaks at 2 x 109 + 15 = 233 W, inside both ratings (they separate above 384 W:
    test_p_pack_delivers_960_w_only_through_two_loaded_faces)."""
    out = {}
    for pack in ('packE', 'packP', 'hubH'):
        c = W.p07_arm(pack)
        d = mujoco.MjData(c.model)
        P = PowerModel().attach(c)
        c.ctrl(d, 'a0', -1.2); c.ctrl(d, 'a2', -1.2)
        w, lam = [], 1.0
        for k in range(1500):
            run(c, d, 1, [P])
            F, v = d.actuator_force[P.aid], d.actuator_velocity[P.aid]
            w.append(HOTEL + 2 * IDLE + float(P.elec(F, v).sum()))       # bus draw at every step
            lam = min(lam, P.derating('core'))
        out[pack] = (np.array(w), lam, P)
    assert out['packE'][0] == pytest.approx(out['packP'][0], rel=1e-3) and out['packE'][0].max() < 384.0
    assert out['packE'][1] == 1.0 and out['hubH'][1] < 0.6
    w = out['hubH'][0]
    # the 60 W buffer limit holds from the first electrical update on (10 ms lag), within 15 %
    assert w[:5].max() > 100.0 and w[10:].max() < 1.15 * CORE_W and np.mean(w > 1.02 * CORE_W) < 0.03
    assert out['hubH'][2].stored_wh('core') < 20.0 and out['packE'][2].stored_wh('core') == 20.0
    up, flat = W.lift('packE', 1.5), W.lift('hubH', 1.5)
    assert up['ok'] and up['q'] < -0.6 and up['lam_min'] == 1.0
    assert not flat['ok'] and flat['q'] > -0.3 and flat['lam_min'] < 0.5


# ------------------------------------------------------------------------------------------------ latch rules
def test_p07b_two_unpowered_beams_do_not_latch():
    m = Morph().add('b0', 'B300').add('b1', 'B300')
    c = build(Scene(m, poses={'b0': ((0, 0, 1), I4), 'b1': ((0.303, 0.002, 1), I4)}, opts=W.ZERO_G))
    d, P, S = W.models(c)
    assert not P.can_latch('b0', 'x+', 'b1', 'x-')                     # neither side powered
    assert not S.can_latch('b0', 'x+', 'b1', 'x-') and S.why == 'no working camera on either body'


def test_latch_refused_without_view_accepted_with():
    # front dock: the core camera looks along +x and sees the part's fiducial at the pre-dock standoff
    c, mate = W.dock_scene('front')
    d, P, S = W.models(c)
    assert P.can_latch(*mate) and S.can_latch(*mate) and 'seen by core' in S.why
    # rear dock (behind the pack): the core camera cannot see it
    c, mate = W.dock_scene('rear')
    d, P, S = W.models(c)
    assert P.can_latch(*mate) and not S.can_latch(*mate)
    # the same with a V-sense camera on a J-L joint on top of the core: refused while it looks up, accepted when
    # it is turned to look back over the pack
    c, mate = W.dock_scene('rear', cam=True)
    d, P, S = W.models(c)
    assert not S.can_latch(*mate)
    c.set_q(d, 'pan', 1.57); mujoco.mj_forward(c.model, d)
    assert S.can_latch(*mate) and 'seen by eye' in S.why
    # a camera on a dead bus sees nothing
    P.energy['pk'] = 0.0; P.energy['core'] = 0.0
    for b in P.buses:
        P._refresh(b, d)
    assert not S.can_latch(*mate) and not P.can_latch(*mate)
    # side dock: neither the core camera nor an upward camera sees it
    c, mate = W.dock_scene('side', cam=True)
    d, P, S = W.models(c)
    assert not S.can_latch(*mate)
    # stated alternatives: a surveyed fixture pose, and a loop closure on one body
    S2 = SenseModel(power=P, known=[{(mate[0], mate[1]), (mate[2], mate[3])}]).attach(c)
    assert S2.can_latch(*mate, data=d) and S2.why == 'known pose'
    assert S.can_latch('pk', 'z+', 'eye', 'top') and 'same body' in S.why


def test_occlusion_and_field_of_view():
    c, pts, n = W.mast_scene(0)
    d, P, S = W.models(c)
    core_eye = S.pose(d, 'core')[0]
    ahead = core_eye + np.array([1.0, 0.0, 0.0])
    vis, names = S.visible([ahead], sensors=['core'])
    assert not vis[0, 0]                                               # the 0.4 m wall at 0.3 m is in the way
    over = core_eye + np.array([0.25, 0.0, 0.0])
    assert S.visible([over], sensors=['core'])[0][0, 0]                # in front of the wall: seen
    assert not S.visible([core_eye + np.array([0.2, 0.3, 0.0])], sensors=['core'])[0][0, 0]    # 56 deg off axis
    assert not S.visible([core_eye + np.array([0.2, 0.0, 0.15])], sensors=['core'])[0][0, 0]   # 37 deg up
    assert not S.visible([core_eye + np.array([-0.5, 0.0, 0.0])], sensors=['core'])[0][0, 0]   # behind
    # incidence: a patch facing away is not seen
    assert not S.visible([over], [[1.0, 0.0, 0.0]], sensors=['core'])[0][0, 0]
    assert S.visible([over], [[-1.0, 0.0, 0.0]], sensors=['core'])[0][0, 0]


def test_viewpoint_coverage_needs_height_and_a_sensor():
    """F8: a floor patch 0.5 m behind a 0.4 m wall.  The core camera sees none of it; a V-sense on the core's top
    (no mast) sees none; on one B400 it sees all of it."""
    res = {}
    for k in (0, 1):
        c, pts, n = W.mast_scene(k)
        d, P, S = W.models(c)
        res[k] = W.best_view(c, pts, n, S, d)[0]
        assert S.coverage(pts, n, sensors=['core'])['frac'] == 0.0
    assert res[0] == 0.0 and res[1] == 1.0
    # range: the same patch 3.5 m away is beyond the camera's 3 m, however high the mast
    c, pts, n = W.mast_scene(3, patch_x=3.6)
    d, P, S = W.models(c)
    assert W.best_view(c, pts, n, S, d)[0] == 0.0
    # lidar on the core's top port (spin axis up, scan plane 0.18 m above the floor), no wall: of an upright
    # 5 x 5 patch at 3.6 m centred 0.15 m up it sees the two rows inside its 1 deg sheet; a camera there sees none
    # (it looks up, and 3.6 m is out of its range); a floor patch is never in the scan plane
    c, pts, n = W.mast_scene(0, sensor='lidar', patch_x=3.6, target='upright', head=False, wall_h=0)
    d, P, S = W.models(c)
    cov = S.coverage(pts, n, sensors=['eye'])
    assert cov['frac'] == pytest.approx(0.4) and not cov['ok']
    assert S.coverage(pts, n, sensors=['core'])['frac'] == 0.0
    c, pts, n = W.mast_scene(0, sensor='lidar', patch_x=2.0, head=False, wall_h=0)
    d, P, S = W.models(c)
    assert S.coverage(pts, n, sensors=['eye'])['frac'] == 0.0
    # behind the 0.4 m wall the 0.18 m scan plane is blocked
    c, pts, n = W.mast_scene(0, sensor='lidar', patch_x=3.6, target='upright', head=False)
    d, P, S = W.models(c)
    assert S.coverage(pts, n, sensors=['eye'])['frac'] == 0.0
