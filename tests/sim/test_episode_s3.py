"""S3E: sanctioned model writes (Episode.overrides), the audit across recompiles (AS1 #2), mate wrenches on world-fixed
trees (AS1 #3), and the static scan that guards both.  All pinned to catalogue v1."""
import os
import sys

import numpy as np
import mujoco
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from forge.sim import spec as S                                              # noqa: E402
import pw_common as W                                                        # noqa: E402
from forge.sim.spec import catalog, weight                                   # noqa: E402
from forge.sim.morph import Morph, chain                                     # noqa: E402
from forge.sim.compile import Scene, build                                   # noqa: E402
from forge.sim.connector import mate_wrenches, utilisation                   # noqa: E402
from forge.sim.episode import Episode, Overrides                             # noqa: E402
from forge.sim.power import PowerModel, run                                  # noqa: E402
from forge.sim.bodies import rover, ride_height                              # noqa: E402
from forge.sim.topology import retopo                                        # noqa: E402
from forge.sim import env, limits                                            # noqa: E402
from forge.validate import scan                                              # noqa: E402
from forge.validate.audit import Audit, fingerprint, mutated                 # noqa: E402

I4 = (1, 0, 0, 0)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(autouse=True)
def _catalogue_v1(monkeypatch):
    monkeypatch.setattr(S, 'DEFAULT', 'v1')


def arm(payload=0.5, fixed=True, **scene):
    cat = {**catalog(), 'W': weight(payload)}
    m = Morph().add('core', 'core')
    chain('a', ['JH16', 'B300', 'W'], root='core', root_port='x+', m=m)
    return build(Scene(m, fixed={'core': ((0, 0, 1.0), I4)}, cat=cat, **scene))


# ------------------------------------------------------------------------------------------- sanctioned model writes
def test_overrides_are_reversible_journalled_and_fingerprinted():
    c = arm()
    m = c.model
    fp0 = fingerprint(m)
    ov = Overrides(m)
    aid = c.acts[('a0', 0)][0]
    nat = m.actuator_forcerange[aid].copy(), int(m.actuator_forcelimited[aid])
    assert ov.fingerprint() == '0' and not ov.active()
    assert ov.set('actuator_forcerange', aid, (-1.0, 1.0), 'test') and ov.set('actuator_forcelimited', aid, 1, 'test')
    assert not ov.set('actuator_forcerange', aid, (-1.0, 1.0), 'test')              # no change, no write
    assert tuple(m.actuator_forcerange[aid]) == (-1.0, 1.0) and ov.n == 2 and len(ov.journal) == 2
    f1 = ov.fingerprint()
    assert f1 != '0' and mutated(fp0, fingerprint(m)) and not mutated(fp0, fingerprint(m, overrides=ov))
    ov.set('actuator_forcerange', aid, (-2.0, 2.0), 'test')
    assert ov.fingerprint() != f1                                                   # the hash follows the value
    assert ov.restore('someone else') == 0 and ov.restore('test') == 2
    assert np.array_equal(m.actuator_forcerange[aid], nat[0]) and int(m.actuator_forcelimited[aid]) == nat[1]
    assert ov.fingerprint() == '0' and not mutated(fp0, fingerprint(m))
    with pytest.raises(AssertionError):
        ov.set('body_mass', 1, 0.0)                                                 # not an overridable field


def test_episode_authority_override_takes_the_torque_away_and_gives_it_back():
    """Consequence: with the authority of the shoulder cut to 0.2 N m the arm falls; restored, it comes back up."""
    ep = Episode(arm(0.5))
    ep.ctrl('a0', 0.0)
    ep.run(1.0)
    assert abs(ep.c.q(ep.d, 'a0')) < 0.05
    assert ep.set_authority('a0', 0, -0.2, 0.2, by='test')
    ep.run(1.0)
    aid = ep.c.acts[('a0', 0)][0]
    assert abs(ep.c.q(ep.d, 'a0')) > 0.5 and abs(ep.d.actuator_force[aid]) <= 0.2 + 1e-9
    ev = [e for e in ep.events if e['kind'] == 'override']
    assert len(ev) >= 1 and ev[0]['by'] == 'test' and ev[0]['key'][0].startswith('actuator_force')
    assert ep.overrides.fingerprint() != '0'
    assert ep.restore_overrides('test') >= 1 and ep.overrides.fingerprint() == '0'
    ep.run(2.0)
    assert abs(ep.c.q(ep.d, 'a0')) < 0.05


def test_episode_contact_ctrlrange_and_gain_overrides():
    c = build(Scene(rover('W4'), poses={'core': ((0, 0, ride_height()), I4)}, env=[env.Ground()]))
    ep = Episode(c)
    ep.run(0.3)
    z0 = float(ep.d.xpos[ep.c.model.body('core/p0').id][2])
    ground = [ep.c.model.geom('ground').id]
    assert ep.set_contact(ground, False, by='test')
    ep.run(0.3)
    assert float(ep.d.xpos[ep.c.model.body('core/p0').id][2]) < z0 - 0.1              # nothing holds it up any more
    assert ep.set_contact(ground, True, by='test') and ep.overrides.fingerprint() == '0'
    ep2 = Episode(arm(0.5))
    aid = ep2.c.acts[('a0', 0)][0]
    g0 = ep2.c.model.actuator_gainprm[aid].copy()
    assert ep2.set_ctrlrange('a0', 0, -0.1, 0.1, by='test') and ep2.set_gain('a0', 0, gainprm=[0.5 * g0[0]], by='test')
    assert tuple(ep2.c.model.actuator_ctrlrange[aid]) == (-0.1, 0.1) and ep2.c.model.actuator_gainprm[aid][0] == 0.5 * g0[0]
    assert np.array_equal(ep2.c.model.actuator_gainprm[aid][1:], g0[1:])
    assert ep2.restore_overrides() == 4 or ep2.restore_overrides() == 0
    assert np.array_equal(ep2.c.model.actuator_gainprm[aid], g0) and ep2.overrides.fingerprint() == '0'


def test_power_plugin_writes_only_through_overrides_and_the_audit_stays_clean():
    """Brownout caps and their release are sanctioned writes: the audit sees none of them as a mutation, a write
    that bypasses the API on the same field is still caught."""
    c, d, P, arms = W.stall_star('packP')
    a = Audit(c.model, d, energy=False, overrides=P.ov)
    aid = c.acts[(arms[0], 0)][0]
    for _ in range(200):
        a.step(d)
        P.step(c.model, d)
    assert P.derating('core') < 1.0 and c.model.actuator_forcelimited[aid] == 1
    s = a.summary()
    assert a.clean() and not s['mutations'] and s['overrides']['writes'] > 0 and s['overrides']['fingerprint'] != '0'
    assert all(o == 'power' for _, _, o in P.ov.active().values())
    blind = Audit(c.model, d, energy=False)            # an audit that is not told about the overrides starts from here
    P.detach()
    assert P.ov.fingerprint() == '0' and not c.model.actuator_forcelimited[aid]
    assert a.clean() and not blind.clean()                                          # a write the audit does not know of
    c.model.actuator_forcerange[aid] = (-1.0, 1.0)                                  # bypassing the API
    assert not a.clean() and 'actuator_forcerange' in a.summary()['mutations'][0]['fields']


def test_power_hook_on_an_episode_uses_the_episode_overrides_across_a_recompile():
    c, d, P, arms = W.stall_star('packP')
    ep = Episode(c, d, hooks=[P])
    assert P.ov is ep.overrides
    a = Audit(ep.c.model, ep.d, energy=False, overrides=ep.overrides)
    ep.run(0.02)
    assert P.derating('core') < 1.0 and ep.overrides.n > 0 and a.clean() and ep.c is c
    ep.run(0.4)                 # five stalled joints on one hub: the core-hub face breaks, the loop recompiles
    assert 'break' in [e['kind'] for e in ep.events] and ep.c is not c
    assert P.ov is ep.overrides and ep.overrides.model is ep.c.model and ep.override_writes > 0
    a.rebind(ep.c.model, ep.d, overrides=ep.overrides)
    ep.power(arms[0], False)
    a.rebind(ep.c.model, ep.d, overrides=ep.overrides)
    ep.run(0.2)
    s = a.summary()
    assert a.clean() and not s['mutations'] and s['overrides']['writes'] >= ep.override_writes


def test_static_scan_has_no_unsanctioned_model_write_and_no_false_positive():
    bad, ok = scan.scan_tree(ROOT)
    bad = [h for h in bad if h['kind'] in ('model.opt', 'model array')]
    assert not bad, bad
    assert not [h for h in ok if h['file'] == 'forge/sim/power.py']                  # the plug-in writes nothing itself
    assert [h for h in ok if h['file'] == 'forge/sim/episode.py' and h['kind'] == 'model array']
    rx = scan.PATTERNS['model array']
    for line in ('m.body_mass[b] = 2', 'm.geom_friction[g, 0] *= 2', 'self.c.model.actuator_forcerange[a] = (lo, hi)',
                 'm.eq_data[i][3:6] = 0', 'getattr(self.model, field)[k] = v', 'M.actuator_gainprm[a][0] += 1'):
        assert rx.search(line), line
    for line in ('self.loose[int(m.body_rootid[b])] = name', 'x = m.body_mass[b] == 3', 'if m.geom_bodyid[i] == 0 and A[i] == 1:',
                 'self.A[[i for i in range(m.ngeom) if m.geom_bodyid[i] == 0 and i not in g]] = False',
                 'f = m.body_mass[i] * m.opt.gravity', 'y[m.jnt_dofadr[j]] = getattr(m, "nv")'):
        assert not rx.search(line), line


# ------------------------------------------------------------------------------------------- audit across recompiles
def test_audit_rebind_twice_without_a_step_and_before_the_first_step():
    """AS1 #2: Audit.rebind used the data of the model before last and raised ValueError on the second of two
    recompiles with no step between."""
    cat = {**catalog(), 'W': weight(0.5)}
    m = Morph().add('core', 'core')
    chain('a', ['B300', 'B300', 'W'], root='core', root_port='x+', m=m)
    c = build(Scene(m, poses={'core': ((0, 0, 1.0), I4)}, cat=cat, env=[env.Ground()]))
    d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
    a = Audit(c.model, d)
    c1, d1 = retopo(c, d, lambda mo: mo.detach('a1', 'a2'), consistent=True)
    a.rebind(c1.model, d1)                           # before any step
    for _ in range(20):
        a.step(d1)
    c2, d2 = retopo(c1, d1, lambda mo: mo.detach('a0', 'a1'), consistent=True)
    a.rebind(c2.model, d2)
    c3, d3 = retopo(c2, d2, lambda mo: mo.detach('core', 'a0'), consistent=True)
    a.rebind(c3.model, d3)                           # second rebind, no step between: raised ValueError before S3E
    for _ in range(20):
        a.step(d3)
    s = a.summary()
    assert s['steps'] == 40 and a.clean() and len(s['energy']['topo_dE']) == 2
    # a detach changes no position and no velocity.  Only with consistent=True: by default a recompile reads the body
    # poses of the step before (free bodies set back by one step), which shows as an energy jump of some mJ here
    assert all(abs(x) < 1e-6 for x in s['energy']['topo_dE'])
    b = Audit(c3.model, d3)
    for _ in range(5):
        b.step(d3)
    c5, d5 = retopo(c3, d3, lambda mo: None)
    b.rebind(c5.model, d5)
    assert abs(b.summary()['energy']['topo_dE'][0]) > 1e-4
    c3.model.body_mass[1] *= 2.0
    c4, d4 = retopo(c3, d3, lambda mo: None)
    a.rebind(c4.model, d4)
    assert a.mutations and a.mutations[-1]['fields'] == ['body_mass']   # the retired model is still checked


# ------------------------------------------------------------------------------------------- world-fixed trees
def parked(dz, mount):
    m = rover('W4')
    z = ride_height() + dz
    return build(Scene(m, fixed={'core': ((0, 0, z), I4)}, env=[env.Ground()], mount={'core': True} if mount else {}))


def test_fixed_tree_with_a_blocked_contact_is_undefined_and_the_loop_says_so_instead_of_breaking():
    """AS1 #3: the wheels of a rigidly world-fixed body pressed 1 mm into the floor read about 1e16 N."""
    c = parked(-0.0015, mount=False)
    ep = Episode(c)
    ep.run(0.2)
    w = mate_wrenches(ep.c, ep.d)
    assert max(np.abs(x).max() for x in w.values()) > 1e12
    assert limits.blocked_contacts(ep.c, ep.d) and not all(limits.wrenches_valid(ep.c, ep.d).values())
    kinds = [e['kind'] for e in ep.events]
    assert kinds.count('undefined_load') == 1 and 'break' not in kinds and ep.c is c


def test_mounted_fixed_tree_gives_real_mate_wrenches_and_a_force_balance():
    """Same body held by a mount weld (Scene.mount): finite wrenches, mount reaction + floor reaction = weight."""
    for dz in (0.0005, -0.0008):                    # clear of the floor / pressed 0.3 mm into it
        c = parked(dz, mount=True)
        ep = Episode(c)
        ep.run(1.0)
        m, d = ep.c.model, ep.d
        assert not [e for e in ep.events if e['kind'] in ('break', 'undefined_load')]
        W_ = float(m.body_subtreemass[m.body('core/p0').id]) * 9.81
        f6, N = np.zeros(6), 0.0
        for i in range(d.ncon):
            mujoco.mj_contactForce(m, d, i, f6); N += f6[0]
        mw = limits.mount_wrench(ep.c, d, 'core')
        assert mw[2] + N == pytest.approx(W_, rel=2e-3)
        assert (N > 5.0) == (dz < 0) and all(limits.wrenches_valid(ep.c, d).values())
        assert max(float(utilisation(w)) for w in mate_wrenches(ep.c, d).values()) < 1.0
        assert abs(float(d.xpos[m.body('core/p0').id][2]) - (ride_height() + dz)) < 5e-4


def test_mounted_cantilever_reads_the_same_wrenches_as_the_rigid_one_and_survives_a_recompile():
    cat = {**catalog(), 'W': weight(2.0)}
    m = Morph().add('core', 'core')
    chain('b', ['B300', 'B300', 'W'], root='core', root_port='x+', m=m)
    out = {}
    for mount in ({}, {'core': True}):
        c = build(Scene(m, fixed={'core': ((0, 0, 1.0), I4)}, cat=cat, mount=mount))
        d = mujoco.MjData(c.model)
        for _ in range(1000):
            mujoco.mj_step(c.model, d)
        out[bool(mount)] = (c, d, np.array(list(mate_wrenches(c, d).values())))
    ref, got = out[False][2], out[True][2]
    assert np.abs(got - ref).max() < 0.01 * np.abs(ref).max()
    c, d, _ = out[True]
    mw = limits.mount_wrench(c, d, 'core')
    mass = float(c.model.body_subtreemass[c.model.body('core/p0').id])
    lever = float(d.subtree_com[c.model.body('core/p0').id][0] - d.xpos[c.model.body('core/p0').id][0])
    assert mw[2] == pytest.approx(mass * 9.81, rel=2e-3) and mw[4] == pytest.approx(-mass * 9.81 * lever, rel=0.02)
    c2, d2 = retopo(c, d, lambda mo: mo.detach('b1', 'b2'))      # the mount goes with the scene
    assert 'core' in c2.mounts and c2.hash != out[False][0].hash
    for _ in range(500):
        mujoco.mj_step(c2.model, d2)
    assert limits.mount_wrench(c2, d2, 'core')[2] == pytest.approx((mass - 2.0) * 9.81, rel=5e-3)
    assert abs(float(d2.xpos[c2.model.body('core/p0').id][2]) - 1.0) < 5e-4


def test_door_leaf_swings_through_its_full_range_without_touching_its_own_post():
    """Coordinator item (S3E): the post stood where the hinge-side corner of the leaf sweeps, and stopped every door
    at 43.4 deg.  Driven by a hinge torque only, the leaf must reach its open stop with no leaf-post contact."""
    door = env.Door('door', (1.0, 0.0, 0.0), torque=2.0, open_deg=100.0)
    c = build(Scene(rover('W4'), poses={'core': ((-2.0, 0, ride_height()), I4)}, env=[env.Ground(), door]))
    m = c.model
    d = mujoco.MjData(m)
    dof = m.jnt_dofadr[m.joint('door/hinge').id]
    qa = m.jnt_qposadr[m.joint('door/hinge').id]
    post, leaf_body = m.geom('door/post').id, m.body('door').id
    touched, peak = 0, 0.0
    for _ in range(int(6.0 / m.opt.timestep)):
        d.qfrc_applied[dof] = 6.0
        mujoco.mj_step(m, d)
        peak = max(peak, float(d.qpos[qa]))
        for i in range(d.ncon):
            g1, g2 = d.contact[i].geom1, d.contact[i].geom2
            if post in (g1, g2) and leaf_body in (m.geom_bodyid[g1], m.geom_bodyid[g2]):
                touched += 1
    assert touched == 0
    assert np.degrees(peak) > 99.0
    # geometry: the corner circle of the leaf (half thickness) stays outside the post
    assert env.DOOR_POST_OFF - env.DOOR_POST_R > 0.02


# ------------------------------------------------------------------------------------ sim-v1.0 integration (S3 -> S3E)
def test_episode_carries_the_contact_hooks_by_default_in_order_and_a_passed_instance_replaces_its_default():
    from forge.sim.stiction import JointStiction
    from forge.sim.grasp import PadStiction, GraspMonitor
    seen = []
    ep = Episode(arm(0.5), hooks=[lambda e: seen.append(1)])
    assert [type(h) for h in ep.hooks[:3]] == [JointStiction, PadStiction, GraspMonitor] and len(ep.hooks) == 4
    assert ep.contact_hooks == ep.hooks[:3] and ep.grasp.stiction is ep.pad_stiction
    js = JointStiction(t_rel=0.1)
    ep = Episode(arm(0.5), hooks=[js])
    assert ep.joint_stiction is js and ep.hooks[0] is js and len(ep.hooks) == 3
    ep = Episode(arm(0.5), contact=False)
    assert ep.hooks == [] and ep.joint_stiction is None


def test_audit_hook_is_clean_with_the_contact_hooks_and_books_their_work():
    """A valve held at 0.9 x breakaway for 5 s through Episode: the stick state acts through qfrc_applied, the audit
    hook sees nothing unsanctioned, and the energy books close with the hook's own work meter."""
    import forge.validate.scenes as VS
    from forge.validate.audit import Load, joint_load
    c, d, j, sc = VS.mechanism('valve', 35.0)
    ld = Load(c.model, 'ob')
    ld.set(d, *joint_load(c.model, d, j, 0.9 * 35.0))
    _, a = VS.run(c, d, 5.0, sanctioned=[ld], energy=True, episode=True)
    s = a.summary()
    assert a.clean() and s['forces']['unsanctioned_qfrc_steps'] == 0 and s['forces']['unsanctioned_xfrc_steps'] == 0
    assert abs(float(d.qpos[0])) * sc < 0.01                     # 2.2 deg per minute without the hook
    assert a.episode.joint_stiction.work < 0
    assert abs(s['energy']['residual_end']) < 2e-3
    # the same audit placed BEFORE the stiction hooks sees their force in the arrays and subtracts it (`_q`)
    c, d, j, sc = VS.mechanism('valve', 35.0)
    ld = Load(c.model, 'ob'); ld.set(d, *joint_load(c.model, d, j, 0.9 * 35.0))
    ah = VS.AuditHook(sanctioned=[ld])
    ep = Episode(c, d, hooks=[ah])
    ep.hooks.remove(ah); ep.hooks.insert(0, ah)
    ep.run(1.0)
    assert ah.a.clean() and float(np.abs(ep.d.qfrc_applied).max()) == 0.0


def test_pad_load_weighs_contact_plus_hold_force_and_the_episode_owns_the_payload_rule():
    """S3 request 4: with the pads sticking the contact rows read nothing; the episode's rule 5 weighs the sum."""
    import forge.validate.scenes as VS
    ctx = VS.Ctx()
    c, d, gu = VS.grip_scene(ctx, VS.T1, 2.0)
    ep = Episode(c, d)
    if gu not in ep._grip:
        pytest.skip('catalogue v0 gripper has no payload rating')
    assert ep.pad_stiction.payload == {}                       # PadStiction's own copy of the rule is off
    for k in (0, 1):
        ep.ctrl(gu, 100.0, k)
    ep.run(2.0)
    fingers, own = ep._grip[gu][0], ep._grip[gu][1]
    raw = limits.pad_load(ep.c, ep.d, fingers, own)
    ep.step()                                                  # read inside a step: the hold force of that step
    tot = ep._f[('payload', gu)]
    assert tot == pytest.approx(2.0 * 9.81, rel=0.03) and raw < 0.2 * tot
    assert not ep.events


def test_pad_contacts_keep_the_global_stiffness_and_get_a_shorter_damping_time_constant_nothing_else_changes():
    """S3 request 7 / S3E: the pad_tc option (4 ms here) acts on the finger pads only, in MuJoCo's direct solref form
    (-stiffness, -damping) with the stiffness of the 8 ms global reference; wheels, floor and stacking untouched.
    The default is None since SIM-C (D0056 R2): every contact, pads included, has the global reference."""
    from forge.sim.compile import SimOptions
    m = rover('W4', arm=['grip'])
    sc = dict(poses={'core': ((0, 0, ride_height()), I4)}, env=[env.Ground()])
    assert SimOptions().pad_tc is None
    a = build(Scene(m, opts=SimOptions(pad_tc=0.004), **sc))
    b = build(Scene(m, opts=SimOptions(), **sc))
    diff = np.flatnonzero(np.abs(a.model.geom_solref - b.model.geom_solref).max(1) > 0)
    assert len(diff) == 2 and all(a.model.body(a.model.geom_bodyid[g]).name.split('/')[1] in ('p1', 'p2') for g in diff)
    assert np.allclose(a.model.geom_solref[diff], (-1.0 / 0.008 ** 2, -2.0 / 0.004))
    assert np.all(b.model.geom_solref[:, 0] == 0.008)
    n = build(Scene(rover('W4'), opts=SimOptions(pad_tc=0.004), **sc))
    assert np.all(n.model.geom_solref[:, 0] == 0.008)          # no gripper: every contact is the global reference
    fine = build(Scene(m, opts=SimOptions(dt=0.0005, pad_tc=0.004), **sc))   # the same pad contact at the audit timestep
    assert np.allclose(fine.model.geom_solref[diff], a.model.geom_solref[diff])


# ------------------------------------------------------------------------------------------- AS2 core-change requests
def test_mount_weld_is_anchored_at_the_mounted_body_and_does_not_droop_away_from_the_world_origin():
    """AS2 #1: the mount weld held position at the world origin, so a mounted body 0.9 m away drooped 16 mm under a
    cantilevered load.  Anchored at the body: under 0.5 mm, and the same wherever the body stands."""
    cat = {**catalog(), 'W': weight(2.0)}
    m = Morph().add('core', 'core')
    chain('b', ['B300', 'B300', 'W'], root='core', root_port='x+', m=m)
    drop = {}
    for x in (0.0, 0.9, -3.0):
        c = build(Scene(m, fixed={'core': ((x, 0.9, 1.0), I4)}, cat=cat, mount={'core': True}))
        d = mujoco.MjData(c.model)
        for _ in range(1500):
            mujoco.mj_step(c.model, d)
        b = c.model.body('core/p0').id
        drop[x] = (1.0 - float(d.xpos[b][2]), float(np.linalg.norm(d.xpos[b][:2] - (x, 0.9))))
        assert drop[x][0] < 5e-4 and drop[x][1] < 5e-4
        assert limits.mount_wrench(c, d, 'core')[2] == pytest.approx(float(c.model.body_subtreemass[b]) * 9.81, rel=2e-3)
    assert max(v[0] for v in drop.values()) - min(v[0] for v in drop.values()) < 2e-5


def test_break_filter_does_not_keep_an_undefined_reading_across_a_release_from_the_world():
    """AS2 #2: a rover bolted to the world through a rail, wheels pressed into the floor (undefined face loads).  When
    the rail lets go the filter of the wheel faces must start from zero, not decay from 1e14 through the breaking
    range (that opened both wheel faces 0.5 s after the release)."""
    m = rover('W4')
    m.add('rail', 'B300', to=('core', 'z+', 'x-'))
    z = ride_height() - 0.0015
    c0 = build(Scene(m, fixed={'core': ((0, 0, z), I4)}, env=[env.Ground()]))
    d0 = mujoco.MjData(c0.model); mujoco.mj_forward(c0.model, d0)
    b = c0.model.body('rail/p0').id
    pose = (tuple(float(v) for v in d0.xpos[b]), tuple(float(v) for v in d0.xquat[b]))
    ep = Episode(build(Scene(m, fixed={'rail': pose}, env=[env.Ground()])))
    ep.run(0.2)
    assert [e['kind'] for e in ep.events] == ['undefined_load']
    assert float(np.abs(ep.mon.filt).max()) < 1e6                 # nothing undefined is kept in the filter
    ep.edit(lambda mo: mo.detach('rail', 'core'))                 # the rail lets go
    assert ep.c.model.body('core/p0').id >= 0 and float(np.abs(ep.mon.filt).max()) < 1e6
    ep.run(1.5)
    kinds_ = [e['kind'] for e in ep.events]
    assert 'break' not in kinds_ and kinds_.count('undefined_load') == 1
    assert len([k for k in ep.c.scene.morph.mates]) == len(m.mates) - 1          # every wheel face still shut


def test_recompile_under_a_live_latch_leaves_no_latch_wrench_behind():
    """AS2 #4: something recompiles the scene while a latch is drawing (a break, a trip, a power cut).  The transfer
    carries applied wrenches by body name; the latch's must be taken out again, the attempt has failed."""
    from forge.sim.compile import SimOptions

    class Trip:
        def __init__(self): self.n, self.seen, self.done = 0, 0.0, False
        def post(self, ep):
            x = float(np.abs(ep.d.xfrc_applied).max())
            self.seen = max(self.seen, x)
            self.n += x > 1.0                     # v1 hooks engage for 0.5 s before they pull
            if self.n == 5 and not self.done:
                self.done = True
                ep.edit(lambda mo: None)
    mm = Morph().add('b0', 'B300').add('b1', 'B300')
    c = build(Scene(mm, poses={'b0': ((0, 0, 1), I4), 'b1': ((0.303, 0.002, 1), I4)}, opts=SimOptions(gravity=(0, 0, 0))))
    t = Trip()
    ep = Episode(c, hooks=[t])
    info = ep.latch('b0', 'x+', 'b1', 'x-')
    assert info['state'] == 'failed' and t.done and t.seen > 1.0     # the latch was pulling when the scene changed
    assert float(np.abs(ep.d.xfrc_applied).max()) == 0.0
    p0 = ep.d.qvel[0:3] + ep.d.qvel[6:9]; ep.run(0.2)                    # equal masses: total momentum
    assert np.allclose(ep.d.qvel[0:3] + ep.d.qvel[6:9], p0, atol=1e-9) and float(np.abs(ep.d.xfrc_applied).max()) == 0.0


# ---------------------------------------------------------------------------------------------- D0056 (2): the ledger
def _parked(hooks):
    from forge.tasks.guards import AuditGuard
    cat = catalog()
    m = rover('W4')
    c = build(Scene(rover('W4'), poses={'core': ((0, 0, ride_height()), I4)}, env=[env.Ground()]))
    g = AuditGuard()
    ep = Episode(c, hooks=list(hooks) + [g])          # the order of forge.tasks.core.make_task: caller hooks first
    return ep, g


class _PushAndHide:
    """G1 pre-review finding 2: 30 N on the core in `pre`, taken out again in `post`, ahead of the audit guard."""

    def pre(self, ep):
        ep.d.xfrc_applied[ep.c.model.body('core/p0').id, 0] += 30.0

    def post(self, ep):
        ep.d.xfrc_applied[ep.c.model.body('core/p0').id, 0] -= 30.0


def test_a_force_applied_in_pre_and_removed_in_post_trips_the_audit_guard():
    ep, g = _parked([])
    ep.step(200)
    r = g.report()
    assert r['ok'] and ep.ledger.n == 200 and ep.ledger.x_steps == 0 and ep.ledger.n_state == 0
    ep, g = _parked([_PushAndHide()])
    x0 = ep.d.qpos[0]
    ep.step(200)
    assert ep.d.qpos[0] - x0 > 1e-4                   # it did push the rover
    r = g.report()
    assert not r['ok'] and r['bad']['kind'] == 'unsanctioned_force', r
    assert r['bad']['first']['body'] == 'core/p0' and r['bad']['first']['at'] == 'before mj_step'
    assert ep.ledger.x_steps == 200 and g.audit.unsanct_x == 200
    assert ep.ledger.first['body'] == 'core/p0' and ep.ledger.peak == pytest.approx(30.0)


def test_a_state_write_between_steps_trips_the_audit_guard():
    for write in ('set_q', 'qvel', 'time', 'mj_step', 'after_last_step'):
        ep, g = _parked([])
        ep.step(20)
        c, d = ep.c, ep.d
        if write == 'set_q':
            uid, k = next(iter(c.joints))
            c.set_q(d, uid, c.q(d, uid, k) + 0.3, k)
        elif write == 'qvel':
            d.qvel[0] += 0.5
        elif write == 'time':
            d.time -= 0.01
        elif write == 'mj_step':
            mujoco.mj_step(c.model, d)                # a step outside the enforcing loop
        if write == 'after_last_step':
            ep.step(20)
            assert g.report()['ok']
            d.qpos[0] += 0.5                          # teleport after the last step, before the outcome is read
        else:
            ep.step(20)
        r = g.report()
        assert not r['ok'] and r['bad']['kind'] == 'model_mutation', (write, r)
        assert all(f.startswith('state.') for f in r['bad']['fields']), (write, r)
        assert ep.ledger.n_state == 1 and ep.ledger.breaks[0]['fields'] == r['bad']['fields'], write


def test_ledger_accepts_contact_hooks_a_live_latch_and_a_declared_test_load_but_the_task_guard_accepts_no_load():
    from forge.validate.audit import Load
    from forge.validate import scenes as VS
    from forge.tasks.guards import AuditGuard
    c = arm(0.5)
    # a declared test load: clean for the audit that declared it, unsanctioned for an audit that did not
    ld = Load(c.model, 'a2/p0')
    ah, g = VS.AuditHook(sanctioned=[ld]), AuditGuard()
    ep = Episode(c, hooks=[ah, g])
    ld.set(ep.d, force=(0, 0, -2.0))
    ep.step(50)
    assert ah.a.clean() and ah.a.summary()['ledger']['test_load_steps'] == 50
    assert ep.ledger.x_steps == 0
    r = g.report()
    assert not r['ok'] and r['bad']['kind'] == 'unsanctioned_force' and g.audit.unsanct_x == 50
    # the same load with nobody declaring it is plain unsanctioned
    ld2 = Load(c.model, 'a2/p0')
    ep2 = Episode(arm(0.5))
    ld2.set(ep2.d, force=(0, 0, -2.0))
    ep2.step(5)
    assert ep2.ledger.x_steps == 5


# ------------------------------------------------------------------------- D0056 (3): the result hash pins the physics
def _ring(order):
    m = Morph()
    for i in range(4):
        m.add(f'h{i}', 'hubH')
    legs = [('b0', 'h0', 'x+', 'h1', 'x-'), ('b1', 'h1', 'y+', 'h2', 'y-'), ('b2', 'h2', 'x-', 'h3', 'x+'),
            ('b3', 'h3', 'y-', 'h0', 'y+')]
    for i in order:
        b, a, pa, z, pz = legs[i]
        m.add(b, 'B100', to=(a, pa, 'x-')); m.attach(b, 'x+', z, pz)
    return m


def test_model_hash_follows_catalogue_values_contact_constants_environment_and_mate_order(monkeypatch):
    import dataclasses
    import forge.sim.compile as C
    from forge.sim import stiction, grasp, episode as E, friction
    sc = lambda **k: Scene(rover('W4'), poses={'core': ((0, 0, ride_height()), I4)}, **{'env': [env.Ground()], **k})
    h0 = build(sc()).hash
    assert build(sc()).hash == h0                                               # deterministic
    # catalogue contents: a value that reaches the model (floor friction) and one only the episode rules read (a limit)
    assert build(sc(env=[env.Ground(mu=0.5)])).hash != h0
    cat = catalog()
    t = next(k for k in rover('W4').units.values() if cat[k].limits)
    lim = dict(cat[t].limits); k0 = next(iter(lim)); lim[k0] = lim[k0] * 1.1
    assert build(sc(cat={**cat, t: dataclasses.replace(cat[t], limits=type(cat[t].limits)(lim))})).hash != h0
    cat2 = {**cat, 'core': dataclasses.replace(cat['core'], mass=cat['core'].mass * 1.01)}
    assert build(sc(cat=cat2)).hash != h0
    # environment objects and solver options
    assert build(sc(env=[env.Ground(), env.Step(h=0.02, x0=1.0)])).hash != h0
    assert build(sc(opts=dataclasses.replace(C.T1, contact_tc=0.004))).hash != h0
    # module constants: contact physics written into the model, and thresholds / hook constants that never reach it
    for mod, name, val in ((C, 'PAD_DAMPING_ONLY', False), (C, 'PAD_TC_STEPS', 3.0), (C, 'V1_LOOP_SOLREF', 0.006),
                           (C, 'MOUNT_SOLREF', 0.006), (C, 'THERMAL_TRIP', 80.0), (C, 'STICK', C.STICK.replace('0.004', '0.006')),
                           (stiction, 'T_REL', 0.08), (stiction, 'ALPHA', 0.3), (grasp, 'ANCHOR_MAX', 3.0),
                           (E, 'THERMAL_RESET', 50.0), (friction, 'MU_CAP', 5.0), (S, 'WHEEL_BACKDRIVE', 0.03)):
        with monkeypatch.context() as mp:
            mp.setattr(mod, name, val)
            assert build(sc()).hash != h0, name
    assert build(sc()).hash == h0
    # mate order: one closed-loop body, two build orders -> the same morphology signature, different welds, different hash
    a, b = _ring([0, 1, 2, 3]), _ring([1, 2, 3, 0])
    ca, cb = (build(Scene(m, fixed={'h0': ((0, 0, 1), I4)})) for m in (a, b))
    assert a.signature() == b.signature() and list(ca.loops) != list(cb.loops)
    assert ca.hash != cb.hash


def test_episode_hash_follows_the_loop_flags_the_hooks_and_the_overrides():
    c = build(Scene(rover('W4'), poses={'core': ((0, 0, ride_height()), I4)}, env=[env.Ground()]))

    class Hook:
        def pre(self, ep):
            pass

    h = Episode(c).hash
    assert Episode(c).hash == h
    assert len({h, Episode(c, enforce=False).hash, Episode(c, contact=False).hash, Episode(c, hooks=[Hook()]).hash,
                Episode(c, strength={next(iter(c.mates)): 0.5}).hash}) == 5
    ep = Episode(c)
    uid = next(u for (u, k) in c.acts)
    ep.set_authority(uid, 0, 0.5)
    assert ep.hash != h and ep.identity()['model'] == c.hash


def test_provenance_covers_simulator_assembly_catalogue_probes_tasks_and_controllers(tmp_path):
    from forge.validate.run import source_hashes, provenance, SOURCES
    files = ['forge/sim/a.py', 'forge/sim/assembly/b.py', 'forge/spec/c.py', 'forge/spec/data/catalog.json',
             'forge/validate/d.py', 'forge/tasks/e.py', 'forge/control/f.py', 'forge/analytic/params.py']
    for f in files:
        p = tmp_path / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('x = 1\n')
    (tmp_path / 'forge/methods').mkdir()
    (tmp_path / 'forge/methods/g.py').write_text('x = 1\n')
    h0, g0 = source_hashes(str(tmp_path))
    assert sum(v['files'] for v in g0.values()) == len(files)
    for f in files:
        p = tmp_path / f
        p.write_text('x = 2\n')
        h1, _ = source_hashes(str(tmp_path))
        assert h1 != h0, f
        p.write_text('x = 1\n')
    (tmp_path / 'forge/methods/g.py').write_text('x = 2\n')                    # not a source of sim results
    assert source_hashes(str(tmp_path))[0] == h0
    (tmp_path / 'forge/tasks/e2.py').write_text('')                            # a new (even empty) file is a change
    assert source_hashes(str(tmp_path))[0] != h0
    pr = provenance(ROOT)
    assert set(pr['sources']) == {s.split('/*')[0] for s in SOURCES} and pr['sources']['forge/sim']['files'] > 20
    assert len(pr['physics']) == 12 and pr['catalogue'] == 'v1' and pr['sim_sha1'] == pr['sources']['forge/sim']['sha1']


# ------------------------------------------------------------------ D0056 (7): a parked velocity drive holds on a grade
def _park_on_slope(deg, ti='default', opts=None, T=6.0):
    """W4 drives onto a slope, is commanded to zero speed, and the drift of the core along the slope is read over the
    last T seconds.  Returns (rollback speed [mm/s], rollback while stopping [mm], wheel turn x radius share)."""
    import forge.sim.episode as E
    from forge.sim.compile import T1
    from forge.validate import scenes as VS
    old = E.VEL_TI
    if ti != 'default':
        E.VEL_TI = ti
    try:
        c = build(Scene(rover('W4'), poses={'core': ((0, 0, ride_height()), I4)}, opts=opts or T1,
                        env=[env.Ground(), env.Slope(deg, x0=0.5, length=4.0)]))
        ep = Episode(c)
        b = c.model.body('core/p0').id
        VS.drive(c, ep.d, 0.3)
        while ep.d.xpos[b][0] < 1.6 and ep.d.time < 12.0:
            ep.step()
        assert ep.d.xpos[b][0] >= 1.6
        VS.drive(c, ep.d, 0.0)
        p_stop = ep.d.xpos[b].copy()
        ep.run(2.0)
        p0, t0 = ep.d.xpos[b].copy(), ep.d.time
        ep.run(T)
        up = np.array([np.cos(np.radians(deg)), 0, np.sin(np.radians(deg))])
        return (-float((ep.d.xpos[b] - p0) @ up) / (ep.d.time - t0) * 1e3, -float((p0 - p_stop) @ up) * 1e3,
                ep.ledger.summary())
    finally:
        E.VEL_TI = old


def test_parked_rover_holds_on_a_twenty_degree_slope_and_the_bare_proportional_loop_did_not():
    v_p, _, _ = _park_on_slope(20.0, ti=None)
    assert 2.0 < v_p < 5.0                              # the pre-review's 3.2 mm/s: the P loop yields for ever
    v, back, led = _park_on_slope(20.0)
    assert abs(v) < 0.1, v                              # mm/s; what is left (0.04) is creep of the tyre contact rows
    assert back < 3.0                                   # stopping from 0.3 m/s uphill, including the integrator transient
    assert led['unsanctioned_xfrc_steps'] == 0 and led['state_breaks'] == 0


# ------------------------------------------------- winch line end and its own housing (GEN-REP compile check, 29 bodies)
def test_a_winch_with_its_fairlead_up_keeps_the_line_end_outside_its_housing_and_comes_to_rest(monkeypatch):
    import forge.sim.compile as C
    out = {}
    for stop in (False, True):
        monkeypatch.setattr(C, 'WINCH_HOUSING_STOP', stop)
        m = Morph().add('w', 'winch')
        q = (0.7071068, 0, -0.7071068, 0)                         # module x+ (the fairlead) points up
        c = build(Scene(m, fixed={'w': ((0, 0, 0.5), q)}, env=[env.Ground()]))
        d = mujoco.MjData(c.model)
        mujoco.mj_forward(c.model, d)
        c.ctrl(d, 'w', c.line(d, 'w', 0), 0)                      # hold the line that is paid out (0.10 m)
        bob, box = c.model.body('w/p1').id, c.model.body('w/p0').id
        inside, v = 0, []
        for i in range(2000):
            mujoco.mj_step(c.model, d)
            inside += bool(np.all(np.abs(d.xpos[bob] - d.xpos[box]) < 0.03))
            if i >= 1500:
                v.append(float(np.linalg.norm(d.cvel[bob][3:])))
        out[stop] = (inside, max(v), c)
    assert out[False][0] > 0                                      # before: the line end falls through the housing
    assert out[True][0] == 0 and out[True][1] < 0.05              # now: never inside, at rest within 3 s
    c = out[True][2]
    tid = c.model.tendon(c.tendons[('w', 0)]).id
    aid = c.acts[('w', 0)][0]
    assert c.model.tendon_range[tid][0] == pytest.approx(C.WINCH_LINE_MIN) and c.model.actuator_ctrlrange[aid][0] == pytest.approx(C.WINCH_LINE_MIN)
    assert out[True][2].hash != out[False][2].hash
    # a line compiled shorter than the stop starts at the stop, not inside the housing
    c0 = build(Scene(Morph().add('w', 'winch'), fixed={'w': ((0, 0, 0.5), I4)}, line0={'w': 0.0}))
    d0 = mujoco.MjData(c0.model); mujoco.mj_forward(c0.model, d0)
    assert c0.line(d0, 'w', 0) == pytest.approx(C.WINCH_LINE_MIN, abs=1e-6) and d0.ncon == 0


def test_a_pair_wrench_against_the_ground_leaves_nothing_on_the_world_row_after_a_recompile():
    """SIM-D defect 1: a hook holding a body against the ground has (+w on the body, -w on the world row) in
    xfrc_applied.  A recompile in the same step used to carry the body row only; the hook then took its world half
    out of a row that was empty, and -w stayed there (an undeclared applied force in the ledger from then on)."""
    from forge.sim.stiction import XfrcSource

    class Hold(XfrcSource):
        def rebind(self, ep):
            self._x_init(ep)

        def pre(self, ep):
            self._x[ep.c.model.body('a2/p0').id, 2] = 3.0
            self._x[0, 2] = -3.0
            self._x_put(ep)

        def post(self, ep):
            self._x_take(ep)

    class Recompile:
        n = 0

        def pre(self, ep):
            self.n += 1
            if self.n == 5:
                ep.power('a0', False)                 # a recompile while the pair wrench is in the arrays

    c = arm(0.5)
    h = Hold()
    ep = Episode(c, hooks=[h, Recompile()])
    ep.contact_hooks.append(h)                        # sanctioned like the pad hook it stands for
    ep.step(20)
    assert ep.c is not c                              # it did recompile
    assert float(np.abs(ep.d.xfrc_applied).max()) == 0.0
    assert ep.ledger.x_steps == 0, ep.ledger.summary()


# ---------------------------------------------------------------- SIM-D tickets T7 and T8: latch work on a held chain
def _held_chain(tier, hooks=()):
    """SIM-D's servo-held arm tip (JLb + B300, +4.5 mm inside the zone) ready to latch to a post of the same tree."""
    from forge.validate import probes_g1 as G, scenes as VS
    ctx = VS.Ctx()
    opts = getattr(G, tier)
    lever, u = G.chain_geometry(ctx, opts, 'JLb', 'B300')
    q_cmd = 0.0045 / lever
    for _ in range(2):
        c, d, pp, roll = G._chain_start(ctx, opts, 'JLb', 'B300', q_cmd)
        ep = Episode(c, d)
        ep.run(1.0, lambda e: e.ctrl('a0', q_cmd))
        q_cmd -= (G._tip_offset(ep.c, ep.d, pp, u) - 0.0045) / lever
    c, d, pp, roll = G._chain_start(ctx, opts, 'JLb', 'B300', q_cmd)
    hook = VS.AuditHook(energy=True)
    ep = Episode(c, d, hooks=[hook, *hooks])
    hold = lambda e: e.ctrl('a0', q_cmd)
    ep.run(1.0, hold)
    return ep, hook, hold, pp, roll


@pytest.mark.skipif(os.environ.get('FORGE_CATALOG', 'v1') != 'v1', reason='the chain rig is built from the v1 catalogue')
def test_latch_meter_and_audit_book_the_same_work_and_the_draw_does_not_depend_on_the_timestep_for_its_speed():
    out = {}
    for tier in ('T1', 'T2'):
        ep, hook, hold, pp, roll = _held_chain(tier)
        w0 = hook.a.w_ext
        info = ep.latch('a1', 'x+', 'post', pp, roll, control=hold)
        assert info['state'] == 'seated'
        # the meter books wrench x displacement of the step, as the audit does (it read 37 % under it at T1)
        assert info['work_net'] == pytest.approx(hook.a.w_ext - w0, rel=1e-3, abs=1e-6)
        assert info['work_net'] <= info['work'] <= 1.02 * info['work_net']
        assert info['work'] <= 35.0 * 0.0045 * 1.02            # never more than the force cap over the travel
        out[tier] = info
    # with the damper of the directions the chain cannot move in bounded, the T1 draw no longer chatters at the force
    # cap: it took 0.61 s and 135 mJ (audit) against 0.20 s at T2; now both draw in under 0.25 s
    assert out['T1']['t'] - 0.5 < 0.25 and out['T2']['t'] - 0.5 < 0.25
    assert out['T1']['work'] < 0.105


@pytest.mark.skipif(os.environ.get('FORGE_CATALOG', 'v1') != 'v1', reason='the chain rig is built from the v1 catalogue')
def test_the_weld_that_closes_a_seated_loop_is_metered_booked_inside_the_seat_allowance_and_billed():
    class Pack:
        def __init__(self):
            self.bills = []

        def charge(self, uid, joules):
            self.bills.append(joules)
            return True

    pack = Pack()
    ep, hook, hold, pp, roll = _held_chain('T2', hooks=[pack])
    for _ in range(2):
        info = ep.latch('a1', 'x+', 'post', pp, roll, control=hold)
        assert info['state'] == 'seated' and len(ep.c.loops) == 1
        ep.run(0.3, hold)
        assert ep.release('a1', 'post', control=hold)
        ep.run(0.5, hold)
    L = ep.ledger
    assert L.closures == 2 and 0.010 < L.w_weld < L.weld_allow        # ~7.5 mJ per closure, allowance 26 mJ each
    e = hook.a.summary(ep.d)['energy']
    assert e['w_weld'] == pytest.approx(L.w_weld) and e['residual_max'] < 5e-4 and e['gain_max'] < 5e-4
    # billed: actuation + draw-in per latch, the release actuation, and the weld's work in between
    assert sum(pack.bills) >= 2 * info['work'] + L.weld_booked() - 2e-4
    assert any(1e-4 < b < 0.02 for b in pack.bills)
    # the allowance is what makes it legal: without one the same work stays in the residual (the detector is alive)
    ep2, hook2, hold2, pp2, roll2 = _held_chain('T2')
    ep2.ledger.close = lambda allow: None
    ep2.latch('a1', 'x+', 'post', pp2, roll2, control=hold2)
    ep2.run(0.3, hold2)
    assert hook2.a.summary(ep2.d)['energy']['residual_max'] > 4e-3


# ---------------------------------------------------------------- D0062: sense-rule rulings and the powered rail
def _rear_dock(target, core=True, raw=False, settle=0.0):
    """Body (core or hub, E pack on its rear) with a `target` behind the pack, out of the core camera's view.
    target 'plate': a hub bolted to the world; 'part': a free B300, on a fixture block (raw) or on the ground."""
    from forge.sim.sense import SenseModel
    m = Morph().add('core', 'core' if core else 'hubH').add('pk', 'packE', to=('core', 'x-', 'x+'))
    fixed, poses, envs = {'core': ((0, 0, 0.1), I4)}, {}, [env.Ground()]
    if target == 'plate':
        m.add('tg', 'hubH')
        fixed['tg'] = ((-0.36, 0, 0.1), I4)
    else:
        m.add('tg', 'B300')
        poses['tg'] = ((-0.46, 0, 0.11 if raw else 0.06), I4)
        if raw:
            envs.append(env.Raw(world='<geom name="s0/floor" type="box" pos="-0.46 0 0.025" size="0.2 0.08 0.025"/>'))
    c = build(Scene(m, fixed=fixed, poses=poses, env=envs))
    d = mujoco.MjData(c.model)
    ep = Episode(c, d)
    ep.run(settle)
    mujoco.mj_forward(ep.c.model, ep.d)
    P = PowerModel().attach(ep.c)
    mk = lambda **kw: SenseModel(power=P, **kw).attach(ep.c)
    return ep, P, mk, ('pk', 'x-', 'tg', 'x+')


def test_rail_plates_are_surveyed_and_powered_by_default_and_the_docking_body_still_needs_a_camera():
    ep, P, mk, mate = _rear_dock('plate')
    assert P.external == {'tg': pytest.approx(480.0)} and P.powered('tg')          # D0062 (3)
    assert PowerModel(external={}).attach(ep.c).external == {}
    S_on, S_off = mk(), mk(surveyed=False)
    assert S_on.can_latch(*mate, data=ep.d) and 'rail plate' in S_on.why and 'own pose from core' in S_on.why
    assert not S_off.can_latch(*mate, data=ep.d)                                   # the PW1 rule alone: no view of the rear
    ep2, P2, mk2, mate2 = _rear_dock('plate', core=False)
    S2 = mk2()
    assert not S2.can_latch(*mate2, data=ep2.d) and 'no working camera' in S2.why  # surveyed target, blind docking body


def test_a_part_resting_on_rack_fixture_geometry_is_surveyed_and_one_lying_on_the_ground_is_not():
    ep, P, mk, mate = _rear_dock('part', raw=True, settle=0.6)
    S = mk()
    assert S.is_surveyed('tg', ep.d) == 'racked part'
    assert S.can_latch(*mate, data=ep.d) and 'racked part' in S.why
    ep, P, mk, mate = _rear_dock('part', raw=False, settle=0.6)
    S = mk()
    assert S.is_surveyed('tg', ep.d) == '' and not S.can_latch(*mate, data=ep.d)


def test_a_dock_made_with_a_gripped_part_is_checked_with_the_cameras_of_the_holder():
    from forge.sim.sense import SenseModel
    cat = catalog()

    def scene(q, wall=False):
        m = Morph().add('core', 'core')
        chain('a', ['grip'], root='core', root_port='x+', m=m)
        m.add('new', 'B200').add('tg', 'hubH')
        fx = {'core': ((0, 0, 1.0), I4)}
        c0 = build(Scene(m, fixed=fx, poses={'new': ((5, 0, 1), I4), 'tg': ((1.0, 0, 1.0), I4)}, cat=cat))
        d0 = mujoco.MjData(c0.model); mujoco.mj_forward(c0.model, d0)
        b = c0.model.body('a0/p0').id
        ctr = d0.xpos[b] + d0.xmat[b].reshape(3, 3) @ np.array([0.03, 0, 0])
        up = (float(np.cos(np.pi / 4)), 0.0, -float(np.sin(np.pi / 4)), 0.0)          # beam axis vertical, between the pads
        envs = [env.Box('wall', (0.4, 0.4, 0.02), (0.6, 0, 1.0), 1.0)] if wall else []
        c = build(Scene(m, fixed=fx, poses={'new': (tuple(float(x) for x in ctr), up), 'tg': ((1.0, 0, 1.0), I4)}, env=envs, cat=cat))
        d = mujoco.MjData(c.model)
        for k in (0, 1):
            c.set_q(d, 'a0', q, k)
        mujoco.mj_forward(c.model, d)
        P = PowerModel().attach(c)
        return c, d, P
    closed = 0.059 - 0.006 - 0.0185 + 0.0003               # pads 0.3 mm into the 18.5 mm tube
    mate = ('new', 'x+', 'tg', 'x-')
    c, d, P = scene(closed)
    S = SenseModel(power=P).attach(c)
    assert S.holder_of(d) == {S.body_of['new']: S.body_of['core']}
    assert S.can_latch(*mate, data=d) and 'camera of the holder' in S.why
    assert not SenseModel(power=P, holder=False).attach(c).can_latch(*mate, data=d)     # the gap SIM-E reported
    c, d, P = scene(0.0)                                    # jaws open: nobody holds the part
    S = SenseModel(power=P).attach(c)
    assert S.holder_of(d) == {} and not S.can_latch(*mate, data=d)


def test_a_refused_latch_names_the_hook_and_its_reason_and_the_hash_follows_power_and_sense_settings():
    from forge.sim.sense import SenseModel
    from forge.sim.power import PowerParams

    def ep_of(P, S):
        m = Morph().add('core', 'core').add('pk', 'packE', to=('core', 'x-', 'x+')).add('tg', 'B300')
        c = build(Scene(m, fixed={'core': ((0, 0, 0.1), I4), 'tg': ((-0.454, 0, 0.1), I4)}))
        return Episode(c, mujoco.MjData(c.model), hooks=[P, S])
    P = PowerModel(); S = SenseModel(power=P)
    ep = ep_of(P, S)
    r = ep.latch('pk', 'x-', 'tg', 'x+')                    # a rear dock: out of the core camera's view
    assert r['state'] == 'refused' and r['by'] == 'SenseModel' and 'fiducials of neither face' in r['why'] and r['billed'] == 0.0
    assert ep.events[-1]['kind'] == 'latch_refused' and ep.events[-1]['why'] == r['why']
    assert ep._bill(('core',), 0.5) == 0.5 and Episode(ep.c, mujoco.MjData(ep.c.model))._bill(('core',), 0.5) == 0.0
    h0 = ep.hash
    both = lambda pk=None, sk=None: ep_of(*(lambda P_: (P_, SenseModel(power=P_, **(sk or {}))))(PowerModel(**(pk or {})))).hash
    assert both() == h0
    for pk, sk in ((dict(params=PowerParams(core_w=45.0)), None), (dict(soc=0.5), None), (dict(external={}), None),
                   (None, dict(standoff=0.2)), (None, dict(surveyed=False)), (None, dict(holder=False)),
                   (None, dict(known=[(('pk', 'x-'), ('tg', 'x+'))]))):
        assert both(pk, sk) != h0


# ---------------------------------------------------------------- D0064: the mid-step slot writes pad friction rows only
def _carry(T=1.0, freq=0.5, convective=True, extra=(), rest=0.3):
    """SIM-C's carry scene (1 kg box in the catalogue gripper, wrist swinging +-0.5 rad) with an energy audit."""
    import math
    from forge.sim.compile import T1 as OPT
    from forge.sim.grasp import PadStiction
    from forge.validate import scenes as VS
    from forge.validate.audit import Load
    c, d, gu = VS.grip_scene(VS.Ctx(), OPT, 1.0, carry=True)
    ld = Load(c.model, 'bx')
    hook = VS.AuditHook(energy=True, sanctioned=[ld])
    ep = Episode(c, d, hooks=[PadStiction(convective=convective), *extra, hook])
    while d.time < 1.5 + T + rest:
        for k in (0, 1):
            c.ctrl(d, gu, 19.62, k)
        ld.set(d, force=(0, 0, 9.81 * (1 - float(np.clip((d.time - 1.0) / 0.5, 0, 1)))))
        if d.time > 1.5:
            c.ctrl(d, 'a0', 0.5 * math.sin(2 * math.pi * freq * (d.time - 1.5)) if d.time < 1.5 + T else 0.0)
        ep.step()
    return ep, hook


@pytest.mark.skipif(os.environ.get('FORGE_CATALOG', 'v1') != 'v1', reason='the grip scene is built from the v1 catalogue')
def test_the_pad_friction_rows_are_the_only_thing_the_mid_slot_writes_and_the_energy_books_stay_clean_with_the_fix_on():
    ep, hook = _carry()
    s = hook.a.summary(ep.d)
    mid = s['ledger']['mid']
    # the ledger works the allowed rows out by itself; every row the hook completed is one of them
    assert ep.pad_stiction.mid_active and mid['aref_rows'] == ep.pad_stiction.aref_n > 1000 and mid['breaks'] == 0
    assert 0.05 < mid['aref_peak'] < 1.0 and hook.a.clean() and not s['mutations']
    # energy books with the fix on (D0064 condition 2): nothing from nowhere while the part is carried
    e = s['energy']
    assert e['residual_max'] < 1e-4 and e['gain_max'] < 2e-4 and e['residual_end'] < 0.0


@pytest.mark.skipif(os.environ.get('FORGE_CATALOG', 'v1') != 'v1', reason='the grip scene is built from the v1 catalogue')
@pytest.mark.parametrize('what, field', [('normal', 'efc.aref row'), ('D', 'efc.D'), ('passive', 'mid.qfrc_passive'),
                                         ('J', 'efc.J'), ('friction', 'mid.contact.friction')])
def test_a_mid_hook_that_writes_anything_but_a_pad_friction_reference_is_reported_as_a_break(what, field):
    class Tamper:
        mid_active = True
        n = 0

        def mid(self, ep):
            d = ep.d
            if d.time < 1.2 or self.n:
                return
            k = next((d.contact[i] for i in range(d.ncon) if d.contact[i].efc_address >= 0 and d.contact[i].dim >= 3), None)
            if k is None:
                return
            self.n += 1
            a = int(k.efc_address)
            if what == 'normal':
                d.efc_aref[a] += 0.5              # the normal row of a pad contact: pushes the part
            elif what == 'D':
                d.efc_D[a + 1] *= 0.5
            elif what == 'J':
                d.efc_J.flat[np.flatnonzero(d.efc_J)[0]] *= 1.01
            elif what == 'passive':
                d.qfrc_passive[0] += 0.1
            else:
                d.contact.friction[0, 0] *= 0.5
    t = Tamper()
    ep, hook = _carry(T=0.1, rest=0.0, extra=[t])
    s = hook.a.summary(ep.d)
    assert t.n == 1 and s['ledger']['mid']['breaks'] == 1 and not hook.a.clean()
    assert any(field in f for mu in s['mutations'] for f in mu['fields']), s['mutations']


def test_static_scan_flags_constraint_row_writes_and_sanctions_only_the_pad_hook_and_the_loop(tmp_path):
    bad, ok = scan.scan_tree(ROOT)
    assert not [h for h in bad if h['kind'] == 'efc row'], bad
    assert sorted({h['file'] for h in ok if h['kind'] == 'efc row'}) == ['forge/sim/episode.py', 'forge/sim/grasp.py']     # T13b: Episode._convective (the term, and the class friction reference)
    src = tmp_path / 'forge' / 'ctl.py'
    src.parent.mkdir()
    src.write_text('d.efc_aref[r] -= c\nnp.copyto(d.efc_J, J)\ndata.efc_D[3] = 0\nx = d.efc_aref[r] + d.efc_KBIP[r, 1]\n'
                   'ok = d.efc_vel[a:a + 3] == v\nself.d.efc_frictionloss *= 2\n')
    bad, ok = scan.scan_tree(str(tmp_path))
    assert sorted(h['line'] for h in bad if h['kind'] == 'efc row') == [1, 2, 3, 6] and not ok


# ---------------------------------------------------------------- T18: the latch spec is the catalogue's, not the caller's
@pytest.mark.skipif(os.environ.get('FORGE_CATALOG', 'v1') != 'v1', reason='the rest scene is built from the v1 catalogue')
def test_a_caller_cannot_give_a_latch_more_force_or_work_than_the_catalogue():
    import dataclasses
    from forge.validate import probes_edit as PE, scenes as VS
    from forge.sim.spec import dock_latch
    cat = dock_latch()
    big = dataclasses.replace(cat, draw_force=10 * cat.draw_force, work_max=10 * cat.work_max)
    # refused: nothing is simulated or billed, the refusal is in the journal and the books stay clean
    ep, hook = PE._start(VS.Ctx(), 0.003)
    assert ep.latch_spec('core', 'b0') == cat
    t0 = ep.d.time
    r = ep.latch('core', 'x+', 'b0', 'x-', spec=big)
    assert r['state'] == 'refused' and r['by'] == 'latch_spec' and r['work'] == 0.0 and r['billed'] == 0.0 and ep.d.time == t0
    assert 'draw_force' in r['why'] and 'work_max' in r['why']
    e = ep.ledger.edits[-1]
    assert e['refused'] and not e['flagged'] and e['kind'] == ['latch_spec_override'] and sorted(e['spec_diff']) == ['draw_force', 'work_max']
    assert ep.events[-1]['kind'] == 'latch_refused' and ep.ledger.n_edit == 0
    assert not any({mt.a, mt.b} == {'core', 'b0'} for mt in ep.c.scene.morph.mates)
    ep.run(0.05)
    assert hook.a.clean()
    # a spec equal to the catalogue's is the catalogue's: same as passing none
    r = ep.latch('core', 'x+', 'b0', 'x-', spec=dock_latch())
    assert r['state'] == 'seated' and r['peak_f'] <= cat.draw_force * (1 + 1e-9) and r['work'] <= cat.work_max * (1 + 1e-9)
    assert [e['kind'] for e in ep.ledger.edits[-1:]] == [['mate']] and ep.ledger.n_edit == 0 and hook.a.clean()
    # diagnostic: used, named in the journal with every changed field, and the audit is unclean
    ep, hook = PE._start(VS.Ctx(), 0.003)
    r = ep.latch('core', 'x+', 'b0', 'x-', spec=big, diagnostic=True)
    assert r['state'] in ('seated', 'failed', 'out')
    e = next(e for e in ep.ledger.edits if e['kind'] == ['latch_spec_override'])
    assert e['flagged'] and not e['refused'] and sorted(e['spec_diff']) == ['draw_force', 'work_max'] and ep.ledger.n_edit == 1
    assert any('latch.spec override' in f for b in ep.ledger.breaks for f in b['fields'])
    ep.run(0.05)
    assert not hook.a.clean()
    # a spec of another catalogue version is refused as well
    from forge.sim.spec import LatchSpec
    ep, hook = PE._start(VS.Ctx(), 0.003)
    r = ep.latch('core', 'x+', 'b0', 'x-', spec=LatchSpec())
    assert r['state'] == 'refused' and ep.ledger.edits[-1]['spec_diff'] == {'type': ["'DockLatch'", "'LatchSpec'"]}


# ---------------------------------------------------------------- SIM-D ticket T9: edits are named, far mates refused
@pytest.mark.skipif(os.environ.get('FORGE_CATALOG', 'v1') != 'v1', reason='the rest scene is built from the v1 catalogue')
def test_an_edit_cannot_move_a_part_at_rest_or_add_mass_without_a_named_entry_and_a_far_mate_is_refused():
    from forge.validate import probes_edit as PE, scenes as VS
    from forge.sim.episode import EditRefused
    r = PE.edit_rest_teleport(VS.Ctx())
    assert r.status == 'PASS', r.summary
    # the pieces, directly: refusal leaves the episode usable and writes the entry; a release is journalled too
    ep, hook = PE._start(VS.Ctx(), 0.05)
    with pytest.raises(EditRefused, match='outside the latch capture zone'):
        ep.edit(lambda mo: mo.attach('core', 'x+', 'b0', 'x-'))
    e = ep.ledger.edits[-1]
    assert e['refused'] and e['kind'] == ['mate'] and e['offset'] == pytest.approx(0.05, abs=1e-3) and ep.events[-1]['kind'] == 'edit_refused'
    ep.run(0.1)
    assert hook.a.clean() and hook.a.summary(ep.d)['ledger']['edits']['refused'] == 1
    ep, hook = PE._start(VS.Ctx(), 0.003)
    assert ep.latch('core', 'x+', 'b0', 'x-')['state'] == 'seated'
    assert ep.release('core', 'b0', force=True)
    kinds = [e['kind'] for e in ep.ledger.edits]
    assert kinds == [['mate'], ['release', 'unmate']] and not any(e['flagged'] for e in ep.ledger.edits)
    assert ep.ledger.edits[-1]['pose_jump'] < 1e-6 and ep.ledger.edits[-1]['mass_delta'] == 0.0 and hook.a.clean()


# ---------------------------------------------------------------- SIM-D ticket T11: no contact comes alive at depth
def test_parts_one_joint_apart_collide_in_v1_and_a_random_body_that_gained_joules_at_a_break_no_longer_does():
    from forge.validate import probes_g1 as G
    from forge.analytic.params import PARAMS_V1
    off = int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)
    assert arm().model.opt.disableflags & off                                   # v1: the engine's parent filter is off
    from forge.sim.compile import SimOptions
    assert not arm(opts=SimOptions(joint_collide=False)).model.opt.disableflags & off
    if os.environ.get('FORGE_CATALOG', 'v1') != 'v1':
        return
    specs, bodyspec, _ = G.canary_bodies(300)
    r = G.canary_body(220, specs[220], bodyspec, PARAMS_V1)     # pack on a J-L swung 38 mm into the track, then a break
    assert r['gain_max'] < 0.05 and r['pen_max_mm'] < 5.0, (r['gain_max'], r['pen_max_mm'], r['violations'])   # was 2.45 J, 38 mm


def _blade_on_a_beam(monkeypatch=None, depth=None):
    """Fixed core, B200 on its x+, a blade mated by its 'back' blank: by the catalogue's geometry the blade's plate
    reaches 25 mm past that port, so the two units overlap while mated."""
    from forge.sim import episode as EP
    from forge.validate import scenes as VS
    if depth is not None:
        monkeypatch.setattr(EP, 'GHOST_DEPTH', depth)
    m = Morph().add('core', 'core').add('bm', 'B200', to=('core', 'x+', 'x-')).add('bl', 'blade', to=('bm', 'x+', 'back'))
    c = build(Scene(m, fixed={'core': ((0, 0, 1.0), I4)}))
    hook = VS.AuditHook(energy=True)
    ep = Episode(c, mujoco.MjData(c.model), hooks=[hook])
    ep.run(0.1)
    return ep, hook


def _blade_velocity(ep):
    v = np.zeros(6)
    mujoco.mj_objectVelocity(ep.c.model, ep.d, mujoco.mjtObj.mjOBJ_BODY, ep.c.model.body('bl/p0').id, v, 0)
    return v


def test_breaking_a_mate_whose_geometry_overlaps_gives_no_impulse_and_no_energy_and_the_pair_is_recorded(monkeypatch):
    ep, hook = _blade_on_a_beam()
    assert ep._unit_gap('bm', 'bl') < -0.02                     # 25 mm of overlap by design while mated
    assert ep.release('bm', 'bl', force=True)
    assert ep.ledger.ghosts == 1 and ('bl', 'bm') in ep._ghost and ep.c.scene.ghost == frozenset({('bl', 'bm')})
    assert [e['kind'] for e in ep.events if e['kind'].startswith('ghost')] == ['ghost']
    assert ep.ledger.edits[-1]['kind'] == ['ghost'] and ep.ledger.edits[-1]['pairs'][0][2] == pytest.approx(0.025, abs=0.002)
    t0 = ep.d.time
    ep.run(0.04)
    v = _blade_velocity(ep)
    # free fall and nothing else: no sideways speed, no spin, g t downwards
    assert np.abs(v[:3]).max() < 1e-6 and np.abs(v[3:5]).max() < 1e-6 and abs(v[5] + 9.81 * (ep.d.time - t0)) <= 9.81 * 0.002 + 1e-9   # (derived velocities are one step old)
    ep.run(0.6)                                                 # it falls clear of the beam: the pair collides again
    assert not ep._ghost and ep.c.scene.ghost == frozenset() and ep.events[-1]['kind'] == 'ghost_clear'
    e = hook.a.summary(ep.d)['energy']
    assert e['residual_max'] < 1e-6 and e['gain_max'] < 1e-6 and hook.a.clean()
    # without the exclusion the contact comes alive 25 mm deep and throws the blade
    ep, hook = _blade_on_a_beam(monkeypatch, depth=0.0)
    assert ep.release('bm', 'bl', force=True) and not ep._ghost
    ep.run(0.04)
    v = _blade_velocity(ep)
    assert np.linalg.norm(v[3:]) > 1.0 and hook.a.summary(ep.d)['energy']['residual_max'] > 0.05


# ---------------------------------------------------------------------------------------------------- T12
def _held_beam(offset):
    """A B300 bolted-up on a post (a hub fixed to the world), its x- port `offset` m short of the mated pose on the
    x+ face of a core that is fixed to the world as well: a part presented by a rigid holder."""
    from forge.validate import scenes as VS
    full = Morph().add('core', 'core').add('b0', 'B300', to=('core', 'x+', 'x-')).add('hold', 'hubH', to=('b0', 'x+', 'x-'))
    c = build(Scene(full, fixed={'core': ((0, 0, 1.0), I4)}))
    d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
    b = c.model.body('hold/p0').id
    pos, quat = d.xpos[b] + np.array([offset, 0.0, 0.0]), d.xquat[b].copy()
    m = Morph().add('core', 'core').add('hold', 'hubH').add('b0', 'B300', to=('hold', 'x-', 'x+'))
    fixed = {'core': ((0, 0, 1.0), I4), 'hold': (tuple(pos), tuple(quat))}
    c = build(Scene(m, fixed=fixed))
    d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
    hook = VS.AuditHook(energy=True)
    return Episode(c, d, hooks=[hook]), hook, pos


def test_two_bolted_trees_joined_by_a_latch_keep_both_bolts_and_the_hand_over_moves_only_the_part_within_the_seat_band():
    ep, hook, pos = _held_beam(0.0003)
    hold = lambda: ep.d.xpos[ep.c.model.body('hold/p0').id].copy()          # noqa: E731
    info = ep.latch('core', 'x+', 'b0', 'x-')
    assert info['state'] == 'seated'
    # the mate between the two bolted trees is a loop weld: both units stay roots, the holder stays on its bolt
    assert ep.c.roots == ['core', 'hold'] and list(ep.c.loops) == [(('b0', 'x-'), ('core', 'x+'))]
    assert ep.ledger.edits[-1]['kind'] == ['mate'] and ep.ledger.edits[-1]['pose_jump'] == 0.0
    ep.run(0.1)
    assert np.abs(hold() - pos).max() < 1e-12
    b0 = ep.d.xpos[ep.c.model.body('b0/p0').id].copy()
    assert ep.release('hold', 'b0', force=True)
    e = ep.ledger.edits[-1]
    assert np.abs(hold() - pos).max() < 1e-12                  # (it moved 0.6-4.8 mm here before the fix: SIM-D T12)
    assert e['kind'] == ['release', 'unmate', 'rigidify'] and e['loops_made_rigid'] == [(('b0', 'x-'), ('core', 'x+'))]
    moved = float(np.linalg.norm(ep.d.xpos[ep.c.model.body('b0/p0').id] - b0))
    sp = S.latch_spec(1)
    assert 0.0002 < moved < 0.0004 and e['pose_jump'] == pytest.approx(moved, abs=1e-6) and e['jump_body'].startswith('b0')
    assert e['tolerance'] <= sp.seat_lat + 0.3 * sp.seat_ang + 1e-5 and not e['flagged'] and ep.ledger.n_edit == 0
    assert hook.a.clean()


def test_a_loop_face_strained_past_the_seat_band_is_flagged_when_the_hand_over_makes_it_rigid():
    ep, hook, pos = _held_beam(0.002)
    ep.edit(lambda m: m.attach('core', 'x+', 'b0', 'x-'), setup=True)        # t = 0: a face closed 2 mm open
    ep.run(0.05)
    assert ep.release('hold', 'b0', force=True)
    e = ep.ledger.edits[-1]
    assert e['flagged'] and e['pose_jump'] == pytest.approx(0.002, abs=2e-4) and ep.ledger.n_edit == 1
    assert 'edit.pose' in ep.ledger.breaks[-1]['fields'][0] and not hook.a.clean()


def _loaded_frame(F, weld=0.2, **kw):
    import test_sim_s2 as T2_
    from forge.sim.compile import SimOptions
    from forge.validate import scenes as VS
    hook = VS.AuditHook(energy=True)
    ep = Episode(build(Scene(T2_.frame(), fixed={'h0': ((0, 0, 1), I4)}, opts=SimOptions(**T2_.ZG))), hooks=[hook],
                 strength={T2_.WELD: weld, **kw})
    ld = Load_(ep.c.model, 'h2/p0')
    hook.a.sanctioned = [ld]

    def control(e):
        ld.set(e.d, force=(0, 0, -F * min(1.0, e.d.time)))
    return ep, hook, control


class Load_:
    """A declared test load that survives a recompile (the body is found again by name)."""

    def __init__(self, model, body):
        self.name, self.m, self._x = body, model, np.zeros((model.nbody, 6))

    def set(self, d, force):
        d.xfrc_applied -= self._x
        self._x[:] = 0.0
        self._x[self.m.body(self.name).id, :3] = force
        d.xfrc_applied += self._x


def test_a_loop_that_opens_releases_the_deflection_of_its_flexure_faces_and_the_journal_names_it():
    """Catalogue v1: the faces of a closed frame are flexures.  When the loop weld breaks they are rigid again and the
    frame moves by their elastic deflection (about 1 mm here).  That is recorded by name and is not a relocation; the
    elastic energy they held is booked by name, so the energy books stay closed (D0071)."""
    ep, hook, control = _loaded_frame(45.0)
    ep.run(0.8, control=control)
    assert not ep.events
    e0 = hook.a.summary(ep.d)['energy']
    # the flexures' energy is in the potential: the work of the load went into them, the residual is not a loss of it
    stored = sum(0.5 * f[2] * f[0] ** 2 for f in ep._flex(ep._poses()[1]).values())
    assert stored > 1e-3 and abs(e0['residual_end']) < 0.25 * stored
    while not ep.events:
        ep.run(0.002, control=control)
    assert [e['kind'] for e in ep.events] == ['break']
    e = ep.ledger.edits[-1]
    assert 'flex_release' in e['kind'] and e['flex_released'] >= 3 and not e['flagged'] and ep.ledger.n_edit == 0
    assert 0.0005 < e['pose_jump'] < 0.002 and e['flex_jump'] == pytest.approx(e['pose_jump'], rel=0.05)
    # (a) every deflection is inside what a face can hold: rated moment over the face stiffness
    assert e['flex_angle'] < ep.mon.P.CONN_M / ep.c.scene.opts.face_k and not e['flex_over']
    # (b) the energy the flexures held is booked by name, and with it the break neither creates nor loses energy
    ep.run(0.004, control=control)                              # (the audit reads the energy of a state one step later)
    s = hook.a.summary(ep.d)
    assert e['flex_energy'] > 1e-3 and s['energy']['e_flex_released'] == pytest.approx(e['flex_energy'])
    assert s['ledger']['flex']['released_J'] == pytest.approx(e['flex_energy'])
    assert s['energy']['topo_dE'][-1] == pytest.approx(-e['flex_energy'], rel=0.05, abs=1e-5)
    assert abs(s['energy']['residual_end'] - e0['residual_end']) < 0.05 * e['flex_energy'] + 1e-5
    assert not s['mutations']                                   # the release is no mutation of the model or the state


def test_a_flexure_found_beyond_rated_moment_over_stiffness_when_the_loop_opens_is_flagged_as_a_broken_face():
    """The same frame and load, but the journal is told the faces are rated at half the moment they carry (in a real
    scene the break rule or the hub rule acts first, so the rating is lowered here to reach the journal's own line)."""
    ep, hook, control = _loaded_frame(45.0)
    orig = ep._flex
    ep._flex = lambda ds: {n: f[:3] + (0.5 * f[2] * f[0], f[4]) for n, f in orig(ds).items()}
    while not ep.events:
        ep.run(0.002, control=control)
    e = ep.ledger.edits[-1]
    assert e['flex_over'] and e['flagged'] and ep.ledger.n_edit == 1 and ep.events[-1]['kind'] == 'edit_flex'
    assert all(a == pytest.approx(2.0 * lim) for _, a, lim in e['flex_over'])
    assert 'edit.flex' in ep.ledger.breaks[-1]['fields'][0] and 'a broken face' in ep.ledger.breaks[-1]['fields'][0]
    assert any('edit.flex' in f for mu in hook.a.summary(ep.d)['mutations'] for f in mu['fields'])


# ---------------------------------------------------------------------------------------------------- T13b
def _turntable(mu=0.416, w=2.119, R=0.40, opts=None, armature=50.0):
    """A 0.5 kg box at radius R on a plate that turns about z (hinge, inertia `armature`): spun up by a declared torque
    in 1 s, then left to coast.  Returns (episode, audit hook, control, box offset in the plate frame)."""
    from forge.sim.compile import T1 as _T1
    from forge.validate import scenes as VS
    from forge.validate.audit import Load
    raw = env.Raw()
    raw.world = (f'<body name="plate" pos="0 5 0.99"><joint name="plate/j" type="hinge" axis="0 0 1" armature="{armature}"/>'
                 '<geom name="plate/g" type="box" size="0.55 0.55 0.01" mass="0.3"/></body>')
    box = env.Box('cargo', (0.08, 0.08, 0.04), (0.0, 5.0 + R, 1.0205), 0.5, mu=mu)
    c = build(Scene(Morph().add('core', 'core'), fixed={'core': ((0, 0, 0.5), I4)}, env=[env.Ground(), raw, box], opts=opts or _T1))
    m = c.model
    hook = VS.AuditHook(energy=True)
    ep = Episode(c, mujoco.MjData(m), hooks=[hook])
    ld = Load(m, 'plate')
    hook.a.sanctioned = [ld]
    I = armature + float(m.body_inertia[m.body('plate').id][2])

    def control(e):
        t = e.d.time - 0.3
        ld.set(e.d, torque=(0, 0, I * w if 0.0 <= t < 1.0 else 0.0))

    def rel():
        pb, bb = m.body('plate').id, m.body('cargo').id
        return ep.d.xmat[pb].reshape(3, 3).T @ (ep.d.xpos[bb] - ep.d.xpos[pb])
    return ep, hook, control, rel


def test_a_box_on_a_turning_deck_stays_where_it_is_below_the_friction_limit_and_the_books_stay_closed(monkeypatch):
    """SIM-D ticket T13b.  Centripetal demand w^2 R = 1.8 m/s^2 = 0.18 g, friction 0.416: 44 % of the limit.  Without
    the velocity-product term the box walks outward at w^2 R (1 / b - dt / 2) = 5 mm/s whatever the friction."""
    from forge.sim import episode as EP
    out = {}
    for on in (True, False):
        monkeypatch.setattr(EP, 'CONVECTIVE', on)
        ep, hook, control, rel = _turntable()
        ep.run(2.0, control)
        p0 = rel()
        ep.run(2.0, control)
        s = hook.a.summary(ep.d)
        out[on] = (float(np.hypot(*rel()[:2]) - np.hypot(*p0[:2])), s, ep)
    dr, s, ep = out[True]
    assert abs(dr) < 0.0001                                     # < 0.05 mm/s: what is left is the soft-friction creep
    assert 0.008 < out[False][0] < 0.012                        # 4-6 mm/s outward with the engine's rows alone
    assert s['ledger']['mid']['loop_rows'] > 1000 and s['ledger']['mid']['breaks'] == 0 and hook.a.clean()
    e = s['energy']
    assert e['residual_max'] < 1e-4 and e['gain_max'] < 1e-4    # the completed rows put no energy in
    assert ep.conv_peak < 1.2 * 2.119 ** 2 * 0.45               # nothing larger than the centripetal term itself


def test_the_completed_rows_do_not_raise_the_friction_limit(monkeypatch):
    """Friction 0.12 against a demand of 0.18 g: the box must slide off the turning deck, with the term as without."""
    ep, hook, control, rel = _turntable(mu=0.12)
    ep.run(2.0, control)
    p0 = rel()
    ep.run(1.0, control)
    assert np.hypot(*rel()[:2]) - np.hypot(*p0[:2]) > 0.05


def test_the_velocity_product_term_of_the_loop_is_the_one_of_the_contact_point_and_leaves_pad_rows_to_the_pad_hook():
    ep, hook, control, rel = _turntable()
    ep.run(1.0, control)
    m, d = ep.c.model, ep.d
    control(ep)
    mujoco.mj_step1(m, d)
    a0 = d.efc_aref.copy()
    ep._convective(None)
    jd = np.zeros((3, m.nv))
    n = 0
    for i in range(d.ncon):
        k = d.contact[i]
        b1, b2 = int(m.geom_bodyid[k.geom1]), int(m.geom_bodyid[k.geom2])
        if 'cargo' not in (m.body(b1).name, m.body(b2).name):
            continue
        mujoco.mj_jacDot(m, d, jd, None, k.pos, b2); a = jd @ d.qvel
        mujoco.mj_jacDot(m, d, jd, None, k.pos, b1); a -= jd @ d.qvel
        r = slice(k.efc_address + 1, k.efc_address + 3)
        want = k.frame.reshape(3, 3)[1:3] @ a * (1.0 - 0.5 * m.opt.timestep * d.efc_KBIP[r, 1])
        assert np.allclose(a0[r] - d.efc_aref[r], want, rtol=1e-9, atol=1e-12) and np.abs(want).max() > 0.1
        assert d.efc_aref[k.efc_address] == a0[k.efc_address]              # the normal row is not touched
        n += 1
    assert n >= 4
    mujoco.mj_step2(m, d)
    # rows a pad hook has completed are skipped
    mujoco.mj_step1(m, d)
    a0 = d.efc_aref.copy()
    ep._convective(np.ones(d.nefc, bool))
    assert np.array_equal(a0, d.efc_aref)


def _rolling(geom, Om=2.0, arm=0.3, R=0.075):
    """A wheel on a yawing arm, rolling without slip on a circle at steady rates (every coordinate acceleration zero).
    Returns (episode shell around the bare model, data)."""
    from types import SimpleNamespace as NS
    m = mujoco.MjModel.from_xml_string(f'''<mujoco><option timestep="0.002" cone="elliptic" impratio="10"/>
      <worldbody><geom name="ground" type="plane" size="5 5 .1" friction="0.8"/>
      <body name="arm" pos="0 0 {R - 0.0001}"><joint type="hinge" axis="0 0 1"/><geom type="sphere" size="0.01" mass="1" contype="0" conaffinity="0"/>
        <body name="wheel" pos="{arm} 0 0"><joint type="hinge" axis="1 0 0"/>{geom}</body></body></worldbody></mujoco>''')
    d = mujoco.MjData(m)
    ep = Episode.__new__(Episode)
    ep.c = NS(model=m, scene=NS(opts=NS(friction_ref=())))
    ep.d, ep._jdp, ep._jdr, ep.conv_rows, ep.conv_peak, ep._fr_m, ep.fr_rows = d, None, None, 0, 0.0, None, 0
    slip = {}
    for s in (1.0, -1.0):
        d.qvel[:] = (Om, s * Om * arm / R)
        mujoco.mj_forward(m, d)
        slip[s] = max(abs(d.efc_vel[d.contact[i].efc_address + 1 + k]) for i in range(d.ncon) for k in (0, 1))
    d.qvel[1] = min(slip, key=slip.get) * Om * arm / R
    mujoco.mj_forward(m, d)
    return ep, d


@pytest.mark.parametrize('geom,half', [('<geom type="sphere" size="0.075" mass="0.5" friction="0.8"/>', 0.0),
                                       ('<geom type="cylinder" size="0.075 0.02" euler="0 90 0" mass="0.5" friction="0.8"/>', 0.02)])
def test_a_wheel_rolling_on_a_circle_gets_no_sideways_reference_because_the_row_follows_the_contact_point(geom, half, monkeypatch):
    """Steady rolling on a circle: no coordinate accelerates, so the rate of the slip at the contact point is zero and
    the completed rows must ask for nothing.  The material point the spin carries has v Omega sideways (1.2 m/s^2);
    following it asked every rolling wheel in a turn for that acceleration.  What is left for the cylinder is the
    scrub of its two rim points (Omega x slip, slip = Omega x half width)."""
    from forge.sim import episode as EP
    Om, arm = 2.0, 0.3
    out = {}
    for roll in (True, False):
        monkeypatch.setattr(EP, 'CONVECTIVE_ROLL', roll)
        ep, d = _rolling(geom, Om, arm)
        a0 = d.efc_aref.copy()
        ep._convective(None)
        out[roll] = max(float(np.abs((a0 - d.efc_aref)[d.contact[i].efc_address + 1:d.contact[i].efc_address + 3]).max()) for i in range(d.ncon))
    kappa = 1.0 - 0.5 * 0.002 * 2.0 / (0.9 * 0.02)          # engine default reference: b = 2 / (dmax tc)
    assert out[False] > 0.8 * kappa * Om ** 2 * arm          # the material point: v Omega
    assert out[True] < 2.2 * Om ** 2 * half + 0.01           # the contact point: only the rim scrub is left


def test_friction_reference_per_contact_class_is_the_row_of_an_explicit_pair_and_off_by_default():
    from dataclasses import replace
    from forge.sim.compile import T1 as _T1
    from forge.sim.episode import contact_classes, friction_tc
    ep, hook, control, rel = _turntable()
    ep.run(1.5, control)
    assert ep.fr_rows == 0                                    # nothing listed: the engine's rows
    ep, hook, control, rel = _turntable(opts=replace(_T1, friction_ref=(('object', 0.4),)))
    m, d = ep.c.model, ep.d
    cls = contact_classes(ep.c)
    g = {n: m.geom(n).id for n in ('ground', 'plate/g')}
    cargo = [i for i in range(m.ngeom) if m.body(int(m.geom_bodyid[i])).name == 'cargo'][0]
    core = [i for i in range(m.ngeom) if m.body(int(m.geom_bodyid[i])).name.startswith('core/')][0]
    assert (cls[g['ground']], cls[g['plate/g']], cls[cargo], cls[core]) == (4, 5, 5, 3)
    tc = friction_tc(ep.c, np.array([g['plate/g'], g['ground'], core]), np.array([cargo, cargo, cargo]))
    assert tc[0] == 0.4 and tc[1] == 0.4 and np.isnan(tc[2])  # robot part on an object: class 'part', not listed here
    ep.run(1.0, control)
    control(ep)
    mujoco.mj_step1(m, d)
    a0, v0 = d.efc_aref.copy(), d.efc_vel.copy()
    monkey = ep.conv_rows
    ep._convective(None)
    n = 0
    for i in range(d.ncon):
        k = d.contact[i]
        if cargo not in (k.geom1, k.geom2):
            continue
        r = slice(k.efc_address + 1, k.efc_address + 3)
        b = 2.0 / (k.solimp[1] * 0.4)
        assert np.allclose(a0[r], -d.efc_KBIP[r, 1] * v0[r], rtol=1e-9, atol=1e-12)          # the engine's row: -b u
        jd = np.zeros((3, m.nv))
        b1, b2 = int(m.geom_bodyid[k.geom1]), int(m.geom_bodyid[k.geom2])
        mujoco.mj_jacDot(m, d, jd, None, k.pos, b2); a = jd @ d.qvel
        mujoco.mj_jacDot(m, d, jd, None, k.pos, b1); a -= jd @ d.qvel
        want = -b * v0[r] - k.frame.reshape(3, 3)[1:3] @ a * (1.0 - 0.5 * m.opt.timestep * b)
        assert np.allclose(d.efc_aref[r], want, rtol=1e-9, atol=1e-10)
        assert d.efc_aref[k.efc_address] == a0[k.efc_address]
        n += 1
    assert n >= 4 and ep.fr_rows >= 2 * n and ep.conv_rows > monkey
    mujoco.mj_step2(m, d)


def test_term_skip_leaves_the_rows_of_a_listed_class_as_the_engine_set_them():
    """SimOptions.term_skip (D0082 arm C', off by default): a yawing two-wheel rover; with ('roll',) the wheel rows
    keep the engine's reference, without it the loop completes them."""
    from dataclasses import replace
    from forge.sim.compile import T1 as _T1
    from forge.sim.episode import contact_classes
    from forge.validate import scenes as VS
    ctx = VS.Ctx()
    mo = ctx.rover('W2')
    changed = {}
    for skip in ((), ('roll',)):
        c = build(Scene(mo, poses={'core': ((0, 0, ctx.rest_z(mo)), VS.I4)}, env=[env.Ground()], opts=replace(_T1, term_skip=skip), cat=ctx.cat))
        ep = Episode(c, mujoco.MjData(c.model))
        for _ in range(150):
            ep.ctrl('wl', -2.0); ep.ctrl('wr', 2.0)
            ep.step()
        m, d = c.model, ep.d
        cls = contact_classes(c)
        mujoco.mj_step1(m, d)
        a0 = d.efc_aref.copy()
        ep._convective(None)
        n = 0
        for i in range(d.ncon):
            k = d.contact[i]
            if 1 in (cls[k.geom1], cls[k.geom2]) and k.efc_address >= 0:
                r = slice(k.efc_address + 1, k.efc_address + 3)
                n += int(np.abs(d.efc_aref[r] - a0[r]).max() > 1e-9)
        changed[skip] = n
        mujoco.mj_step2(m, d)
    assert changed[()] >= 1 and changed[('roll',)] == 0
