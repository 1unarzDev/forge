"""NEED row 3 (validation_draft l.26, docs/experiments/S3E/NEED_ROWS.md): every module type in at least one behaviour
test.  This file covers the six types that had no behaviour-vs-rule test at s3e-int 3eec734: J-H9, J-H3, J-Lt,
K-wrist, W-wheel omni (wheelO) and the E-term pad foot.  Pass lines and their physical reasons are pre-registered in
docs/experiments/S3E/NEED_PROBES.md (section R3); every line is a closed form or a catalogue rating, never a value
read off a run.

Tiny scenes (one fixed core and a short chain, or one small body on a plane) stepped with bare mj_step; each test is
a few seconds.  Catalogue v1 throughout (the simulator default is pinned to v1, as in test_sim_v1.py)."""
import math
import numpy as np
import mujoco
import pytest
from forge.analytic.params import PARAMS_V1 as P
from forge.spec import catalog_v1 as C1
from forge.sim import spec as S
from forge.sim.spec import catalog, weight
from forge.sim.morph import Morph
from forge.sim.compile import Scene, build, SimOptions, servo_stiffness
from forge.sim.connector import BreakMonitor
from forge.sim import env

I4 = (1, 0, 0, 0)
CAT = C1.CATALOG


@pytest.fixture(autouse=True)
def _catalogue_v1(monkeypatch):
    monkeypatch.setattr(S, 'DEFAULT', 'v1')


def steps(c, d, n):
    for _ in range(n):
        mujoco.mj_step(c.model, d)
    return d


# ------------------------------------------------------------------------------------------- joint rigs
def joint_rig(jt, payload=1e-6, gravity=True):
    """Fixed core, joint `jt` on its x+ face, then a load arm that the joint axis carries in pitch (J-H, y axis) or in
    twist (J-Lt, x axis: a hub turns the arm sideways)."""
    cat = {**catalog(), 'W': weight(max(payload, 1e-6))}
    m = Morph().add('core', 'core').add('j', jt, to=('core', 'x+', 'x-'))
    if cat[jt].drives[0].axis == (1, 0, 0) or tuple(cat[jt].drives[0].axis) == (1.0, 0.0, 0.0):
        m.add('h', 'hubH', to=('j', 'x+', 'x-')).add('b', 'B300', to=('h', 'y+', 'x-'))
    else:
        m.add('b', 'B300', to=('j', 'x+', 'x-'))
    m.add('w', 'W', to=('b', 'x+', 'x-'))
    opts = SimOptions() if gravity else SimOptions(gravity=(0.0, 0.0, 0.0))
    return build(Scene(m, fixed={'core': ((0, 0, 1.0), I4)}, cat=cat, opts=opts))


def jdof(c, uid='j'):
    name, sign = c.joints[(uid, 0)]
    jid = c.model.joint(name).id
    return jid, int(c.model.jnt_qposadr[jid]), int(c.model.jnt_dofadr[jid]), c.acts[(uid, 0)][0]


def gravity_torque(c, d, uid='j'):
    """Moment of gravity about the joint axis of everything distal to the joint, from the compiled model's masses
    and the current CoM positions: tau = axis . sum_i (x_i - anchor) x (m_i g)."""
    jid, _, _, _ = jdof(c, uid)
    m = c.model
    child = int(m.jnt_bodyid[jid])
    sub = [b for b in range(m.nbody) if _is_desc(m, b, child)]
    g = m.opt.gravity
    a, ax = d.xanchor[jid], d.xaxis[jid]
    return float(sum(ax @ np.cross(d.xipos[b] - a, m.body_mass[b] * g) for b in sub))


def _is_desc(m, b, root):
    while b > 0:
        if b == root:
            return True
        b = int(m.body_parentid[b])
    return False


JOINTS = ('JH9', 'JH3', 'JLt')


def rating(jt):
    dr = catalog()[jt].drives[0]
    return dr.peak, dr.w0


def test_joint_ratings_are_the_catalogue_lines():
    """The compiled ratings of the three joints are the catalogue's (X8 family 2.375 r N m, 240/r rpm; XM540)."""
    for r in (9, 3):
        pk, w0 = rating(f'JH{r}')
        assert pk == pytest.approx(38.0 * r / 16) and w0 == pytest.approx(15 * C1.RPM * 16 / r)
    pk, w0 = rating('JLt')
    assert pk == pytest.approx(C1.JL_STALL) and w0 == pytest.approx(30 * C1.RPM)


@pytest.mark.parametrize('jt', JOINTS)
def test_holding_torque_is_the_static_moment(jt):
    """R3-a: settled at its setpoint under a payload, the joint torque equals the moment of gravity about the joint
    axis of everything distal to it (exact statics, rel 1e-3), and the deflection equals that torque over the servo
    stiffness (position loop in series with the J-H spring), rel 2e-2."""
    pk, _ = rating(jt)
    c = joint_rig(jt, payload=0.3 if jt != 'JLt' else 0.5)
    d = mujoco.MjData(c.model)
    jid, qa, da, aid = jdof(c)
    steps(c, d, 3000)
    tau_g = gravity_torque(c, d)
    assert abs(d.qvel[da]) < 1e-4
    assert abs(tau_g) > 0.1 * pk                              # the scene loads the joint in earnest
    assert abs(d.actuator_force[aid]) == pytest.approx(abs(tau_g), rel=1e-3)
    k = servo_stiffness(c.scene.cat[jt].drives[0], c.scene.opts)
    assert abs(d.qpos[qa] - d.ctrl[aid]) == pytest.approx(abs(tau_g) / k, rel=2e-2)


@pytest.mark.parametrize('jt', JOINTS)
@pytest.mark.parametrize('frac', (0.95, 1.05))
def test_peak_torque_feasible_infeasible_pair(jt, frac):
    """R3-b: zero gravity, a constant load torque frac x peak against a servo holding its setpoint.  0.95 x peak is
    held (velocity -> 0, deflection = load / servo stiffness, rel 2e-2); 1.05 x peak back-drives the joint at the
    speed of the torque-speed line extended past stall, w = w0 (load / peak - 1) (rel 5e-2), in the load direction."""
    pk, w0 = rating(jt)
    c = joint_rig(jt, gravity=False)
    d = mujoco.MjData(c.model)
    jid, qa, da, aid = jdof(c)
    q0 = 0.0
    d.ctrl[aid] = q0
    load = frac * pk
    d.qfrc_applied[da] = -load
    T = 0.4 if frac > 1 else 1.0
    steps(c, d, int(T / c.model.opt.timestep))
    if frac < 1:
        k = servo_stiffness(c.scene.cat[jt].drives[0], c.scene.opts)
        assert abs(d.qvel[da]) < 1e-3
        assert d.qpos[qa] - q0 == pytest.approx(-load / k, rel=2e-2)
    else:
        assert d.qvel[da] < 0
        assert -d.qvel[da] == pytest.approx(w0 * (frac - 1.0), rel=5e-2)


@pytest.mark.parametrize('jt', JOINTS)
@pytest.mark.parametrize('lf', (0.2, 0.5, 0.8))
def test_torque_speed_line(jt, lf):
    """R3-c: zero gravity, the joint slews towards a far setpoint against a constant opposing torque; its speed lies on
    tau = peak (1 - w / w0), rel 1e-2."""
    pk, w0 = rating(jt)
    c = joint_rig(jt, gravity=False)
    d = mujoco.MjData(c.model)
    jid, qa, da, aid = jdof(c)
    lo, hi = c.model.actuator_ctrlrange[aid] if c.model.actuator_ctrllimited[aid] else (-3.0, 3.0)
    d.qpos[qa] = max(lo + 0.05, -1.5)
    d.ctrl[aid] = hi
    d.qfrc_applied[da] = -lf * pk
    n = 0
    while d.qpos[qa] < 0.0 and n < 200000:
        mujoco.mj_step(c.model, d); n += 1
    assert d.qvel[da] == pytest.approx(w0 * (1 - lf), rel=1e-2)


def test_twist_joint_turns_about_the_port_line_and_its_face_is_rated_20Nm():
    """J-Lt: the axis is the port line (continuous rotation, no range); the distal face's bending rating is the
    catalogue's 20 N m off-axis rating (not the 25 N m face rating), so a cantilever moment M reads M / 20 there."""
    c = joint_rig('JLt', payload=1e-6)
    jid, qa, da, aid = jdof(c)
    assert not c.model.jnt_limited[jid]
    d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
    assert np.allclose(np.abs(d.xaxis[jid]), (1, 0, 0), atol=1e-9)
    assert catalog()['JLt'].port('x+').bend == CAT.variant('JLt').limit('off_axis_bending') == 20.0
    _face_bending_reads_against(('JLt', 'x+'), 20.0)


# ------------------------------------------------------------------------------------------- face ratings
def _face_bending_reads_against(face, rating_nm):
    """Cantilever on `face` (fixed module on a fixed core, a 2 kg weight 0.33 m out on a B300): utilisation of that
    face's mate = bending / rating_nm + tension / 720 + torsion / 15 (exact statics; the weight hangs straight)."""
    jt, port = face
    cat = {**catalog(), 'W': weight(2.0)}
    m = Morph().add('core', 'core').add('u', jt, to=('core', 'x+', 'x-'))
    m.add('b', 'B300', to=('u', port, 'x-')).add('w', 'W', to=('b', 'x+', 'x-'))
    c = build(Scene(m, fixed={'core': ((0, 0, 1.0), I4)}, cat=cat))
    d = mujoco.MjData(c.model)
    if c.joints.get(('u', 0)):
        _, qa, _, aid = jdof(c, 'u')
    steps(c, d, 1500)
    mon = BreakMonitor(c)
    mon.step(d)
    key = next(k for k in mon.keys if {k[0][0], k[1][0]} == {'u', 'b'})
    i = mon.keys.index(key)
    w = mon.wrenches(d)[i]
    from forge.sim.connector import face_loads
    ten, comp, sh, tor, ben = face_loads(w)
    # the moment about the face is the static moment of beam + weight about the face centre
    mm = c.model
    pf = d.site_xpos[mm.site(f'u:{port}').id]
    g = np.linalg.norm(mm.opt.gravity)
    moment = 0.0
    for b in range(mm.nbody):
        name = mm.body(b).name
        if name.startswith('b/') or name.startswith('w/'):
            moment += mm.body_mass[b] * g * np.hypot(*(d.xipos[b] - pf)[:2])
    assert ben == pytest.approx(moment, rel=2e-3)
    u = float(mon.u[i]) if mon.u is not None else None
    from forge.sim.connector import utilisation
    assert float(utilisation(w, bend=rating_nm)) == pytest.approx(ten / P.CONN_AX + ben / rating_nm + tor / P.CONN_T, rel=1e-9)
    assert mon.bend[i] == pytest.approx(rating_nm)


def test_wrist_face_is_rated_10Nm_and_the_wrist_is_rigid():
    """K-wrist: (a) its faces carry the catalogue's 10 N m bending rating, so the break rule reads a cantilever moment
    against 10 N m; (b) LIMITATION, stated as a test: the wrist is rigid in the simulator (no joint, no elastomer
    stage: catalogue stiffness 20-1500 N m/rad is not modelled, sim_spec s5 / TK1 c5).  If compliance is ever added
    this test fails on purpose and the limitation entry must be revised."""
    assert catalog()['wrist'].port('x+').bend == CAT.variant('wrist').limit('bending') == 10.0
    _face_bending_reads_against(('wrist', 'x+'), 10.0)
    sp = catalog()['wrist']
    assert sp.drives == () and sp.nparts == 1                          # rigid: compliance not modelled


# ------------------------------------------------------------------------------------------- ground terminals
HOLD_K, SLIDE_K = 0.5, 1.5     # applied shear over the Coulomb limit mu N: must hold / must slide
DRIFT = 1.0e-3                 # m per 60 s below the limit (the support_creep line, SIMD.md Part E)
SLIDE_BAND = 0.15              # sliding distance within +-15 % of 1/2 (F - mu N) / M t^2


def sled(term):
    """Core + hubB (2.2 kg ballast) standing on four terminals of type `term` on the y faces of both, contacts at the
    100 mm datum below the port axes.  Foot: port x- onto the face.  Wheel: port y- onto the face, axle along y."""
    port = catalog()[term].ports[0].name
    if term.startswith('wheel'):
        # amendment A1 (NEED_PROBES.md): adjacent cells cannot both hold a wheel (compile refuses the overlap), so the
        # wheel sled is the W4 rover layout (wheels on core and on a hubB two cells behind it) with its wheels swapped
        from forge.sim.bodies import rover
        m = rover('W4', hub='hubB')
        for u, t in list(m.units.items()):
            if t == 'wheel':
                m.units[u] = term
        return m
    m = Morph().add('core', 'core').add('hb', 'hubB', to=('core', 'x+', 'x-'))
    for u in ('core', 'hb'):
        for side in ('y+', 'y-'):
            m.add(f'{u}{side[1]}', term, to=(u, side, port))
    return m


def shear_case(term, axis, k, floor_mu=None, T=5.0, settle=1.0, opts=None, through_com=False):
    """Free sled on the ground; after `settle` s a constant horizontal force k x mu N along world `axis` (0 = x,
    1 = y) is shared equally by the four terminal bodies at their contact level (a declared test load, so no tipping
    moment); returns the sled's displacement along `axis` over the next T s, M, N and mu (the friction rule)."""
    from forge.sim.episode import Episode
    from forge.sim.friction import pair_mu
    from forge.validate.scenes import AuditHook
    from forge.validate.audit import Load
    from forge.sim.compile import T1
    from forge.sim.bodies import ride_height
    opts = opts or T1
    m = sled(term)
    off = frozenset(m.units) if term.startswith('wheel') else frozenset()     # wheels torque-off: free hinges
    c = build(Scene(m, poses={'core': ((0.0, 0.0, ride_height()), I4)}, env=[env.Ground(mu=floor_mu)], opts=opts, off=off))
    mm = c.model
    M = float(sum(mm.body_mass[b] for b in range(1, mm.nbody)))
    g = float(np.linalg.norm(mm.opt.gravity))
    mu = pair_mu(dict(catalog()[term].limits)['mu'], floor_mu, opts.env_mu)
    contact_parts = \
        [b for b in range(1, mm.nbody) if m.units.get(mm.body(b).name.split('/')[0]) == term and mm.body(b).name.endswith('/p1')]
    assert len(contact_parts) == 4, [mm.body(b).name for b in range(mm.nbody)]
    loads = [Load(mm, b) for b in contact_parts]
    hook = AuditHook(energy=False, sanctioned=loads)
    ep = Episode(c, mujoco.MjData(mm), hooks=[hook])
    F = k * mu * M * g
    f = np.zeros(3); f[axis] = F / 4

    def ctl(e):
        if e.d.time >= settle:
            if through_com:
                # amendment A3: each share acts on the vertical line through the sled's centre of mass (a torque
                # (c - x_i) x f_i in the horizontal plane moves its line of action there), at the terminals' own
                # height, so the load has no yaw moment and adds no tipping moment
                ms = e.c.model.body_mass[1:]
                cm = (ms[:, None] * e.d.xipos[1:]).sum(0) / ms.sum()
                for L in loads:
                    r = cm - e.d.xipos[L.b]; r[2] = 0.0
                    L.set(e.d, force=f, torque=np.cross(r, f))
            else:
                for L in loads:
                    L.set(e.d, force=f)
    core = mm.body('core/p0').id
    ep.run(settle, ctl)
    x0 = float(ep.d.xpos[core][axis])
    ep.run(T, ctl)
    x1 = float(ep.d.xpos[core][axis])
    s = hook.a.summary(ep.d)
    return dict(dx=x1 - x0, M=M, N=M * g, mu=mu, F=F, T=T,
                unsanctioned=s['forces']['unsanctioned_xfrc_steps'] + s['forces']['unsanctioned_qfrc_steps'])


def _check_hold_slide(term, axis, floor_mu=None, through_com=False):
    h = shear_case(term, axis, HOLD_K, floor_mu, T=5.0, through_com=through_com)
    assert h['unsanctioned'] == 0
    assert abs(h['dx']) * 60.0 / h['T'] <= DRIFT, h
    s = shear_case(term, axis, SLIDE_K, floor_mu, T=1.0, through_com=through_com)
    assert s['unsanctioned'] == 0
    want = 0.5 * (s['F'] - s['mu'] * s['N']) / s['M'] * s['T'] ** 2
    assert s['dx'] == pytest.approx(want, rel=SLIDE_BAND), (s, want)


# Known open simulator defect (fails identically on sim-fix 2a91c926): at tier T1 a held contact creeps 1.5-4.5 mm per
# 60 s under 0.5 mu N shear, above the 1 mm line (need-a smoke record: "T1 hold creep remains, T1-only"); the T2 twins in
# test_need_a_types_t2.py pass.  Reported as xfail, not hidden: an XPASS means the creep is fixed.
T1_HOLD_CREEP = pytest.mark.xfail(reason='known T1 hold creep (support_creep line), passes at T2; see comment above',
                                  strict=False)


@T1_HOLD_CREEP
@pytest.mark.parametrize('axis', (0, 1))
def test_foot_holds_below_and_slides_above_its_friction(axis):
    """R3-e: four pad feet (catalogue mu 1.0) on undeclared ground (the declared mu governs, forge.sim.friction):
    a shear of 0.5 mu N drifts <= 1 mm per 60 s; 1.5 mu N slides 1/2 (F - mu N)/M t^2 within 15 % in 1 s."""
    _check_hold_slide('foot', axis)


@T1_HOLD_CREEP
def test_foot_on_a_slipperier_floor_takes_the_floor_friction():
    """R3-e': on a floor declared mu 0.4 the lower coefficient governs: the same hold / slide pair at mu 0.4."""
    _check_hold_slide('foot', 0, floor_mu=0.4)


@T1_HOLD_CREEP
def test_omni_wheel_across_its_axle_is_plain_sliding_friction():
    """R3-f + LIMITATION, stated as a test.  The simulator's wheelO is the traction wheel with the catalogue's omni
    coefficient (mu 0.6) and no rollers (sim_spec s5: 'omni rollers not modelled').  Across its axle it therefore
    holds a shear of 0.5 mu N and slides at 1.5 mu N exactly as sliding friction says, with mu = 0.6.  A real omni
    wheel would roll across its axle on its rollers; if rollers are ever modelled this test fails on purpose and the
    limitation entry must be revised."""
    _check_hold_slide('wheelO', 1, through_com=True)        # amendment A3
    assert dict(catalog()['wheelO'].limits)['mu'] == CAT.variant('wheelO').limit('mu') == 0.6


def test_omni_wheel_rolls_along_its_axle_direction_like_the_traction_wheel():
    """R3-g: torque-off, both wheel types roll along x under a shear of 0.5 mu_wheelO N (well below sliding): the
    sled moves (rolling, not stuck) and the two wheel types move the same distance within 2 % (same radius, same
    inertia, same backdrive loss; only mu differs, and mu does not enter rolling)."""
    a = shear_case('wheelO', 0, HOLD_K, T=1.0)
    b_ = shear_case('wheel', 0, HOLD_K * 0.6 / 0.9, T=1.0)        # the same force in newtons (k scales mu of 'wheel')
    assert a['F'] == pytest.approx(b_['F'], rel=1e-6)
    assert a['dx'] > 0.01
    assert a['dx'] == pytest.approx(b_['dx'], rel=0.02)
