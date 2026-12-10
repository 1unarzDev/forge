"""S1 (c) cross-fidelity table, ported to the pin (NEED-C, NEED row 8).  Source: docs/experiments/S1/c_crossfid.py
(c64e876).  What changed against S1, and nothing else:
  - row() / skip() REGISTER the rows (forge.validate.xfid runs them by group, at the pin's T1 and T2 objects; S1 ran
    T1 and T1 at dt 0.5 ms);
  - the pusher row takes its rule@sim from the row's own pusher mass instead of a run at import; the 500 kg stall
    diagnostic print of S1 is dropped;
  - the terrain rows (E9 steps, E15 gap) are re-simulated by forge.validate.xfid.terrain instead of read from
    S1/data/a_terrain.json;
  - E9 10 m course time stays here (group 'mech').
Rows, scenes, loads, bisection ranges and the analytic side are S1's, unchanged."""
from .registry import row, skip, T0, t0
from .rig import *
from forge.sim.spec import weight
from forge.sim.bodies import rover, drive, ride_height, boom_rig
from forge.sim.connector import Latch, BreakMonitor
from forge.sim import env, ops
from forge.analytic import mech, v1_examples
from forge.analytic.arm import ArmModel

RH = ride_height()




kg = 1 / G
def pad_rule(elems, tool, lim=None):
    """T0 statics with the root face of the first module checked at its pad centre (the mount point) instead of at the
    joint axis: largest tip load [N]. Uses the analytic model's own masses and geometry."""
    s = ArmModel(elems, tool, 'F', P).fk()
    x0 = 0.05
    return float(((lim or P.CONN_M) - G * (s.Sx[0] - x0 * s.mass)) / (s.tipx[0] - x0))


# ================================================================= arm statics (E1, E2, E6, E7, E8, E12, E14-E17, E19)
def cap(types, rating='pk', direction=(0, 0, -1), **kw):
    return lambda o: Rig(types, opts=o, **kw).capacity(direction, rating)


def e1(o):
    def diff(L):
        cat = cat_with(BX=L)
        return Rig(['JH16', 'B300', 'JLb', 'BX', 'grip'], cat=cat, opts=o).capacity()[0] - Rig(['JH16', 'B300', 'JH16', 'BX', 'grip'], cat=cat, opts=o).capacity()[0]
    L = bisect(lambda L: diff(L) > 0, 0.05, 0.40, 9)
    cat = cat_with(BX=L)
    return L, 'binds: light ' + str(Rig(['JH16', 'B300', 'JLb', 'BX', 'grip'], cat=cat, opts=o).capacity()[1]) + ', heavy ' + str(Rig(['JH16', 'B300', 'JH16', 'BX', 'grip'], cat=cat, opts=o).capacity()[1])


row('arm: face-limited', 'E1', 'forearm length', e1, 'm')
row('arm: face-limited', 'E2', 'face limit payload', cap(['JH16', 'B300', 'grip']), 'kg', kg, rule=pad_rule(['JH16', 'B300'], 'G') * kg)
row('arm: joint-limited', 'E12', 'single JH arm continuous', cap(['JH16', 'B300', 'grip'], 'ct'), 'kg', kg)
row('arm: face-limited', 'E12', 'single JH arm peak', cap(['JH16', 'B300', 'grip']), 'kg', kg, rule=pad_rule(['JH16', 'B300'], 'G') * kg)
row('arm: joint-limited', 'E6', 'arm tip force continuous', cap(['JH16', 'B200', 'fork'], 'ct'), 'N')
row('arm: face-limited', 'E6', 'arm tip force peak', cap(['JH16', 'B200', 'fork']), 'N', rule=pad_rule(['JH16', 'B200'], 'FK'))
row('arm: face-limited', 'E6', 'arm->jack slab mass', cap(['JH16', 'B200', 'fork']), 'kg', 2 * kg, rule=2 * kg * pad_rule(['JH16', 'B200'], 'FK'))
row('arm: face-limited', 'E7', 'beam forearm payload', cap(['B300', 'grip']), 'kg', kg)
row('L-lin: rod side moment', 'E7', 'horizontal rod payload', cap(['lin', 'grip'], q={'a0': 0.10}), 'kg', kg)


def e7_tilt(o):
    def ok(deg):
        r = Rig(['JH16', 'lin', 'grip'], port='z+', q={'a0': -np.radians(deg), 'a1': 0.10}, opts=o)
        return r.util((0, 0, -4.0 * G), only=('lin_side',))[0] < 1.0
    sg = 1.0
    deg = bisect(ok, 1.0, 89.0, 10)
    r = Rig(['JH16', 'lin', 'grip'], port='z+', q={'a0': -np.radians(deg), 'a1': 0.10}, opts=o)
    d = r.settle((0, 0, -4.0 * G))
    ax = d.site_xmat[r.M.site('a1:x+').id].reshape(3, 3)[:, 0]
    return float(np.degrees(np.arccos(abs(ax[2])))), f'commanded {deg:.1f} deg, settled tilt reported (J-H spring sag included)'


row('L-lin: rod side moment', 'E7', 'max rod tilt', e7_tilt, 'deg')


def e6_jack(o):
    r = Rig(['lin'], port='z+', q={'a0': 0.10}, gravity=(0, 0, 0), opts=o)
    ok = lambda deg: r.util((P.LIN_F * np.sin(np.radians(deg)), 0, -P.LIN_F * np.cos(np.radians(deg))), only=('lin_side',))[0] < 1.0
    return bisect(ok, 0.1, 10.0, 12), 'side moment taken at the rod bearing, 0.18 m from the rod end at full stroke'


row('L-lin: rod side moment', 'E6', 'jack tilt', e6_jack, 'deg', rule=float(np.degrees(np.arcsin(P.LIN_SIDE_M / (P.LIN_F * (P.LIN_LEN + P.LIN_STROKE - P.LIN_BEARING))))))


def e8(o):
    def tau(L):
        r = Rig(['JLt', 'JH16', 'BX', 'grip'], port='z+', q={'a1': np.pi / 2}, cat=cat_with(BX=L), opts=o)
        return r.util((0, 0, -2.0 * G))[2][('joint', 'a1')]['v']
    L = bisect(lambda L: tau(L) < 16.0, 0.05, 1.2, 12)
    return L + 0.10 + 2 * P.JH_HALF, ''


row('arm: joint-limited', 'E8', 'single JH continuous-limited', e8, 'm')
skip('E8', 'twin JH', 'twin-shoulder (two J-H on one hub driving one link) is a closed loop the S1 body set does not build')
skip('E12', 'twin-JH ladder', 'same: twin shoulder + ladder is two closed loops; not built in S1')


def e14(mp):
    def f(o):
        ok = lambda L: Rig(['JLb', 'BX'], cat=cat_with(BX=L), load_off=0.15, opts=o).util((0, 0, -mp * G), 'ct')[0] < 1.0
        if not ok(0.005):
            return 0.0, 'cannot hold the part on the shortest beam'
        return bisect(ok, 0.005, 1.2, 12) + 0.20, ''
    return f


row('arm: joint-limited', 'E14', 'JL-shoulder max reach placing beam300', e14(0.21), 'm')
row('arm: joint-limited', 'E14', 'JL-shoulder max reach placing gripper', e14(0.62), 'm')
row('arm: joint-limited', 'E14', 'JL-shoulder max reach placing JH', e14(0.85), 'm')
row('arm: joint-limited', 'E14', 'part mass a JL shoulder places', cap(['JLb', 'B200'], 'ct', load_off=0.15), 'kg', kg)


def e15(o):
    ok = lambda L: Rig(['BX'], cat=cat_with(BX=L), opts=o).util((0, 0, -5.0 * G))[0] < 1.0
    return bisect(ok, 0.1, 1.0, 11), ''


row('arm: face-limited', 'E15', 'single cantilever beam', e15, 'm')


def e16(m):
    def f(o):
        r = Rig(['B400', 'B100'], opts=o)
        ok = lambda off: r.util((0, 0, -m * G), torque=(m * G * off, 0, 0))[0] < 1.0
        if not ok(0.0):
            return 0.0, ''
        off = bisect(ok, 0.0, 2.0, 12)
        L = r.util((0, 0, -m * G), torque=(m * G * off, 0, 0))[2][('face', 'a0', 'core')]
        return off, f"root face at the limit: bending {L['bend']:.2f} N m (of which beam weight {G * (0.38 * 0.2 + 0.29 * 0.45):.2f}), torsion {L['tors']:.2f} N m"
    return f


row('arm: face-limited', 'E16', 'lateral offset at which 2 kg', e16(2.0), 'm')
row('arm: face-limited', 'E16', 'same, 1 kg', e16(1.0), 'm')
row('arm: joint-limited', 'E17', 'J-H r16: sustained payload', cap(['JH16', 'B300', 'fork'], 'ct'), 'kg', kg)
row('arm: face-limited', 'E17', 'J-H r16: short-duty payload', cap(['JH16', 'B300', 'fork']), 'kg', kg, rule=kg * pad_rule(['JH16', 'B300'], 'FK'))


def seat(types):
    def f(o):
        r = Rig(types, opts=o)
        c = {n: r.capacity(u, 'ct', hi=400.0)[0] for n, u in (('+x', (1, 0, 0)), ('+z', (0, 0, 1)), ('-z', (0, 0, -1)))}
        n = min(c, key=c.get)
        return c[n], f'direction {n}; ' + str({k: round(v, 1) for k, v in c.items()})
    return f


row('arm: joint-limited', 'E19', 'seating force left: J-L shoulder, no link, holding a 300 mm beam', seat(['JLb', 'B300']), 'N')
row('arm: joint-limited', 'E19', 'seating force left: J-L shoulder, no link, holding the gripper', seat(['JLb', 'grip']), 'N')
row('arm: joint-limited', 'E19', 'seating force left: J-H shoulder, 200 mm link, holding the gripper', seat(['JH16', 'B200', 'grip']), 'N')
row('arm: joint-limited', 'E19', 'seating force left: J-L shoulder, 200 mm link', seat(['JLb', 'B200', 'B300']), 'N')
row('arm: joint-limited', 'E19', 'seating force left: J-H shoulder, 200 mm link, holding an L-lin', seat(['JH16', 'B200', 'lin']), 'N')


# ================================================================= joint speed under load (E2, E17)
def omega(types, m, o, sweep=None, runup=0.5):
    """Angular speed of joint a0 as the arm passes the horizontal while lifting m at the tool point (0 if it stalls);
    with sweep: time to raise through `sweep` rad centred on the horizontal."""
    r = Rig(types, opts=o)
    c, M = r.c, r.M
    d = mujoco.MjData(M)
    c.set_q(d, 'a0', 0.3); mujoco.mj_forward(M, d)
    sg = -1.0 if r.point(d)[2] > 1.0 else 1.0           # sg * q > 0 : below the horizontal
    q0 = sg * runup
    c.set_q(d, 'a0', q0); c.ctrl(d, 'a0', q0)
    F = np.array([0, 0, -m * G])
    w = 0.0; t_in = None
    for i in range(int(6.0 / o.dt)):
        mujoco.mj_forward(M, d) if i == 0 else None
        p = r.point(d)
        d.xfrc_applied[r.body, :3] = F; d.xfrc_applied[r.body, 3:] = np.cross(p - d.xipos[r.body], F)
        if d.time > 0.5:
            c.ctrl(d, 'a0', -sg * (runup + 0.1))
        qa = sg * c.q(d, 'a0')
        mujoco.mj_step(M, d)
        qb = sg * c.q(d, 'a0')
        if sweep and t_in is None and qb <= sweep / 2 and d.time > 0.5:
            t_in = d.time
        if sweep and t_in is not None and qb <= -sweep / 2:
            return d.time - t_in
        if not sweep and qa > 0 >= qb:
            return (qa - qb) / o.dt
    return float('inf') if sweep else 0.0


def e2(lo_r, hi_r, lo, hi):
    def f(o):
        m = bisect(lambda m: omega([f'JH{lo_r}', 'B300', 'grip'], m, o) > omega([f'JH{hi_r}', 'B300', 'grip'], m, o), lo, hi, 9)
        a = ArmModel([('JH', lo_r), ('B', 0.3)], 'G', 'F', P).fk()
        w_qs = float(P.jh(lo_r)[2] * (1 - abs(a.moments(0, -m * G)[0, a.jcol[0]]) / P.jh(lo_r)[0]))
        return m, (f"speed through the horizontal at the crossover: r{lo_r} {omega([f'JH{lo_r}', 'B300', 'grip'], m, o):.3f}, r{hi_r} {omega([f'JH{hi_r}', 'B300', 'grip'], m, o):.3f} rad/s "
                   f"after a 0.5 rad run-up; r{lo_r} after a 1.3 rad run-up {omega([f'JH{lo_r}', 'B300', 'grip'], m, o, runup=1.3):.3f}; T0 steady speed of r{lo_r} at this payload {w_qs:.3f}")
    return f


row('joint speed under load', 'E2', 'r3->r9 payload', e2(3, 9, 0.0, 0.85), 'kg')
row('joint speed under load', 'E2', 'r9->r16 payload', e2(9, 16, 0.3, 3.2), 'kg')
row('joint speed under load', 'E17', 'J-H r16: time to raise 2 kg', lambda o: omega(['JH16', 'B300', 'fork'], 2.0, o, sweep=np.radians(25)), 's',
    note='T0 = sweep / steady speed at the horizontal moment; the simulated move starts from rest 16 deg below the window')


# ================================================================= boom (E17)
def boom_scene(o, q_lin=0.0):
    m, h = boom_rig()
    m.add('b', 'B300', to=(h, 'x+', 'x-')).add('f', 'fork', to=('b', 'x+', 'x-'))
    c = build(Scene(m, fixed={'core': ((0, 0, 1), I4)}, opts=o))
    return c


def boom_state(o, pay, n=1500):
    c = boom_scene(o); M = c.model; d = mujoco.MjData(M)
    s = M.site('f:x-').id; b = M.site_bodyid[s]
    F = np.array([0, 0, -pay * G])
    for i in range(int(n * 0.002 / o.dt)):
        mujoco.mj_forward(M, d) if i == 0 else None
        p = d.site_xpos[s] - 0.05 * d.site_xmat[s].reshape(3, 3)[:, 0]
        d.xfrc_applied[b, :3] = F; d.xfrc_applied[b, 3:] = np.cross(p - d.xipos[b], F)
        mujoco.mj_step(M, d)
    return c, d


def e17_boom(o):
    own = lambda L: {k: v for k, v in L.items() if not any(str(x).startswith('t') for x in k[1:])}      # without the bench anchor tower t0..t4

    def u(pay, rig=False):
        c, d = boom_state(o, pay)
        return worst(loads(c, d) if rig else own(loads(c, d)), 'ct')
    pay = bisect(lambda p: u(p)[0] < 1.0, 0.5, 12.0, 11)
    c, d = boom_state(o, pay)
    L = loads(c, d)
    xh = d.xanchor[c.model.joint('bmA/j0').id][0]
    lever = (d.site_xpos[c.model.site('f:x-').id][0] + 0.05) - xh
    pay_rig = bisect(lambda p: u(p, True)[0] < 1.0, 0.1, 12.0, 11)
    return pay, dict(binds=u(pay * 1.02)[1], payload_at_which_the_bench_anchor_tower_binds=round(pay_rig, 2), tower_element=u(pay_rig * 1.02, True)[1], strut_axial_N=round(L[('lin_axial', 'bmL')]['v'], 1), hub_moment=round(L[('hub', 'bmH')]['v'], 2),
                     hinge_to_load_m=round(float(lever), 3), strut_torque_about_hinge=round(L[('lin_axial', 'bmL')]['v'] * 0.10, 2),
                     worst_face=max(((k, round(v['v'], 2)) for k, v in L.items() if k[0] == 'face'), key=lambda kv: kv[1]))


row('boom', 'E17', 'boom: sustained payload', e17_boom, 'kg')


def e17_boom_motion(o):
    c = boom_scene(o); M = c.model; d = mujoco.MjData(M)
    s = M.site('f:x-').id; b = M.site_bodyid[s]
    F = np.array([0, 0, -2.0 * G])
    j = M.joint('bmA/j0').qposadr[0]
    tr = []
    for i in range(int(16.0 / o.dt)):
        mujoco.mj_forward(M, d) if i == 0 else None
        p = d.site_xpos[s] - 0.05 * d.site_xmat[s].reshape(3, 3)[:, 0]
        d.xfrc_applied[b, :3] = F; d.xfrc_applied[b, 3:] = np.cross(p - d.xipos[b], F)
        if d.time > 1.0:
            c.ctrl(d, 'bmL', 0.10)
        mujoco.mj_step(M, d)
        tr.append((d.time, d.qpos[j], c.q(d, 'bmL')))
    tr = np.array(tr)
    a = np.abs(tr[:, 1] - tr[0, 1])
    sweep = float(np.degrees(a.max()))
    t25 = float(tr[np.argmax(a >= np.radians(25)), 0] - 1.0) if sweep >= 25 else float('inf')
    return t25, sweep, float(tr[-1, 2])


row('boom', 'E17', 'boom: time to raise 2 kg', lambda o: (e17_boom_motion(o)[0], f'stroke reached {e17_boom_motion(o)[2] * 1e3:.1f} mm'), 's',
    note='simulated from the retracted strut (boom horizontal), the first 25 deg of the sweep')
row('boom', 'E17', 'boom sweep', lambda o: e17_boom_motion(o)[1], 'deg', note='simulated sweep is one-sided: retracted strut = boom horizontal, perpendicular strut')
skip('E17', 'boom torque about the hinge', 'input constant of the analytic boom (400 N x 0.10 m); the simulated strut load at the payload limit is in the E17 payload row')


# ================================================================= L-lin pushing (E5)
def lin_speed_at(load, o):
    UP = (0.7071068, 0.0, -0.7071068, 0.0)
    c = build(Scene(Morph().add('L', 'lin'), fixed={'L': ((0, 0, 1), UP)}, opts=SimOptions(**{**o.__dict__, 'gravity': (0, 0, 0)})))
    d = mujoco.MjData(c.model)
    d.xfrc_applied[c.model.body('L/p1').id, 2] = -load
    c.ctrl(d, 'L', 0.1)
    n = int(2.0 / o.dt)
    run_steps(c, d, n); q0 = c.q(d, 'L'); run_steps(c, d, n)
    return (c.q(d, 'L') - q0) / 2.0


def inch(o):
    v = lin_speed_at(P.LIN_F * 0.99, o)
    return 1e3 * P.LIN_STROKE / (P.LIN_STROKE / v + 25.0), f'rod speed at 660 N (0.99 x rated; the last 1 % of the line is cut off by the force clamp): {1e3 * v:.2f} mm/s'


row('L-lin: force and speed', 'E5', 'inchworm speed', inch, 'mm/s')


def lin_push(o, mass, via_hub=False, T=8.0, rod_mu=None):
    """Fixed core, L-lin pushing a box (mu 0.6) along the floor. via_hub: the actuator sits on a hub on the core's top
    face, so the push crosses that face in shear (floor dock plate). rod_mu: friction of the rod end on the box."""
    m = Morph().add('core', 'core')
    z = 0.15
    if via_hub:
        m.add('h', 'hubH', to=('core', 'z+', 'z-')); m.add('L', 'lin', to=('h', 'x+', 'x-'))
    else:
        m.add('L', 'lin', to=('core', 'x+', 'x-'))
    zc = z + (0.10 if via_hub else 0.0)
    box = env.Box('deb', (0.3, 0.3, 2 * zc + 0.1), (0.35 + 0.15 + 0.002, 0, zc + 0.05), mass, mu=0.6)
    c = build(Scene(m, fixed={'core': ((0, 0, z), I4)}, env=[env.Ground(), box], opts=o))
    M = c.model
    if rod_mu is not None:
        for g in range(M.ngeom):
            if M.body(M.geom_bodyid[g]).name.startswith('L/'):
                M.geom_friction[g, 0] = rod_mu; M.geom_priority[g] = 3
    d = mujoco.MjData(M)
    c.ctrl(d, 'L', 0.10)
    b = M.body('deb').id
    mon = BreakMonitor(c)
    x_start = None; vert = []
    f6 = np.zeros(6)
    for i in range(int(T / o.dt)):
        mujoco.mj_step(M, d)
        if i == 10:
            x_start = d.xpos[b][0]
        if d.time > 0.3:
            mon.step(d)
        if d.time > T / 2 and i % 10 == 0:
            N = 0.0
            for k in range(d.ncon):
                if 0 in (M.geom_bodyid[d.contact[k].geom1], M.geom_bodyid[d.contact[k].geom2]):
                    mujoco.mj_contactForce(M, d, k, f6); N += f6[0]
            vert.append(N)
    u = float(mon.peak_filt[mon.keys.index(next(k for k in c.mates if {k[0][0], k[1][0]} == {'h', 'core'}))]) if via_hub else 0.0
    ll = limits.lin_loads(c, d)[('L', 0)]
    return float(d.xpos[b][0] - x_start), u, float(ll['axial']), float(np.mean(vert)) / (mass * G), float(ll['side'])


def e5_wall(rod_mu=None):
    def f(o):
        m = bisect(lambda mm: lin_push(o, mm, rod_mu=rod_mu)[0] > 0.03, 40.0, 200.0, 10)
        r = lin_push(o, m * 0.97, rod_mu=rod_mu)
        return m, f'just below the limit: rod force {abs(r[2]):.0f} N, floor normal force on the box = {r[3]:.2f} x its weight, rod side moment {r[4]:.1f} N m (limit 8)'
    return f


def e5_floor(rod_mu=None):
    def f(o):
        m = bisect(lambda mm: lin_push(o, mm, True, rod_mu=rod_mu)[1] < 1.0, 20.0, 200.0, 10)
        r = lin_push(o, m * 0.97, True, rod_mu=rod_mu)
        return m, f'30 ms filtered utilisation of the hub-core face reaches 1; just below: rod force {abs(r[2]):.0f} N, floor normal = {r[3]:.2f} x box weight, rod side moment {r[4]:.1f} N m (limit 8)'
    return f


row('L-lin: force and speed', 'E5', 'L-lin + wall dock plate', e5_wall(), 'kg')
row('L-lin: force and speed', 'E5', ('L-lin + wall dock plate, frictionless rod end [kg] (diagnostic)', t0('E5', 'L-lin + wall dock plate')[1]), e5_wall(1e-4), 'kg')
row('L-lin: force and speed', 'E5', 'L-lin + floor dock plate', e5_floor(), 'kg')
row('L-lin: force and speed', 'E5', ('L-lin + floor dock plate, frictionless rod end [kg] (diagnostic)', t0('E5', 'L-lin + floor dock plate')[1]), e5_floor(1e-4), 'kg')
skip('E5', 'L-lin + gripper clamp', 'needs the gripper pad friction hold (30 N self-locking pinch); S1 keeps the v0 gripper contact model, not validated on v1')


# ================================================================= pushing on traction (E5)
def pusher(o, mass, box_mu=0.6, blade_mu=None, T=8.0, measure=False):
    cat = catalog()
    m = rover('W4', arm=['blade'], arm_port='x+')
    box = env.Box('deb', (0.25, 0.3, 0.2), (0.33, 0, 0.1), mass, mu=box_mu)
    c = build(Scene(m, poses={'core': ((0, 0, RH), I4)}, env=[env.Ground(), box], opts=o))
    M = c.model
    if blade_mu is not None:                       # friction of the blade - debris contact only
        for g in range(M.ngeom):
            if M.geom_bodyid[g] == M.body('deb').id:
                pass
        for g in range(M.ngeom):
            if M.body(M.geom_bodyid[g]).name.startswith('a0/'):
                M.geom_friction[g, 0] = blade_mu; M.geom_priority[g] = 3
    d = mujoco.MjData(M); drive(c, d, 0.15)
    b = M.body('deb').id; acc = []
    f6 = np.zeros(6)
    for i in range(int(T / o.dt)):
        mujoco.mj_step(M, d)
        if measure and d.time > T / 2 and i % 5 == 0:
            N = Tn = H = V = 0.0
            for k in range(d.ncon):
                cn = d.contact[k]; mujoco.mj_contactForce(M, d, k, f6)
                b1, b2 = M.geom_bodyid[cn.geom1], M.geom_bodyid[cn.geom2]
                fw = cn.frame.reshape(3, 3).T @ f6[:3]
                if b in (b1, b2) and 0 not in (b1, b2):
                    H += abs(fw[0]); V += fw[2] * (1 if b2 == b else -1)
                elif 0 in (b1, b2) and b not in (b1, b2):
                    N += f6[0]; Tn += abs(fw[0])
            acc.append((N, Tn, H, V))
    moved = float(d.xpos[b][0] - 0.33)
    mr = float(M.body_subtreemass[M.body('core/p0').id])
    return (moved, mr, np.mean(acc, 0) if measure else None)


def e5_push(o, **kw):
    mr = pusher(o, 1.0, T=0.1, **kw)[1]
    m = bisect(lambda mm: pusher(o, mm, **kw)[0] > 0.3, 1.0, 40.0, 10)
    return m, mr


# S1 computed the pusher mass at import (a 0.1 s run); here the rule reads it from the row's own info (the same run)
row('traction push', 'E5', 'pusher debris mass', lambda o: e5_push(o), 'kg',
    rule=lambda mr: float(mech.push_mass(mech.traction(mr, P.MU_TRACTION), 0.6)),
    note='T0 assumes a 5.0 kg pusher; rule@sim = mu m g / (mu_obj g) with the simulated pusher mass (info)')




# ================================================================= tipping (E3, E4, E11)
ARM3 = ['JH16', 'B300', 'JLb', 'B300', 'grip']


def tip_scene(o, kind, arm, sgn=1.0, phi=np.pi / 2):
    m = rover(kind)
    chain('a', arm, root='core', root_port='z+', m=m, rolls={0: 1})
    c = build(Scene(m, poses={'core': ((0, 0, RH), I4)}, env=[env.Ground()], opts=o))
    return c


def tip_run(o, kind, phi, pay_rate=0.0, phi_rate=0.0, arm=ARM3, T=40.0):
    """Arm on the top port, rolled to swing sideways (+y). Either ramp a payload at the gripper point with the arm at
    phi from the vertical (pay_rate kg/s), or lower the unloaded arm (phi_rate rad/s). Stops when the base has rolled
    3 deg. Returns (payload and reach of the load point from the core centre at that moment, the last state
    with less than 1 deg of roll for the rule, compiled scene)."""
    c = tip_scene(o, kind, arm); M = c.model; d = mujoco.MjData(M)
    c.set_q(d, 'a0', 0.4); mujoco.mj_forward(M, d)
    last = f'a{len(arm) - 1}'
    s = M.site(f'{last}:x-').id; bt = M.site_bodyid[s]
    sg = 1.0 if d.site_xpos[s][1] > 0 else -1.0
    b = M.body('core/p0').id
    ph = phi if not phi_rate else 0.2
    c.set_q(d, 'a0', sg * ph)
    pay = 0.0; snap = None
    for i in range(int(T / o.dt)):
        t = d.time
        if phi_rate and t > 1.0:
            ph = min(np.pi / 2, 0.2 + phi_rate * (t - 1.0))
        c.ctrl(d, 'a0', sg * ph)
        if i == 0:
            mujoco.mj_forward(M, d)
        p = d.site_xpos[s] - TOOL_POINT['grip'] * d.site_xmat[s].reshape(3, 3)[:, 0]
        if pay_rate and t > 1.5:
            pay = pay_rate * (t - 1.5)
        F = np.array([0, 0, -pay * G])
        d.xfrc_applied[bt, :3] = F; d.xfrc_applied[bt, 3:] = np.cross(p - d.xipos[bt], F)
        mujoco.mj_step(M, d)
        if t > 1.0 and tilt_deg(d, b) < 1.0:
            snap = (pay, float(p[1] - d.xpos[b][1]), float(d.xpos[b][1]), d.qpos.copy())
        if t > 1.0 and tilt_deg(d, b) > 3.0:
            break
    else:
        return float('inf'), float('nan'), None, c
    return pay, abs(float(p[1] - d.xpos[b][1])), snap, c


def tip_rule(c, snap, edge_a, edge_b, pay_point_y=None):
    """Static tipping about the line edge_a - edge_b (ground points, world xy relative to the core): the payload at
    lateral reach R that makes the net moment about the edge zero, from every body mass of the compiled model."""
    M = c.model; d = mujoco.MjData(M); d.qpos[:] = snap[3]; mujoco.mj_forward(M, d)
    o_ = d.xpos[M.body('core/p0').id][:2]
    a = np.asarray(edge_a, float) + o_; e = np.asarray(edge_b, float) + o_ - a; e /= np.linalg.norm(e)
    n = np.array([-e[1], e[0]])
    if n @ (o_ - a) < 0:
        n = -n                                         # n points to the inside of the support
    rest = sum(M.body_mass[i] * float(n @ (d.xipos[i][:2] - a)) for i in range(1, M.nbody))
    s = M.site([M.site(i).name for i in range(M.nsite) if M.site(i).name.endswith('grip:x-') or M.site(i).name == 'a4:x-'][0]).id
    p = d.site_xpos[s] - TOOL_POINT['grip'] * d.site_xmat[s].reshape(3, 3)[:, 0]
    out = -float(n @ (p[:2] - a))
    return rest / out if out > 0 else float('inf'), rest


def geom_edges(kind):
    """Support edges on the +y side: wheel contact (tyre centre and outer rim) to the rear contact."""
    c = tip_scene(T1, kind, ARM3); M = c.model; d = mujoco.MjData(M); mujoco.mj_forward(M, d)
    o_ = d.xpos[M.body('core/p0').id]
    w = d.xpos[M.body('wl/p1').id] - o_
    rear = (d.xpos[M.body('cs/p0').id] - o_) if kind == 'W2' else (d.xpos[M.body('wl2/p1').id] - o_)
    return w[:2], rear[:2]


def e3_payload(kind, R_target):
    def f(o):
        # arm angle that puts the load point at R_target (rigid kinematics), then ramp the payload
        c = tip_scene(o, kind, ARM3); M = c.model; d = mujoco.MjData(M)
        s = M.site('a4:x-').id
        def reach(ph):
            c.set_q(d, 'a0', ph); mujoco.mj_forward(M, d)
            p = d.site_xpos[s] - TOOL_POINT['grip'] * d.site_xmat[s].reshape(3, 3)[:, 0]
            return abs(p[1] - d.xpos[M.body('core/p0').id][1])
        ph = bisect(lambda a: reach(a) < R_target, 0.0, np.pi / 2, 30)
        pay, R, snap, c = tip_run(o, kind, ph, pay_rate=0.05 if R_target < 0.5 else 0.03)
        w, rear = geom_edges(kind)
        info = dict(reach_at_tip=round(R, 3))
        if snap:
            info['rule_edge_wheel_to_rear_contact'] = round(float(tip_rule(c, snap, w + [0, 0.0285], rear if kind == 'W2' else rear + [0, 0.0285])[0]), 3)
            info['rule_edge_parallel_at_tyre_rim'] = round(float(tip_rule(c, snap, w + [0, 0.0285], w + [-1, 0.0285])[0]), 3)
            info['rule_edge_parallel_b_0.10'] = round(float(tip_rule(c, snap, (0, 0.10), (-1, 0.10))[0]), 3)
        return pay, info
    return f


row('tipping', 'E3', ('payload that tips the narrow base (2 wheels + caster) at the reach where T0 says 1 kg (0.371 m) [kg]', 1.0), e3_payload('W2', t0('E3', 'same, evaluator')[1]), 'kg',
    rule=lambda info: info.get('rule_edge_wheel_to_rear_contact'))


def e3_unloaded(o):
    pay, R, snap, c = tip_run(o, 'W2', 0.0, phi_rate=0.05)
    return (R if snap else float('inf')), 'reach of the gripper point when the base rolls 3 deg; inf = never tips (full reach %.3f m)' % 0.935


row('tipping', 'E3', 'unloaded arm tips narrow base', e3_unloaded, 'm')
skip('E3', 'reach where 1 kg tips', 'lumped-mass form of the row above (same rule, P3 lumps); covered by the E3 payload row')
skip('E3', 'outrigger payload', 'same rule with a wider edge; the edge rule is tested on two bases (E3 triangle, E4 rectangle)')
row('tipping', 'E4', ('payload that tips the 4-wheel base at 0.60 m side reach [kg] (T0 column = rule@sim, rectangle edge at the tyre rim)', float('nan')), e3_payload('W4', 0.60), 'kg',
    rule=lambda info: info.get('rule_edge_parallel_at_tyre_rim'))
skip('E4', 'outrigger half-width', 'lumped rule (E3 family); the simulated check of the same rule is the E4 4-wheel row')
skip('E4', 'counterweight', 'lumped rule (E3 family)')


def e11_slope(nb):
    def f(o):
        m = rover('W4'); chain('a', ['B400'] * nb + ['cam'], root='core', root_port='z+', m=m)
        c = build(Scene(m, poses={'core': ((0, 0, RH), I4)}, env=[env.Ground()], opts=o)); M = c.model; d = mujoco.MjData(M)
        drive(c, d, 0.0)
        b = M.body('core/p0').id
        run_steps(c, d, int(1.0 / o.dt))
        com = d.subtree_com[b].copy(); yw = abs(d.xpos[M.body('wl/p1').id][1] - d.xpos[b][1]) + 0.0285
        ycm = com[1] - d.xpos[b][1]
        rule_deg = float(np.degrees(np.arctan2(yw - abs(ycm), com[2])))
        a = 0.0
        while a < 60.0:
            a = 1.5 * (d.time - 1.0)                 # 1.5 deg/s: gravity rotated about x (side slope)
            M.opt.gravity[:] = (0, G * np.sin(np.radians(a)), -G * np.cos(np.radians(a)))
            mujoco.mj_step(M, d)
            if tilt_deg(d, b) > 3.0:
                break
        M.opt.gravity[:] = (0, 0, -G)
        return a, dict(rule_at_sim_deg=round(rule_deg, 2), com_height=round(float(com[2]), 4), half_width_tyre_rim=round(float(yw), 4), mass=round(float(M.body_subtreemass[b]), 2))
    return f


row('tipping', 'E11', 'static tip slope, 2-beam mast', e11_slope(2), 'deg', rule=lambda i: i['rule_at_sim_deg'])
row('tipping', 'E11', 'static tip slope, 4-beam mast', e11_slope(4), 'deg', rule=lambda i: i['rule_at_sim_deg'])
t20 = np.radians(20)
row('arm: face-limited', 'E11', 'bump force breaking 4-beam root', cap(['B400'] * 4 + ['cam'], direction=(-1, 0, 0), port='z+', gravity=(-G * np.sin(t20), 0, -G * np.cos(t20))), 'N')



def e9_course(o):
    c = build(Scene(rover('W4'), poses={'core': ((0, 0, RH), I4)}, env=[env.Ground()], opts=o)); d = mujoco.MjData(c.model)
    drive(c, d, 5.0)
    b = c.model.body('core/p0').id
    run_steps(c, d, int(3.0 / o.dt)); x0 = d.xpos[b][0]; run_steps(c, d, int(2.0 / o.dt))
    v = (d.xpos[b][0] - x0) / 2.0
    return 10.0 / v, f'top speed {v:.3f} m/s'


row('locomotion speed', 'E9', '10 m course wheels', e9_course, 's')


# ================================================================= winch (E18)
def winch_scene(o, mass, line=0.5):
    cat = {**catalog(), 'W': weight(mass)}
    m = Morph().add('core', 'core').add('b', 'B300', to=('core', 'x+', 'x-')).add('w', 'winch', to=('b', 'x+', 'x-'))
    m.add('load', 'W', to=('w', 'line', 'x-'))
    c = build(Scene(m, fixed={'core': ((0, 0, 3.0), I4)}, cat=cat, line0={'w': line}, opts=o))
    d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
    ops.hang_line(c, d, 'w')
    return c, d


def e18_speed(o):
    c, d = winch_scene(o, 5.0 - 0.05)
    run_steps(c, d, int(2.0 / o.dt)); c.ctrl(d, 'w', 0.1)
    run_steps(c, d, int(1.0 / o.dt)); L0 = c.line(d, 'w'); run_steps(c, d, int(1.0 / o.dt))
    return 1e3 * (L0 - c.line(d, 'w')), ''


def e18_moment(o):
    c, d = winch_scene(o, 5.0 - 0.05)
    run_steps(c, d, int(3.0 / o.dt))
    w = mate_wrenches(c, d)[(('b', 'x-'), ('core', 'x+'))]
    x = d.xpos[c.model.body('load/p0').id][0] - 0.05
    return float(face_loads(w)[4]), f'line hangs {x:.3f} m from the root face (T0 formula: 0.30 m, hook mass instead of the winch mass)'


def e18_stall(o):
    def lifts(mass):
        c, d = winch_scene(o, mass, line=1.0)
        run_steps(c, d, int(1.0 / o.dt)); c.ctrl(d, 'w', 0.5); L0 = c.line(d, 'w')
        run_steps(c, d, int(3.0 / o.dt))
        return c.line(d, 'w') < L0 - 0.002
    return bisect(lifts, 5.0, 60.0, 10), ''


row('winch', 'E18', 'winch line speed at 5 kg', e18_speed, 'mm/s')
row('winch', 'E18', 'root face moment, 5 kg under a 0.3 m jib', e18_moment, 'N m', rule=G * (5.0 * 0.40 + P.beam_m(0.3) * 0.15 + (catalog()['winch'].mass - 0.05) * 0.35))
row('winch', 'E18', ('winch stall hoist [kg] (T0 = catalogue peak line force 365 N / g)', 365.0 / G), e18_stall, 'kg')
skip('E18', 'winch hoist at the continuous rating', 'the catalogue gives the winch no thermal time constant; the simulator holds any load below stall indefinitely (monitor: line force vs 73 N)')
skip('E18', 'winch hoist for 20 s', 'same: no thermal state on the winch')
skip('E18', 'debris the winch drags', 'friction rule on the continuous line force; no thermal state on the winch')


# ================================================================= docking (E19)
def e19_work(o):
    import math
    worst_w, n = 0.0, 0
    for off, ang in (((0.0059, 0.0049, 0.0), 0.0), ((0.0059, 0.0034, 0.0034), math.radians(4.9)), ((0.0059, 0.0, 0.0049), math.radians(-4.9)),
                     ((0.0059, 0.0, -0.0049), math.radians(4.9)), ((0.003, 0.0, 0.0), 0.0)):
        m = Morph().add('core', 'core'); m, last = chain('b', ['B400', 'B400'], m=m)
        Lb = 0.2
        q = (math.cos(ang / 2), 0.0, math.sin(ang / 2), 0.0)
        pose = ((0.05 + Lb * math.cos(ang) + off[0], off[1], 1.0 - Lb * math.sin(ang) + off[2]), q)
        c = build(Scene(m, fixed={'core': ((0, 0, 1.0), I4)}, poses={'b0': pose}, opts=SimOptions(**{**o.__dict__, 'gravity': (0, 0, 0)})))
        d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
        L = Latch(c, 'core', 'x+', 'b0', 'x-')
        while L.step(d) not in ('seated', 'failed', 'out'):
            mujoco.mj_step(c.model, d)
        n += L.state == 'seated'
        worst_w = max(worst_w, L.work)
    return worst_w, f'{n}/5 start poses seated (four zone corners + a centred 3 mm gap); value = largest work metered'


row('docking', 'E19', 'draw-in work per latch', e19_work, 'J', note='T0 is the cap (35 N x 6 mm); the simulated latch must stay below it')
skip('E19', 'arm attach time', 'operation-time rule (servoing, retries); not a physics threshold. Latch capture + draw-in time is measured in e_connector')

skip('E19', 'drive-dock time', 'same')
skip('E10', 'peak W', 'no electrical model in the simulator (power routing 480 W per face is not modelled)')
skip('E10', 'JH count', 'same')
skip('E13', 'rigid pads', 'gripper pad contact / crush model not validated on v1 (S1 keeps the v0 finger model)')
skip('E13', 'soft pads', 'same')
skip('E15', 'crossings to pay off', 'operation-time rule; needs build-episode timings (not a physics threshold)')
skip('E15', 'deck span', 'geometric constant')
skip('E15', 'lip a wheel meets', 'geometric constant; the 8 mm lip is below every simulated wheel step limit (33 mm for 2 wheels + caster)')
skip('E14', 'JL-shoulder max reach placing L-lin', 'T0 = 0 (cannot be held at any reach); the simulated arm row for the J-H part at the shortest reach is the nearest check')
skip('E14', 'JL-shoulder max reach placing track', 'same')
