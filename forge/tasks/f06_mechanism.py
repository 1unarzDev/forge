"""F6. Mechanism operation: valve, drawer (door is a sealed subtype, H4t: its builder branch is written, never run).

Mechanism parameters (T0 F6 table; D0020 c; D0021: every assumed value carries a +-50 % sensitivity sweep):
  valve   Coulomb torque = instance; viscous damping 0.2 N m s/rad  [A] ASSUMED, unverified (T0 range 0.05-0.5);
          rotating inertia 0.01 kg m2 [I]; handwheel modelled as a T-bar with a 50 mm square grip block on the stem
          (MODELLING CHOICE of this builder: the catalogue gripper needs flats to carry torque by pad pressure).
  drawer  Coulomb pull force = instance; viscous damping 10 N s/m [A] ASSUMED, unverified (T0 range 5-20);
          D-handle pull bar (forge.sim.env.Drawer).
  door    EN 1154 closer sizes 1-4 (closing / opening moments [R2, V2]); spring shape linear [A] ASSUMED; closer
          damping from the ADA 5 s rule [D, R1]; leaf 25 kg x 0.85 m; hinge friction 0.5-3 N m; forge.sim.env.Door.en1154.
ASSUMED = dict below; flips / sensitivity code reads it."""
from __future__ import annotations
import math
import numpy as np
from forge.sim import env
from . import splits
from .core import make_task, Stop
from .common import robot, scene
from .guards import ForceAlarm
from .f03_relocate import tier_floor
from .registry import Family, Ref, register
from .rig import Rig

T_H = dict(valve=120.0, door=30.0, drawer=30.0)
ASSUMED = dict(valve_damping=(0.2, 'N m s/rad', 'T0 [A] unverified, range 0.05-0.5'),
               valve_inertia=(0.01, 'kg m2', 'T0 [I]'),
               drawer_damping=(10.0, 'N s/m', 'T0 [A] unverified, range 5-20'),
               closer_spring_shape=('linear 0 -> 60 deg to 0.9 x opening maximum', '', 'T0 [A]'),
               latch=('lever 1-3 N m, 45 deg', '', 'T0 [A]; not modelled'))
CITED = dict(closer_moments='EN 1154 sizes 1-4: 9/13/18/26 N m closing, 26/36/47/62 N m opening [R2, V2]',
             closer_damping='ADA 404.2.8.1: 90 -> 12 deg in >= 5 s, c = closing moment / (78 deg / 5 s) [R1, V]',
             leaf='11-16 kg hollow, 27-36 kg solid [R13]', valve_ceiling='API 6D 360 N rim force [R4, V]',
             drawer_force='ADA 309.4 <= 22.2 N [R12, V]')
BLOCK = 0.05          # grip block across flats [m]


def ranges(subtype):
    if subtype == 'valve':
        return dict(tau=('log', 0.5, 35.0), turns=('log', 0.25, 8.0), radius=('u', 0.05, 0.20), axis=('choice', ['x', 'z']),
                    height=('u', 0.15, 1.2), floor_radius=('u', 0.3, 1.5), anchor=('bool',))
    if subtype == 'drawer':
        return dict(force=('log', 5.0, 60.0), travel=('u', 0.30, 0.45), mass=('log', 2.0, 20.0), height=('u', 0.1, 0.8))
    if subtype == 'door':
        # closer: EN 1154 sizes 1-4 only.  D0020 (c): every F6 door carries a closer spring.  The range held 0 (no closer)
        # until D0080; a closer-less leaf coasts past the mechanism-hit guard on any bump (probe mechanism_hit) and no
        # latch is modelled, so it is not a sampled instance.  A hand-written instance may still ask for closer=0.
        return dict(side=('choice', ['push', 'pull']), closer=('choice', [1, 2, 3, 4]), hinge=('u', 0.5, 3.0),
                    latched=('bool',), width=('u', 0.75, 0.95), mass=('u', 11.0, 36.0), need=('choice', ['open80', 'through', 'N_through']))
    raise ValueError(subtype)


def valve_xml(name, pos, torque, radius, target, damping, inertia):
    """Horizontal-axis valve (stem along world x, operated from -x): T-bar hand wheel of the given radius plus a square
    grip block on the stem towards the operator."""
    x, y, z = pos
    i_geom = 0.5 * 0.2 * 0.02 ** 2 + 0.2 * (2 * radius) ** 2 / 12 + 0.15 * BLOCK ** 2 / 6
    arm = max(inertia - i_geom, 1e-3)
    lim = abs(target) + math.pi
    return env.Raw(world=(
        f'<body name="{name}" pos="{x} {y} {z}" quat="0.7071068 0 0.7071068 0">'
        f'<joint name="{name}/stem" type="hinge" axis="0 0 1" frictionloss="{torque}" {env.STICK} damping="{damping}" '
        f'armature="{arm:.6g}" range="{-lim} {lim}"/>'
        f'<geom name="{name}/hub" type="cylinder" size="0.02 0.015" mass="0.2" rgba=".7 .1 .1 1"/>'
        f'<geom name="{name}/bar" type="capsule" fromto="0 {-radius} 0 0 {radius} 0" size="0.012" mass="0.2" rgba=".7 .1 .1 1"{env._mu(0.6)}/>'
        f'<geom name="{name}/block" type="box" pos="0 0 -0.07" size="{BLOCK / 2} {BLOCK / 2} 0.04" mass="0.15" rgba=".8 .2 .2 1"{env._mu(0.6)}/>'
        f'</body>'
        f'<geom name="{name}_mount" type="box" pos="{x + 0.04} {y} {z / 2}" size="0.02 0.05 {z / 2}" rgba=".3 .3 .3 1"/>'),
        sensor=f'<jointpos name="{name}/angle" joint="{name}/stem"/>')


def door_resistance(size, hinge, deg=80.0):
    """Largest resisting moment [N m] of an F6 door up to `deg` of opening: Coulomb hinge friction plus the closer (EN 1154
    size 1-4, env.Door.en1154's linear shape); size 0 = no closer.  The declared resistance of the door subtype."""
    if not size:
        return float(hinge)
    m0, m60 = env.EN1154[int(size)]
    return float(hinge + m0 + (0.9 * m60 - m0) / math.radians(60.0) * math.radians(deg))


def build(inst, body, tier=None, audit=True, damping_scale=1.0, t1_diagnostic=False):
    splits.require_open(inst)
    p, kind = inst.params, inst.subtype
    rb = robot(body)
    if kind == 'valve':
        target = 2 * math.pi * p['turns']
        z = p.get('height', 0.25)
        xv = 0.80
        ob = valve_xml('valve', (xv, 0.0, z), p['tau'], p.get('radius', 0.10), target, ASSUMED['valve_damping'][0] * damping_scale,
                       ASSUMED['valve_inertia'][0])
        guards = [ForceAlarm('mount_400N', ('valve',), 400.0)]

        def success(task):
            q = float(task.d.sensor('valve/angle').data[0])
            e = math.degrees(abs(abs(q) - target))
            return bool(e <= 10.0), dict(angle_deg=round(math.degrees(q), 1), target_deg=round(math.degrees(target), 1), err_deg=round(e, 2))
        return make_task(inst, body, scene(rb, [env.Ground(), ob], tier or 'T1'), T_h=T_H[kind], joints=['valve/stem'],
                         success=success, guards=guards, audit=audit, meta=dict(target=target, block_x=xv - 0.07, z=z, tau=p['tau']))
    if kind == 'drawer':
        zb = p.get('height', 0.20)
        xd = 0.90
        travel = p.get('travel', 0.30)
        ob = env.Drawer('drawer', (xd, 0.0, zb), force=p['force'], travel=travel + 0.05, mass=p.get('mass', 2.0),
                        damping=ASSUMED['drawer_damping'][0] * damping_scale)
        guards = [ForceAlarm('mount_400N', ('drawer',), 400.0)]

        def success(task):
            q = float(task.d.sensor('drawer/pos').data[0])
            return bool(abs(q - travel) <= 0.010), dict(travel_m=round(q, 4), target_m=travel)
        # D0020 (d), D0097: the guarded push / pull threshold of this family does not agree between T1 and T2 within 5 % (S3E REPORT
        # limitation 13: drawer 54 N at T1 against 84 N at T2), so the family is evaluated at T2.  A T1 build is refused unless the
        # caller waives the floor for a diagnostic (t1_diagnostic=True); the outcome then carries meta['tier_floor_waived'].
        tier, waived = tier_floor(tier, t1_diagnostic)
        return make_task(inst, body, scene(rb, [env.Ground(), ob], tier), T_h=T_H[kind], joints=['drawer/slide'],
                         success=success, guards=guards, audit=audit,
                         meta=dict(bar_x=xd - 0.06, bar_z=zb, travel=travel, tier_floor_waived=waived,
                                   resistance=dict(kind='force', value=float(p['force']), unit='N', source='Coulomb friction of the drawer slide (viscous damping not included)')))
    if kind == 'door':            # sealed subtype (H4t): reached only through heldout_instance; never executed in TK1
        size = int(p.get('closer', 0))
        x0 = rb['front'] + 0.375
        kw = dict(width=p.get('width', 0.85), mass=p.get('mass', 25.0), torque=p.get('hinge', 2.0), height=1.0)
        ob = env.Door.en1154('door', (x0, -kw['width'] / 2 - 0.1, 0.01), size, **kw) if size else env.Door('door', (x0, -kw['width'] / 2 - 0.1, 0.01), damping=0.5, **kw)
        guards = [ForceAlarm('mount_400N', ('door/',), 400.0, by='robot')]   # readiness probe: leaf-on-post contact read 650 N by itself

        def success(task):
            q = math.degrees(float(task.d.sensor('door/angle').data[0]))
            if p.get('need', 'open80') == 'open80':
                return bool(q >= 80.0), dict(angle_deg=round(q, 1))
            from .common import extent
            back = -extent(task, (-1, 0, 0))
            return bool(back >= x0 + 0.1), dict(angle_deg=round(q, 1), rear_x=round(float(back), 3))
        task = make_task(inst, body, scene(rb, [env.Ground(), ob], tier or 'T2'), T_h=T_H[kind], joints=['door/hinge'],
                         hold=bool(size), success=success, guards=guards, audit=audit,
                         meta=dict(x_door=x0, resistance=dict(kind='moment', value=door_resistance(size, kw['torque']), unit='N m', arm_max=kw['width'],
                                                              source='hinge friction + EN 1154 closer moment at 80 deg (viscous damping not included)')))
        # env.Door defect (TK1c): the post cylinder overlaps the swept volume of the leaf's hinge-side edge and stops
        # every door at 43.6 deg.  Until env.Door is fixed the post's contact is switched off through the sanctioned
        # Episode.set_contact (logged as an override); the post is 0.4 m outside the robot's lane.
        task.ep.set_contact(['door/post'], False, by='F6 door: post blocks its own leaf at 43.6 deg')
        return task
    raise ValueError(kind)


def _tip(task, types):
    c = task.c
    tool = next(u for u, t in c.scene.morph.units.items() if t in types)
    mate = next(m for m in c.scene.morph.mates if tool in (m.a, m.b) and (m.pa if m.a == tool else m.pb) == 'x-')
    other, port = (mate.b, mate.pb) if mate.a == tool else (mate.a, mate.pa)
    return f'{other}:{port}', tool


def turn_valve(task):
    """Lay the arm level at the stem height, drive the open gripper onto the grip block, clamp at full force, turn
    the twist wrist at 1 rad/s to the target angle, let go and back away."""
    rig = Rig(task)
    m = task.meta
    site, g = _tip(task, ('grip', 'gripS'))
    tw = next(u for u, t in task.c.scene.morph.units.items() if t == 'JLt')
    lim = dict(task.c.spec(g).limits)
    q = rig.solve_forward(site, z=m['z'], pitch=0.0)
    if q is None:
        task.notes.append('no IK solution at the stem height'); raise Stop('controller')
    rig.arm.move(q, speed=0.8)
    hold = lambda r: rig.arm.servo(site, z=m['z'], pitch=0.0)
    rig.servo_to(site, T=2.0, z=m['z'], pitch=0.0)
    pad = lambda: float(rig.site(site)[0][0] + 0.105)
    rig.drive_to(rem=lambda: m['block_x'] - pad(), cruise=0.10, tick=hold)
    rig.stop(0.2)
    rig.close_on(g, BLOCK, lim['grip_max'], hold)
    sg = 1.0
    t0, T = task.t, m['target'] / 1.0
    read = lambda: abs(float(task.d.sensor('valve/angle').data[0]))

    def turn(r):
        rig.set_joint(tw, sg * min(m['target'] + 0.05, 1.0 * (task.t - t0)))
        hold(r)
    rig.run(T + 3.0, turn, until=lambda r: read() >= m['target'] - 0.01)
    rig.grip(g, -lim['grip_max'])
    rig.run(0.8, hold)
    rig.drive_to(rig.pose2('core')[0] - 0.12, reverse=True, cruise=0.10, tick=hold)
    rig.stop(0.2)


def pull_drawer(task):
    """Hold the hook above the pull bar, drive in until the tooth is between bar and drawer front, lower it, reverse
    until the drawer is at its target travel, lift the hook out."""
    rig = Rig(task)
    m = task.meta
    site, hk = _tip(task, ('hook',))
    z_hi, z_lo = m['bar_z'] + 0.085, m['bar_z'] + 0.025
    def at(z):
        return lambda r: rig.arm.servo(site, z=z)
    q = rig.solve_forward(site, z=z_hi)
    if q is None:
        task.notes.append('no IK solution above the pull bar'); raise Stop('controller')
    rig.arm.move(q, speed=0.8)
    rig.servo_to(site, T=2.0, z=z_hi)
    tooth = lambda: float(rig.site(site)[0][0] + 0.052)
    read = lambda: float(task.d.sensor('drawer/pos').data[0])
    rig.drive_to(rem=lambda: (m['bar_x'] + 0.028) - tooth(), cruise=0.10, tick=at(z_hi))
    rig.stop(0.2)
    rig.servo_to(site, T=2.0, z=z_lo)
    rig.drive_to(rem=lambda: m['travel'] - read() - 0.002, reverse=True, cruise=0.10, tick=at(z_lo))
    rig.stop(0.3)
    x = rig.pose2('core')[0]
    rig.drive_to(x + 0.012, cruise=0.05, tick=at(z_lo))       # slacken the hook before lifting it out
    rig.stop(0.1)
    rig.servo_to(site, T=2.0, z=z_hi)
    rig.stop(0.2)


WRIST = 'B4+hubtop:JH16-B300-JLt-grip'
REFS = [
    Ref('twist wrist + gripper turns a 3 N m valve one turn', 'feasible', dict(tau=3.0, turns=1.0, radius=0.10, height=0.25), WRIST, 'valve',
        'valve', why='J-L twist continuous to 2.12 N m, 138 s allowed at 3 N m; base reacts 5.2 N m (T0 flips 1-2)'),
    Ref('the same body on a 7 N m valve, 5 turns', 'must_fail', dict(tau=7.0, turns=5.0, radius=0.10, height=0.25), WRIST, 'valve',
        'valve', why='T0 flip 1: 7 N m x 5 turns is past the wrist thermal line (3.5 turns), and past the 5.2 N m base reaction'),
    Ref('B4 + hook arm opens a 10 N drawer by 0.30 m', 'feasible', dict(force=10.0, travel=0.30, mass=2.0, height=0.20),
        'B4+hubtop:JH16-B300-hook@2', 'drawer', 'drawer', why='10 N against 52 N of traction'),
    Ref('B2c + hook arm on a 27 N drawer', 'must_fail', dict(force=27.0, travel=0.30, mass=2.0, height=0.20),
        'B2c+pktop:JH16-B300-hook@2', 'drawer', 'drawer', why='27 N against 24 N of traction (T0 flip 6: pull force crossing 24 N flips the base)'),
    Ref('B4 + hook arm on the 27 N drawer', 'feasible', dict(force=27.0, travel=0.30, mass=2.0, height=0.20),
        'B4+hubtop:JH16-B300-hook@2', 'drawer', 'drawer', why='the other side of the 24 N base flip'),
]

FAMILY = register(Family(
    'F6', 'Mechanism operation', 'E', T_H, ('valve', 'door', 'drawer'), ranges, build,
    dict(valve=turn_valve, drawer=pull_drawer), REFS,
    guards_doc='G1; mechanism mount force < 400 N; settled read 2 s after contact ends (hold for closers); Coulomb joints with the no-creep impedance',
    sealed_note='door subtype sealed (H4t): run only by forge.tasks.readiness (D0030)'))
