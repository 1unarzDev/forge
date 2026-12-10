"""F10. Precision insertion: put a square peg into a square hole in a fixture wall (hole axis horizontal).

Peg 30 x 30 x 160 mm, hole side = 30 mm + 2 x radial clearance, depth 40 mm.  The insertion force F_i is a Coulomb
plug that fills the hole and has to be pushed in by the peg (slide joint, no-creep impedance).  Guards: lateral
contact force on the hole walls below the generated jamming limit at every step (raw), which is also G6 on the hole.

NOT DONE, stated: (1) the chamfer is a parameter but is not in the geometry (box primitives); (2) T0 admits the
family only after a T2 probe reproduces the analytic wedging condition (Whitney) on three clearances - that probe
has not been written, so nothing here supports a precision claim; (3) vertical hole axis, fixture bracing and the
K-wrist / camera regimes have no reference controller.  T2 is the family's tier (T0); clearance floor 0.2 mm."""
from __future__ import annotations
import numpy as np
from forge.sim import env
from . import splits
from .core import make_task, Stop
from .common import robot, scene
from .guards import ForceAlarm
from .pickplace import tip_site, grip_command, PAD
from .registry import Family, Ref, register
from .rig import Rig

T_H = 30.0
PEG = (0.16, 0.03)       # length, side (the peg must stick out 40 mm + margin beyond the 45 mm pad tips)
X_F = 0.95               # mouth of the hole (near face of the fixture wall)
Z_STAND = 0.25
SHELF = 0.15


def ranges(subtype=None):
    return dict(clearance=('log', 0.2e-3, 6e-3), chamfer=('log', 0.1e-3, 3e-3), R=('u', 0.2, 0.9), Fi=('log', 2.0, 60.0),
                axis=('choice', ['horizontal', 'vertical']), height=('u', 0.2, 0.8), fixture=('bool',), depth=('u', 0.020, 0.060),
                jam=('log', 20.0, 100.0), mu=('u', 0.2, 0.6))


def build(inst, body, tier=None, audit=True):
    splits.require_open(inst)
    p = inst.params
    c, Fi, depth, mu = p['clearance'], p['Fi'], p.get('depth', 0.04), p.get('mu', 0.3)
    assert c >= 0.2e-3, 'clearances below 0.2 mm are out of scope (T0 F10)'
    zh = p.get('height', 0.33)
    L, s = PEG
    a = s / 2 + c                       # half side of the hole
    t = 0.06                            # wall thickness
    W = 0.12
    xc = X_F + t / 2
    fr = env._mu(mu)
    hole = ''.join(f'<geom name="hole{i}" type="box" pos="{xc} {y} {z}" size="{t / 2} {sy} {sz}" rgba=".4 .45 .5 1"{fr}/>'
                   for i, (y, z, sy, sz) in enumerate(((a + W / 2, zh, W / 2, a + W), (-a - W / 2, zh, W / 2, a + W),
                                                       (0, zh + a + W / 2, a, W / 2), (0, zh - a - W / 2, a, W / 2))))
    plug = (f'<body name="plug" pos="{X_F + 0.012} 0 {zh}"><joint name="plug/slide" type="slide" axis="1 0 0" range="0 {depth + 0.005}" '
            f'frictionloss="{Fi}" {env.STICK} damping="5"/><geom name="plug/g" type="box" size="0.01 {a - 0.0005} {a - 0.0005}" mass="0.05" '
            f'rgba=".8 .3 .3 1" friction="0.01 0.005 0.0001" priority="5000"/></body>')
    stand = (f'<geom name="stand" type="box" pos="{X_F - SHELF / 2} 0 {Z_STAND - 0.01}" size="{SHELF / 2} 0.011 0.01" rgba=".45 .5 .55 1"{env._mu(0.5)}/>'
             f'<geom name="stand_wall" type="box" pos="{xc} 0 {(zh - a - W) / 2}" size="{t / 2} {a + W} {(zh - a - W) / 2}" rgba=".4 .45 .5 1"/>')
    x_peg = X_F - SHELF + 0.09 - L / 2            # front 90 mm on the stand, rear 70 mm overhanging towards the robot
    peg = env.Box('peg', (L, s, s), (x_peg, 0.0, Z_STAND + s / 2 + 0.0005), p.get('m', 0.1), mu=0.5, rgba='.85 .6 .15 1')
    rb = robot(body)
    guards = [ForceAlarm('hole_lateral', ('hole',), p.get('jam', 50.0), axis=(1, 0, 0), lateral=True, raw=True)]

    def success(task):
        front = float(task.pos('peg')[0]) + L / 2
        q = float(task.d.qpos[task.c.model.joint('plug/slide').qposadr[0]])
        dz = float(task.pos('peg')[2] - zh)
        return bool(front - X_F >= 0.95 * depth), dict(depth_m=round(front - X_F, 4), need_m=round(0.95 * depth, 4), plug_m=round(q, 4), dz=round(dz, 4))
    return make_task(inst, body, scene(rb, [env.Ground(), env.Raw(world=hole + plug + stand), peg], tier or 'T2'), T_h=T_H,
                     objects=['peg'], joints=['plug/slide'], hold=True, success=success, guards=guards, audit=audit,
                     meta=dict(zh=zh, x_grasp=x_peg - L / 2 + 0.047, depth=depth, z_grasp=Z_STAND + s / 2, mass=p.get('m', 0.1),
                               resistance=dict(kind='force', value=float(Fi), unit='N', source='Coulomb insertion force F_i of the plug')))


def insert(task):
    """Grip the peg by its overhanging end, lift it to the hole axis (height loop closed on the peg itself), drive
    it in until the depth is reached, hold still."""
    rig = Rig(task)
    m = task.meta
    site, g = tip_site(task.c)
    lim = dict(task.c.spec(g).limits)
    zg = m['z_grasp']
    L = PEG[0]
    hold = lambda z: (lambda r: rig.arm.servo(site, z=z, pitch=0.0))
    rig.grip(g, -lim['grip_max'])
    q = rig.solve_forward(site, z=zg, pitch=0.0)
    if q is None:
        task.notes.append('no IK solution at the peg height'); raise Stop('controller')
    rig.arm.move(q, speed=0.8)
    rig.servo_to(site, T=2.0, z=zg, pitch=0.0)
    pad = lambda: float(rig.site(site)[0][0] + PAD)
    rig.drive_to(rem=lambda: m['x_grasp'] - pad(), cruise=0.10, tick=hold(zg))
    rig.stop(0.2)
    rig.close_on(g, PEG[1], lim['grip_max'], hold(zg))

    def on_axis(r):          # visual loop on the peg: move the tip by the peg's own height error
        ez = m['zh'] - float(task.pos('peg')[2])
        rig.arm.servo(site, z=float(rig.site(site)[0][2]) + ez, pitch=0.0)
    rig.run(3.0, on_axis, until=lambda r: abs(m['zh'] - float(task.pos('peg')[2])) < 0.0005)
    front = lambda: float(task.pos('peg')[0]) + L / 2
    rig.drive_to(rem=lambda: X_F - 0.015 - front(), cruise=0.12, tick=on_axis, taper=3.0)       # to 15 mm before the mouth
    rig.drive_to(rem=lambda: X_F + m['depth'] + 0.001 - front(), cruise=0.03, tick=on_axis, taper=3.0)
    rig.stop(0.5)


ARM = 'hubtop:JH16-B300-JLb-grip'
REFS = [
    Ref('B4 arm inserts a 30 mm peg, 2 mm clearance, 5 N (T1)', 'feasible', dict(clearance=2e-3, chamfer=1e-3, Fi=5.0, depth=0.04, jam=50.0), 'B4+' + ARM,
        tier='T1', why='shown at T1 only'),
    Ref('the same at T2, the tier T0 prescribes for this family', 'probe', dict(clearance=2e-3, chamfer=1e-3, Fi=5.0, depth=0.04, jam=50.0), 'B4+' + ARM,
        tier='T2', why='OPEN: at T2 the peg stops 1.3 mm inside the mouth with the base still pushing; not diagnosed'),
    Ref('soft gripper on a 20 N insertion (top of the open force range)', 'probe', dict(clearance=2e-3, chamfer=1e-3, Fi=20.0, depth=0.04, jam=50.0),
        'B4+hubtop:JH16-B300-JLb-gripS', tier='T1', why='looked for a failure by insertion force: none, B4 inserts 20 N with either gripper'),
    Ref('B2c arm on a 20 N insertion', 'must_fail', dict(clearance=2e-3, chamfer=1e-3, Fi=20.0, depth=0.04, jam=50.0), 'B2c+pktop:JH16-B300-JLb-grip',
        why='T0 names tip-back under the insertion force (7.6 N at 0.5 m); in simulation this body already tips forward under its own arm before it reaches the peg'),
]

FAMILY = register(Family(
    'F10', 'Precision insertion', 'B', T_H, (), ranges, build, dict(default=insert), REFS, tier='T2',
    guards_doc='G1; lateral contact force on the hole below the jamming limit at every step (raw; also G6 on the hole)',
    notes='chamfer not in the geometry; Whitney wedging admission probe not written; feasible reference passes at T1 and stalls at T2'))
