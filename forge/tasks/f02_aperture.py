"""F2. Aperture reach and retrieval: bring an object out of a cavity through an aperture in a wall.

The aperture starts at the floor (a floor object is dragged out over the sill-less opening).  The wall is three fixed
boxes with G6 at 50 N.  The object carries a staple handle (a bar on two posts) when `handle` is true; a hook engages
it by contact only.  Implemented body: straight probe (J-H outside, beams, hook).  Builder parameters without a
reference controller yet: lateral offset (inside bend joint), plinth, drive-in scout with a hook (a hook on the core
face sits below the handle), winch drag (the line cannot bear on the aperture edge: REPORT sim requests)."""
from __future__ import annotations
import numpy as np
from forge.sim import env
from . import splits
from .core import make_task, Stop
from .f03_relocate import tier_floor
from .common import robot, scene
from .guards import ForceAlarm, BodyMotion
from .registry import Family, Ref, register
from .rig import Rig
from .f06_mechanism import _tip

T_H = 45.0
X_WALL = 0.55         # near face of the wall
THICK = 0.05
OBJ = 0.10            # object edge


def ranges(subtype=None):
    return dict(w=('log', 0.09, 0.45), h_ap=('u', 0.12, 0.45), d=('u', 0.15, 0.90), s=('u', 0.0, 0.40), m=('log', 0.1, 12.0),
                plinth=('choice', [0.0, 0.1, 0.2, 0.3]), handle=('bool',), mu=('u', 0.2, 0.8))


def object_xml(x, m, mu, handle=True):
    bar = (f'<geom name="obj/bar" type="capsule" fromto="0 -0.04 {OBJ / 2 + 0.03} 0 0.04 {OBJ / 2 + 0.03}" size="0.008" mass="0.02" rgba=".8 .8 .8 1"/>'
           f'<geom type="capsule" fromto="0 -0.04 {OBJ / 2} 0 -0.04 {OBJ / 2 + 0.03}" size="0.006" mass="0.01" rgba=".8 .8 .8 1"/>'
           f'<geom type="capsule" fromto="0 0.04 {OBJ / 2} 0 0.04 {OBJ / 2 + 0.03}" size="0.006" mass="0.01" rgba=".8 .8 .8 1"/>') if handle else ''
    return env.Raw(world=(f'<body name="obj" pos="{x} 0 {OBJ / 2 + 0.0005}"><freejoint name="obj/free"/>'
                          f'<geom name="obj/g" type="box" size="{OBJ / 2} {OBJ / 2} {OBJ / 2}" mass="{m}" rgba=".85 .6 .15 1"{env._mu(mu)}/>'
                          f'{bar}</body>'))


def build(inst, body, tier=None, audit=True, t1_diagnostic=False):
    splits.require_open(inst)
    # D0020 (d), D0097: the guarded push / pull threshold of this family does not agree between T1 and T2 within 5 % (S3E REPORT
    # limitation 13: drawer 54 N at T1 against 84 N at T2), so the family is evaluated at T2.  A T1 build is refused unless the
    # caller waives the floor for a diagnostic (t1_diagnostic=True); the outcome then carries meta['tier_floor_waived'].
    tier, waived = tier_floor(tier, t1_diagnostic)
    p = inst.params
    w, ha, d = p['w'], p.get('h_ap', 0.30), p['d']
    xc = X_WALL + THICK / 2
    side = 1.0
    wall = ''.join(
        f'<geom name="apwall{i}" type="box" pos="{xc} {y} {z}" size="{THICK / 2} {sy} {sz}" rgba=".5 .5 .55 1"/>'
        for i, (y, z, sy, sz) in enumerate(((w / 2 + side / 2, 0.3, side / 2, 0.3), (-w / 2 - side / 2, 0.3, side / 2, 0.3),
                                            (0.0, (ha + 0.6) / 2, w / 2, (0.6 - ha) / 2))))
    x_obj = X_WALL + THICK + d
    rb = robot(body, x=-0.5)          # a long probe must be lowered before it reaches the wall
    zone = X_WALL - 0.10
    guards = [ForceAlarm('G6_aperture', ('apwall',), 50.0),
              BodyMotion('exit_speed', 'obj', speed=0.3, t_arm=0.3)]

    def success(task):
        x = float(task.pos('obj')[0])
        return bool(x <= zone), dict(obj_x=round(x, 3), zone_x=round(zone, 3))
    return make_task(inst, body, scene(rb, [env.Ground(), env.Raw(world=wall), object_xml(x_obj, p['m'], p.get('mu', 0.5), p.get('handle', True))],
                                       tier),
                     T_h=T_H, objects=['obj'], success=success, guards=guards, audit=audit,
                     meta=dict(bar_x=x_obj, bar_z=OBJ + 0.03, zone=zone, tier_floor_waived=waived,
                               resistance=dict(kind='force', value=p.get('mu', 0.5) * p['m'] * 9.81, unit='N', source='floor friction mu m g of the dragged object')))


def hook_out(task):
    """Probe in above the handle, drop the hook's tooth behind the bar, reverse until the object is in the delivery
    zone, lift the hook off and back away."""
    rig = Rig(task)
    m = task.meta
    site, hk = _tip(task, ('hook',))
    z_hi, z_lo = m['bar_z'] + 0.085, m['bar_z'] + 0.02
    at = lambda z: (lambda r: rig.arm.servo(site, z=z))
    q = rig.solve_forward(site, z=z_hi)
    if q is None:
        task.notes.append('no IK solution above the handle'); raise Stop('controller')
    rig.arm.move(q, speed=0.8)
    rig.servo_to(site, T=2.0, z=z_hi)
    tooth = lambda: float(rig.site(site)[0][0] + 0.052)
    rig.drive_to(rem=lambda: (m['bar_x'] + 0.03) - tooth(), cruise=0.10, tick=at(z_hi))
    rig.stop(0.2)
    rig.servo_to(site, T=2.0, z=z_lo)
    rig.drive_to(rem=lambda: float(task.pos('obj')[0]) - (m['zone'] - 0.05), reverse=True, cruise=0.10, tick=at(z_lo))
    rig.stop(0.3)
    rig.drive_to(rig.pose2('core')[0] + 0.012, cruise=0.05, tick=at(z_lo))
    rig.servo_to(site, T=2.0, z=z_hi)
    rig.drive_to(rig.pose2('core')[0] - 0.10, reverse=True, cruise=0.10, tick=at(z_hi))
    rig.stop(0.2)


def drive_in(task):
    """A body with no arm: drive at the object (the T0 'scout'); it is expected to meet the wall."""
    rig = Rig(task)
    rig.drive_to(task.meta['bar_x'] - 0.2, cruise=0.10)
    rig.stop(0.2)


PROBE = 'B4+hubtop:JH16-B300-B400-hook@2'
REFS = [
    Ref('straight probe hooks a 1 kg object 0.25 m inside a 0.15 m aperture', 'feasible',
        dict(w=0.15, h_ap=0.30, d=0.25, m=1.0, mu=0.3, handle=True), PROBE, why='0.10 m section through a 0.15 m slot; drag 3 N; mu 0.3 because a top handle tips the 0.10 m box when mu > 0.38'),
    Ref('bare B2c scout drives at the same 0.15 m aperture', 'must_fail', dict(w=0.15, h_ap=0.30, d=0.25, m=1.0, mu=0.3, handle=True),
        'B2c+hook', controller='drive_in', why='body 0.26 m wide: drive-in needs w >= 0.28 m (T0 flip 2); G6 forbids forcing it'),
]

FAMILY = register(Family(
    'F2', 'Aperture reach and retrieval', 'B', T_H, (), ranges, build, dict(default=hook_out, drive_in=drive_in), REFS, tier='T2',
    guards_doc='G1; G6 on the aperture walls at 50 N; object exit speed < 0.3 m/s; hook engages by contact'))
