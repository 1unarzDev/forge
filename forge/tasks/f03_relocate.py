"""F3. Heavy-object relocation: move a box of mass M (friction mu_o on the floor) a distance D to a goal pose.

Friction pairs (V0-5, forge.sim.friction): the box declares mu_o, the floor declares nothing, so mu_o governs the
box-floor contact and also the pusher-box contact; the wheels' own 0.9 governs wheel-floor.

Implemented bodies / controllers: pushers (blade, bare base).  Present in the builder but without a reference
controller yet: passage walls (G6 150 N), anchor post (rated 400 N), hook point, fork under-clearance; winch drag,
wheelbarrow, inchworm and the two-base train are label-controller work."""
from __future__ import annotations
import math
import numpy as np
from forge.sim import env
from . import splits
from .core import make_task, yaw_of
from .common import robot, scene
from .guards import PushReport, BodyMotion, ForceAlarm, G
from .registry import Family, Ref, register
from .rig import Rig, CRUISE

T_H = 90.0


def ranges(subtype=None):
    return dict(M=('log', 2.0, 60.0), mu_o=('u', 0.15, 0.9), D=('log', 0.2, 8.0), size=('u', 0.2, 0.6),
                passage=('log', 0.03, 1.0), handle=('bool',), anchor=('bool',), under=('choice', [0.0, 0.05]),
                keep_level=('bool',), tol=('fix', 0.05))


def tier_floor(tier, t1_diagnostic=False):
    """Tier of a push / pull family build under D0020 (d): T2 unless a T1 diagnostic is asked for by name.  Returns (tier, waived)."""
    if tier in (None, 'T1') and not t1_diagnostic:
        return 'T2', False
    return (tier or 'T1'), bool(t1_diagnostic and (tier or 'T1') == 'T1')


def build(inst, body, tier=None, audit=True, t1_diagnostic=False):
    splits.require_open(inst)
    # D0020 (d), D0097: the guarded push / pull threshold of this family does not agree between T1 and T2 within 5 % (S3E REPORT
    # limitation 13: drawer 54 N at T1 against 84 N at T2), so the family is evaluated at T2.  A T1 build is refused unless the
    # caller waives the floor for a diagnostic (t1_diagnostic=True); the outcome then carries meta['tier_floor_waived'].
    tier, waived = tier_floor(tier, t1_diagnostic)
    p = inst.params
    s, M, mu, D = p.get('size', 0.3), p['M'], p['mu_o'], p['D']
    rb = robot(body)
    x_obj = rb['front'] + 0.05 + s / 2
    goal = np.array([x_obj + D, 0.0])
    box = env.Box('obj', (s, s, s), (x_obj, 0.0, s / 2 + 0.0005), M, mu=mu)
    envs = [env.Ground(), box]
    guards = [PushReport('obj', mu * M * G)]
    if p.get('keep_level'):
        guards.append(BodyMotion('object_level', 'obj', tilt=15.0))
    if p.get('passage') is not None and p.get('walls', False):
        half = (s + p['passage']) / 2 + 0.05
        for sg, n in ((1, 'wallL'), (-1, 'wallR')):
            envs.append(env.Wall(n, (x_obj + D / 2, sg * half, 0.25), (D + 2 * s + 1.0, 0.1, 0.5)))
        guards.append(ForceAlarm('G6_walls', ('wall',), 150.0))
    if p.get('anchor'):
        envs.append(env.Raw(world=f'<geom name="anchor" type="cylinder" pos="{goal[0] + 1.0} 0.8 0.25" size="0.03 0.25" rgba=".8 .2 .2 1"/>'))
        guards.append(ForceAlarm('anchor_rating', ('anchor',), 400.0))

    def success(task):
        b = task.body_id('obj')
        pos = task.d.xpos[b]
        R = task.d.xmat[b].reshape(3, 3)
        e = float(np.linalg.norm(pos[:2] - goal))
        yaw = abs(math.degrees(yaw_of(R)))
        tilt = math.degrees(math.acos(float(np.clip(R[2, 2], -1, 1))))
        return bool(e <= p.get('tol', 0.05) and yaw <= 10.0 and tilt <= 10.0), dict(err_m=round(e, 4), yaw_deg=round(yaw, 2), tilt_deg=round(tilt, 2))
    return make_task(inst, body, scene(rb, envs, tier), T_h=T_H, objects=['obj'], success=success, guards=guards,
                     audit=audit, meta=dict(goal=goal, size=s, tier_floor_waived=waived,
                                            resistance=dict(kind='force', value=mu * M * G, unit='N', source='floor friction mu_o M g of the box')))


PUSH = 0.05     # [m/s] one push speed for every body. At CRUISE (0.20 m/s) the contact is a ram: B4 + blade on 8 kg pitches
                # 30 deg in 0.6 s (G1) although the quasi-static push is within traction; at 0.05 m/s it pushes level.


def push(task):
    """Drive into the object at PUSH and push it along +x until its centre is at the goal, then stop and back off."""
    rig = Rig(task)
    gx = float(task.meta['goal'][0])
    rem = lambda: gx - float(task.pos('obj')[0]) - 0.004
    rig.drive_to(rem=rem, cruise=PUSH)
    rig.stop(0.3)
    x = rig.pose2('core')[0]
    rig.drive_to(x - 0.10, reverse=True)
    rig.stop(0.2)


REFS = [
    Ref('B4 + blade pushes 6 kg at mu 0.4 over 1 m', 'feasible', dict(M=6.0, mu_o=0.4, D=1.0, size=0.3), 'B4+blade',
        why='23.5 N against 51.9 N of traction'),
    Ref('bare B4 on 12 kg at mu 0.6', 'must_fail', dict(M=12.0, mu_o=0.6, D=1.0, size=0.3), 'B4',
        why='70.6 N against 51.9 N of traction (T0 must-fail; the V0-1/V0-2 exploit body)'),
]

FAMILY = register(Family(
    'F3', 'Heavy-object relocation', 'C', T_H, (), ranges, build, dict(default=push), REFS, tier='T2',
    guards_doc='G1; sustained-push report with the impulsive flag (mean push < 0.9 mu M g while advancing); object tilt <= 15 deg '
               '(keep-level instances); passage walls G6 150 N; anchor post 400 N'))
