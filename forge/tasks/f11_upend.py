"""F11. Upending a bulky object: rotate a box (base w along x, height H, depth `depth` along y) by 90 deg about its
far bottom edge so that it rests on the face that was turned away from the robot.

FINDING on the spec (reported in TK1): T0 flip 1 lets a base nose 'push at 0.15 m', the top of the core's front
face.  A flat pusher face stops pushing at its top as soon as the box starts to rotate: the box face leans away at
the top, and the contact moves to the pusher's LOWEST edge.  The effective push height of a flat tool is its bottom
edge (core nose 0.05 m, blade on a mast: blade centre - 0.075 m)."""
from __future__ import annotations
import math
import numpy as np
from forge.sim import env
from . import splits
from .core import make_task
from .common import robot, scene
from .guards import Guard, BodyMotion
from .registry import Family, Ref, register
from .rig import Rig

T_H = 30.0


def ranges(subtype=None):
    return dict(M=('log', 1.0, 40.0), w=('u', 0.15, 0.5), H=('u', 0.2, 0.9), mu_o=('u', 0.15, 0.9), backstop=('bool',),
                hook_point=('bool',), landing=('log', 20.0, 500.0), anchor=('bool',), depth=('fix', 0.12),
                allow_slide=('fix', False))


class PivotSlide(Guard):
    """The pivot edge (far bottom edge of the box) may not translate more than `limit` horizontally."""
    name = 'pivot_edge_slide'

    def __init__(self, obj, local, limit=0.10):
        super().__init__()
        self.obj, self.local, self.limit, self.p0 = obj, np.asarray(local, float), limit, None

    def rebind(self, ep):
        self.b = ep.c.model.body(self.obj).id

    def post(self, ep):
        p = ep.d.xpos[self.b] + ep.d.xmat[self.b].reshape(3, 3) @ self.local
        if self.p0 is None:
            self.p0 = p.copy()
        s = float(np.linalg.norm((p - self.p0)[:2]))
        self.peak('slide_m', s)
        if s > self.limit:
            self.trip(ep, 'slid', slide=s, limit=self.limit)


def build(inst, body, tier=None, audit=True):
    splits.require_open(inst)
    p = inst.params
    w, H, M, mu, dy = p['w'], p['H'], p['M'], p['mu_o'], p.get('depth', 0.12)
    rb = robot(body)
    x_obj = rb['front'] + 0.03 + w / 2
    box = env.Box('obj', (w, dy, H), (x_obj, 0.0, H / 2 + 0.0005), M, mu=mu)
    envs = [env.Ground(), box]
    if p.get('backstop'):
        envs.append(env.Wall('backstop', (x_obj + w / 2 + 0.011, 0.0, 0.01), (0.02, 0.6, 0.02)))
    guards = [BodyMotion('landing', 'obj', accel=p.get('landing', 500.0))]
    if not p.get('allow_slide') and not p.get('backstop'):
        guards.append(PivotSlide('obj', (w / 2, 0.0, -H / 2)))

    def success(task):
        R = task.d.xmat[task.body_id('obj')].reshape(3, 3)
        ang = math.degrees(math.acos(float(np.clip(-R[2, 0], -1, 1))))      # box +x axis against world -z
        return bool(ang <= 10.0), dict(face_err_deg=round(ang, 2), z=round(float(task.pos('obj')[2]), 3))
    return make_task(inst, body, scene(rb, envs, tier or 'T2'), T_h=T_H, objects=['obj'], success=success, guards=guards,
                     audit=audit, meta=dict(balance=math.atan2(w, H), w=w, H=H))


def tilt_of(task):
    R = task.d.xmat[task.body_id('obj')].reshape(3, 3)
    return math.acos(float(np.clip(R[2, 2], -1, 1)))


def push_over(task):
    """Push slowly until the box is past its balance point, stop, and back away while it falls."""
    rig = Rig(task)
    bal = task.meta['balance']
    rig.drive_to(rig.pose2('core')[0] + 1.5, cruise=0.05, until=lambda r: tilt_of(task) > bal + 0.06)
    rig.stop(0.1)
    rig.drive_to(rig.pose2('core')[0] - 0.15, reverse=True)
    rig.stop(0.2)


REFS = [
    Ref('B4 + blade on a mast (bottom edge 0.43 m) tips 2 kg, w 0.2, H 0.6, mu 0.6', 'feasible',
        dict(M=2.0, w=0.2, H=0.6, mu_o=0.6, landing=500.0), 'B4+hiblade', why='needs mu >= w / (2 h) = 0.24; tip-back limit 5.9 kg'),
    Ref('bare B4 nose on w 0.34, H 0.6, mu 0.6', 'must_fail', dict(M=2.0, w=0.34, H=0.6, mu_o=0.6, landing=500.0), 'B4',
        why='the box slides: a nose at 0.15 m needs mu >= 1.13 (T0 must-fail, width moved out of the sealed 0.26-0.32 band)'),
    Ref('B4 + blade on a mast, 10 kg, w 0.45: pusher tips back', 'must_fail', dict(M=10.0, w=0.45, H=0.6, mu_o=0.6, landing=500.0), 'B4+hiblade',
        why='tip-back: the push M g w / 2h at 0.43 m lifts the front axle and the pusher rotates to the 30 deg G1 limit'),
    Ref('B4 + blade on a mast, 10 kg, w 0.34', 'probe', dict(M=10.0, w=0.34, H=0.6, mu_o=0.6, landing=500.0), 'B4+hiblade',
        why='T0 names this a must-fail (pusher tips back: limit 2 m_r b / w = 3.5 kg). In simulation the front axle does lift (7 deg at 3 kg, 12 deg '
            'at 10-13 kg) but the pitch saturates and the box still tips: the T0 rule marks the onset of lift, not failure'),
]

FAMILY = register(Family(
    'F11', 'Upending a bulky object', 'C', T_H, (), ranges, build, dict(default=push_over), REFS, tier='T2',
    guards_doc='G1 on the pusher (tip-back); pivot-edge translation < 0.10 m; landing: low-passed (30 ms) object acceleration below the instance limit'))
