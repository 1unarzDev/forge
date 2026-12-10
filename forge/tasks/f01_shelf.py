"""F1. Shelf pick and place: take an object from the lower shelf of a rack and set it at a goal pose on the upper
shelf (height h, recess d behind the shelf's front edge).  See pickplace.py for the rack and the controller."""
from __future__ import annotations
import numpy as np
from forge.sim import env
from . import splits
from .core import make_task
from .common import robot, scene
from .guards import ForceAlarm, BodyMotion, Crush
from .pickplace import rack, pick_place, success_at_goal, OBJ_H
from .registry import Family, Ref, register

T_H = 30.0
X_EDGE = 0.75


def ranges(subtype=None):
    return dict(h=('u', 0.2, 1.6), d=('u', 0.05, 0.60), m=('log', 0.1, 8.0), width=('u', 0.04, 0.10), undercut=('u', 0.0, 0.3),
                shelf_limit=('log', 50.0, 500.0), mu=('u', 0.3, 0.6), z_pick=('fix', 0.25))


def build(inst, body, tier=None, audit=True):
    splits.require_open(inst)
    p = inst.params
    h, d, m, wd = p['h'], p['d'], p['m'], p.get('width', 0.05)
    zp = p.get('z_pick', 0.25)
    rk, xu = rack(X_EDGE, zp, h, shelf_mu=p.get('mu', 0.5))
    x_obj = X_EDGE + 0.03
    goal = np.array([xu + d, 0.0, h + OBJ_H / 2])
    obj = env.Box('obj', (wd, wd, OBJ_H), (x_obj, 0.0, zp + OBJ_H / 2 + 0.0005), m, mu=p.get('mu', 0.5))
    rb = robot(body)
    released = lambda ep: True
    guards = [ForceAlarm('shelf_limit', ('shelf',), p.get('shelf_limit', 200.0)),
              Crush('obj', 200.0, name='object_peak_force')]
    task = make_task(inst, body, scene(rb, [env.Ground(), rk, obj], tier or 'T1'), T_h=T_H, objects=['obj'],
                     success=success_at_goal, guards=guards, audit=audit,
                     meta=dict(goal=goal, mass=m, width=wd, obj_mu=p.get('mu', 0.5), z_grasp=zp + OBJ_H / 2, z_release=h + OBJ_H / 2))
    # release speed < 0.05 m/s: armed from the moment the jaws are commanded open
    def opened(ep):
        c = ep.c
        g = next((u for u, t in c.scene.morph.units.items() if t in ('grip', 'gripS')), None)
        a = c.acts.get((g, 0), (None,))[0] if g else None
        return a is not None and ep.d.ctrl[a] * c.acts[(g, 0)][1] < 0 and ep.d.time > 2.0
    rel = BodyMotion('release_speed', 'obj', speed=0.05, when=opened)
    rel.rebind(task.ep)
    task.guards.insert(-1, rel); task.ep.hooks.insert(-1, rel)
    return task


ARM = 'hubtop:JH16-B300-JLb-grip'
REFS = [
    Ref('B4, J-H r16 arm on the rear hub: 0.4 kg from 0.25 m to a shelf at 0.45 m, recess 0.08 m', 'feasible',
        dict(h=0.45, d=0.08, m=0.4, width=0.05, shelf_limit=200.0, mu=0.5), 'B4+' + ARM),
    Ref('B2c with the same arm on its core, 1.4 kg', 'must_fail', dict(h=0.45, d=0.08, m=1.4, width=0.05, shelf_limit=200.0, mu=0.5),
        'B2c+top:JH16-B300-JLb-grip', why='strong joint on a narrow base (T0 must-fail; mass moved below the sealed 1.5-2.2 kg band)'),
]

FAMILY = register(Family(
    'F1', 'Shelf pick and place', 'A', T_H, (), ranges, build, dict(default=pick_place), REFS,
    guards_doc='G1; shelf contact force below the generated shelf limit (G6); object peak contact force < 200 N; release speed < 0.05 m/s'))
