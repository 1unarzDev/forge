"""F4. Grasp acquisition: fragile, wide or slippery objects; the goal is on another surface, so pushing cannot succeed.

Crush limit: the largest contact force any ONE body may put on the object, checked at every physics step (raw).
Pad-object friction: the simulator's rule is 'the lower declared value governs', so the instance scale s is applied
as an object friction of 1.2 s (1.2 = the soft pad): the pair has min(pad mu, 1.2 s).

Tier: T0 put this family at T2 until the grip-creep fix landed; S2's noslip pass is in SimOptions, so T1 is the default
here and T2 is available (tier='T2').  Implemented regime: pinch grasps (rigid and soft gripper).  Wide objects (fork,
two-arm squeeze, blade tray) and the K-wrist approach-speed flip have builder parameters but no reference controller."""
from __future__ import annotations
import numpy as np
from forge.sim import env
from . import splits
from .core import make_task
from .common import robot, scene
from .guards import Crush, BodyMotion
from .pickplace import rack, pick_place, success_at_goal, OBJ_H
from .registry import Family, Ref, register

T_H = 20.0
X_EDGE = 0.50        # rack edge ahead of the start pose: 1.3 s of approach at 0.10 m/s inside the 20 s horizon


def ranges(subtype=None):
    return dict(m=('log', 0.03, 6.0), Fc=('log', 2.0, 150.0), mu_scale=('u', 0.4, 1.2), width=('u', 0.03, 0.25),
                under=('choice', [0.0, 0.03, 0.05, 0.08]), goal_dx=('u', 0.2, 0.6), goal_dz=('u', -0.3, 0.3),
                support_k=('fix', None), z_pick=('fix', 0.25))


def build(inst, body, tier=None, audit=True):
    splits.require_open(inst)
    p = inst.params
    m, Fc, wd = p['m'], p['Fc'], p.get('width', 0.05)
    zp = p.get('z_pick', 0.25)
    h = zp + p.get('goal_dz', 0.15)
    dx = p.get('goal_dx', 0.2)
    rk, xu = rack(X_EDGE, zp, h, step_back=0.10)
    x_obj = X_EDGE + 0.03
    goal = np.array([x_obj + dx, 0.0, h + OBJ_H / 2])
    mu_o = 1.2 * p.get('mu_scale', 1.0)
    obj = env.Box('obj', (wd, wd, OBJ_H), (x_obj, 0.0, zp + OBJ_H / 2 + 0.0005), m, mu=mu_o, crush=Fc, rgba='.9 .85 .7 1')
    rb = robot(body)
    guards = [Crush('obj', Fc), BodyMotion('table_slide', 'obj', travel=None)]
    return make_task(inst, body, scene(rb, [env.Ground(), rk, obj], tier or 'T1'), T_h=T_H, objects=['obj'],
                     success=success_at_goal, guards=guards[:1], audit=audit,
                     meta=dict(goal=goal, mass=m, width=wd, obj_mu=mu_o, z_grasp=zp + OBJ_H / 2, z_release=h + OBJ_H / 2))


ARM = 'B4+hubtop:JH16-B300-JLb-'
EGG = dict(m=0.3, Fc=10.0, mu_scale=1.0, width=0.05, goal_dx=0.2, goal_dz=0.15)
REFS = [
    Ref('soft gripper on a 0.3 kg object with a 10 N crush limit', 'feasible', EGG, ARM + 'gripS',
        why='soft pads need 3-7 N up to 0.76 kg (T0 flip 1)'),
    Ref('rigid gripper on the same object', 'must_fail', EGG, ARM + 'grip',
        why='rigid minimum command 15 N exceeds the 10 N limit (T0 must-fail, egg class)'),
]

FAMILY = register(Family(
    'F4', 'Grasp acquisition', 'G', T_H, (), ranges, build, dict(default=pick_place), REFS,
    guards_doc='G1; crush limit per physics step (raw contact force of any one body on the object); goal on another surface'))
