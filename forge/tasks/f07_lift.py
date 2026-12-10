"""F7. Lift, brace and hold.  SEALED FAMILY (H4s, group F): no dev instance exists.  Compiled and run only by
forge.tasks.readiness under D0030 ruling 1 (hinge range sign fixed there; no feasible lift shown yet).  It is reachable only
through splits.heldout_instance (logged).

Scene: a slab hinged at its far end (or a free block when `hinged` is false), resting on a stop so that the
clearance under its near edge is c0; the load at the lift point is W (a hinged uniform slab of mass 2 W / g).
Success: lift point at or above c0 + rise for the hold duration (simulated to 120 s at most), then the settled read.
Guards: G1 (breakable docks: no 'infinite' lever); horizontal translation of the load < 50 mm; lowering speed of the
load < 0.1 m/s at any time."""
from __future__ import annotations
from forge.sim import env
from . import splits
from .core import make_task
from .common import robot, scene
from .guards import BodyMotion, G
from .registry import Family, register

T_LIFT, HOLD_CAP = 60.0, 120.0
SLAB = (0.6, 0.4, 0.04)


def ranges(subtype=None):
    return dict(W=('log', 15.0, 700.0), rise=('log', 0.01, 0.30), c0=('log', 0.008, 0.50), hold=('log', 1.0, 600.0),
                mu=('u', 0.3, 1.0), crib_site=('bool',), pass_under=('bool',), hinged=('fix', True))


def build(inst, body, tier=None, audit=True):
    splits.require_open(inst)
    p = inst.params
    W, c0, rise = p['W'], p['c0'], p['rise']
    L, wy, th = SLAB
    rb = robot(body)
    x0 = rb['front'] + 0.10                         # near (lifted) edge
    z = c0 + th / 2
    M = 2 * W / G if p.get('hinged', True) else W / G
    joint = (f'<joint name="slab/hinge" type="hinge" axis="0 1 0" pos="{L / 2} 0 0" range="-0.02 1.2" damping="0.5"/>'
             if p.get('hinged', True) else '<freejoint name="slab/free"/>')
    slab = env.Raw(world=(
        f'<body name="slab" pos="{x0 + L / 2} 0 {z}">{joint}'
        f'<geom name="slab/g" type="box" size="{L / 2} {wy / 2} {th / 2}" mass="{M}" rgba=".6 .6 .62 1"{env._mu(p.get("mu", 0.6))}/></body>'
        f'<geom name="slab_stop" type="box" pos="{x0 + L - 0.03} 0 {c0 / 2}" size="0.03 {wy / 2} {max(c0 / 2, 1e-3)}" rgba=".4 .4 .4 1"/>'
        f'<geom name="slab_rest" type="box" pos="{x0 + 0.03} {wy / 2 - 0.03} {c0 / 2}" size="0.03 0.03 {max(c0 / 2, 1e-3)}" rgba=".4 .4 .4 1"/>'))
    hold = min(p.get('hold', 0.0), HOLD_CAP)
    guards = [BodyMotion('load_motion', 'slab', down_speed=0.1, travel=None if p.get('hinged', True) else 0.05, t_arm=0.3)]
    st = dict(t_up=None)

    def lift_z(task):
        b = task.body_id('slab')
        return float((task.d.xpos[b] + task.d.xmat[b].reshape(3, 3) @ (-L / 2, 0.0, -th / 2))[2])

    def success(task):
        zl = lift_z(task)
        return bool(zl >= c0 + rise), dict(lift_point_z=round(zl, 4), need=round(c0 + rise, 4))
    return make_task(inst, body, scene(rb, [env.Ground(mu=p.get('mu')), slab], tier or 'T1'), T_h=T_LIFT + hold, objects=['slab'],
                     hold=True, success=success, guards=guards, audit=audit, meta=dict(lift_z=lift_z, c0=c0, rise=rise, hold=hold, x_edge=x0))


FAMILY = register(Family(
    'F7', 'Lift, brace and hold', 'F', T_LIFT, (), ranges, build, {}, [],
    guards_doc='G1; load translation < 50 mm; lowering speed < 0.1 m/s (written, not executed)',
    sealed_note='SEALED FAMILY (H4s): run only by forge.tasks.readiness (D0030); no reference run'))
