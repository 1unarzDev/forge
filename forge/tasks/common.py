"""Pieces shared by several families: robot placement, extents, a payload riding on the deck by contact."""
from __future__ import annotations
import numpy as np
import mujoco
from forge.sim.compile import Scene
from forge.sim import env
from forge.validate.contact import robot_geoms, lowest_point
from . import bodies
from .core import ctx, I4, opts_for


def robot(name, x=0.0, y=0.0, z_floor=0.0, yaw=0.0):
    """(morph, pose dict for Scene.poses, rest height of the core, front extent, rear extent) of a named body
    standing on a floor at z_floor with its core at (x, y)."""
    C = ctx()
    m = bodies.morph(name, C.cat)
    z = C.rest_z(m)
    front = C.front_x(m)
    c = _scratch(m)
    rear = lowest_point(c[0].model, c[1], robot_geoms(c[0]), axis=(-1, 0, 0))
    top = lowest_point(c[0].model, c[1], robot_geoms(c[0]), axis=(0, 0, 1)) - 1.0 + z
    q = (float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2)))
    return dict(morph=m, poses={'core': ((x, y, z + z_floor), q)}, z=z, front=front, rear=rear, top=top,
                mass=sum(C.cat[t].mass for t in m.units.values()))


_SCR = {}


def _scratch(m):
    from forge.sim.compile import build
    C = ctx()
    k = (m.signature(), id(C.cat))
    if k not in _SCR:
        c = build(Scene(m, poses={'core': ((0, 0, 1.0), I4)}, cat=C.cat))
        d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
        _SCR[k] = (c, d)
    return _SCR[k]


def extent(task, axis):
    """Largest extent of the robot's collision geometry along a world axis (support function) [m]."""
    return lowest_point(task.c.model, task.d, robot_geoms(task.c), axis=axis)


def scene(rb, envs, tier='T1', contact_tc=None, **kw):
    from dataclasses import replace
    o = opts_for(tier)
    if contact_tc is not None:
        o = replace(o, contact_tc=contact_tc)
    return Scene(rb['morph'], poses=rb['poses'], env=list(envs), opts=o, cat=ctx().cat, **kw)


def deck_payload(rb, mass, com_z=0.05, name='load', mu=0.6, size=(0.09, 0.09)):
    """A box resting on the deck (top of the core and of the modules behind it) by contact only: no weld, no
    constraint.  Its height is 2 x com_z, so its CoM sits com_z above the deck.  Returns the env.Box (None if 0)."""
    if mass <= 0:
        return None
    (x, y, z), _ = rb['poses']['core']
    deck = z + 0.05
    return env.Box(name, (size[0], size[1], 2 * com_z), (x - 0.05, y, deck + com_z + 0.0005), mass, mu=mu, rgba='.3 .5 .8 1')
