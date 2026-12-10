"""F12. Hoist and lower on a line.  SEALED FAMILY (H4s, group F): no dev instance exists.  Compiled and run
only by forge.tasks.readiness under D0030 ruling 1 (idle scenes and a bare body; no hoist: see KNOWN SIM LIMIT).
Crane flip (D0029, A3 recalibration): a ballasted B4 crane holds 3.3 kg, not the 5 kg of the T0 text.  It is reachable only
through splits.heldout_instance (logged).

Scene: the robot stands on a deck whose edge is at x = EDGE; beyond it the floor is H lower (H < 0: a pit, the load
starts at the bottom and the goal is the deck) or the load starts on the deck side and the goal is a ledge H higher.
The load carries a staple handle as hook eye; an optional overhead bar (rated 400 N, G6) spans the edge.
KNOWN SIM LIMIT: the winch line is a straight tendon and the episode loop cuts the winch when anything crosses it
(event line_blocked), so a line bearing on the bar or on the edge cannot be simulated today (REPORT, sim requests).
Guards: load speed < 0.3 m/s at any time; set-down acceleration under the instance limit; swing < 15 deg; G6 400 N
on bar and edge; the hook must engage by contact."""
from __future__ import annotations
import numpy as np
from forge.sim import env
from . import splits
from .core import make_task
from .common import robot, scene
from .guards import BodyMotion, ForceAlarm
from .registry import Family, register

T_H = 60.0
EDGE = 0.45


def ranges(subtype=None):
    return dict(H=('u', -2.5, 2.5), m=('log', 0.2, 24.0), overhang=('u', 0.1, 0.5), bar=('bool',), hookable=('bool',),
                set_down=('log', 20.0, 500.0), anchor=('bool',))


def build(inst, body, tier=None, audit=True):
    splits.require_open(inst)
    from .f02_aperture import object_xml, OBJ
    p = inst.params
    H, m, x = p['H'], p['m'], p.get('overhang', 0.3)
    deck_z = max(-H, 0.0)                        # the robot's deck is the high side for a pit
    rb = robot(body, z_floor=deck_z)
    w = (f'<geom name="edge_deck" type="box" pos="{EDGE - 2.0} 0 {deck_z / 2}" size="2.0 1 {max(deck_z / 2, 1e-3)}" material="grid"/>'
         f'<geom name="floor_lo" type="plane" pos="0 0 0" size="20 20 .1" rgba=".3 .3 .3 1"/>')
    if H > 0:
        w += f'<geom name="ledge" type="box" pos="{EDGE + x + 0.2} 0 {H / 2}" size="0.2 0.4 {H / 2}" rgba=".45 .5 .55 1"/>'
    if p.get('bar'):
        w += (f'<geom name="bar" type="capsule" fromto="{EDGE + x} -0.5 {max(H, 0) + deck_z + 0.8} {EDGE + x} 0.5 {max(H, 0) + deck_z + 0.8}" '
              f'size="0.015" rgba=".8 .2 .2 1"{env._mu(0.2)}/>')
    start_z = 0.0 if H < 0 else deck_z
    load = object_xml(EDGE + x if H < 0 else EDGE - 0.15, m, 0.5, p.get('hookable', True))
    load = env.Raw(world=load.world.replace(f'{OBJ / 2 + 0.0005}">', f'{start_z + OBJ / 2 + 0.0005}">', 1))
    goal = np.array([EDGE - 0.15, 0.0, deck_z + OBJ / 2]) if H < 0 else np.array([EDGE + x + 0.2, 0.0, H + OBJ / 2])
    guards = [BodyMotion('load_motion', 'obj', speed=0.3, accel=p.get('set_down', 500.0), tilt=15.0, t_arm=0.3),
              ForceAlarm('G6_bar_edge', ('bar', 'edge_deck'), 400.0)]

    def success(task):
        e = float(np.linalg.norm(task.pos('obj') - goal))
        return bool(e <= 0.05), dict(err_m=round(e, 4))
    return make_task(inst, body, scene(rb, [env.Raw(world=w), load], tier or 'T1'), T_h=T_H, objects=['obj'], success=success,
                     guards=guards, audit=audit, meta=dict(goal=goal))


FAMILY = register(Family(
    'F12', 'Hoist and lower on a line', 'F', T_H, (), ranges, build, {}, [],
    guards_doc='load speed < 0.3 m/s; set-down limit; swing < 15 deg; bar and edge G6 400 N (written, not executed)',
    sealed_note='SEALED FAMILY (H4s): run only by forge.tasks.readiness (D0030); no reference run'))
