"""F13. Shuttle run (provisional family, D0021): carry a payload that rides on the deck by contact over a distance D,
optionally over a sill and between aisle walls.

Implemented: straight runs (turns = 0), one item, sill, aisle walls with G6.  Not yet scripted: turns, lateral
docking, trailers, several items (label-controller item).  D0024: the spot-turn flip does not exist in the analytic
tier; the D0021 kill test (does any embodiment flip appear in simulation?) is run on the payload axis at a fixed sill
(flips.py)."""
from __future__ import annotations
import numpy as np
from forge.sim import env
from . import splits
from .core import make_task
from .common import robot, scene, extent, deck_payload
from .guards import BodyMotion, ForceAlarm
from .registry import Family, Ref, register
from .rig import Rig

T_H = 240.0
SILL_LEN = 0.04        # m along the travel direction (a door threshold strip)


def ranges(subtype=None):
    return dict(D=('log', 5.0, 60.0), payload=('u', 0.0, 15.0), payload_z=('u', 0.05, 0.40), items=('int', 1, 6),
                turns=('u', 0.0, 8.0), aisle=('log', 0.30, 1.5), lateral=('bool',), sill=('u', 0.0, 0.040), mu=('u', 0.4, 1.0))


def build(inst, body, tier=None, policy='crawl', contact_tc=None, audit=True, walls=False):
    splits.require_open(inst)
    p = inst.params
    D, mu, sill = p['D'], p.get('mu'), p.get('sill', 0.0)
    rb = robot(body)
    envs = [env.Ground(mu=mu)]
    edges = []
    xs = min(1.0, D / 2)
    if sill > 0:
        envs.append(env.Raw(world=f'<geom name="sill" type="box" pos="{xs + SILL_LEN / 2} 0 {sill / 2}" '
                                  f'size="{SILL_LEN / 2} 2 {sill / 2}" rgba=".6 .55 .5 1"{env._mu(mu)}/>'))
        edges = [xs, xs + SILL_LEN]
    guards, objects = [], ['core/p0']
    load = deck_payload(rb, p.get('payload', 0.0), p.get('payload_z', 0.05))
    if load is not None:
        envs.append(load); objects.append('load')
        guards.append(BodyMotion('payload_tilt', 'load', tilt=20.0))
    if walls:
        half = p.get('aisle', 1.0) / 2 + 0.05
        for sg, n in ((1, 'aisleL'), (-1, 'aisleR')):
            envs.append(env.Wall(n, (D / 2, sg * half, 0.15), (D + 2.0, 0.1, 0.3)))
        guards.append(ForceAlarm('G6_aisle', ('aisle',), 100.0))

    def success(task):
        back = -extent(task, (-1, 0, 0))
        det = dict(rear_x=round(float(back), 3), zone_x=D)
        ok = back >= D
        if load is not None:
            rel = task.pos('load') - task.pos('core/p0')
            on = rel[2] > 0.03 and abs(rel[0] + 0.05) < 0.15 and abs(rel[1]) < 0.10
            det.update(load_on_deck=bool(on), load_shift_m=round(float(np.hypot(rel[0] + 0.05, rel[1])), 3)); ok = ok and on
        return bool(ok), det
    return make_task(inst, body, scene(rb, envs, tier or 'T1', contact_tc), T_h=T_H, objects=objects, hold=True,
                     success=success, guards=guards, audit=audit, meta=dict(edges=edges, D=D, rear=rb['rear'], policy=policy))


def shuttle(task):
    rig = Rig(task)
    m = task.meta
    rig.drive_to(m['D'] + m['rear'] + 0.10, edges=m['edges'], policy=m['policy'], ramp=0.3)
    rig.stop(0.3)


REFS = [
    Ref('B2c carries 3 kg over 5 m of flat floor', 'feasible', dict(D=5.0, payload=3.0, payload_z=0.05, sill=0.0, mu=0.9), 'B2c'),
    Ref('B4 carries 8 kg over a 24 mm sill', 'feasible', dict(D=5.0, payload=8.0, payload_z=0.05, sill=0.024, mu=0.9), 'B4',
        why='4WD keeps 25-29 mm loaded (T0 F13 flip 1)'),
    Ref('B2c with 8 kg over a 24 mm sill', 'must_fail', dict(D=5.0, payload=8.0, payload_z=0.05, sill=0.024, mu=0.9), 'B2c',
        why='loaded caster limit 4 mm (T0 must-fail at 15 mm; sill moved out of the sealed 15-22 mm band)'),
]

FAMILY = register(Family(
    'F13', 'Shuttle run', 'D', T_H, (), ranges, build, dict(default=shuttle), REFS,
    guards_doc='G1; payload on the deck by contact, tilt <= 20 deg; aisle walls G6 100 N',
    notes='provisional (D0021)'))
