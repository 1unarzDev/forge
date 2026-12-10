"""F5. Terrain crossing: step up, step down, slope (gap is a sealed subtype, H4t).

D0023: step capability is defined at CRAWL (0.02 m/s at the edge, rig.policy_speed), with the contact time constant
stated (SimOptions.contact_tc; the band is 0.02 .. 0.002 s).  `policy='runup'` is the separate labelled manoeuvre:
CRUISE throughout, the same speed for every drive.

HORIZON (needs an orchestrator decision, TK1/REPORT.md): T0 gives 20 s for one crossing.  A track's roller span is
0.30 m long, so crawling it over an edge takes 0.36 m / 0.02 m/s = 18 s before any approach: the crawl manoeuvre
cannot fit 20 s.  Here: 20 s for the run-up manoeuvre, 45 s for the crawl manoeuvre.

Not implemented here (label-controller item): repeated crossings with a built ramp (N > 1, 300 s), tethered
descent (the winch line is a straight tendon: it cannot bear on a crest, see REPORT sim requests)."""
from __future__ import annotations
import math
import numpy as np
from forge.sim import env
from . import splits
from .core import make_task, ctx
from .common import robot, scene, extent, deck_payload
from .guards import CoreAccel, BodyMotion
from .registry import Family, Ref, register
from .rig import Rig

X0 = 0.6            # near face of the step / foot of the slope [m]
FAR = 0.10          # the far zone starts this far behind the edge
T_RUNUP, T_CRAWL = 20.0, 45.0


def ranges(subtype):
    common = dict(mu=('u', 0.4, 1.0), N=('log', 1, 60), robots=('int', 1, 4), payload=('u', 0.0, 6.0),
                  payload_z=('u', 0.05, 0.40), detour=('choice', [0.0, 5.0, 10.0, 20.0, 40.0]), recover=('bool',))
    if subtype in ('step_up', 'step_down'):
        return dict(h=('u', 0.0, 0.25), **common)
    if subtype == 'slope':
        return dict(deg=('u', 0.0, 75.0), anchor=('bool',), **common)
    if subtype == 'gap':
        return dict(g=('u', 0.0, 0.40), **common)
    raise ValueError(subtype)


def build(inst, body, tier=None, policy='crawl', contact_tc=None, audit=True):
    splits.require_open(inst)
    p, kind = inst.params, inst.subtype
    mu = p.get('mu')
    support, edges, z0 = None, [], 0.0
    if kind == 'step_up':
        envs = [env.Ground(mu=mu), env.Step(p['h'], x0=X0, mu=mu)]
        edges, far_x = [X0], X0 + FAR
    elif kind == 'step_down':
        h = p['h']
        envs = [env.Ground(mu=mu),
                env.Raw(world=f'<geom name="step" type="box" pos="{X0 - 2.0} 0 {h / 2}" size="2.0 1 {max(h / 2, 1e-4)}" '
                              f'rgba=".6 .55 .5 1"{env._mu(mu)}/>')]
        edges, far_x, z0 = [X0], X0 + FAR, h
    elif kind == 'slope':
        a = math.radians(p['deg'])
        envs = [env.Ground(mu=mu), env.Slope(p['deg'], x0=X0, mu=mu)]
        far_x = X0 + 1.0 * math.cos(a)
        n = np.array([-math.sin(a), 0.0, math.cos(a)])
        support = lambda pos: ((0.0, 0.0, 1.0), n) if pos[0] < X0 + 0.35 else (n,)
    elif kind == 'gap':
        envs = [env.Gap(p['g'], x0=X0, mu=mu)]
        edges, far_x = [X0, X0 + p['g']], X0 + p['g'] + FAR
    else:
        raise ValueError(kind)
    rb = robot(body, z_floor=z0)
    load = deck_payload(rb, p.get('payload', 0.0), p.get('payload_z', 0.05))
    guards = [CoreAccel(30.0)]
    objects = ['core/p0']
    if load is not None:
        envs.append(load); objects.append('load')
        guards.append(BodyMotion('payload_tilt', 'load', tilt=20.0))

    def success(task):
        back = -extent(task, (-1, 0, 0))                 # rearmost point of the robot
        ok = back >= far_x
        det = dict(rear_x=round(float(back), 3), far_x=round(far_x, 3))
        if load is not None:
            lx = float(task.pos('load')[0]); cz = float(task.pos('load')[2] - task.pos('core/p0')[2])
            on = cz > 0.03 and abs(lx - task.pos('core/p0')[0]) < 0.25
            det.update(load_on_deck=bool(on)); ok = ok and on
        return bool(ok), det
    T_h = T_RUNUP if (policy == 'runup' or kind == 'slope') else T_CRAWL
    return make_task(inst, body, scene(rb, envs, tier or 'T1', contact_tc), T_h=T_h, objects=objects, hold=True,
                     success=success, guards=guards, support=support, audit=audit,
                     meta=dict(edges=edges, far_x=far_x, rear=rb['rear'], policy=policy, kind=kind))


def cross(task):
    """Drive straight across under the speed policy until the whole body is inside the far zone, then stop."""
    rig = Rig(task)
    m = task.meta
    rig.drive_to(m['far_x'] + m['rear'] + 0.08, edges=m['edges'], policy=m['policy'])
    rig.stop(0.2)


REFS = [
    Ref('B4 over a 20 mm step at crawl', 'feasible', dict(h=0.020, mu=0.9), 'B4', 'step_up',
        why='4WD crawl limit 33.6-38.7 mm (S1 / A2 band)'),
    Ref('B4 on a 60 mm step at crawl', 'must_fail', dict(h=0.060, mu=0.9), 'B4', 'step_up',
        why='above the 4WD crawl band (and above the sealed 28-40 mm band); T0 named 50 mm'),
    Ref('BT down a 20 mm step', 'feasible', dict(h=0.020, mu=0.9), 'BT', 'step_down'),
    Ref('B4 up a 25 deg slope', 'feasible', dict(deg=25.0, mu=0.9), 'B4', 'slope'),
    Ref('omni B4 on a 35 deg slope', 'must_fail', dict(deg=35.0, mu=0.9), 'B4+omni', 'slope',
        why='omni wheels mu 0.6: friction angle 31 deg (T0 must-fail)'),
]

FAMILY = register(Family(
    'F5', 'Terrain crossing', 'D', dict(step_up=T_CRAWL, step_down=T_CRAWL, slope=T_RUNUP, gap=T_CRAWL),
    ('step_up', 'step_down', 'gap', 'slope'), ranges, build, dict(default=cross), REFS,
    guards_doc='G1 against the terrain plane (slope normal on the slope); core acceleration < 30 m/s2 (30 ms); payload tilt <= 20 deg',
    sealed_note='gap subtype sealed (H4t): run only by forge.tasks.readiness (D0030)'))
