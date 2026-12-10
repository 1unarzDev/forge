"""F8. Viewpoint acquisition: see a target patch behind a wall.

Success is computed by the environment (forge.sim.sense.SenseModel ray casts against collision geometry), never
reported by the robot: at least 90 % of the 5 x 5 target patches within range, inside the field of view and under
60 deg incidence, continuously for 1 s while the sensor moves slower than 0.05 m/s and 0.1 rad/s.

Camera pose convention (forge.sim.sense): optical axis = module +x, so on a vertical mast it looks up.  The
reference masts end in two J-L bend joints (each +-90 deg): the first lays the camera horizontal, the second
depresses it.  Lintel, approach slope, bypass and side aperture are builder parameters without a reference
controller yet."""
from __future__ import annotations
import math
import numpy as np
from forge.sim import env
from forge.sim.sense import SenseModel, patch_grid
from . import splits
from .core import make_task
from .common import robot, scene
from .guards import Guard
from .registry import Family, Ref, register
from .rig import Rig

T_H = 30.0
X_WALL = 1.0        # near face of the wall
THICK = 0.10
X1 = 0.15           # T0: horizontal distance from the sensor mast to the wall
PATCH = 0.10        # half edge of the target patch


def ranges(subtype=None):
    return dict(Hw=('u', 0.3, 1.6), ht=('u', 0.0, 0.5), x2=('u', 0.2, 2.0), range=('log', 1.0, 10.0),
                target=('choice', ['patch', 'perimeter']), lintel=('u', 0.25, 2.0), slope=('u', 0.0, 30.0),
                bypass=('choice', [0.0, 2.0, 5.0, 10.0, 20.0]), aperture=('u', 0.10, 0.45))


class ViewDwell(Guard):
    """Coverage of the target patches by the body's sensors, sampled every `every` steps; `best` is the longest run
    [s] with coverage >= need and the sensors slower than the dwell limits, `now` whether the current run counts."""
    name = 'view_dwell'
    terminal = False

    def __init__(self, sense, points, normal, need=0.9, every=25, v_max=0.05, w_max=0.1):
        super().__init__()
        self.sense, self.pts, self.n, self.need, self.every = sense, points, normal, need, every
        self.v_max, self.w_max, self.k, self.run, self.best = v_max, w_max, 0, 0.0, 0.0

    def rebind(self, ep):
        m = ep.c.model
        self.sb = [m.body(f'{u}/p0').id for u in self.sense.sensors]

    def post(self, ep):
        self.k += 1
        if self.k % self.every:
            return
        d = ep.d
        slow = all(np.linalg.norm(d.cvel[b][3:]) < self.v_max and np.linalg.norm(d.cvel[b][:3]) < self.w_max for b in self.sb)
        cov = self.sense.coverage(self.pts, self.n, need=self.need, data=d)
        self.stats.update(frac=cov['frac'], by=cov['by'])
        self.peak('frac_max', cov['frac'])
        if cov['ok'] and slow:
            self.run += self.every * ep.c.model.opt.timestep
        else:
            self.run = 0.0
        self.best = max(self.best, self.run)
        self.stats.update(run_s=self.run, best_s=self.best)


def build(inst, body, tier=None, audit=True):
    splits.require_open(inst)
    p = inst.params
    Hw, ht, x2 = p['Hw'], p.get('ht', 0.0), p['x2']
    rb = robot(body)
    xc = X_WALL + THICK + x2
    envs = [env.Ground(), env.Wall('wall', (X_WALL + THICK / 2, 0.0, Hw / 2), (THICK, 3.0, Hw))]
    if ht > 0:
        envs.append(env.Wall('plinth', (xc, 0.0, ht / 2), (2 * PATCH + 0.02, 2 * PATCH + 0.02, ht)))
    if p.get('lintel') is not None:
        envs.append(env.Wall('lintel', (0.45, 0.0, p['lintel'] + 0.05), (0.1, 3.0, 0.1)))
    pts, n = patch_grid((xc, 0.0, ht + 0.001), (PATCH, 0, 0), (0, PATCH, 0))
    sense = SenseModel()
    dwell = ViewDwell(sense, pts, n)

    def success(task):
        return bool(dwell.run >= 1.0), dict(coverage=round(dwell.stats.get('frac', 0.0), 3), dwell_s=round(dwell.run, 2),
                                            best_frac=round(dwell.stats.get('frac_max', 0.0), 3))
    return make_task(inst, body, scene(rb, envs, tier or 'T1'), T_h=T_H, objects=['core/p0'], hold=True, success=success,
                     guards=[dwell], hooks=[sense], audit=audit, meta=dict(target=np.array([xc, 0.0, ht]), x_stand=X_WALL - X1))


def look(task):
    """Drive to the stand-off, lay the camera horizontal with the first bend joint and aim it at the target with the
    last one (the aim is computed from the surveyed target position), then hold still."""
    rig = Rig(task)
    c = task.c
    bends = [u for u, t in c.scene.morph.units.items() if t == 'JLb']
    cam = next(u for u, t in c.scene.morph.units.items() if t in ('cam', 'lidar'))
    rig.drive_to(task.meta['x_stand'])
    rig.stop(0.2)
    if bends:
        rig.set_joint(bends[0], rig.bend_sign(bends[0]) * (math.pi / 2 - 0.01))
        task.run(1.0)
        p = task.pos(f'{cam}/p0')
        t = task.meta['target']
        dep = math.atan2(p[2] - t[2], t[0] - p[0])
        if len(bends) > 1:
            rig.set_joint(bends[-1], rig.bend_sign(bends[-1]) * min(dep, math.pi / 2 - 0.01))
    task.run(3.5)


MAST1, MAST2 = 'B4+top:B400-JLb-JLb-cam', 'B4+top:B400-B400-JLb-JLb-cam'
REFS = [
    Ref('2-beam mast + camera over a 0.7 m wall, target 1.0 m behind', 'feasible', dict(Hw=0.7, ht=0.0, x2=1.0), MAST2,
        why='T0: sensor height needed 0.85 m = 2 beams'),
    Ref('1-beam mast + camera on the same wall', 'must_fail', dict(Hw=0.7, ht=0.0, x2=1.0), MAST1,
        why='lens below the sight line over the wall'),
    Ref('lidar on the 2-beam mast, floor patch behind the wall', 'must_fail', dict(Hw=0.7, ht=0.0, x2=1.0),
        'B4+top:B400-B400-JLb-JLb-lidar', why='planar scan: a floor patch off the scan plane is not covered (T0 must-fail)'),
]

FAMILY = register(Family(
    'F8', 'Viewpoint acquisition', 'A', T_H, (), ranges, build, dict(default=look), REFS,
    guards_doc='G1 while viewing; rays cast against collision geometry (wall has thickness); dwell 1 s under 0.05 m/s and 0.1 rad/s'))
