"""Dev-side winch hoist probe `winch_hoist` (SIM-F ticket T10b; rulings D0092 to D0094).

One catalogue winch fixed to the world; nothing of forge/tasks is used.  Cases (criteria in
docs/experiments/S3E/SIMF.md section 6b, written before the first run):
  H5, H10, H20, H40   a load of that many kg fixed to the line end, hanging on 0.60 m of line; at 1 s reel in 0.30 m
  R                   the line end at rest on the back face of its own housing; at 0.3 s reel in to 0.05 m of line
  P5, P20             the line end on the floor on a slack line; a vertically guided block of that many kg rests on it
Pass lines: (1) no line-end contact deeper than 1.5 mm for longer than 0.1 s; (2) H: the load rises 0.30 m within the
rated time, or the winch reports a cut with a reason (within 60 s when the load is beyond the stall force); (3) R: the
line reaches 0.05 m within the rated time, or a cut with a reason, within 10 s; (4) state finite, no engine warning.

Not registered in the default suite: with SimOptions.winch_end_contact off (the default) it fails by the defect it
probes.  Run: docs/experiments/S3E/simf/winch_hoist.py TIER (arms off / on / stiff contact only)."""
from __future__ import annotations
import math
from dataclasses import replace
import numpy as np
import mujoco
from forge.sim.compile import T1, T2, Scene, build
from forge.sim.episode import Episode
from forge.sim.morph import Morph
from forge.sim import env, limits as L
from forge.sim.topology import place_tether
from .probes import Result

DEEP, HELD = 0.0015, 0.1            # m, s: the audit guard of D0092
RISE, TOL = 0.30, 0.005             # m
DOWN = (math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0)      # winch x (fairlead) pointing down; its back face is then on top
G0 = 9.81
ARMS = ('off', 'on', 'stiff contact only')


def _opts(tier, arm):
    return replace(T2 if tier == 'T2' else T1, winch_end_contact=arm != 'off')


class _Held:
    """Runs of steps in which a contact of the line end is deeper than DEEP; `held` lists those longer than HELD."""
    def __init__(self):
        self.run, self.n, self.depth, self.held, self.deepest = 0, 0, 0.0, [], 0.0

    def step(self, ep):
        m, d = ep.c.model, ep.d
        try:
            eb = m.body('w/p1').id
        except KeyError:
            return
        deep = max([0.0] + [-float(k.dist) for k in d.contact[:d.ncon] if eb in (m.geom_bodyid[k.geom1], m.geom_bodyid[k.geom2])])
        self.deepest = max(self.deepest, deep)
        if deep > DEEP:
            self.n += 1; self.depth = max(self.depth, deep)
        else:
            self.close(m.opt.timestep)

    def close(self, dt):
        if self.n * dt > HELD:
            self.held.append(dict(seconds=self.n * dt, depth_mm=1e3 * self.depth))
        self.n, self.depth = 0, 0.0


def _run(c, d, T, command, done=None):
    """Step the episode for at most T seconds; command(ep) sets the winch each step; done(ep) -> True stops it."""
    ep = Episode(c, d)
    h = _Held()
    t_done = None
    dt = c.model.opt.timestep
    for k in range(int(round(T / dt))):
        if 'w' not in ep.c.scene.off:
            command(ep)
        ep.step()
        h.step(ep)
        if t_done is None and done is not None and done(ep):
            t_done = float(ep.d.time)
        cut = L.winch_cuts(ep)
        if (t_done is not None or cut['n']) and ep.d.time > (t_done or ep.d.time) + 0.5 - 1e-9 or (cut['n'] and ep.d.time > cut['cuts'][0]['t'] + 0.5):
            break
    h.close(dt)
    finite = bool(np.isfinite(ep.d.qpos).all() and np.isfinite(ep.d.qvel).all())
    warn = int(sum(int(w.number) for w in ep.d.warning))
    return dict(t_done=t_done, cut=L.winch_cuts(ep), held=h.held, deepest_mm=1e3 * h.deepest, finite=finite, warnings=warn, t_end=float(ep.d.time)), ep


def hoist(tier, arm, kg, L0=0.60, t_cmd=1.0):
    drive = None
    load = env.Raw(world=f'<body name="load" pos="0 0 {1.2 - 0.05 - L0 - 0.10}"><freejoint/>'
                         f'<geom name="load/g" type="box" size="0.05 0.05 0.05" mass="{kg}" rgba=".5 .5 .2 1"/></body>',
                   equality='<connect body1="w/p1" body2="load" anchor="0 0 0"/>')
    c = build(Scene(Morph().add('w', 'winch'), fixed={'w': ((0, 0, 1.2), DOWN)}, line0={'w': L0}, env=[env.Ground(), load], opts=_opts(tier, arm)))
    d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
    drive = c.cat['winch'].drives[0]
    W = kg * G0
    rated = None if W >= drive.peak else 1.5 * RISE / (drive.w0 * (1.0 - W / drive.peak)) + 1.0
    z = lambda ep: float(ep.d.xpos[ep.c.model.body('load').id][2])
    st = {}

    def command(ep):
        if ep.d.time < t_cmd:
            st['z0'] = z(ep)
        ep.c.ctrl(ep.d, 'w', L0 if ep.d.time < t_cmd else L0 - RISE)
    r, ep = _run(c, d, t_cmd + (rated if rated is not None else 60.0) + 1.0, command, done=lambda ep: ep.d.time > t_cmd and z(ep) - st['z0'] >= RISE - TOL)
    rose = r['t_done'] is not None and rated is not None and r['t_done'] - t_cmd <= rated
    reason = r['cut']['cuts'][0]['reason'] if r['cut']['n'] else None
    r.update(case=f'H{kg:g}', rated_s=rated, rise_mm=1e3 * (z(ep) - st['z0']), time_s=None if r['t_done'] is None else r['t_done'] - t_cmd,
             line2=bool(rose or reason), outcome='lifted' if rose else (f'cut: {reason}' if reason else 'neither lifted in the rated time nor cut'))
    return r


def reel_through_housing(tier, arm, L0=0.13, to=0.05, t_cmd=0.3):
    c = build(Scene(Morph().add('w', 'winch'), fixed={'w': ((0, 0, 1.0), DOWN)}, line0={'w': L0}, opts=_opts(tier, arm)))
    m = c.model; d = mujoco.MjData(m)
    H = float(c.cat['winch'].drives[0].anchor[0])
    d.qpos[m.joint('w/tether0:x').qposadr[0]] = -(2 * H + 0.02 + L0)        # onto the back face
    mujoco.mj_forward(m, d)
    start = c.line(d, 'w')
    rated = 1.5 * (start - to) / c.cat['winch'].drives[0].w0 + 1.0
    r, ep = _run(c, d, 10.0, lambda ep: ep.c.ctrl(ep.d, 'w', start if ep.d.time < t_cmd else to),
                 done=lambda ep: ep.d.time > t_cmd and ('w', 0) in ep.c.tendons and ep.c.line(ep.d, 'w') <= to + TOL)
    there = r['t_done'] is not None and r['t_done'] - t_cmd <= rated
    reason = r['cut']['cuts'][0]['reason'] if r['cut']['n'] else None
    r.update(case='R', rated_s=rated, line_mm=1e3 * ep.c.line(ep.d, 'w') if ('w', 0) in ep.c.tendons else None, time_s=None if r['t_done'] is None else r['t_done'] - t_cmd,
             line2=bool(there or reason), outcome='reeled in' if there else (f'cut: {reason}' if reason else 'neither reeled in nor cut'))
    return r


def pinned(tier, arm, kg):
    """The line end on the floor 0.15 m to the side of the fairlead, the line slack; a block guided vertically rests
    on the end, clear of the straight line from the fairlead."""
    block = env.Raw(world=f'<body name="block" pos="0.045 0 {0.04 + 0.05}"><joint name="block/z" type="slide" axis="0 0 1"/>'
                          f'<geom name="block/g" type="box" size="0.05 0.05 0.05" mass="{kg}" rgba=".5 .5 .2 1"/></body>')
    c = build(Scene(Morph().add('w', 'winch'), fixed={'w': ((-0.15, 0, 0.25), DOWN)}, line0={'w': 0.30}, env=[env.Ground(), block], opts=_opts(tier, arm)))
    m = c.model; d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    place_tether(m, d, 'w/tether0', np.array([0.0, 0.0, 0.02]), [1.0, 0.0, 0.0, 0.0])
    mujoco.mj_forward(m, d)
    r, ep = _run(c, d, 3.0, lambda ep: ep.c.ctrl(ep.d, 'w', 0.30))
    r.update(case=f'P{kg:g}', rated_s=None, time_s=None, line2=True, outcome='at rest' if not r['cut']['n'] else f"cut: {r['cut']['cuts'][0]['reason']}")
    return r


def cases(tier, arm):
    L.OWN_HOUSING_BLOCKS = arm != 'stiff contact only'
    try:
        rows = [hoist(tier, arm, kg) for kg in (5, 10, 20, 40)] + [reel_through_housing(tier, arm)] + [pinned(tier, arm, kg) for kg in (5, 20)]
    finally:
        L.OWN_HOUSING_BLOCKS = True
    for r in rows:
        r.update(tier=tier, arm=arm, line1=not r['held'], line4=bool(r['finite'] and not r['warnings']))
        r['ok'] = bool(r['line1'] and r['line2'] and r['line4'])
    return rows


def winch_hoist(arm='on', tiers=('T1', 'T2')):
    """The probe for one arm, as a Result (PASS when every case passes at every tier)."""
    rows = [r for t in tiers for r in cases(t, arm)]
    bad = [f"{r['tier']} {r['case']}" for r in rows if not r['ok']]
    txt = f"arm '{arm}': {len(rows) - len(bad)} of {len(rows)} cases pass" + (f"; not: {', '.join(bad)}" if bad else '')
    return Result('winch_hoist', 'Exploit probes', 'PASS' if not bad else 'FAIL', txt, dict(rows=rows, arm=arm))
