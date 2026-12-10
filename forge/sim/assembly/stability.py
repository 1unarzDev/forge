"""Static stability of an intermediate state, measured: nudge, settle 2 s, then test tip, fall, face load and rest.

The nudge is a sanctioned test load (forge.validate.audit.Load) on every core: a pitch torque of 0.3 N m for 0.2 s
(a 1 N push 0.3 m above the axle), forward, then after the settle backward, each followed by the 2 s settle.
Without it a body balanced on two wheels sits on its equilibrium for ever.  Criteria
  tip    a core ends more than TIP_DEG from where it stood or from level, or swings more than SWING_DEG during the check
         or it rests on the ground with a unit that is not a wheel, track, caster or foot
  marginal (reported, not a failure)  it swings more than TIP_DEG under the nudge but comes back
  fall   any unit ends more than FALL_M lower than it started
  face   a face exceeds its rating (filtered utilisation > 1) or the break rule opens a mate
  rest   something still moves faster than REST_V at the end
  hold   a position drive ends above its continuous rating (reported; the analytic rule R3 uses the same rating)"""
from __future__ import annotations
import math
import numpy as np
import mujoco
from forge.validate.audit import Load

SUPPORTS = ('wheel', 'wheelO', 'track', 'trackR', 'caster', 'foot')
TIP_DEG, SWING_DEG, FALL_M, REST_V, NUDGE_NM, NUDGE_S = 5.0, 20.0, 0.010, 0.01, 0.3, 0.2


def settle_check(sim, T=2.0, control=None, nudge=NUDGE_NM):
    m = sim.c.model
    cores = [u for u in sim.cores.values() if u is not None]
    z0 = {u: float(sim.d.xpos[sim.body(u)][2]) for u in sim.c.scene.morph.units}
    att0 = {u: sim.pose2(u)[3:] for u in cores}
    nb0 = len(sim.breaks)
    sim._retire(); sim.mon.peak_filt[:] = 0
    tip = {u: 0.0 for u in cores}

    def watch(s):
        if s.n % 10 == 0:
            for u in cores:
                if u in s.comp:
                    tip[u] = max(tip[u], max(abs(math.degrees(a - b)) for a, b in zip(s.pose2(u)[3:], att0[u])))
    sim.on_step.append(watch)
    for sg in (1.0, -1.0):
        if len(sim.breaks) > nb0 or max(tip.values(), default=0.0) > 3 * TIP_DEG:
            break
        loads = [Load(sim.c.model, f'{u}/p0') for u in cores]
        sim.sanct.extend(loads)
        for u, L in zip(cores, loads):
            yaw = sim.pose2(u)[2]
            L.set(sim.d, torque=(-sg * nudge * math.sin(yaw), sg * nudge * math.cos(yaw), 0.0))
        sim.run(NUDGE_S, control)
        for L in loads:
            L.set(sim.d)
            sim.sanct.remove(L)
        sim.run(T, control)
    sim.on_step.remove(watch)
    units = sim.c.scene.morph.units
    drop = {u: z0[u] - float(sim.d.xpos[sim.body(u)][2]) for u in units}
    # faces of a tree bolted rigidly to the world have undefined sensor readings (the episode logs 'undefined_load'
    # and does not break on them): they are read by statics instead
    static = set(sim.static_keys)
    live = [u for k, u in zip(sim.mon.keys, sim.mon.peak_filt) if k not in static]
    util = max([float(u) for u in live] + [float(sim.util(k[0][0], k[1][0]) or 0.0) for k in static], default=0.0)
    v = float(np.abs(sim.d.cvel[1:, 3:]).max()) if m.nbody > 1 else 0.0
    hold = 0.0
    for e in sim._el:
        if sim.c.acts[(e[5], e[6])][2] == 'pos' and e[3] > 0:
            hold = max(hold, abs(float(sim.d.actuator_force[e[0]])) / e[3])
    end = max((max(abs(math.degrees(a - b)) for a, b in zip(sim.pose2(u)[3:], att0[u])) for u in cores if u in sim.comp), default=0.0)
    out = dict(tip_deg=max(tip.values(), default=0.0), end_deg=end, drop=max(drop.values(), default=0.0), util=util, v=v, hold=hold,
               broke=len(sim.breaks) > nb0)
    why = []
    lean = max((max(abs(math.degrees(a)) for a in sim.pose2(u)[3:]) for u in cores if u in sim.comp), default=0.0)
    out['lean_deg'] = lean                                # absolute: a body that already lies on its nose has tipped
    if end > TIP_DEG or out['tip_deg'] > SWING_DEG or lean > TIP_DEG:
        why.append('tip')
    out['marginal'] = bool(out['tip_deg'] > TIP_DEG and 'tip' not in why)
    # a body that has come to rest on something other than its wheels, tracks, caster or feet has tipped onto it
    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'ground')
    mine = {u for c_ in cores if c_ in sim.comp for u in sim.members(c_)}
    resting = set()
    for i in range(sim.d.ncon):
        k = sim.d.contact[i]
        if gid in (k.geom1, k.geom2):
            u = m.body(m.geom_bodyid[k.geom2 if k.geom1 == gid else k.geom1]).name.split('/')[0]
            if u in mine and sim.c.scene.morph.units[u] not in SUPPORTS:
                resting.add(u)
    out['resting_on'] = sorted(resting)
    if resting and 'tip' not in why:
        why.append('tip')
    if out['drop'] > FALL_M:
        why.append('fall')
    if util > 1.0 or out['broke']:
        why.append('face')
    if v > REST_V:
        why.append('rest')
    out['why'] = why
    out['ok'] = not why
    out['over_continuous'] = hold > 1.0
    return out
