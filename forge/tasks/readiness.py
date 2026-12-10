"""Simulator-readiness probes of the four sealed builders (D0030 ruling 1): F7, F12, F6 door, F5 gap.

Allowed here and nowhere else: compile, execute, guard sanity, one feasible and one must-fail body each.  Every
instance comes from splits.heldout_instance (each call is logged to the sealed-access log with this file as caller).
The parameters below were written down ONCE from the T0 text before the first run and are not tuned: when a case does
not behave as labelled, that is the reported outcome.  No threshold sweep; nothing here may feed dev-family tuning.

  python -m forge.tasks.readiness [--out docs/experiments/TK1/data]"""
from __future__ import annotations
import argparse
import json
import math
import os
import numpy as np
from . import registry, splits
from .core import evaluate, brief, Stop
from .rig import Rig

PURPOSE = 'D0030 ruling 1: simulator-readiness probe of a sealed builder (compile / execute / guard sanity)'


def idle(task):
    """No command: the scene only has to stand still for 3 s with every guard quiet (guard sanity)."""
    task.run(3.0)


def cross(task):
    from .f05_terrain import cross as c
    c(task)


def drive_through(task):
    """Door, push side: drive straight at the leaf and on until the body is past the door line."""
    rig = Rig(task)
    rig.drive_to(task.meta['x_door'] + 0.1 + rig.task.meta.get('length', 0.45) + 0.1, cruise=0.10)
    rig.stop(0.3)


def fork_lift(task):
    """Fork on an arm: hold the tine TIPS 20 mm below the near edge (never on the floor), drive them 80 mm under it,
    raise the tips by rise + 40 mm at 25 mm/s and hold.  The height servo acts on the arm's tool site; its target is
    corrected every tick for the tilt of the tines, so the controlled point is the tine tip.
    (TK1b drove the SITE to half the clearance: the tilted tines reached the floor and the height servo jacked the
    body up on them - the load-independent 30 deg pitch.)"""
    from .f06_mechanism import _tip
    rig = Rig(task)
    m = task.meta
    site, _ = _tip(task, ('fork',))
    kw = dict(pitch=0.0) if len(rig.arm.joints()) > 1 else {}       # one joint: height only, the tines tilt with the arm

    def tip():
        p, R = rig.site(site)
        return p + TINE * R[:, 0]

    def hold(z_tip):
        def f(r):
            p, R = rig.site(site)
            rig.arm.servo(site, z=z_tip - TINE * float(R[2, 0]), **kw)
        return f
    z_in = max(m['c0'] - 0.020, 0.03)
    rig.run(3.0, hold(z_in))
    rig.drive_to(rem=lambda: m['x_edge'] + 0.08 - float(tip()[0]), cruise=0.05, tick=hold(z_in))
    rig.stop(0.2)
    z_up = m['c0'] + m['rise'] + 0.040
    T_up = (z_up - z_in) / 0.025
    t0 = task.t
    ramp = lambda r: hold(z_in + (z_up - z_in) * min(1.0, (task.t - t0) / T_up))(r)
    rig.run(T_up + 0.5, ramp)
    rig.run(m['hold'] + 2.5, hold(z_up))


TINE = 0.25           # fork tine length ahead of its mount [m]
FORK = 'B4+bal+rear:hubB+front:JH16-fork'    # fork on a J-H r16 joint at the core front; ballast hub + bay hub behind.
# Without the rear hub the same lift passes too, but with 21 deg of body pitch (TK1c).
CASES = [
    # (family, subtype, label, kind, params, body, controller)
    ('F5', 'gap', 'BT over an 80 mm gap', 'feasible', dict(g=0.08, mu=0.9), 'BT', cross),
    ('F5', 'gap', 'B2c at a 300 mm gap', 'must_fail', dict(g=0.30, mu=0.9), 'B2c', cross),
    ('F6', 'door', 'B4 pushes through a door without closer (hinge 2 N m)', 'feasible',
     dict(side='push', closer=0, hinge=2.0, width=0.85, mass=25.0, need='through'), 'B4+blade', drive_through),
    ('F6', 'door', 'B2c against an EN 1154 size 4 closer', 'must_fail',
     dict(side='push', closer=4, hinge=2.0, width=0.85, mass=25.0, need='through'), 'B2c+blade', drive_through),
    ('F7', None, 'idle scene: slab rests on its stop, guards quiet', 'sanity', dict(W=15.0, c0=0.10, rise=0.05, hold=2.0, mu=0.6), 'B4', idle),
    ('F7', None, 'fork arm lifts 15 N by 50 mm and holds 2 s', 'feasible', dict(W=15.0, c0=0.10, rise=0.05, hold=2.0, mu=0.6), FORK, fork_lift),
    ('F7', None, 'the same fork arm on 300 N', 'must_fail', dict(W=300.0, c0=0.10, rise=0.05, hold=2.0, mu=0.6), FORK, fork_lift),
    ('F12', None, 'idle scene, pit 0.5 m, 2 kg load: guards quiet', 'sanity', dict(H=-0.5, m=2.0, overhang=0.3, bar=True, hookable=True), 'B4', idle),
    ('F12', None, 'idle scene, ledge 0.3 m', 'sanity', dict(H=0.3, m=2.0, overhang=0.3, bar=False, hookable=True), 'B4', idle),
    ('F12', None, 'crane (jib + winch + hook, ballast + rear hub) hoists 2 kg out of a 0.5 m pit onto the deck', 'feasible',
     dict(H=-0.5, m=2.0, overhang=0.3, bar=True, hookable=True), 'B4+bal+rear:hubB+jib', 'hoist'),
    ('F12', None, 'the same crane without the rear counterweight hub', 'must_fail',
     dict(H=-0.5, m=2.0, overhang=0.3, bar=True, hookable=True), 'B4+bal+jib', 'hoist'),
]


def row_as_expected(o, kind, exp):
    """None for an INVALID episode (D0092): it neither confirms nor contradicts its label, and a sanity run that hit a
    simulator limitation is not a clean sanity run either."""
    from .core import status_of
    if status_of(o) == 'invalid':
        return None
    return (not [g for g in o['guards'] if not g['ok']]) if kind == 'sanity' else bool(o['success'] == exp)


def summary(rows):
    """Readiness rows by kind: as labelled / not as labelled among the valid ones; invalid and errors apart."""
    out = {}
    for r in rows:
        c = out.setdefault(r['kind'], dict(valid=0, as_expected=0, not_as_labelled=0, invalid=0, error=0))
        if 'error' in r:
            c['error'] += 1
        elif r['as_expected'] is None:
            c['invalid'] += 1
        else:
            c['valid'] += 1
            c['as_expected' if r['as_expected'] else 'not_as_labelled'] += 1
    return out


def run(out, only=None):
    from .run import mem_wait, _save
    from forge.validate.run import provenance
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    rows = []
    for fid, st, label, kind, params, body, ctl in CASES:
        if only and fid not in only:
            continue
        mem_wait()
        row = dict(family=fid, subtype=st, label=label, kind=kind, body=body, params=params)
        try:
            inst = splits.heldout_instance(fid, params, st, unseal=splits.UNSEAL, purpose=PURPOSE)
            task = registry.get(fid).build(inst, body)
            row['compiled'] = True
            o = evaluate(task, globals()[ctl] if isinstance(ctl, str) else ctl)
            o.pop('params', None)
            row.update(o, label=label, kind=kind)
            exp = dict(feasible=True, must_fail=False).get(kind)
            row['as_expected'] = row_as_expected(o, kind, exp)
            print(f'[{kind:9s}] {"INVALID" if row["as_expected"] is None else "ok " if row["as_expected"] else "NOT AS LABELLED"} {brief(o)} | {label} {o["notes"]}', flush=True)
        except Exception as e:                                      # noqa: BLE001  a builder defect is the finding
            import traceback
            row.update(error=f'{type(e).__name__}: {e}', trace=traceback.format_exc()[-1500:], as_expected=False)
            row.setdefault('compiled', False)
            print(f'[{kind:9s}] ERROR {fid}{"." + st if st else ""} {body}: {row["error"][:300]} | {label}', flush=True)
        rows.append(row)
    _save(os.path.join(out, 'readiness_sealed.json'), dict(provenance=provenance(root), purpose=PURPOSE, rows=rows, summary=summary(rows)))
    return rows



def sweep_door(task):
    """Door, push side, with a yawing boom.  (1) Boom straight ahead: drive until the tip has pushed the leaf to
    about 45 deg.  (2) Base at rest: swing the boom towards the hinge side; the tip moves along the leaf's normal and
    opens it to 80-90 deg.  (3) Drive through beside the open leaf; the boom keeps it there.
    Why not drive straight: a point sliding along the leaf while pushed along x is friction-locked once
    tan(theta) > 1 / mu (63 deg at mu 0.5), and a body without a pusher ahead of and outside its hinge-side wheel
    meets the leaf with a driven wheel tread, whose friction lifts the body (the wheel front moves down the leaf)."""
    from .common import extent
    rig = Rig(task)
    j = next(u for u, t in task.c.scene.morph.units.items() if t == 'JLb')
    sg = -rig.bend_sign(j, about=(0.0, 0.0, 1.0))                              # setpoint sign that swings towards -y
    ang = lambda: math.degrees(float(task.d.sensor('door/angle').data[0]))
    rig.drive_to(task.meta['x_door'] + 2.0, cruise=0.10, until=lambda r: ang() >= 45.0)
    rig.stop(0.3)
    t0, T = task.t, 4.0
    rig.run(T + 0.5, lambda r: rig.set_joint(j, sg * (math.pi / 2 - 0.05) * min(1.0, (task.t - t0) / T)))
    task.notes.append(f'leaf at {ang():.0f} deg after the boom swing')
    goal = task.meta['x_door'] + 0.13
    rig.drive_to(rem=lambda: goal + extent(task, (-1, 0, 0)), cruise=0.10)
    rig.stop(0.3)


def hoist(task):
    """F12 pit: crane body (jib + winch + hook on the line, tooth pointing forward).  Hang the hook, stop with the
    tooth short of the load's staple, lower the hook to staple height, creep forward so the tooth slides under the
    bar, reel in until the load clears the deck, back up until the load is over the goal, lower it onto the deck,
    slacken, back the tooth out, reel up.  The base is positioned by its own pose (fairlead offset measured at
    rest), not by the swinging hook."""
    from forge.sim import ops
    rig = Rig(task)
    c, d = task.c, task.d
    w = next(u for u, t in c.scene.morph.units.items() if t == 'winch')
    hk = next(u for u, t in c.scene.morph.units.items() if t == 'hook')
    st = dict(L=ops.hang_line(c, d, w, 0.15))
    hook = lambda: task.pos(f'{hk}/p0')
    obj = lambda: task.pos('obj')
    core_x = lambda: float(rig.pose2('core')[0])
    off = float(hook()[0]) - core_x()            # fairlead ahead of the core
    DZ = 0.083                                   # hook centre above the load centre with the tooth in the staple gap

    def line(to_z=None, rate=0.08):
        """Per-tick winch command: move the line setpoint (at most `rate`) until the hook centre is at height to_z."""
        def f(r=None):
            dt = task.c.model.opt.timestep * rig.every()
            if to_z is not None:
                st['L'] += float(np.clip(15.0 * (hook()[2] - to_z), -1.0, 1.0)) * rate * dt
            c.ctrl(d, w, st['L'])
        return f
    keep = line()
    bar_x = float(obj()[0])
    z_eng = float(obj()[2]) + DZ
    rig.drive_to(bar_x - 0.085 - off, cruise=0.08, tick=line(z_eng + 0.05), ramp=1.5); rig.stop(0.2)
    rig.run(12.0, line(z_eng), until=lambda r: abs(hook()[2] - z_eng) < 0.0015)
    rig.run(1.0, line(z_eng))
    rig.drive_to(rem=lambda: bar_x - 0.020 - float(hook()[0]), cruise=0.02, tick=line(z_eng), taper=4.0); rig.stop(0.3)
    task.notes.append(f'hook {bar_x - float(hook()[0]):.3f} m short of the bar at engagement')
    # the tooth is flat: a load hanging outboard of the line tilts the hook tip-down and the bar slides off.  Put the
    # fairlead 25 mm BEYOND the bar instead, so the line leans back and the bar sits in the corner of shank and tooth.
    rig.drive_to(bar_x + 0.025 - off, cruise=0.02, tick=line(z_eng), taper=4.0, give_up=4.0); rig.stop(0.3)
    rig.run(4.0, line(z_eng + 0.06, rate=0.02), until=lambda r: hook()[2] >= z_eng + 0.055)      # take the weight slowly
    z_clear = task.meta['goal'][2] + 0.08 + DZ
    rig.run(12.0, line(z_clear), until=lambda r: hook()[2] >= z_clear - 0.003)
    task.notes.append(f'load lifted to z {obj()[2]:.3f} m at t {task.t:.1f} s')
    gx = float(task.meta['goal'][0])
    rig.drive_to(core_x() - (float(obj()[0]) - gx), reverse=True, cruise=0.06, tick=keep, ramp=2.0, taper=0.6); rig.stop(1.0)
    z_set = task.meta['goal'][2] + DZ - 0.006
    rig.run(6.0, line(z_set, rate=0.04), until=lambda r: abs(hook()[2] - z_set) < 0.0015)
    rig.run(0.5, line(z_set))
    rig.drive_to(core_x() - 0.07, reverse=True, cruise=0.03, tick=line(z_set)); rig.stop(0.2)
    rig.run(3.0, line(z_set + 0.15), until=lambda r: hook()[2] >= z_set + 0.14)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('only', nargs='*')
    ap.add_argument('--out', default='docs/experiments/TK1/data')
    a = ap.parse_args()
    run(a.out, a.only)
