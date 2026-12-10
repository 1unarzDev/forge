"""Two-level rack scene and the pick-carry-place reference controller shared by F1 (shelf pick and place) and
F4 (grasp acquisition).

Rack: two cantilevered shelves on a back wall, free underneath (the undercut: a base may drive under).  The object
starts on the lower shelf near its front edge; the goal is on the upper shelf, recessed `d` behind ITS front edge.
T0 does not say where an F1 object starts; 'kitting from racking' (pick from one shelf, place on another) is the
reading taken here.

Arm convention: a sagittal chain [.., pitch joint(s), .., gripper]; the tip site is the distal face of the last
pitch joint, PAD m behind the pad centre.  The controller keeps the gripper level (pitch 0) with the measured-pose
tip servo, which is what closes the loop on servo droop and on the J-H series spring."""
from __future__ import annotations
import math
import numpy as np
from forge.sim import env
from forge.analytic import mech
from .core import ctx, Stop
from .guards import ForceAlarm, BodyMotion, G
from .rig import Rig

PAD = 0.105            # m from the gripper's port to the pad centre
OBJ_H = 0.12           # object height: the palm (97 mm tall) clears the shelf when the object is held at mid-height
SLAB = 0.02


def rack(x_edge, z_pick, z_place, step_back=0.10, depth=0.75, shelf_mu=0.5, width=0.5):
    """MJCF of the rack: lower shelf (top at z_pick, front edge at x_edge), upper shelf (top at z_place, front edge
    step_back further), back wall.  Returns (env.Raw, x of the upper front edge)."""
    xu = x_edge + step_back
    xb = x_edge + depth
    def slab(name, x0, z):
        return (f'<geom name="{name}" type="box" pos="{(x0 + xb) / 2} 0 {z - SLAB / 2}" size="{(xb - x0) / 2} {width / 2} {SLAB / 2}" '
                f'rgba=".45 .5 .55 1"{env._mu(shelf_mu)}/>')
    w = slab('shelf_lo', x_edge, z_pick) + slab('shelf_hi', xu, z_place)
    top = max(z_pick, z_place) + 0.3
    w += f'<geom name="rack_back" type="box" pos="{xb + 0.02} 0 {top / 2}" size="0.02 {width / 2} {top / 2}" rgba=".35 .4 .45 1"/>'
    return env.Raw(world=w), xu


def tip_site(c):
    """(tip site name, gripper uid, pitch-joint uids) of the arm carried by the body."""
    units = c.scene.morph.units
    g = next(u for u, t in units.items() if t in ('grip', 'gripS'))
    mate = next(m for m in c.scene.morph.mates if g in (m.a, m.b) and (m.pa if m.a == g else m.pb) == 'x-')
    other, port = (mate.b, mate.pb) if mate.a == g else (mate.a, mate.pa)
    return f'{other}:{port}', g


def grip_command(c, g, mass, obj_mu=None):
    """Closing force per jaw: T0 F4 rule, safety factor 2 on the friction the pair really has (lower declared value)."""
    lim = dict(c.spec(g).limits)
    mu = lim['pad_mu'] if obj_mu is None else min(lim['pad_mu'], obj_mu)
    return float(min(max(2.0 * mass * G / (2.0 * mu), lim['grip_min']), lim['grip_max']))


def pick_place(task):
    """Level the gripper at the object's height, drive in, close, lift, drive to the goal, set down, open, retreat."""
    rig = Rig(task)
    m = task.meta
    site, g = tip_site(task.c)
    F = grip_command(task.c, g, m['mass'], m.get('obj_mu'))
    task.notes.append(f'grip command {F:.1f} N per jaw')
    zg = m['z_grasp']

    def pad_f():
        p, R = rig.site(site)
        return float(p[0] + PAD * R[0, 0])

    def hold(z):
        return lambda r: rig.arm.servo(site, z=z, pitch=0.0)

    rig.grip(g, -dict(task.c.spec(g).limits)['grip_max'])
    q = rig.solve_forward(site, z=zg, pitch=0.0)
    if q is None:
        task.notes.append('no IK solution for the grasp height')
        raise Stop('controller')
    rig.arm.move(q, speed=1.5)
    rig.servo_to(site, T=2.0, z=zg, pitch=0.0)
    # drive in until the pad centre is over the object
    x_obj = float(task.pos('obj')[0])
    lim = dict(task.c.spec(g).limits)
    q_pre = lim['stroke'] / 2 - m['width'] / 2 - 0.006          # jaws run in to 6 mm a side while the base drives in

    def approach(r):
        rig.arm.servo(site, z=zg, pitch=0.0)
        rig.grip(g, lim['grip_max'] if task.c.q(task.d, g, 0) < q_pre else 0.0)
    rig.drive_to(rem=lambda: x_obj - pad_f(), cruise=0.10, tick=approach)
    rig.stop(0.2)
    rig.close_on(g, m['width'], F, hold(zg), margin=0.0007, hold=0.4)
    # lift clear, travel, set down
    z_carry = max(zg, m['z_release']) + 0.04
    rig.servo_to(site, T=3.0, z=z_carry, pitch=0.0)
    gx = float(m['goal'][0])
    rig.drive_to(rem=lambda: gx - float(task.pos('obj')[0]), cruise=0.10, tick=hold(z_carry))
    rig.stop(0.2)
    zr = m['z_release'] - 0.001          # set the object ON the surface (1 mm of grip compliance), never drop it
    T_low = (z_carry - zr) / 0.05
    t0 = task.t

    def lower(r):       # the tip moves on an arc while it comes down: the base keeps the object over the goal
        rig.arm.servo(site, z=z_carry + (zr - z_carry) * min(1.0, (task.t - t0) / T_low), pitch=0.0)
        rig.base.cmd(float(np.clip(3.0 * (gx - float(task.pos('obj')[0])), -0.05, 0.05)), 0.0)
    rig.run(T_low + 0.3, lower)
    rig.base.cmd(0.0, 0.0)
    rig.run(0.4, hold(zr))                                      # base and arm at rest before the jaws open
    rig.grip(g, -dict(task.c.spec(g).limits)['grip_max'])       # jaw speed follows the command: open at full force
    rig.run(0.6, hold(zr))
    x = rig.pose2('core')[0]
    rig.drive_to(x - 0.06, reverse=True, cruise=0.10, tick=hold(zr))
    rig.stop(0.2)


def success_at_goal(task, tol=0.02, ang=10.0):
    b = task.body_id('obj')
    pos, R = task.d.xpos[b], task.d.xmat[b].reshape(3, 3)
    e = float(np.linalg.norm(pos - task.meta['goal']))
    tilt = math.degrees(math.acos(float(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    return bool(e <= tol and tilt <= ang), dict(err_m=round(e, 4), rot_deg=round(tilt, 2), dxyz=[round(float(v), 4) for v in pos - task.meta['goal']])
