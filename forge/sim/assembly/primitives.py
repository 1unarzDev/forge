"""Scripted assembly primitives.  Each is a controller on wheel-speed and joint-position setpoints, a success test
on the resulting state, and the measured sim time and energy.  A primitive never edits the state: connections are
`Sim.latch` (capture -> draw-in -> seat -> merge) and separations are `Sim.release` (load-limited).

  drive_dock   a body drives one of its free faces (core front, rear of its stack, or an arm tip held at rack
               height) onto the presented port of a part in a cradle, or of another body, or of a rail plate
  park         the reverse: the body puts its outermost part back into an empty cradle, releases it and backs off
  tip_pick / tip_stow   drive_dock / park with the arm servoing its tip face on the cradle height and level
  arm_attach   a body whose arm tip holds a part by its second port or blank presents the part's free port to a
               face of another body (or of itself), latches it there and lets go
  rail_park / rail_leave   drive_dock onto / release from a rail dock plate"""
from __future__ import annotations
import math
import numpy as np
from ..connector import Latch
from ..topology import best_roll, dock_error
from .base import Base, wrap

PRE = 0.22            # stand-off of the pre-dock point along the port normal [m] (callers add the part's depth)


def _res(sim, m0, ok, cause='', **kw):
    m1 = sim.meters()
    out = dict(ok=bool(ok), cause=cause, t=m1['t'] - m0['t'], e_elec=m1['e_elec'] - m0['e_elec'],
               e_mech=m1['e_mech'] - m0['e_mech'], e_latch=m1['e_latch'] - m0['e_latch'])
    out.update(kw)
    return out


def _plan(base, face, pos, n, pre=PRE):
    """Heading, direction and core targets that put `face` (uid, port) on a port at `pos` with outward normal n."""
    fx, fy, fyaw = base.face_offset(f'{face[0]}:{face[1]}')
    if abs(fyaw) < math.radians(20):
        rev = False
    elif abs(wrap(fyaw - math.pi)) < math.radians(20):
        rev = True
    else:
        return None
    nn = np.array([n[0], n[1]], float); nn /= np.linalg.norm(nn)
    h = wrap(math.atan2(-nn[1], -nn[0]) - (math.pi if rev else 0.0))
    c, s = math.cos(h), math.sin(h)
    P = np.array([pos[0] - (c * fx - s * fy), pos[1] - (s * fx + c * fy)])
    return h, rev, P, P + pre * nn, fx


def drive_dock(sim, base: Base, face, target, pos, n, tick=None, retreat=True, gap=0.003, op='drive_dock', pre=PRE, press=0.0):
    """Dock `face` = (uid, port) of the body onto `target` = (uid, port), which is presented at `pos` with normal n.
    press > 0: the base keeps creeping towards the face at that speed [m/s] during the draw-in (a gripped part that
    the latch cannot pull through the pads is carried in by the body instead: S3 'arm closing')."""
    m0 = sim.meters()
    if sim.comp[face[0]] == sim.comp[target[0]]:
        return _res(sim, m0, False, 'already one assembly', op=op)
    if tipped(sim, base):
        return _res(sim, m0, False, 'body is tipped', op=op)
    pl = _plan(base, face, pos, n, pre)
    if pl is None:
        return _res(sim, m0, False, 'face does not point along the drive axis', op=op)
    h, rev, P, Ppre, fx = pl
    base.goto(Ppre[0], Ppre[1], h, tick=tick)
    pl = _plan(base, face, pos, n, pre)           # re-read the face offset after the turn (arm sag, wheel slip)
    h, rev, P, Ppre, fx = pl
    base.align(Ppre, h, reverse=rev, tick=tick)
    t_at = sim.d.time
    roll = best_roll(sim.c, sim.d, face[0], face[1], target[0], target[1])
    L = Latch(sim.c, face[0], face[1], target[0], target[1], roll)

    def close(s):
        return L.in_zone(s.d) and abs(dock_error(s.c, s.d, face[0], face[1], target[0], target[1], roll)[1]) <= gap
    why = base.line(P, h, reverse=rev, vmax=0.12, vmin=base.V_DOCK, tol=0.0005, T=25.0, until=close, tick=tick, L=fx)
    err = dock_error(sim.c, sim.d, face[0], face[1], target[0], target[1], roll)
    if why != 'until':
        if retreat:
            base.line(Ppre, h, reverse=not rev, tick=tick)
        return _res(sim, m0, False, 'no capture: lateral %.1f mm, gap %.1f mm, angle %.1f deg' %
                    (1e3 * err[0], 1e3 * err[1], math.degrees(err[2])), op=op, err=err)
    sim.run(0.15, tick)
    ctl = tick
    if press:
        def ctl(s_):
            if tick:
                tick(s_)
            base.cmd(-press if rev else press, 0.0)
    info = sim.latch(face[0], face[1], target[0], target[1], roll, control=ctl)
    if press:
        base.cmd(0.0, 0.0)
    if info['state'] != 'seated':
        if retreat:
            base.line(Ppre, h, reverse=not rev, tick=tick)
        return _res(sim, m0, False, 'latch ' + info['state'], op=op, latch=info)
    if retreat:
        base.line(Ppre, h, reverse=not rev, vmax=0.12, tick=tick)
        base.stop(0.3)
    return _res(sim, m0, True, op=op, latch=info, t_dock=sim.d.time - t_at)


def tipped(sim, base, lim=math.radians(6.0)):
    """The body leans more than `lim`: a tip servo would otherwise hide a base standing on its nose."""
    _, _, _, pitch, roll = sim.pose2(base.core)
    return abs(pitch) > lim or abs(roll) > lim


def mate_between(sim, a, b):
    """(port on a, port on b) of the mate between two units."""
    for m in sim.c.scene.morph.mates:
        if (m.a, m.b) == (a, b):
            return m.pa, m.pb
        if (m.a, m.b) == (b, a):
            return m.pb, m.pa
    return None


def park(sim, base: Base, part, holder, slot, tick=None, op='park'):
    """Put `part` (held by unit `holder` of the body) back into the empty cradle `slot`, release, back off."""
    m0 = sim.meters()
    mt = mate_between(sim, holder, part)
    if mt is None:
        return _res(sim, m0, False, 'not mated', op=op)
    if mt[1] != slot.port or slot.uid is not None:
        return _res(sim, m0, False, 'cradle does not fit', op=op)
    if tipped(sim, base):
        return _res(sim, m0, False, 'body is tipped', op=op)
    face = (holder, mt[0])
    pre = PRE + slot.depth
    pl = _plan(base, face, slot.pos, slot.n, pre)
    if pl is None:
        return _res(sim, m0, False, 'face does not point along the drive axis', op=op)
    h, rev, P, Ppre, fx = pl
    base.goto(Ppre[0], Ppre[1], h, tick=tick)
    h, rev, P, Ppre, fx = _plan(base, face, slot.pos, slot.n, pre)
    base.align(Ppre, h, reverse=rev, tick=tick)
    why = base.line(P, h, reverse=rev, vmax=0.12, vmin=0.01, tol=0.001, T=25.0, tick=tick, L=fx + (slot.depth if fx > 0 else -slot.depth))
    sim.run(0.4, tick)
    if why != 'arrived':
        base.line(Ppre, h, reverse=not rev, tick=tick)
        return _res(sim, m0, False, 'could not enter the cradle', op=op)
    ok, u = False, None
    for _ in range(4):
        ok, u = sim.release(holder, part, control=tick)
        if ok:
            break
        sim.run(0.5, tick)
    if not ok:
        base.line(Ppre, h, reverse=not rev, tick=tick)
        return _res(sim, m0, False, 'release refused: face at %.2f of its rating' % u, op=op, util=u)
    slot.uid = part
    base.line(Ppre, h, reverse=not rev, vmax=0.12, tick=tick)
    base.stop(0.5)
    e = in_cradle(sim, slot)
    return _res(sim, m0, e['ok'], '' if e['ok'] else 'part not at rest in the cradle', op=op, util=u, rest=e)


def in_cradle(sim, slot, tol=0.006, tilt=math.radians(3)):
    b = sim.body(slot.uid)
    dp = sim.d.xpos[b] - slot.t
    Rr = slot.R.T @ sim.d.xmat[b].reshape(3, 3)
    ang = float(np.arccos(np.clip((np.trace(Rr) - 1) / 2, -1, 1)))
    v = float(np.linalg.norm(sim.d.cvel[b][3:]))
    return dict(ok=bool(np.linalg.norm(dp) < tol and ang < tilt and v < 0.005), dp=float(np.linalg.norm(dp)), ang=ang, v=v)


def tip_pick(sim, base: Base, arm, tip, part, slot, op='tip_pick'):
    """Grow the appendage at its tip: hold the tip face `tip` = (uid, port) level at the cradle height, drive it
    onto the part, latch, back out with the part."""
    m0 = sim.meters()
    site = f'{tip[0]}:{tip[1]}'
    z = slot.pos[2]
    q = arm.solve(site, z=z, pitch=0.0)
    if q is None:
        return _res(sim, m0, False, 'tip face cannot be held level at the cradle height', op=op)
    arm.move(q)

    def tick(s):
        arm.servo(site, z=z, pitch=0.0)
    sim.run(0.6, tick)
    r = drive_dock(sim, base, tip, (part, slot.port), slot.pos, slot.n, tick=tick, pre=PRE + slot.depth, op=op)
    if r['ok']:
        slot.uid = None
    r['t'] = sim.d.time - m0['t']
    for k in ('e_elec', 'e_mech', 'e_latch'):
        r[k] = sim.meters()[k] - m0[k]
    return r


def tip_stow(sim, base: Base, arm, part, holder, slot, op='tip_stow'):
    """Shrink the appendage at its tip: carry the tip part level into an empty cradle, release, back out."""
    m0 = sim.meters()
    mt = mate_between(sim, holder, part)
    if mt is None:
        return _res(sim, m0, False, 'not mated', op=op)
    site = f'{holder}:{mt[0]}'
    z = slot.pos[2]
    q = arm.solve(site, z=z, pitch=0.0)
    if q is None:
        return _res(sim, m0, False, 'tip face cannot be held level at the cradle height', op=op)
    arm.move(q)

    def tick(s):
        arm.servo(site, z=z, pitch=0.0)
    sim.run(0.6, tick)
    r = park(sim, base, part, holder, slot, tick=tick, op=op)
    r['t'] = sim.d.time - m0['t']
    for k in ('e_elec', 'e_mech', 'e_latch'):
        r[k] = sim.meters()[k] - m0[k]
    return r


def port_pose(sim, uid, port):
    """World position and outward normal of a port."""
    p, R = sim.site(f'{uid}:{port}')
    return p, R[:, 0]


def arm_attach(sim, base: Base, arm, tip, part, hold_port, slot, target, free_port=None, op='arm_attach'):
    """Pick, carry, place, release (catalogue: 31 s nominal, 52.2 s expected).  The arm tip `tip` latches onto the
    part's `hold_port` (its second port or its handling blank) in the cradle, the body carries it to `target` =
    (uid, port) of another body or of a rail-parked body, presents the part's free port level with that face, the
    faces latch, and the tip lets go (load-limited) and backs off.  Only horizontal target faces are scripted."""
    m0 = sim.meters()
    base.exclude.add(part); base._hash = None          # a carried wheel is cargo: it is never commanded
    r = tip_pick(sim, base, arm, tip, part, slot)
    t_grasp = r.get('t_dock')         # pre-dock -> latched -> backed out with the part
    if not r['ok']:
        return _res(sim, m0, False, 'pick: ' + r['cause'], op=op, phase='pick')
    if tipped(sim, base):
        return _res(sim, m0, False, 'pick: the carrier tips with the part in hand', op=op, phase='carry')
    t_pick = sim.d.time - m0['t']
    spec = sim.c.spec(part)
    free_port = free_port or next(p.name for p in spec.ports if p.kind == 'F100' and p.name != hold_port)
    pos, n = port_pose(sim, target[0], target[1])
    if abs(n[2]) > 0.2:
        return _res(sim, m0, False, 'target face is not horizontal: vertical presentation is not scripted', op=op, phase='place')
    site = f'{part}:{free_port}'
    q = arm.solve(site, z=float(pos[2]), pitch=0.0)
    if q is None:
        return _res(sim, m0, False, 'part cannot be presented level at the target face height', op=op, phase='place')
    arm.move(q)

    def tick(s):
        arm.servo(site, z=float(pos[2]), pitch=0.0)
    sim.run(0.6, tick)
    r2 = drive_dock(sim, base, (part, free_port), target, pos, n, tick=tick, retreat=False, pre=PRE + 0.10, op=op)
    if not r2['ok']:
        return _res(sim, m0, False, 'place: ' + r2['cause'], op=op, phase='place', latch=r2.get('latch'))
    arm.hold()
    t_seated = sim.d.time
    ok, u = False, None
    for _ in range(6):
        ok, u = sim.release(tip[0], part)
        if ok:
            break
        sim.run(0.5)
    if not ok:
        return _res(sim, m0, False, 'release refused: tip face at %.2f of its rating' % u, op=op, phase='release', util=u)
    x, y, yaw = base.pose()
    base.line((x - 0.25 * math.cos(yaw), y - 0.25 * math.sin(yaw)), yaw, reverse=True, vmax=0.12)
    base.stop(0.3)
    held = sim.comp[part] == sim.comp[target[0]] and sim.comp[part] != sim.comp[base.core]
    return _res(sim, m0, held, '' if held else 'part did not stay on the target', op=op, t_pick=t_pick, util=u, latch=r2.get('latch'),
                t_grasp=t_grasp, t_place=r2.get('t_dock'), t_local=(t_grasp or 0.0) + (r2.get('t_dock') or 0.0) + (sim.d.time - t_seated))


def rail_park(sim, base: Base, face, plate, port='x-'):
    """Park on a rail dock plate: a drive-dock of one of the body's faces onto the plate; the body stays latched."""
    pos, n = port_pose(sim, plate, port)
    return drive_dock(sim, base, face, (plate, port), pos, n, retreat=False, pre=PRE + 0.05, op='rail_park')


def rail_leave(sim, base: Base, unit, plate):
    """Leave the rail: load-limited release of the plate face, then back away."""
    m0 = sim.meters()
    ok, u = sim.release(unit, plate)
    if not ok:
        why = ('release refused: no mate between %s and %s' % (unit, plate) if u is None else      # gate p2b: u None crashed the format
               'release refused: plate face at %.2f of its rating' % u)
        return _res(sim, m0, False, why, op='rail_leave', util=u)
    mt = base.face_offset(f'{base.core}:x+')
    x, y, yaw = base.pose()
    ps, ns = port_pose(sim, plate, 'x-')
    d = 0.25
    fwd = (ns[0] * math.cos(yaw) + ns[1] * math.sin(yaw)) > 0            # the plate normal points along the heading
    base.line((x + d * ns[0], y + d * ns[1]), yaw, reverse=not fwd, vmax=0.12)
    base.stop(0.3)
    return _res(sim, m0, True, op='rail_leave', util=u)


def helper_morph(p='h_', arm=('JH16', 'JLb')):
    """The helper body used in AS1: ballasted 4-wheel base (core, pack, ballast hub with the second axle, a second
    pack behind it) with a short front arm.  A longer arm tips this base forward with a 1 kg part in hand."""
    from ..bodies import rover
    from ..morph import chain
    m = rover('W4', hub='hubB', p=p)
    m.add(p + 'pk2', 'packE', to=(p + 'hub', 'x-', 'x+'))
    chain(p + 'a', list(arm), root=p + 'core', root_port='x+', m=m)
    return m


# ---------------------------------------------------------------------------------------------- gripper variant
GRIP_REACH = 0.064        # holder face -> gripper palm (60 mm base) + 4 mm stand-off


def _grip(sim, g, f):
    for k in range(len(sim.c.spec(g).drives)):
        if sim.c.acts.get((g, k), (None,))[0] is not None:
            sim.c.ctrl(sim.d, g, float(f), k)


def _in_hand(sim, g, part):
    """Pose of the part in the gripper frame: (x, y, z, pitch) -- the slip read-out."""
    pg, Rg = sim.d.xpos[sim.body(g)], sim.d.xmat[sim.body(g)].reshape(3, 3)
    pp, Rp = sim.d.xpos[sim.body(part)], sim.d.xmat[sim.body(part)].reshape(3, 3)
    r = Rg.T @ (pp - pg); Rr = Rg.T @ Rp
    return np.array([r[0], r[1], r[2], math.asin(float(np.clip(-Rr[2, 0], -1, 1)))])


def _fold(sim, part):
    """Largest |angle| [rad] of the part's own hinges (an unpowered joint module is a free hinge in the jaws)."""
    sp = sim.c.spec(part)
    return max((abs(float(sim.c.q(sim.d, part, k))) for k, dr in enumerate(sp.drives) if dr.kind == 'hinge'), default=0.0)


def grip_attach(sim, base: Base, arm, g, part, slot, target, free_port='x+', force=None, relax=None, press=0.0, op='grip_attach'):
    """Arm attach with the catalogue gripper `g` at the arm tip instead of a tip latch: close the jaws on the part
    where it stands (a pedestal without side rails, its free port pointing away), back out, carry, present the free
    port level at `target` = (uid, port), latch, open, back off.

    The grasp is the one the catalogue gripper has on a module end-on (S3): the pads close on the edges of the end
    flange (or on the sides of a cube module), 4 mm off the palm; a beam's tube cannot be reached.
    `force`  grip force [N] during pick and carry (default: the gripper's rating; the episode clamps the command
             into the gripper's band [grip_min, grip_max])
    `relax`  S3 relax window: grip force [N] the jaws ease to once the faces are inside the capture zone, so that
             the latch's 35 N draw-in can beat the pad friction 2 mu N (None: the grip stays at `force` and the gap
             is closed by whatever can move: a free target rolls in, or the base carries the part in with `press`)
    `press`  creep speed [m/s] of the carrier towards the face during the draw-in
    Grasp-limited outcomes are named 'grasp: ...' so they can be counted apart from docking and stability failures."""
    m0 = sim.meters()
    lim = dict(sim.c.spec(g).limits)
    fmax = float(lim.get('grip_max', 170.0))
    fmin = float(lim.get('grip_min', 5.0))
    force = fmax if force is None else min(force, fmax)
    mt = next(k for k in sim.c.mates if g in (k[0][0], k[1][0]))
    holder, hp = mt[0] if mt[1][0] == g else mt[1]
    site = f'{holder}:{hp}'
    z = slot.pos[2]
    q = arm.solve(site, z=z, pitch=0.0)
    if q is None:
        return _res(sim, m0, False, 'gripper cannot be held level at the cradle height', op=op)
    _grip(sim, g, -fmin)
    arm.move(q)
    want = dict(z=z, pitch=0.0)

    def tick(s):
        arm.servo(site, **want)
    sim.run(0.6, tick)
    n = np.asarray(slot.n, float); pos = np.asarray(slot.pos, float) + GRIP_REACH * n
    pl = _plan(base, (holder, hp), pos, n, PRE + 0.10)
    h, rev, P, Ppre, fx = pl
    base.goto(Ppre[0], Ppre[1], h, tick=tick)
    h, rev, P, Ppre, fx = _plan(base, (holder, hp), pos, n, PRE + 0.10)
    base.align(Ppre, h, reverse=rev, tick=tick)
    p_before = sim.d.xpos[sim.body(part)].copy()
    t_pre = sim.d.time                # aligned at the pre-grasp point: the clock the catalogue's nominal time starts on
    base.line(P, h, reverse=rev, vmax=0.12, vmin=base.V_DOCK, tol=0.001, T=25.0, tick=tick, L=fx)
    base.stop(0.2)
    if np.linalg.norm(sim.d.xpos[sim.body(part)] - p_before) > 0.01:
        return _res(sim, m0, False, 'grasp: the open jaws pushed the part off its pedestal (%.0f mm)' %
                    (1e3 * np.linalg.norm(sim.d.xpos[sim.body(part)] - p_before)), op=op, phase='approach')
    fold0 = _fold(sim, part)
    _grip(sim, g, force); sim.run(1.2, tick)
    h0 = _in_hand(sim, g, part)
    if abs(h0[1]) > 0.01 or abs(h0[2]) > 0.03 or not 0.0 < h0[0] < 0.45:
        return _res(sim, m0, False, 'grasp: jaws closed without the part between them', op=op, phase='grasp', hand=h0.tolist())
    base.line(Ppre, h, reverse=not rev, vmax=0.12, tick=tick); base.stop(0.3)
    slot.uid = None
    h1 = _in_hand(sim, g, part)
    t_pick = sim.d.time - m0['t']
    t_grasp = sim.d.time - t_pre      # final approach, close, back out with the part
    if g in sim.ep.cuts:
        return _res(sim, m0, False, 'grasp: the gripper was cut (%s)' % sim.ep.cuts[g], op=op, phase='lift', t_pick=t_pick)
    if np.linalg.norm((h1 - h0)[:3]) > 0.03 or sim.d.xpos[sim.body(part)][2] < 0.6 * z:
        return _res(sim, m0, False, 'grasp: the part stayed behind or dropped (slip %.0f mm)' % (1e3 * np.linalg.norm((h1 - h0)[:3])),
                    op=op, phase='lift', t_pick=t_pick, slip=(h1 - h0).tolist())
    if tipped(sim, base):
        return _res(sim, m0, False, 'the carrier tips with the part in hand', op=op, phase='carry', t_pick=t_pick)
    pos_t, n_t = port_pose(sim, target[0], target[1])
    fsite = f'{part}:{free_port}'
    wz = dict(z=float(sim.site(site)[0][2]))
    st = dict(relaxed=None)

    def tick3(s):                 # the part is not in the arm's tree: servo the holder face by the part's measured height error
        if part not in s.comp or s.comp[part] == s.comp[base.core]:
            return
        pf, _ = s.site(fsite)
        wz['z'] += 0.02 * (pos_t[2] - pf[2])
        arm.servo(site, z=wz['z'], pitch=0.0)
        if relax is not None and st['relaxed'] is None:
            e = dock_error(s.c, s.d, part, free_port, target[0], target[1], 0)
            if abs(e[1]) < 0.006 and abs(e[0]) < 0.005:
                _grip(s, g, relax); st['relaxed'] = float(s.d.time)
    r2 = drive_dock(sim, base, (part, free_port), target, pos_t, n_t, tick=tick3, retreat=False, pre=PRE + 0.10, op=op, press=press)
    h2 = _in_hand(sim, g, part)
    slip = (h2 - h1).tolist()
    fold = _fold(sim, part) - fold0
    kw = dict(t_pick=t_pick, t_grasp=t_grasp, t_place=r2.get('t_dock'), slip=slip, latch=r2.get('latch'), sag_deg=math.degrees(h1[3]),
              fold_deg=math.degrees(fold), t_relaxed=st['relaxed'])
    t_seated = sim.d.time
    if not r2['ok']:
        if g in sim.ep.cuts:
            why = 'the gripper was cut (%s)' % sim.ep.cuts[g]
        elif abs(fold) > math.radians(5.0):
            why = 'the unpowered joint module folded in the jaws (%.0f deg)' % math.degrees(abs(fold))
        else:
            why = 'place failed with the part in the jaws'
        return _res(sim, m0, False, 'grasp: %s (%s; in-hand slip %.1f mm, %.1f deg)' %
                    (why, r2['cause'], 1e3 * np.linalg.norm((h2 - h1)[:3]), math.degrees(h2[3] - h0[3])), op=op, phase='place', **kw)
    arm.hold()
    _grip(sim, g, -fmin); sim.run(1.0)
    x, y, yaw = base.pose()
    base.line((x - 0.25 * math.cos(yaw), y - 0.25 * math.sin(yaw)), yaw, reverse=True, vmax=0.12)
    base.stop(0.3)
    held = sim.comp[part] == sim.comp[target[0]]
    # t_local: the attach without the transits (final approach + close + back out, pre-dock -> seated, open + back off)
    kw['t_local'] = t_grasp + (kw['t_place'] or 0.0) + (sim.d.time - t_seated)
    return _res(sim, m0, held, '' if held else 'part did not stay on the target', op=op, **kw)
