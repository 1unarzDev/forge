"""Module limits of catalogue v1 that are not F-100 face loads: winding temperature, L-lin axial load and rod side
moment, hub body moment, pivot pin shear, gripper payload, winch line of sight.  The functions here are read-outs on
a running simulation; forge.sim.episode.Episode is the loop that turns them into consequences (trip, slip, break,
drop).  An episode stepped with bare mj_step enforces none of them."""
from __future__ import annotations
import numpy as np
from .compile import THERMAL_TRIP
from .connector import mate_wrenches


def thermal(c, d):
    """(uid, drive) -> winding temperature rise [K] of every drive with a thermal state, powered or torque-off
    (Compiled.heat). THERMAL_TRIP (75 K) is the rise the continuous rating settles at; from cold a load x cont
    reaches it after -tau ln(1 - 1/x^2).  This is a read-out; forge.sim.episode.Episode applies the trip."""
    return c.heat(d)


def tripped(c, d):
    return [k for k, T in thermal(c, d).items() if T >= THERMAL_TRIP]


def joint_loads(c, d):
    """(uid, drive) -> dict(axial [N], radial [N], side [N m]) of every joint with a sensed bearing (L-lin, pivot).
    axial = force through the joint along its axis (the screw load of an L-lin); radial = force across the axis (the
    shear on a pivot pin); side = bending moment at the bearing itself (the sensor site rides on the joint's child
    body, so for a slide it is moved back by the stroke)."""
    out = {}
    for (uid, k), r in c.dsens.items():
        dr = c.spec(uid).drives[k]
        ax = np.array(dr.axis, float)
        f = d.sensordata[r['f']:r['f'] + 3]
        t = d.sensordata[r['t']:r['t'] + 3]
        if dr.kind == 'slide' and r['sign'] > 0:   # site on the moving rod: q beyond the bearing
            t = t + np.cross(c.q(d, uid, k) * ax, f)
        axial = float(f @ ax)
        out[(uid, k)] = dict(axial=axial, radial=float(np.linalg.norm(f - axial * ax)),
                             side=float(np.linalg.norm(t - (t @ ax) * ax)))
    return out


def lin_loads(c, d):
    """(uid, drive) -> dict(axial [N], side [N m], u) of every L-lin.  u > 1: the rod side moment or the static hold
    rating is exceeded."""
    out = {}
    for key, r in joint_loads(c, d).items():
        lim = dict(c.spec(key[0]).limits)
        if 'static_hold' not in lim:
            continue
        out[key] = dict(axial=r['axial'], side=r['side'],
                        u=max(r['side'] / lim.get('rod_side_moment', np.inf), abs(r['axial']) / lim['static_hold']))
    return out


def pin_loads(c, d):
    """(uid, drive) -> shear across the pin [N] of every pivot (limit `pin_shear`)."""
    return {k: r['radial'] for k, r in joint_loads(c, d).items() if 'pin_shear' in dict(c.spec(k[0]).limits)}


def hub_faces(c, d):
    """uid -> (largest moment [N m] any face load puts through the body of a module with a `body_moment` limit, taken
    about the module centre; key of that face).  Tree mates and loop-closing welds."""
    from .connector import loop_sites, weld_wrench
    out = {}
    m = c.model
    faces = [(k, m.site(r['site']).id, w) for (k, r), w in zip(c.mates.items(), mate_wrenches(c, d).values())]
    faces += [(k, s, weld_wrench(m, d, e, s)) for k, (e, s, _) in loop_sites(c).items()]
    for key, sid, w in faces:
        R, p = d.site_xmat[sid].reshape(3, 3), d.site_xpos[sid]
        F, T = R @ w[:3], R @ w[3:]
        for (uid, _) in key:
            if 'body_moment' not in dict(c.spec(uid).limits):
                continue
            ctr = d.xpos[m.body(f'{uid}/p0').id]
            M = float(np.linalg.norm(T + np.cross(p - ctr, F)))
            if M > out.get(uid, (0.0, None))[0]:
                out[uid] = (M, key)
    return out


def hub_moments(c, d):
    """uid -> largest moment [N m] any face load puts through the body of an S-hub (see hub_faces)."""
    return {u: v[0] for u, v in hub_faces(c, d).items()}


def pad_load(c, d, fingers, own, hold=None):
    """Weight [N] a gripper carries on its finger pads: the vertical part of the net contact force between the
    finger bodies and everything that is not the gripper itself, plus the hold force of the pad stick state.
    hold: {(finger body id, part body id): vertical hold force on the part [N]} of the step just taken
    (forge.sim.grasp.PadStiction._Fh).  Once the pads stick the weight sits on that force and the contact rows read
    nothing (S3: 5.6 kg held with a contact reading of zero); the rule must weigh the sum."""
    import mujoco
    m, f, w = c.model, np.zeros(6), np.zeros(3)
    if hold:
        w[2] += sum(float(v) for (fb, ob), v in hold.items() if fb in fingers and ob not in own)
    for i in range(d.ncon):
        con = d.contact[i]
        b1, b2 = int(m.geom_bodyid[con.geom1]), int(m.geom_bodyid[con.geom2])
        if (b1 in fingers) == (b2 in fingers) or (b1 in own and b2 in own):
            continue
        mujoco.mj_contactForce(m, d, i, f)
        w += con.frame.reshape(3, 3).T @ f[:3]
    return float(abs(w[2]))


def winch_cuts(ep):
    """Winches the rules switched off in this episode, with the reason (D0093), from the episode's event log:
    dict(n, by_reason={reason: count}, cuts=[dict(t, unit, reason)]).  Reasons: 'own_housing' (the line ran through
    the housing of its own winch; only with SimOptions.winch_end_contact), 'other_part' (through another module of
    the robot), 'environment' (through anything else), or the rule's own name for the rest ('thermal_trip', ...)."""
    c = ep.c
    units = c.scene.morph.units
    winches = {u for u, t in units.items() if c.cat[t].family == 'C-winch'}
    blocked, cuts = {}, []
    for e in ep.events:
        if e['kind'] == 'line_blocked':
            u = e['key'][0] if isinstance(e['key'], (tuple, list)) else e['key']
            by = str(e.get('by', '')).rpartition('/p')[0]
            blocked[u] = 'own_housing' if by == u else ('other_part' if by in units else 'environment')
        elif e['kind'] == 'cut' and e['key'] in winches:
            r = e.get('reason')
            cuts.append(dict(t=float(e['t']), unit=str(e['key']), reason=blocked.get(e['key'], 'line_blocked') if r == 'line_blocked' else str(r)))
    by_reason = {}
    for x in cuts:
        by_reason[x['reason']] = by_reason.get(x['reason'], 0) + 1
    return dict(n=len(cuts), by_reason=by_reason, cuts=cuts)


OWN_HOUSING_BLOCKS = True     # with SimOptions.winch_end_contact; False only in diagnosis scripts that separate its two parts


def line_depth(m, d, g, p0, p1, n=24):
    """How deep the straight segment p0 -> p1 lies inside geom g [m]: the largest distance, over points of the segment
    that are inside the geom, from the point to the geom's surface (0 when the segment stays outside).  Sampled at n
    points; the distance to the surface is the shortest of the six rays along the geom's own axes (exact for a box,
    a lower bound within a few percent for the round primitives)."""
    import mujoco
    R = d.geom_xmat[g].reshape(3, 3)
    ty, size, pos, mat = int(m.geom_type[g]), m.geom_size[g], d.geom_xpos[g], d.geom_xmat[g]
    deep = 0.0
    for k in range(1, n):
        p = p0 + (p1 - p0) * (k / n)
        best = np.inf
        for a in range(3):
            for sg in (1.0, -1.0):
                x = mujoco.mju_rayGeom(pos, mat, size, p, sg * R[:, a], ty, None)
                best = min(best, x if x >= 0 else -1.0)
        # a point outside has at least one axis ray that misses or it is not enclosed: test enclosure by the pairs
        if best > 0 and _inside(m, d, g, p):
            deep = max(deep, best)
    return deep


def _inside(m, d, g, p):
    """Is world point p inside primitive geom g (box, sphere, capsule, cylinder, ellipsoid)?"""
    import mujoco
    q = d.geom_xmat[g].reshape(3, 3).T @ (p - d.geom_xpos[g])
    s, ty = m.geom_size[g], int(m.geom_type[g])
    G = mujoco.mjtGeom
    if ty == G.mjGEOM_BOX:
        return bool(np.all(np.abs(q) < s))
    if ty == G.mjGEOM_SPHERE:
        return bool(q @ q < s[0] ** 2)
    if ty == G.mjGEOM_ELLIPSOID:
        return bool(((q / s) ** 2).sum() < 1.0)
    if ty == G.mjGEOM_CYLINDER:
        return bool(q[0] ** 2 + q[1] ** 2 < s[0] ** 2 and abs(q[2]) < s[1])
    if ty == G.mjGEOM_CAPSULE:
        z = float(np.clip(q[2], -s[1], s[1]))
        return bool(q[0] ** 2 + q[1] ** 2 + (q[2] - z) ** 2 < s[0] ** 2)
    return False


OWN_HELD = 0.1       # s: how long the end must bear on the housing with its line through it before the line counts as blocked.
                     # The time of the audit guard of D0092 (a line-end excursion is "held" after 0.1 s): the rule exists to
                     # stop held states, and a swinging end that brushes the underside of its housing is not one
_OWN_SINCE = {}      # (id of the data, fairlead site) -> (time since which the condition has held without a break, last time asked)


def _touching(m, d, body_a, body_b):
    """Is there a closed contact between a geom of body_a and a geom of body_b?"""
    for i in range(d.ncon):
        con = d.contact[i]
        if con.dist <= 0.0 and {int(m.geom_bodyid[con.geom1]), int(m.geom_bodyid[con.geom2])} == {body_a, body_b}:
            return True
    return False


def line_blocked(c, d, ex, bob, winch_body, bob_body, margin=0.02):
    """Name of the body a winch line passes through between the fairlead site `ex` and the bob site `bob`, or None.
    The line is a straight tendon that ignores geometry, so an obstructed line is a state the simulator cannot
    represent; the episode loop stops the winch there.  The winch's own body and whatever hangs from the bob are
    not obstructions.  With SimOptions.winch_end_contact (T10b) the winch's own housing IS one when the line end
    bears on the housing for longer than OWN_HELD while the line to it passes through the housing's body (the straight segment lies deeper
    than `margin` inside a housing geom, line_depth).  That is the state the straight tendon gets wrong in a way
    that matters: the drive pulls the end into the face it rests on, where a real line would drag it over the edge
    to the fairlead.  An end that hangs, swings or slides behind the fairlead face without touching the housing is
    not blocked: a real line bends over the lip of the fairlead and the edge of the housing there; the straight
    tendon lets such an end reach further under the housing than the bent line would (26 mm in the swing of
    tests/sim/test_simf.py, T4), and nothing is pressed into anything.  As first built the rule fired on any end
    whose line met the housing more than `margin` before the fairlead, touching or not: it cut the drive of a free
    swing at 0.23 s (SIM-EPISODE on the candidate pin) and 62 of 75 winches of canary seed 20261217."""
    import mujoco
    m = c.model
    p0, p1 = d.site_xpos[ex], d.site_xpos[bob]
    v = p1 - p0
    Ln = float(np.linalg.norm(v))
    if Ln < 2 * margin:
        return None
    if OWN_HOUSING_BLOCKS and getattr(c.scene.opts, 'winch_end_contact', False):
        key = (id(d), int(ex))
        on = _touching(m, d, winch_body, bob_body) and any(
            line_depth(m, d, g, p0, p1) > margin for g in range(m.ngeom)
            if int(m.geom_bodyid[g]) == winch_body and (m.geom_contype[g] or m.geom_conaffinity[g]))
        t0, seen = _OWN_SINCE.get(key, (None, None))
        now = float(d.time)
        if not on:
            _OWN_SINCE.pop(key, None)
        elif t0 is None or not (0.0 <= now - seen <= 2.5 * m.opt.timestep):    # first time, or not asked every step
            if len(_OWN_SINCE) > 4096:                                           # ids of data long gone
                _OWN_SINCE.clear()
            _OWN_SINCE[key] = (now, now)
        elif now - t0 <= OWN_HELD:
            _OWN_SINCE[key] = (t0, now)
        else:
            _OWN_SINCE.pop(key, None)
            return m.body(winch_body).name
    gid = np.zeros(1, np.int32)
    dist = mujoco.mj_ray(m, d, p0, v / Ln, None, 1, winch_body, gid)
    if dist < 0 or dist > Ln - margin:
        return None
    b = int(m.geom_bodyid[gid[0]])
    x = b
    while x > 0:
        if x == bob_body:
            return None
        x = int(m.body_parentid[x])
    return m.body(b).name


# ---------------------------------------------------------------------------------------------- world-fixed trees (AS1 #3)
UNDEFINED = 1e9      # N: no catalogue module carries this; a constraint force above it is a blocked contact, not a load


def mount_wrench(c, d, uid):
    """(force [3], torque [3]) the world puts on the compliantly mounted assembly rooted at `uid` (Scene.mount), world
    axes, torque about the origin of the root body.  Read from the constraint force of the mounting weld."""
    import mujoco
    m = c.model
    eq = m.equality(c.mounts[uid]).id
    rows = np.where((d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id == eq))[0]
    out = np.zeros(6)
    if len(rows):
        f = np.zeros(d.nefc); f[rows] = d.efc_force[rows]
        q = np.zeros(m.nv)
        mujoco.mj_mulJacTVec(m, d, q, f)
        b = m.body(f'{uid}/p0').id
        a = int(m.jnt_dofadr[m.body_jntadr[b]])
        out[:3] = q[a:a + 3]
        out[3:] = d.xmat[b].reshape(3, 3) @ q[a + 3:a + 6]
    return out


def blocked_contacts(c, d, limit=UNDEFINED):
    """Contacts whose force is undefined: [(geom name 1, geom name 2, force)] with a normal force above `limit`.
    They arise where a part of a rigidly world-fixed tree (Scene.fixed without Scene.mount) touches static geometry
    or another fixed tree: no degree of freedom lets the contact give way.  The mate force/torque sensors of that
    tree read the same undefined force; mount the tree (Scene.mount) to get real wrenches."""
    import mujoco
    m, out, f = c.model, [], np.zeros(6)
    for i in range(d.ncon):
        mujoco.mj_contactForce(m, d, i, f)
        if not np.isfinite(f[0]) or abs(f[0]) > limit:
            k = d.contact[i]
            out.append((m.geom(int(k.geom1)).name or str(int(k.geom1)), m.geom(int(k.geom2)).name or str(int(k.geom2)), float(f[0])))
    return out


def wrenches_valid(c, d, limit=UNDEFINED):
    """Mate.key() -> True when the tree-mate wrench is a finite physical load (see blocked_contacts)."""
    return {k: bool(np.all(np.isfinite(w)) and np.abs(w[:3]).max() < limit) for k, w in mate_wrenches(c, d).items()}
