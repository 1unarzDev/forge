"""Gripper pad contact model (S3, closes V0-4 and AS1 request 8): pad stiction, the grasp rule and the grasp monitor.

What the engine gives.  A pad and a part meet in a patch of 1-8 contact points with elliptic friction cones.  The
patch carries a shear force up to mu N and a moment about the pad normal up to mu N r_p, with r_p the N-weighted mean
distance of the contact points from the centre of pressure.  Inside that limit a soft contact does not stick: its
friction rows are viscous (f = -D (a + b v)), so a gripped part creeps in proportion to load x time (V0-4: 4.9 mm per
minute held, 5.8 mm carried; a cantilevered module turns at about 0.5 deg/s, AS1).

PadStiction (Episode hook).  Every (finger, gripped body) pair gets a hold wrench in the pad plane: a shear force
F_h and a moment M_h about the pad normal through the centre of pressure.  It is the stick state of the pad, fed by
the friction wrench (F_c, M_c) the engine's contact rows carried in the last step:

    (F_h, M_h) <- (F_h, M_h) + (dt / T_REL) (F_c, M_c)
    then clamped so that  |(F_h, M_h)|_E <= 1  and  |(F_c + F_h, M_c + M_h)|_E <= 1,
    |(F, M)|_E = sqrt((|F| / mu N)^2 + (M / (mu N r_p))^2)      (elliptic limit of the patch)

It is the contact counterpart of forge.sim.stiction.JointStiction (same law, same reason for writing it on the force
and not on a position anchor):

  stick   the load moves from the creeping rows to the hold wrench in T_REL = 50 ms, the rows' shear goes to zero
          and with it the creep velocity.  Travel of a load F applied from rest: F T_REL / c, c = creep damper of
          the rows (1 kg box, 20 N jaws: 4 um).
  slip    the engine's rows saturate (their wrench reaches the ellipse) and the clamp leaves the hold wrench
          nothing: the native cones decide.
  limit   the sum stays inside the ellipse mu N x mu N r_p, the patch's own limit in pure shear and in pure torsion
          (up to the one-step age of the engine's wrench).  The hook therefore never lets a grip hold what the
          patch could not; it only removes the creep below the limit.  The normal force is untouched: grip force,
          crush limit and face loads read as before.  The payload rule does not: the episode loop weighs the pad
          contact forces, and a weight that sits on the hold wrench is not in them.  PadStiction therefore applies
          the same rule to the sum itself (`_payload_rule`: event 'payload', gripper cut, latched).
  carry   what is left on a turning gripper is not friction creep.  The engine constrains J qacc of a contact row
          to the reference a = -b u (u = J v the row velocity, b = 2 / (0.95 tc)) and leaves out the velocity-product
          term Jdot v, which for a part carried on a circle of radius R at rate w is the centripetal a_c = w^2 R
          along the pads.  A friction row has no position term, so nothing bounds the error: per step the row goes
          from u to (1 - b dt) u and the turning Jacobian adds dt a_c, the steady row velocity is a_c / b and the part
          drifts outward at a_c (1 / b - dt / 2): independent of grip force and of the friction model (measured
          1.31 mm per 60 s in the V0-4 carry at 2 ms, 1.29 predicted; 6-8 mm in one gripper attach, where the base
          turns at 1.2 rad/s with the part 0.5 m out; docs/experiments/S3E/SIMC.md).
          `mid` (called by the episode between mj_step1 and mj_step2) completes the reference of the two friction
          rows of every pad contact:  a <- a - kappa t . (Jdot_2 - Jdot_1)(p) v,  kappa = 1 - b dt / 2.
          kappa = 1 is the continuous-time constraint; with it the discrete scheme still drifts at -a_c dt / 2
          (the row is exact at the start of the step, the Jacobian turns during it); kappa = 1 - b dt / 2 makes the
          mean relative velocity over the step zero (`midpoint`, default).  Nothing is tuned: b is read from the
          row, dt from the model.  With it the carry has no secular drift at 8 ms and at 4 ms pad damping, at 2 ms
          and 0.5 ms steps, up to three times the arm's joint speed.  `convective=False` gives the bare rows back.
          What remains is reversible: while the wrist moves the part trails the pads by about v / b times
          dt kd / I (the implicit integrator slows the servo-damped wrist after the constraint solve), 0.24 mm at
          the V0-4 swing and 2 ms, and it is back when the wrist stops.
          An integral position anchor (`anchor=True`) was tried before (S3): pulling a part back through the
          creeping rows costs an internal force c v that loads the rows to 0.8-1.0 of their cone and makes the grip
          slip at 0.5 ms: rejected, off by default, kept for the record.
  energy  the hold wrench opposes the sliding that built it and is bounded; `work` is the net energy the hook has
          put into the system.

The wrench goes through xfrc_applied as an equal and opposite pair at the centre of pressure; `_x` follows the
forge.validate.audit convention.  The model is not changed.

Grasp rule (statics, for tests and planners): `jaw_force_needed`, `holds`.
GraspMonitor (Episode hook): per-gripper read-out of the patch loads and the `crush` flag of fragile objects
(env.Box(crush=...)): the raw contact force any one body puts on the object, every physics step."""
from __future__ import annotations
import math
import numpy as np
import mujoco
from .stiction import XfrcSource, ALPHA, T_REL

ANCHOR_MAX = 2.0        # with anchor=True the hold wrench alone may reach this many friction limits; without, one
G = 9.81


# ---------------------------------------------------------------------------------------------- statics
def _cross(a, b):
    """Cross product of two 3-vectors (numpy's own costs 50 us a call on small arrays)."""
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def patch_radius(a, b, n=4):
    """Torsion arm r_p [m] of a rectangular a x b patch [m]: n=4 -> corner contacts (what the engine's box-box patch
    is: r = half diagonal), n=0 -> uniform pressure (mean distance from the centre)."""
    if n == 4:
        return 0.5 * math.hypot(a, b)
    x = (np.arange(200) + 0.5) / 200 - 0.5
    X, Y = np.meshgrid(a * x, b * x)
    return float(np.hypot(X, Y).mean())


def jaw_force_needed(mass, mu, r_p, lever=0.0, accel=0.0, g=G, pads=2):
    """Jaw force [N] at which a two-pad friction grip just holds a part of `mass` whose centre of mass is `lever` [m]
    from the pad centre across the pad normal (so the weight also twists the patch), under an extra acceleration
    `accel` along gravity: per pad sqrt((W/2)^2 + (W lever / 2 r_p)^2) <= mu N (elliptic limit)."""
    W = mass * (g + accel)
    if lever and r_p <= 0:
        return math.inf
    return math.hypot(W / pads, (W * lever / pads / r_p) if lever else 0.0) / mu


def holds(mass, mu, N, r_p, lever=0.0, accel=0.0, g=G):
    """(holds?, utilisation) of the elliptic friction limit at jaw force N."""
    need = jaw_force_needed(mass, mu, r_p, lever, accel, g)
    u = need / max(N, 1e-12)
    return u <= 1.0, u


def rock_limit(mass, N, half_len, lever, g=G):
    """Utilisation of the pad's rocking limit when the weight moment acts ABOUT AN AXIS IN THE PAD PLANE (jaws above
    and below the part): the normal pressure shifts to the pad edge; per pad M <= N x half pad length. > 1: the part
    peels out of the jaws."""
    return mass * g * lever / 2.0 / max(N * half_len, 1e-12)


# ---------------------------------------------------------------------------------------------- contact read-out
def _grippers(c):
    """uid -> (set of finger body ids, set of all own body ids) for every G-grip unit of the scene."""
    m, out = c.model, {}
    for u in c.scene.morph.units:
        sp = c.spec(u)
        if sp.family != 'G-grip':
            continue
        fingers = {m.body(f'{u}/p{k}').id for k in range(1, sp.nparts)}
        out[u] = (fingers, fingers | {m.body(f'{u}/p0').id})
    return out


def _masks(m, grippers):
    """(finger?[nbody], gripper index of every own body[nbody] or -1) for the contact filter."""
    fing, own = np.zeros(m.nbody, bool), np.full(m.nbody, -1)
    for i, (fingers, bodies) in enumerate(grippers.values()):
        fing[list(fingers)] = True
        own[list(bodies)] = i
    return fing, own


def patches(m, d, grippers, masks=None):
    """(finger body, other body) -> patch dict, from the contacts of the last solved step.
    N normal force, n unit normal (world, from the pad into the part), p centre of pressure (world), r torsion arm,
    F net force on the part (world), Ft its shear part, M moment of the contact forces about the normal through p,
    mu N-weighted friction, c creep damper of the friction rows [N s/m], npt contact points."""
    nc = d.ncon
    if not grippers or nc == 0:
        return {}
    fing, own = masks or _masks(m, grippers)
    con = d.contact
    b1, b2 = m.geom_bodyid[con.geom1[:nc]], m.geom_bodyid[con.geom2[:nc]]
    adr = con.efc_address[:nc]
    s1 = fing[b1] & (own[b2] != own[b1])             # geom1 is a pad, geom2 something that is not this gripper
    s2 = fing[b2] & (own[b1] != own[b2]) & ~s1
    idx = np.flatnonzero((s1 | s2) & (adr >= 0) & (con.dim[:nc] >= 3))
    if not len(idx):
        return {}
    if m.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC:
        f = d.efc_force[adr[idx][:, None] + np.arange(3)]
    else:
        f, f6 = np.zeros((len(idx), 3)), np.zeros(6)
        for j, i in enumerate(idx):
            mujoco.mj_contactForce(m, d, int(i), f6); f[j] = f6[:3]
    keep = f[:, 0] > 0
    idx, f = idx[keep], f[keep]
    if not len(idx):
        return {}
    sg = np.where(s1[idx], 1.0, -1.0)
    R = con.frame[idx].reshape(-1, 3, 3)
    Fw = sg[:, None] * (f[:, :, None] * R).sum(1)    # force on the part, world
    nw = sg[:, None] * R[:, 0]
    pos = con.pos[idx]
    mu = con.friction[idx, 0]
    cd = d.efc_D[adr[idx] + 1] * d.efc_KBIP[adr[idx] + 1, 1]
    fb = np.where(s1[idx], b1[idx], b2[idx]); ob = np.where(s1[idx], b2[idx], b1[idx])
    out = {}
    for key in set(zip(fb.tolist(), ob.tolist())):
        k = (fb == key[0]) & (ob == key[1])
        Nk = f[k, 0]
        N = float(Nk.sum())
        n = Nk @ nw[k]
        n = n / max(np.linalg.norm(n), 1e-12)
        p = (Nk @ pos[k]) / N
        F = Fw[k].sum(0)
        rel = pos[k] - p
        rel = rel - np.outer(rel @ n, n)
        out[key] = dict(N=N, n=n, p=p, r=float(Nk @ np.linalg.norm(rel, axis=1)) / N, F=F, Ft=F - (F @ n) * n,
                        M=float(_cross(rel.T, Fw[k].T).sum(1) @ n), mu=float(Nk @ mu[k]) / N, c=float(cd[k].sum()), npt=int(k.sum()))
    return out


def _util(P):
    """Elliptic utilisation of a patch's own friction wrench."""
    lim = P['mu'] * P['N']
    if lim <= 0:
        return 1.0
    return math.hypot(np.linalg.norm(P['Ft']) / lim, P['M'] / (lim * P['r']) if P['r'] > 1e-6 else 0.0)


# ---------------------------------------------------------------------------------------------- pad stiction
class PadStiction(XfrcSource):
    """Episode hook: stick/slip complement of the gripper pad contacts (see the module docstring)."""

    def __init__(self, t_rel=T_REL, fresh=True, anchor=False, convective=True, midpoint=True):
        self.t_rel, self.fresh, self.anchor, self.convective, self.midpoint = t_rel, fresh, anchor, convective, midpoint
        self.mid_active = False     # set in rebind: the episode takes the split step and calls mid() when true
        self.aref_n = 0             # friction rows whose reference was completed so far (read-out for audits)
        self.aref_peak = 0.0        # largest velocity-product term put into a row [m/s^2]
        self.hold = {}          # (finger body name, part body name) -> dict(F = shear in the finger frame, M)
        self.work = 0.0         # net energy put into the system [J]
        self.last = {}          # pair -> dict(Fh, Mh, native, util, N, r) of the last step (read-out)

    def rebind(self, ep):
        self._x_init(ep)
        self.grip = _grippers(ep.c)
        self.masks = _masks(ep.c.model, self.grip)
        self.P = {}
        self._Fh = {}                                # vertical part of the hold force put on each part in this step
        self._wf = getattr(self, '_wf', {})          # gripper -> filtered carried weight
        self.payload = {u: dict(ep.c.spec(u).limits)['payload'] for u in self.grip if 'payload' in dict(ep.c.spec(u).limits)}
        self.beta = min(ALPHA, ep.c.model.opt.timestep / self.t_rel)
        self.mid_active = bool(self.convective and self.grip
                               and ep.c.model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC)
        self._jd = np.zeros((3, ep.c.model.nv))

    def mid(self, ep):
        """Complete the reference acceleration of the pad friction rows with the velocity-product term the engine
        leaves out (module docstring, 'carry').  Called between mj_step1 and mj_step2: contacts, Jacobians, qvel and
        efc_aref belong to the state being stepped.  Row velocity = t . (v_2(p) - v_1(p)) (geom2 minus geom1, contact
        frame); its true rate is J qacc + Jdot v, the engine constrains J qacc alone, so aref <- aref - t . (Jdot_2 -
        Jdot_1)(p) v.  The rotation of the contact frame times the sliding velocity is left out (zero in stick; a
        sliding row is saturated and does not follow its reference).  Only the two friction rows of a pad contact;
        the normal row has a position term that bounds the same error at a_n tc^2 (micrometres)."""
        m, d = ep.c.model, ep.d
        nc = d.ncon
        if nc == 0:
            return
        fing, own = self.masks
        con = d.contact
        b1, b2 = m.geom_bodyid[con.geom1[:nc]], m.geom_bodyid[con.geom2[:nc]]
        adr = con.efc_address[:nc]
        sel = ((fing[b1] & (own[b2] != own[b1])) | (fing[b2] & (own[b1] != own[b2]))) & (adr >= 0) & (con.dim[:nc] >= 3)
        jd, v, dt = self._jd, d.qvel, m.opt.timestep
        for i in np.flatnonzero(sel):
            p = con.pos[i]
            mujoco.mj_jacDot(m, d, jd, None, p, int(b2[i]))
            a = jd @ v
            mujoco.mj_jacDot(m, d, jd, None, p, int(b1[i]))
            a -= jd @ v
            r = slice(adr[i] + 1, adr[i] + 3)
            c = con.frame[i].reshape(3, 3)[1:3] @ a
            if self.midpoint:
                c = c * np.clip(1.0 - 0.5 * dt * d.efc_KBIP[r, 1], 0.0, 1.0)
            d.efc_aref[r] -= c
            self.aref_n += 2
            self.aref_peak = max(self.aref_peak, float(np.abs(c).max()))

    def post(self, ep):
        if not self.grip:
            return
        m, d = ep.c.model, ep.d
        if self._live:           # power of the pair of wrenches = work rate of the hold wrench on the relative motion
            v = np.zeros(6)
            for b in np.flatnonzero(np.abs(self._x).max(1) > 0):
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, int(b), v, 0)
                vc = v[3:] + _cross(v[:3], d.xipos[b] - d.xpos[b])
                self.work += float(self._x[b, :3] @ vc + self._x[b, 3:] @ v[:3]) * m.opt.timestep
        self._x_take(ep)
        self.P = patches(m, d, self.grip, self.masks)
        self.P_time = float(d.time)
        if self.payload and self._payload_rule(ep):
            return                                   # the gripper was cut: the scene has been recompiled and rebound
        for (fb, ob), P in self.P.items():       # contact geometry in the finger frame (the poses in `d` are one step old)
            Rf = d.xmat[fb].reshape(3, 3)
            P['pf'], P['nf'] = Rf.T @ (P['p'] - d.xpos[fb]), Rf.T @ P['n']

    def _payload_rule(self, ep):
        """The gripper payload rating on what the pads really carry.  The episode loop weighs the pad CONTACT forces
        (forge.sim.limits.pad_load); once the pads stick, the weight sits on the hold wrench and that reading goes to
        zero, so the same rule (same 30 ms filter, same consequence: gripper cut, latched) is applied here to the sum."""
        m, d = ep.c.model, ep.d
        a = m.opt.timestep / (getattr(ep, 'tau', 0.03) + m.opt.timestep)
        for u, (fingers, own) in self.grip.items():
            if u not in self.payload or u in ep.c.scene.off or u in getattr(ep, 'cuts', {}):
                continue
            w = 0.0
            for (fb, ob), P in self.P.items():
                if fb in fingers:
                    w += float(P['F'][2]) + float(self._Fh.get((fb, ob), 0.0))
            v = self._wf.get(u, 0.0)
            v += a * (abs(w) - v)
            self._wf[u] = v
            if v > self.payload[u] * G and hasattr(ep, 'cut'):
                ep.log('payload', u, carried_N=float(v), by='PadStiction')
                self._wf.pop(u, None)
                ep.cut(u, 'payload')
                return True
        return False

    def pre(self, ep):
        if not self.grip:
            return
        m, d = ep.c.model, ep.d
        name = lambda b: m.body(b).name
        seen = set()
        self.last = {}
        self._Fh = {}
        if self.P and self.fresh:
            # after mj_step the body poses in `d` are one step old; the pair of wrenches must act at the current ones
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        for (fb, ob), P in self.P.items():
            key = (name(fb), name(ob))
            seen.add(key)
            lim, r = P['mu'] * P['N'], P['r']
            H = self.hold.get(key)
            if H is None:
                H = self.hold[key] = dict(F=np.zeros(3), M=0.0)
            if lim <= 0:
                H['F'], H['M'] = np.zeros(3), 0.0
                continue
            Rf = d.xmat[fb].reshape(3, 3)
            n, p = Rf @ P['nf'], d.xpos[fb] + Rf @ P['pf']
            tors = r > 1e-6
            a = np.append(P['Ft'] / lim, P['M'] / (lim * r) if tors else 0.0)
            Fh = Rf @ H['F']
            Fh = Fh - (Fh @ n) * n
            b = np.append(Fh / lim, H['M'] / (lim * r) if tors else 0.0) + self.beta * a
            if self.anchor:
                Ro, xo = d.xmat[ob].reshape(3, 3), d.xpos[ob]
                if 'af' not in H:
                    H.update(af=P['pf'].copy(), ao=Ro.T @ (p - xo), R0=Rf.T @ Ro)
                e = (xo + Ro @ H['ao']) - (d.xpos[fb] + Rf @ H['af'])
                et = e - (e @ n) * n
                H['af'] = H['af'] + Rf.T @ (e - et)              # nothing along the normal: the anchor rides with it
                q, rv = np.zeros(4), np.zeros(3)
                mujoco.mju_mat2Quat(q, (H['R0'].T @ Rf.T @ Ro).flatten())
                mujoco.mju_quat2Vel(rv, q, 1.0)
                th = float(rv @ (Ro.T @ n))
                ka = P['c'] / (4.0 * self.t_rel)
                b = b - self.beta * ka / lim * np.append(et, r * th if tors else 0.0)
            bound = False
            nb = float(np.linalg.norm(b))
            bmax = ANCHOR_MAX if self.anchor else 1.0
            if nb > bmax:
                b, nb, bound = b * (bmax / nb), bmax, True
            aa = float(a @ a)
            if nb > 0 and float((a + b) @ (a + b)) > 1.0:        # the sum must stay inside the ellipse
                ab, bb = float(a @ b), nb * nb
                b = b * (0.0 if aa >= 1.0 else min(1.0, max(0.0, (-ab + math.sqrt(ab * ab + bb * (1.0 - aa))) / bb)))
                bound = True
            if bound and self.anchor:                            # slipped: it sticks where it is now
                H.update(af=P['pf'].copy(), ao=Ro.T @ (p - xo), R0=Rf.T @ Ro)
            Fh, Mh = b[:3] * lim, (b[3] * lim * r if tors else 0.0)
            H['F'], H['M'] = Rf.T @ Fh, float(Mh)
            self.last[key] = dict(Fh=float(np.linalg.norm(Fh)), Mh=float(Mh), N=P['N'], r=r, native=math.sqrt(aa),
                                  util=float(np.linalg.norm(a + b)))
            if not (np.any(Fh) or Mh):
                continue
            self._Fh[(fb, ob)] = float(Fh[2])
            T = Mh * n
            self._x[ob, :3] += Fh
            self._x[ob, 3:] += T + _cross(p - d.xipos[ob], Fh)
            self._x[fb, :3] -= Fh
            self._x[fb, 3:] -= T + _cross(p - d.xipos[fb], Fh)
        for key in [k for k in self.hold if k not in seen]:      # contact lost: the stick state is gone with it
            del self.hold[key]
        if np.any(self._x):
            self._x_put(ep)


# ---------------------------------------------------------------------------------------------- monitor
class GraspMonitor:
    """Episode hook: grasp read-out and the crush flag.

    grips[uid] after every step: dict(N per jaw (mean of the pads in contact), util = elliptic friction utilisation
    of the most loaded pad (engine rows + PadStiction when `stiction` is given; one step old then), parts = names of the gripped bodies).
    Fragile objects: every env.Box of the scene with `crush` set (or `fragile={body name: limit}`); when the raw
    contact force any ONE body puts on the object exceeds the limit at any physics step, the object is listed in
    `crushed` and the event 'crush' is logged once.  Nothing is enforced here: a task guard decides what a crushed
    object costs; the gripper force band and the payload rule stay in the episode loop."""

    def __init__(self, fragile=None, stiction=None, t_arm=0.3):
        self.fragile_in = dict(fragile or {})
        self.stiction = stiction
        self.t_arm = t_arm
        self.crushed = {}        # body name -> dict(t, force, limit, by)
        self.peak = {}           # body name -> largest single-body contact force [N]
        self.grips = {}
        self.util_peak = {}

    def rebind(self, ep):
        m = ep.c.model
        self.grip = _grippers(ep.c)
        fr = dict(self.fragile_in)
        for e in ep.c.scene.env:
            if getattr(e, 'crush', None) is not None:
                fr.setdefault(e.name, float(e.crush))
        self.fragile = {}
        for nm, lim in fr.items():
            try:
                self.fragile[m.body(nm).id] = (nm, lim)
            except KeyError:
                pass
        self.static = {b for b in range(m.nbody) if m.body_weldid[b] == 0}

    def post(self, ep):
        m, d = ep.c.model, ep.d
        if self.fragile and d.time >= self.t_arm:
            f6, per = np.zeros(6), {}
            for i in range(d.ncon):
                k = d.contact[i]
                b1, b2 = int(m.geom_bodyid[k.geom1]), int(m.geom_bodyid[k.geom2])
                for o, other in ((b1, b2), (b2, b1)):
                    if o in self.fragile and other not in self.static:       # resting on a support is not crushing
                        mujoco.mj_contactForce(m, d, i, f6)
                        per[(o, other)] = per.get((o, other), 0.0) + k.frame.reshape(3, 3).T @ f6[:3]
            for (o, other), F in per.items():
                nm, lim = self.fragile[o]
                x = float(np.linalg.norm(F))
                self.peak[nm] = max(self.peak.get(nm, 0.0), x)
                if x > lim and nm not in self.crushed:
                    self.crushed[nm] = dict(t=float(d.time), force=x, limit=lim, by=m.body(other).name)
                    ep.log('crush', nm, force=x, limit=lim, by=m.body(other).name)
        if self.grip:
            st = self.stiction
            P = st.P if (st is not None and getattr(st, 'P_time', None) == float(d.time)) else patches(m, d, self.grip)
            self.grips = {}
            for u, (fingers, own) in self.grip.items():
                mine = {k: v for k, v in P.items() if k[0] in fingers}
                if not mine:
                    self.grips[u] = dict(N=0.0, util=0.0, parts=[])
                    continue
                util = 0.0
                for k, v in mine.items():
                    h = self.stiction.last.get((m.body(k[0]).name, m.body(k[1]).name)) if self.stiction is not None else None
                    util = max(util, h['util'] if h else _util(v))
                self.grips[u] = dict(N=float(np.mean([v['N'] for v in mine.values()])), util=float(util),
                                     parts=sorted({m.body(k[1]).name for k in mine}),
                                     r=float(np.mean([v['r'] for v in mine.values()])),
                                     npt=int(sum(v['npt'] for v in mine.values())))
                self.util_peak[u] = max(self.util_peak.get(u, 0.0), float(util))
