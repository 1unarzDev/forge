"""V1 static screen (GEN/PLAN.md s1.1, pipeline stage 3): check(BodySpec) -> {valid, screen, reasons, prune}.

    valid    V0 validity recomputed from scratch (forge.gen.bodyspec.validate): geometry and counting, exact
    screen   analytic statics and tipping of the body under its own weight in up to 8 joint poses:
               tip     signed distance of the centre of mass from the edge of the support polygon (ground contacts
                       on the datum); negative = outside
               joint   gravity torque (hinge) or axial force (slide) over the continuous and the peak rating;
                       rod side moment of a linear actuator; moment a free pivot would have to carry
               face    combined tension + bending + torsion, shear and compression of every mate over the working
                       limit (work_fraction x break load of the catalogue dock; K-wrist and twist-joint overrides)
             screen['ok'] = at zero pose the body does not tip, and some sampled ground-clear pose is held at
             continuous ratings inside the face working limits without tipping
    prune    ALWAYS False in the default mode.

THE SCREEN IS A RULE, NOT A MEASUREMENT.  Per D0048 (owner STOP rule; same one-sided licence as D0045) a rule may
prune only after its false-infeasible rate has been measured on held-out simulated bodies.  Until a decision line
says so, Screen.mode stays 'annotate': the verdict and its margins are features of the value model (features()),
never a filter.  Screen(mode='prune') refuses to construct without the id of the decision that licensed it.

No task load is applied (a task evaluator does that); poses are not checked for self-collision analytically
(pose_collisions does it with the compiled model when asked).  Loads in a closed loop are statically indeterminate:
they are computed on the spanning tree and the body is marked `indeterminate`.

sim_settle() compiles a body in MuJoCo and lets it settle.  It exists for the grammar's compile property test
(tests/gen, docs/experiments/GEN/rep) and is NOT a source of results: the simulator is used before its v1.0 gate."""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from .bodyspec import (default_types, validate, hull, DATUM, LINE0, catalogue, mate_pose)

G = 9.81
GROUND_TOL = 3e-3


@dataclass(frozen=True)
class Screen:
    mode: str = 'annotate'       # 'annotate' (default) | 'prune'
    licence: str = ''            # decision id that licensed pruning on held-out sim numbers (required for 'prune')
    max_poses: int = 8
    tip_margin: float = 0.0      # m the centre of mass must stay inside the support polygon

    def __post_init__(self):
        assert self.mode in ('annotate', 'prune'), self.mode
        if self.mode == 'prune' and not self.licence:
            raise PermissionError('the V1 screen may prune only under a decision line that reports its held-out '
                                  'false-infeasible rate (D0048): pass licence="D0xxx"')


ANNOTATE = Screen()


# ====================================================================================================== kinematics
def _rot(axis, th):
    a = np.array(axis, float); a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)


def _part_frames(info, q):
    """Frame (R, t) of every part in the module's zero frame at drive positions q.  Points of a part are given in
    zero-frame coordinates (part offsets included), so a frame is the displacement from the zero pose.  The bob of a
    winch is drawn in to the fairlead (its weight acts there whatever the line length)."""
    out = [(np.eye(3), np.zeros(3))]
    for i, d in enumerate(info.spec.drives):
        v = float(q[i]) if i < len(q) else 0.0
        if d.mirror >= 0:
            v = float(q[d.mirror]) * d.ratio if d.mirror < len(q) else 0.0
        if d.kind == 'hinge':
            Rj = _rot(d.axis, v); c = np.array(d.anchor, float)
            out.append((Rj, c - Rj @ c))
        elif d.kind == 'slide':
            out.append((np.eye(3), v * np.array(d.axis, float)))
        elif d.kind == 'tendon':
            out.append((np.eye(3), -LINE0 * np.array(d.axis, float)))
        else:
            out.append((np.eye(3), np.zeros(3)))
    return out


def joints(spec, types=None):
    """[(unit, drive)] of the position-controlled hinges and slides (the degrees of freedom a pose sets)."""
    T = types or default_types()
    return [(u, i) for u, ty in enumerate(spec.types) for i, d in enumerate(T[ty].spec.drives)
            if d.mode == 'pos' and d.kind in ('hinge', 'slide')]


def fk(spec, q=None, types=None):
    """World frame (R, t) of every part of every unit: frames[unit][part], for q = {(unit, drive): position}."""
    T = types or default_types()
    q = q or {}
    info = [T[t] for t in spec.types]
    qu = [[q.get((u, i), 0.0) for i in range(len(info[u].spec.drives))] for u in range(spec.n)]
    frames = [None] * spec.n

    def place(u, e, E):
        pf = _part_frames(info[u], qu[u])
        Re, te = pf[e]
        M = (E[0] @ Re.T, E[1] - E[0] @ Re.T @ te)
        frames[u] = [(M[0] @ Rk, M[0] @ tk + M[1]) for Rk, tk in pf]
    place(0, 0, (np.eye(3), np.zeros(3)))
    for i, (par, pp, cp, roll) in enumerate(spec.edges):
        u = i + 1
        k = info[par].port(pp).part
        R0, t0 = mate_pose(np.eye(3), np.zeros(3), info[par], pp, info[u], cp, roll)
        Pk = frames[par][k]
        place(u, info[u].port(cp).part, (Pk[0] @ R0, Pk[0] @ t0 + Pk[1]))
    return frames


def pose_set(spec, types=None, max_poses=8):
    """[(name, q)]: zero, all joints at +-50 % and +-100 % of their reach (a hinge to its limit or 90 deg, a slide
    to its stroke), and the two alternating-sign poses."""
    T = types or default_types()
    J = joints(spec, T)
    if not J:
        return [('zero', {})]

    def val(u, i, s, frac):
        d = T[spec.types[u]].spec.drives[i]
        if d.kind == 'slide':
            return d.lo + (d.hi - d.lo) * frac if s > 0 else d.lo
        lim = math.pi / 2 if d.lo == d.hi else min(abs(d.lo), abs(d.hi), math.pi / 2)
        return s * frac * lim
    P = [('zero', {})]
    for name, frac, alt in (('+50', 0.5, 0), ('-50', -0.5, 0), ('+100', 1.0, 0), ('-100', -1.0, 0), ('alt+', 1.0, 1), ('alt-', -1.0, 1)):
        P.append((name, {(u, i): val(u, i, math.copysign(1, frac) * (-1 if (alt and n % 2) else 1), abs(frac))
                         for n, (u, i) in enumerate(J)}))
    return P[:max_poses]


# ====================================================================================================== statics
def _dock():
    from forge.spec.catalog_v1 import CATALOG
    return CATALOG.dock


def statics(spec, q=None, types=None):
    """Gravity statics of one pose on the spanning tree.  Returns dict(mass, com, tip, support, joints, faces,
    ground): joints = [(unit, drive, kind, load, cont, peak)], faces = [(parent, child, util)], ground = True when
    something that should not reaches below the ground."""
    T = types or default_types()
    D = _dock()
    info = [T[t] for t in spec.types]
    F = fk(spec, q, T)
    # links = (unit, part); mass and centre in the world
    lm, lc = {}, {}
    for u in range(spec.n):
        for k, m, c in info[u].parts:
            R, t = F[u][k]
            lm[(u, k)] = m; lc[(u, k)] = R @ np.array(c) + t
    adj = {l: [] for l in lm}
    for u in range(spec.n):
        for i, d in enumerate(info[u].spec.drives):
            adj[(u, 0)].append(((u, i + 1), ('joint', u, i))); adj[(u, i + 1)].append(((u, 0), ('joint', u, i)))
    for i, (par, pp, cp, roll) in enumerate(spec.edges):
        a, b = (par, info[par].port(pp).part), (i + 1, info[i + 1].port(cp).part)
        adj[a].append((b, ('mate', i))); adj[b].append((a, ('mate', i)))
    order, parent = [(0, 0)], {(0, 0): None}
    for l in order:
        for nb, e in adj[l]:
            if nb not in parent:
                parent[nb] = (l, e); order.append(nb)
    sm = dict(lm); sc = {l: lm[l] * lc[l] for l in lm}
    for l in reversed(order[1:]):
        p = parent[l][0]
        sm[p] += sm[l]; sc[p] = sc[p] + sc[l]
    mass = sm[(0, 0)]; com = sc[(0, 0)] / mass
    jl, fl = [], []
    for l in order[1:]:
        (p, e) = parent[l]
        W = sm[l]
        if W <= 0:
            continue
        c = sc[l] / W
        Fg = np.array([0.0, 0.0, -W * G])
        if e[0] == 'joint':
            _, u, i = e
            d = info[u].spec.drives[i]
            R0, t0 = F[u][0]
            a = R0 @ np.array(d.axis, float)
            if d.kind == 'hinge' and d.mode != 'vel':
                Mo = np.cross(c - (R0 @ np.array(d.anchor, float) + t0), Fg)
                load = abs(float(Mo @ a))
                if d.mode == 'free':
                    jl.append((u, i, 'free', load, 0.0, 0.0))
                else:
                    jl.append((u, i, 'hinge', load, d.cont, d.duty20 or d.peak))
            elif d.kind == 'slide' and d.mode == 'pos':
                lim = dict(info[u].spec.limits)
                hold = lim.get('static_hold', d.peak) if d.lock else d.peak
                jl.append((u, i, 'slide', abs(float(Fg @ a)), hold, hold))
                if d.bearing is not None and 'rod_side_moment' in lim:
                    Mo = np.cross(c - (R0 @ np.array(d.bearing, float) + t0), Fg)
                    side = float(np.linalg.norm(Mo - (Mo @ a) * a))
                    jl.append((u, i, 'side', side, lim['rod_side_moment'], lim['rod_side_moment']))
        else:
            i = e[1]
            par, pp, cp, roll = spec.edges[i]
            child_side = l[0] == i + 1                      # the distal link is the child unit's (always, on a tree)
            pu, pn = (par, pp) if child_side else (i + 1, cp)
            port = info[pu].port(pn)
            Rk, tk = F[pu][port.part]
            x = Rk @ (np.array(port.pos, float) + np.array(info[pu].off[port.part])) + tk
            n = Rk @ np.array(port.out, float)
            Mo = np.cross(c - x, Fg)
            ax = float(Fg @ n)
            bend = float(np.linalg.norm(Mo - (Mo @ n) * n)); tors = abs(float(Mo @ n))
            shear = float(np.linalg.norm(Fg - ax * n))
            rating = min([b for b in (port.bend, info[i + 1].port(cp).bend if child_side else info[par].port(pp).bend) if b] or [D.bending])
            util = max(max(ax, 0.0) / D.axial + bend / rating + tors / D.torsion, shear / D.shear, max(-ax, 0.0) / D.compression)
            fl.append((par, i + 1, util / D.work_fraction))
    # support polygon and ground clearance in this pose
    pts, ground = [], False
    for u in range(spec.n):
        sp = info[u].spec
        k_of = [s.part for s in sp.shapes]
        low = math.inf
        for j, s in enumerate(sp.shapes):
            R, t = F[u][s.part]
            cz = (R @ info[u].bc[j] + t)[2]
            low = min(low, cz - float(np.abs(R[2]) @ info[u].bh[j]))
        if low < -DATUM - GROUND_TOL:
            ground = True
        if info[u].support:
            for cpt in info[u].contacts:
                j = int(np.argmin(np.abs(info[u].bc[:, :2] - cpt[:2]).sum(1) + np.abs(info[u].bc[:, 2] - info[u].bh[:, 2] - cpt[2])))
                R, t = F[u][k_of[j]]
                w = R @ cpt + t
                if abs(w[2] + DATUM) < GROUND_TOL and R[2, 2] > 0.99:
                    pts.append(w[:2])
    H = hull(np.array(pts).reshape(-1, 2))
    return dict(mass=float(mass), com=com, tip=_inside(H, com[:2]), support=H, joints=jl, faces=fl, ground=ground)


def _inside(H, p):
    """Signed distance of point p from the boundary of convex polygon H (counter-clockwise): + inside, - outside.
    -inf when there is no polygon."""
    if len(H) < 3:
        return -math.inf
    d = math.inf
    out = 0.0
    for a, b in zip(H, np.roll(H, -1, axis=0)):
        e = b - a
        L = float(np.linalg.norm(e))
        s = float(e[0] * (p[1] - a[1]) - e[1] * (p[0] - a[0])) / L          # + on the left = inside
        d = min(d, s)
        if s < 0:
            tproj = min(max(float((p - a) @ e) / (L * L), 0.0), 1.0)
            out = max(out, float(np.linalg.norm(p - (a + tproj * e))))
    return d if d >= 0 else -out


# ====================================================================================================== the screen
def screen(spec, cfg=ANNOTATE, types=None):
    T = types or default_types()
    rows = []
    for name, q in pose_set(spec, T, cfg.max_poses):
        s = statics(spec, q, T)
        act = [j for j in s['joints'] if j[2] in ('hinge', 'slide', 'side')]
        u_ct = max([j[3] / j[4] for j in act if j[4] > 0], default=0.0)
        u_pk = max([j[3] / j[5] for j in act if j[5] > 0], default=0.0)
        free = max([j[3] for j in s['joints'] if j[2] == 'free'], default=0.0)
        face = max([f[2] for f in s['faces']], default=0.0)
        rows.append(dict(pose=name, tip=s['tip'], joint_cont=u_ct, joint_peak=u_pk, free=free, face=face,
                         ground=s['ground'], com=tuple(float(x) for x in s['com']), mass=s['mass'],
                         holds=(not s['ground']) and s['tip'] >= cfg.tip_margin and u_ct <= 1.0 and face <= 1.0))
    z = rows[0]
    clear = [r for r in rows if not r['ground']]
    why = []
    if z['tip'] < cfg.tip_margin:
        why.append('tip: no support polygon' if z['tip'] == -math.inf else
                   f"tip: centre of mass {-1000 * z['tip']:.0f} mm outside the support polygon at zero pose")
    if not any(r['holds'] for r in rows):
        why.append('hold: no sampled ground-clear pose is held at continuous ratings inside the face limits')
    if z['joint_peak'] > 1.0:
        why.append(f"joint: {z['joint_peak']:.2f} x peak rating at zero pose")
    if z['face'] > 1.0:
        why.append(f"face: {z['face']:.2f} x working limit at zero pose")
    if z['free'] > 0.05:
        why.append(f"free: a free pivot would carry {z['free']:.2f} N m at zero pose")
    ok = z['tip'] >= cfg.tip_margin and any(r['holds'] for r in rows)
    cap = lambda x: float(max(min(x, 1.0), -1.0))
    return dict(ok=bool(ok), reasons=why, indeterminate=bool(spec.loops), n_poses=len(rows), n_clear=len(clear),
                n_hold=sum(r['holds'] for r in rows), mass=z['mass'], com=z['com'],
                tip_zero=cap(z['tip']), tip_min=cap(min((r['tip'] for r in clear), default=z['tip'])),
                joint_cont_zero=z['joint_cont'], joint_cont_max=max((r['joint_cont'] for r in clear), default=0.0),
                joint_cont_min=min((r['joint_cont'] for r in clear), default=0.0),
                joint_peak_zero=z['joint_peak'], joint_peak_max=max((r['joint_peak'] for r in clear), default=0.0),
                face_zero=z['face'], face_max=max((r['face'] for r in clear), default=0.0), free_zero=z['free'], poses=rows)


FEATURES = ('ok', 'indeterminate', 'n_hold_share', 'n_clear_share', 'mass', 'com_x', 'com_z', 'tip_zero', 'tip_min',
            'joint_cont_zero', 'joint_cont_max', 'joint_cont_min', 'joint_peak_zero', 'joint_peak_max', 'face_zero',
            'face_max', 'free_zero')


def features(sc):
    """The screen as a feature vector of the value model (T0g of PLAN s1.3), FEATURES order.  Tip margins in m,
    clipped to +-1 (no polygon = -1)."""
    d = dict(sc, n_hold_share=sc['n_hold'] / sc['n_poses'], n_clear_share=sc['n_clear'] / sc['n_poses'],
             com_x=sc['com'][0], com_z=sc['com'][2])
    return np.array([float(d[k]) for k in FEATURES])


def check(spec, cfg=ANNOTATE, stock=None, types=None, P=None, max_units=None):
    """Pipeline stage 3.  dict(valid, v0, screen, reasons, prune, mode).
    valid   = V0 (exact).  A body that is not valid has no screen.
    prune   = True only in a licensed 'prune' mode, for a valid body the screen rejects.  In the default
              'annotate' mode it is always False and the caller must not filter on screen['ok']."""
    v0 = validate(spec, stock=stock, complete=True, types=types, P=P, max_units=max_units)
    sc = screen(spec, cfg, types) if not v0 else None
    return dict(valid=not v0, v0=v0, screen=sc, reasons=v0 + (sc['reasons'] if sc else []),
                prune=bool(cfg.mode == 'prune' and sc is not None and not sc['ok']), mode=cfg.mode,
                licence=cfg.licence)


# ====================================================================================================== MuJoCo (compile check only)
def scene(spec, clearance=0.001, sensors=False):
    """A Scene of the body standing on flat ground, catalogue v1 whatever FORGE_CATALOG says."""
    from forge.sim.compile import Scene, SimOptions
    from forge.sim import env
    if spec.abstract:
        from .bodyspec import NotRealizable
        raise NotRealizable(f'abstract body ({"/".join(spec.abstract)}): no Morph to compile')
    return Scene(spec.to_morph(), poses={spec.uid(0): ((0.0, 0.0, DATUM + clearance), (1, 0, 0, 0))}, env=[env.Ground()],
                 cat=catalogue(), opts=SimOptions(sensors=sensors))


def sim_settle(spec, T=2.0, v_rest=0.05, w_rest=0.5):
    """Compile the body in MuJoCo, hold every drive at zero and step T seconds.  NOT A RESULT (see module docstring).
    dict(compiled, error, finite, warnings, settled, upright, core_v, core_w, tilt_deg, core_z, steps, t_compile,
    t_step)."""
    import time
    import mujoco
    from forge.sim.compile import build
    out = dict(compiled=False, error='', finite=False, warnings=0, settled=False, upright=False)
    t0 = time.perf_counter()
    try:
        c = build(scene(spec))
    except Exception as e:                      # noqa: BLE001 -- the test reports what failed
        out['error'] = f'{type(e).__name__}: {e}'[:300]
        return out
    out['compiled'] = True; out['t_compile'] = time.perf_counter() - t0
    m = c.model
    d = mujoco.MjData(m)
    n = int(round(T / m.opt.timestep))
    mujoco.mj_forward(m, d)
    for (uid, k) in c.tendons:                  # a winch holds the line it has paid out (ctrl 0 would reel it in)
        c.ctrl(d, uid, c.line(d, uid, k), k)
    t0 = time.perf_counter()
    for _ in range(n):
        mujoco.mj_step(m, d)
    out['t_step'] = time.perf_counter() - t0; out['steps'] = n
    out['finite'] = bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all())
    out['warnings'] = int(sum(w.number for w in d.warning))
    b = m.body(f'{spec.uid(0)}/p0').id
    v = np.zeros(6)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, v, 0)
    out['core_w'] = float(np.linalg.norm(v[:3])); out['core_v'] = float(np.linalg.norm(v[3:]))
    R = d.xmat[b].reshape(3, 3)
    out['tilt_deg'] = float(math.degrees(math.acos(max(-1.0, min(1.0, R[2, 2])))))
    out['core_z'] = float(d.xpos[b][2])
    out['settled'] = bool(out['finite'] and out['warnings'] == 0 and out['core_v'] < v_rest and out['core_w'] < w_rest)
    out['upright'] = bool(out['settled'] and out['tilt_deg'] < 5.0 and abs(out['core_z'] - DATUM) < 0.01)
    return out


def pose_collisions(spec, types=None, max_poses=8, depth=1e-3):
    """Number of robot-robot contacts deeper than `depth` in each sampled pose, from the compiled model's collision
    pass (mj_forward, no dynamics).  [(pose, n)].  Mated modules are excluded by the compiler."""
    import mujoco
    from forge.sim.compile import build
    c = build(scene(spec))
    m = c.model
    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'ground')
    out = []
    for name, q in pose_set(spec, types, max_poses):
        d = mujoco.MjData(m)
        for (u, i), v in q.items():
            c.set_q(d, spec.uid(u), v, i)
        mujoco.mj_forward(m, d)
        out.append((name, int(sum(1 for k in range(d.ncon) if gid not in (d.contact[k].geom1, d.contact[k].geom2)
                                  and d.contact[k].dist < -depth))))
    return out
