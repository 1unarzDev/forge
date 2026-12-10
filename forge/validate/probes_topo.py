"""G1 topology probes of the NEED rows 10 and 11 (NEED-B; lines in docs/experiments/S3E/NEED_PROBES_TOPO.md, committed
before any run):

  topo_mate_all    every F100 port pair of catalogue v1 at every roll (1953 pairs x 4 = 7812 mates): compile as a tree and
                   as a loop weld (or be refused by the D0069 rule on both paths), faces, mass and CoM per the catalogue,
                   latch from the axial zone centre, merge, rest; gravity rest of the merged body
  topo_attach_seq  100 seeded random latch / release / drive sequences on a free-floating host in zero g: mass and
                   topology ledgers, continuity of state across every recompile, momentum, energy, a no-op-recompile twin

Both are sharded (SHARDED: shard variable FORGE_TOPO_SHARD / FORGE_SEQ_SHARD = 'i/n'); the judged result is the union.
FORGE_TOPO_TIERS / FORGE_SEQ_TIERS ('T1,T2' by default) and FORGE_TOPO_LIMIT / FORGE_SEQ_N (a smoke on fewer cases)
exist for smokes only; the run of record leaves them unset.  Registered like probes_g1 (`python -m forge.validate.run_g1`)."""
from __future__ import annotations
from dataclasses import replace
import hashlib
import math
import os
import time
import numpy as np
import mujoco
from forge.sim.compile import Scene, build, T1, T2, Unbuildable, OVERLAP_LIMIT
from forge.sim.morph import Morph
from forge.sim.episode import Episode
from forge.sim.spec import dock_latch
from . import scenes as S
from . import probes_g1 as G
from .probes import probe, Result, ORDER, LAST, E_TOL, G_TOL

TOPO_NAMES = ('topo_mate_all', 'topo_attach_seq')
# Registry for a full-gate harness: one job per shard, `run.sh REPO g1 NAME <probe>` with `<var>=i/<shards>` in the job
# environment; the judged result is the union of the shards (est_s: planned seconds per shard, from the local timing smoke).
SHARDED = dict(topo_mate_all=dict(var='FORGE_TOPO_SHARD', shards=24, est_s=900, cases=7812),
               topo_attach_seq=dict(var='FORGE_SEQ_SHARD', shards=5, est_s=600, cases=100))
TIERS = dict(T1=T1, T2=T2)
I4 = S.I4
BASE = np.array([0.0, 0.0, 1.0])

# ---------------------------------------------------------------- lines (NEED_PROBES_TOPO.md; do not change after a run)
T0_DEPTH, PEN_LIMIT = G.T0_DEPTH, G.PEN_LIMIT          # canary lines 2 and 6: 1.5 mm at t = 0, 1 mm after
DRIFT_LIN, DRIFT_ANG = G.DRIFT_LIN, G.DRIFT_ANG        # canary line 4: 1 mm, 0.5 deg
C3_TOL = 1e-4             # m, collider vs distance query on the D0069 line
C4_POS, C4_DOT, C4_ROT = 1e-6, 1e-9, 1e-6
C5_MASS, C5_COM = 1e-9, 1e-6
C6_POS, C6_ROT, C6_T = 1e-6, 1e-6, 0.3
P_TOL = 1e-6              # kg m/s
E_JUMP = 1e-6             # J
REST_T = 1.0              # s
GRAV_T = 1.0              # s
RC_POS, RC_ROT, RC_V = 1e-9, 1e-9, 1e-6        # recompile_continuity lines
TWIN_POS, TWIN_ROT = 1e-3, math.radians(0.1)
SEQ_SEED, SEQ_N, SEQ_OPS = 20261203, 100, 10
SEQ_W = (('latch', 0.35), ('release', 0.30), ('drive', 0.20), ('idle', 0.15))
SEQ_JOINTS, SEQ_LINKS = ('JH16', 'JH9', 'JLb', 'lin'), ('B100', 'B200', 'hubH')
SEQ_EXERCISE = 0.8          # Amendment A2: share of the seats / releases the draw makes attainable
DRIVE_T, DRIVE_BACK_T, IDLE_T = 0.4, 0.6, 0.3


def _zero_g(opts):
    return replace(opts, gravity=(0.0, 0.0, 0.0))


def _shard(var):
    s = os.environ.get(var, '')
    if not s:
        return 0, 1
    i, n = s.split('/')
    return int(i), int(n)


def _tiers(var):
    return [t for t in os.environ.get(var, 'T1,T2').split(',') if t]


# ====================================================================== catalogue enumeration
def active_ports(cat):
    """[(type, port)] of every F100 port of the 30 catalogue v1 variants, in catalogue order."""
    from forge.spec.catalog_v1 import CATALOG
    return [(v.key, p.name) for v in CATALOG.variants for p in cat[v.key].ports if p.kind == 'F100']


def mate_cases(cat):
    """[(k, A, pa, B, pb, roll)] for every unordered port pair with repetition and every roll; k = 4 x pair + roll."""
    P = active_ports(cat)
    out, n = [], 0
    for i in range(len(P)):
        for j in range(i, len(P)):
            for r in range(4):
                out.append((4 * n + r, P[i][0], P[i][1], P[j][0], P[j][1], r))
            n += 1
    return out


def blank_ports(cat):
    from forge.spec.catalog_v1 import CATALOG
    return [(v.key, p.name) for v in CATALOG.variants for p in cat[v.key].ports if p.kind != 'F100']


# ====================================================================== state measures
def _scratch(c, d):
    m = c.model
    ds = mujoco.MjData(m)
    ds.qpos[:], ds.qvel[:], ds.time = d.qpos, d.qvel, d.time
    if m.na:
        ds.act[:] = d.act
    mujoco.mj_kinematics(m, ds); mujoco.mj_comPos(m, ds); mujoco.mj_comVel(m, ds)
    return ds


def momentum(c, d):
    """Total linear momentum [kg m/s] of the live state (qpos / qvel), on scratch data."""
    m = c.model
    ds = _scratch(c, d)
    mujoco.mj_subtreeVel(m, ds)
    return float(m.body_subtreemass[0]) * ds.subtree_linvel[0].copy()


def snap(c, d):
    """Copy of what a later measure needs (the episode moves on)."""
    return (c, d.qpos.copy(), d.qvel.copy(), d.act.copy() if c.model.na else None, float(d.time))


def measure_snap(s):
    from .probes_g1b import measure
    c, qp, qv, act, t = s
    d = mujoco.MjData(c.model)
    d.qpos[:], d.qvel[:], d.time = qp, qv, t
    if act is not None:
        d.act[:] = act
    out = measure(c, d)
    out['P'] = momentum(c, d)
    return out


def port_rel(c, d, a, pa, b, pb):
    """(position [m], rotation [rad]) of port b:pb relative to port a:pa, in a's port frame, of the live state."""
    m = c.model
    ds = _scratch(c, d)
    s1, s2 = m.site(f'{a}:{pa}').id, m.site(f'{b}:{pb}').id
    R1 = ds.site_xmat[s1].reshape(3, 3)
    p = R1.T @ (ds.site_xpos[s2] - ds.site_xpos[s1])
    return p, R1.T @ ds.site_xmat[s2].reshape(3, 3)


def seat_rel(sn, a, pa, b, pb):
    """(|relative linear velocity| at the port, |relative angular velocity|) of port b:pb against a:pa in a snapshot."""
    c = sn[0]
    m = c.model
    d = mujoco.MjData(m)
    d.qpos[:], d.qvel[:] = sn[1], sn[2]
    mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); mujoco.mj_comVel(m, d)
    v1, v2 = np.zeros(6), np.zeros(6)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, m.site(f'{a}:{pa}').id, v1, 0)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, m.site(f'{b}:{pb}').id, v2, 0)
    return float(np.linalg.norm(v2[3:] - v1[3:])), float(np.linalg.norm(v2[:3] - v1[:3]))


def rot_angle(R):
    return float(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))


class Watch:
    """Episode hook (post): finiteness, MuJoCo warnings, deepest contact (by phase), linear momentum per step.  Follows
    recompiles (it reads ep.c / ep.d each step)."""

    def __init__(self, track_p=True):
        self.track_p = track_p
        self.nonfinite, self.warn, self.pen, self.pen_at, self.steps = 0, {}, 0.0, None, 0
        self._d, self._w0 = None, None
        self.p_ref, self.p_dev = None, 0.0

    def rebind(self, ep):
        self._d, self._w0 = ep.d, np.array([w.number for w in ep.d.warning])

    def segment(self, ep):
        """Start a new momentum segment at the live state."""
        self.p_ref = momentum(ep.c, ep.d) if self.track_p else None

    def post(self, ep):
        d, m = ep.d, ep.c.model
        if d is not self._d:
            self.rebind(ep)
        self.steps += 1
        if not (np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel)) and np.all(np.isfinite(d.qacc))):
            self.nonfinite += 1
        w = np.array([x.number for x in d.warning])
        for i in np.flatnonzero(w > self._w0):
            k = mujoco.mjtWarning(i).name
            self.warn[k] = self.warn.get(k, 0) + int(w[i] - self._w0[i])
        self._w0 = w
        for i in range(d.ncon):
            dep = -float(d.contact[i].dist)
            if dep > self.pen:
                g1, g2 = int(d.contact[i].geom1), int(d.contact[i].geom2)
                self.pen, self.pen_at = dep, (round(float(d.time), 4), m.geom(g1).name or str(g1), m.geom(g2).name or str(g2))
        if self.track_p and self.p_ref is not None and self.steps % 25 == 0:
            self.p_dev = max(self.p_dev, float(np.linalg.norm(momentum(ep.c, d) - self.p_ref)))


class Hold:
    """Amendment A1 (2): every drive holds its present state.  Position drives hold zero, speed drives zero speed and
    grippers no force (their command 0); a winch drum holds the line it had paid out when this was made (gen_canary
    rule).  Called as (part of) the episode's control, every step, so it survives recompiles."""

    def __init__(self, c, d):
        self.lines = {(u, k): float(c.line(d, u, k)) for (u, k) in c.tendons}

    def __call__(self, ep):
        for (u, k), L in self.lines.items():
            if (u, k) in ep.c.tendons and ep.c.acts.get((u, k), (None,))[0] is not None:
                ep.ctrl(u, L, k)


def both(*fs):
    def f(ep):
        for g in fs:
            g(ep)
    return f


def t0_depth(m, d):
    return max([-float(d.contact[i].dist) for i in range(d.ncon)] or [0.0])


def _events(ep, n0=0):
    return [dict(t=round(e['t'], 4), kind=e['kind'], key=str(e['key'])[:80]) for e in ep.events[n0:] if e['kind'] in S.G1_EVENTS]


def _energy(hook):
    s = hook.a.summary()
    e = s.get('energy') or {}
    f = s['forces']
    return dict(residual_max=float(e.get('residual_max', 0.0)), gain_max=float(e.get('gain_max', 0.0)),
                topo_dE=[float(x) for x in e.get('topo_dE', [])], ok=bool(G._e_ok(e)), clean=bool(hook.a.clean()),
                unsanctioned=int(f['unsanctioned_xfrc_steps'] + f['unsanctioned_qfrc_steps']),
                mutations=[str(x)[:120] for x in s.get('mutations', [])][:3],
                state_breaks=(s.get('ledger') or {}).get('state_breaks'))


# ====================================================================== probe 1: topo_mate_all
def two_morph(A, pa, B, pb, r):
    return Morph().add('a', A).add('b', B, to=('a', pa, pb), roll=r)


def mate_frame(cat, host, poses, fixed, tu, tp, T, pp, roll, opts, uid='x'):
    """World pose of the root body (p0) of a unit of type T whose port pp is mated on port tp of host unit tu at
    `roll`, the host posed as given (zero joint pose).  Read from the compiler itself (host + unit as one tree, overlap
    check skipped), so the convention of multi-part modules is the compiler's.  Returns (p0 position, p0 rotation,
    world position of the host port, world frame of the host port)."""
    mo = host.copy()
    mo.add(uid, T, to=(tu, tp, pp), roll=roll)
    c = build(Scene(mo, poses=poses, fixed=fixed, cat=cat, opts=opts), overlaps='skip')
    d = mujoco.MjData(c.model); mujoco.mj_kinematics(c.model, d)
    b, s = c.model.body(f'{uid}/p0').id, c.model.site(f'{tu}:{tp}').id
    return d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy(), d.site_xpos[s].copy(), d.site_xmat[s].reshape(3, 3).copy()


def displaced(frame, dp=(0.0, 0.0, 0.0), rv=(0.0, 0.0, 0.0)):
    """(position, quaternion) of the root of a unit at its mate frame, turned by rv (port frame) about the host port
    point and moved by dp (port frame; x = outward normal of the host port)."""
    x0, R0, pw, Rs = frame
    Rq = S.rot(Rs @ np.asarray(rv, float))
    return pw + Rq @ (x0 - pw) + Rs @ np.asarray(dp, float), S.quat(Rq @ R0)


def b_pose(cat, A, pa, B, pb, r, opts, dp=(0.0, 0.0, 0.0)):
    fr = mate_frame(cat, Morph().add('a', A), {'a': (BASE, I4)}, {}, 'a', pa, B, pb, r, opts, uid='b')
    return displaced(fr, dp), fr


def _try_build(scene):
    try:
        return build(scene), None
    except Unbuildable as ex:
        return None, dict(kind='Unbuildable', pairs=[dict(a=p['a'], b=p['b'], depth=float(p['depth'])) for p in ex.pairs])


def single_com(cat, T, opts, memo):
    """(mass, CoM in the module frame) of a module compiled alone at the identity pose."""
    if T not in memo:
        c = build(Scene(Morph().add('u', T), poses={'u': ((0, 0, 0), I4)}, cat=cat, opts=opts))
        d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
        b = c.model.body('u/p0').id
        memo[T] = (float(c.model.body_subtreemass[b]), d.subtree_com[b].copy())
    return memo[T]


def compile_checks(ctx, A, pa, B, pb, r, memo):
    """Lines C1-C6 of one mate (tier-independent; T1 options, gravity off)."""
    from forge.spec.catalog_v1 import masses
    cat, opts = ctx.cat, _zero_g(T1)
    v, row = [], {}
    (pos_b, q_b), fr = b_pose(cat, A, pa, B, pb, r, opts)
    mo = two_morph(A, pa, B, pb, r)
    try:                                                                     # C1
        ct, why_t = _try_build(Scene(mo, poses={'a': (BASE, I4)}, cat=cat, opts=opts))
        cl, why_l = _try_build(Scene(mo, fixed={'a': (BASE, I4), 'b': (pos_b, q_b)}, mount={'b': True}, cat=cat, opts=opts))
    except Exception as ex:                                                  # noqa: BLE001
        return dict(refused=None, violations=[f'C1 compile raised {type(ex).__name__}: {str(ex)[:200]}']), None
    row['refused'] = ct is None
    row['refusal'] = why_t
    if (ct is None) != (cl is None):                                         # C2
        v.append(f"C2 tree {'refused' if ct is None else 'built'} but loop {'refused' if cl is None else 'built'}")
    # C3: the unmated scene at the exact mate pose
    cu = build(Scene(Morph().add('a', A).add('b', B), poses={'a': (BASE, I4), 'b': (pos_b, q_b)}, cat=cat, opts=opts))
    du = mujoco.MjData(cu.model); mujoco.mj_forward(cu.model, du)
    ga = {g for g in range(cu.model.ngeom) if cu.model.body(int(cu.model.geom_bodyid[g])).name.startswith('a/')}
    dc = 0.0
    for i in range(du.ncon):
        g1, g2 = int(du.contact[i].geom1), int(du.contact[i].geom2)
        if (g1 in ga) != (g2 in ga):
            dc = max(dc, -float(du.contact[i].dist))
    row['unmated_depth'] = dc
    if ct is not None and dc > OVERLAP_LIMIT + C3_TOL:
        v.append(f'C3 accepted, but a and b overlap {1e3 * dc:.3f} mm in the unmated scene')
    if ct is None:
        row['violations'] = v
        return row, None
    m, d = ct.model, mujoco.MjData(ct.model)
    mujoco.mj_forward(m, d)
    # C4
    sa, sb, sr = m.site(f'a:{pa}').id, m.site(f'b:{pb}').id, m.site(f'b:{pb}~{r}').id
    Ra, Rb, Rr = (d.site_xmat[s].reshape(3, 3) for s in (sa, sb, sr))
    dpos = float(np.linalg.norm(d.site_xpos[sa] - d.site_xpos[sb]))
    dot = float(Ra[:, 0] @ Rb[:, 0])
    rr = rot_angle(Ra.T @ Rr) if np.linalg.norm(d.site_xpos[sa] - d.site_xpos[sr]) <= C4_POS else math.inf
    c_, s_ = [(1, 0), (0, 1), (-1, 0), (0, -1)][r]
    want = np.diag([-1.0, 1.0, -1.0]) @ np.array([[1, 0, 0], [0, c_, -s_], [0, s_, c_]], float)
    face = float(np.abs(Ra.T @ Rb - want).max())
    row.update(face_pos=dpos, normal_dot=dot, roll_frame=rr, face_roll=face)
    if dpos > C4_POS:
        v.append(f'C4 faces {1e3 * dpos:.4f} mm apart')
    if dot > -1.0 + C4_DOT:
        v.append(f'C4 normals not opposed (dot {dot:.9f})')
    if rr > C4_ROT:
        v.append(f'C4 frame b:{pb}~{r} off a:{pa} by {rr:.3g} rad')
    if face > C4_ROT:
        v.append(f'C4 face turned wrong for roll {r} ({face:.3g})')
    # C5
    mc = masses()
    mtot = float(m.body_mass.sum())
    mA, cA = single_com(cat, A, opts, memo)
    mB, cB = single_com(cat, B, opts, memo)
    com_ref = (mA * (BASE + cA) + mB * (fr[0] + fr[1] @ cB)) / (mA + mB)
    com = d.subtree_com[m.body('a/p0').id]
    row.update(mass=mtot, mass_cat=mc[A] + mc[B], com_err=float(np.linalg.norm(com - com_ref)))
    if abs(mtot - (mc[A] + mc[B])) > C5_MASS * max(1.0, mtot):
        v.append(f'C5 mass {mtot:.6f} kg, catalogue {mc[A] + mc[B]:.6f}')
    if row['com_err'] > C5_COM:
        v.append(f"C5 CoM {1e3 * row['com_err']:.4f} mm off the catalogue modules")
    # C6
    lname = next((n for n in (f'loop|a:{pa}|b:{pb}',) if mujoco.mj_name2id(cl.model, mujoco.mjtObj.mjOBJ_EQUALITY, n) >= 0), None)
    if lname is None:
        v.append('C6 no loop weld in the loop compile')
    else:
        from forge.sim.topology import dock_error
        dl = mujoco.MjData(cl.model); mujoco.mj_forward(cl.model, dl)
        lat, gap, ang = dock_error(cl, dl, 'a', pa, 'b', pb, r)
        row.update(loop_t0=float(math.hypot(lat, gap)), loop_t0_ang=ang)
        if math.hypot(lat, gap) > C6_POS or ang > C6_ROT:
            v.append(f'C6 loop weld sites {1e3 * math.hypot(lat, gap):.4f} mm, {ang:.3g} rad apart at t = 0')
        bb = cl.model.body('b/p0').id
        p0, q0 = dl.xpos[bb].copy(), dl.xquat[bb].copy()
        hook, w = S.AuditHook(energy=True), Watch(track_p=False)
        hold = Hold(cl, dl)
        ep = Episode(cl, dl, hooks=[hook, w])
        ep.run(C6_T, hold)
        p1, q1 = ep.d.xpos[ep.c.model.body('b/p0').id], ep.d.xquat[ep.c.model.body('b/p0').id]
        dq = np.zeros(3); qq = np.zeros(4); qn = np.zeros(4)
        mujoco.mju_negQuat(qn, q0); mujoco.mju_mulQuat(qq, qn, q1); mujoco.mju_quat2Vel(dq, qq, 1.0)
        row.update(loop_move=float(np.linalg.norm(p1 - p0)), loop_turn=float(np.linalg.norm(dq)))
        S.ledger(hook.a, f'topo_mate_all loop {A}:{pa}/{B}:{pb} r{r}')
        sp = dock_latch()
        if row['loop_move'] > sp.seat_lat or row['loop_turn'] > sp.seat_ang:
            v.append(f"C6 loop-welded b moved {1e3 * row['loop_move']:.3f} mm, {math.degrees(row['loop_turn']):.3f} deg in {C6_T} s")
        if w.nonfinite:
            v.append('C6 state not finite')
    row['violations'] = v
    return row, ct


class _Pre:
    """`control` of Episode.latch: keeps the state before every latch step, so the last one is the state at the seat,
    right before the merge (Episode.latch calls control, then the latch step, then edits on 'seated')."""

    def __init__(self):
        self.s = None

    def __call__(self, ep):
        self.s = snap(ep.c, ep.d)


def latch_episode(ctx, A, pa, B, pb, r, tier, refused):
    """Lines D1-D8 (accepted) or R1-R2 (refused) of one mate at one tier, then G1-G3 when it seated."""
    cat, opts = ctx.cat, _zero_g(TIERS[tier])
    sp = dock_latch()
    (pos_b, q_b), _ = b_pose(cat, A, pa, B, pb, r, opts, dp=(0.5 * sp.cap_gap, 0.0, 0.0))
    c = build(Scene(Morph().add('a', A).add('b', B), poses={'a': (BASE, I4), 'b': (pos_b, q_b)}, cat=cat, opts=opts))
    d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
    v, row = [], dict(tier=tier)
    row['t0_depth'] = t0_depth(c.model, d)
    hook, w = S.AuditHook(energy=True), Watch()
    hold = Hold(c, d)
    ep = Episode(c, d, hooks=[hook, w])
    s0 = snap(ep.c, ep.d)
    w.segment(ep)
    pre = _Pre()
    info = ep.latch('a', pa, 'b', pb, r, control=both(hold, pre))
    row.update(state=info['state'], peak_f=float(info.get('peak_f', 0.0)), work=float(info.get('work', 0.0)), t_latch=float(info.get('t', 0.0)))
    seated = info['state'] == 'seated'
    mB = float(sum(c.model.body_mass[i] for i in range(1, c.model.nbody) if c.model.body(i).name.startswith('b/')))
    if refused:
        if seated:
            ov = [tuple(sorted(x[:2])) for x in ep.c.overlaps]
            row['flagged'] = ('a', 'b') in ov
            if not row['flagged']:
                v.append('R2 refused mate seated and merged without the overlap flagged')
        if w.nonfinite:
            v.append('R1 state not finite')
        row.update(pen_max=w.pen, violations=v)
        return row
    if row['t0_depth'] > T0_DEPTH:
        v.append(f"D1 contact {1e3 * row['t0_depth']:.3f} mm deep at t = 0")
    if not seated:
        v.append(f"D2 latch {info['state']}")
    if row['peak_f'] > sp.draw_force * (1 + 1e-9):
        v.append(f"D3 peak force {row['peak_f']:.3f} N")
    if row['work'] > sp.work_max * (1 + 1e-6):
        v.append(f"D3 latch work {row['work']:.4f} J")
    a0 = measure_snap(s0)
    if pre.s is not None:
        a1 = measure_snap(pre.s)
        row['dP_draw'] = float(np.linalg.norm(a1['P'] - a0['P']))
        row['dP_draw_max'] = w.p_dev          # reported (Amendment A1 (1))
    if seated and pre.s is not None:
        a2 = measure_snap(snap(ep.c, ep.d))
        cpre = pre.s[0]
        dpre = mujoco.MjData(cpre.model); dpre.qpos[:] = pre.s[1]; mujoco.mj_kinematics(cpre.model, dpre)
        port = dpre.site_xpos[cpre.model.site(f'b:{pb}').id].copy()
        worst = 0.0
        for n, x in a1['bodies'].items():
            if n.startswith('b/') and n in a2['bodies']:
                rb = float(np.linalg.norm(x['pos'] - port))
                jmp = float(np.linalg.norm(a2['bodies'][n]['pos'] - x['pos']))
                worst = max(worst, jmp / (sp.seat_lat + rb * sp.seat_ang + 1e-5))
                row['jump_max'] = max(row.get('jump_max', 0.0), jmp)
        row['jump_ratio'] = worst
        if worst > 1.0:
            v.append(f"D4 merge jump {1e3 * row['jump_max']:.4f} mm, {worst:.2f} x the seat line")
        row['dv_seat'], row['dw_seat'] = seat_rel(pre.s, 'a', pa, 'b', pb)
        row['dP_merge'] = float(np.linalg.norm(a2['P'] - a1['P']))
        row['dE_merge'] = float(a2['E'] - a1['E'])
        if row['dP_merge'] > mB * sp.seat_speed + P_TOL:
            v.append(f"D5 merge momentum change {row['dP_merge']:.3g} kg m/s")
        if row['dE_merge'] > 0.5 * mB * sp.seat_speed ** 2 + E_JUMP:
            v.append(f"D6 merge energy {row['dE_merge']:+.3g} J")
        # D7 rest
        n_ev = len(ep.events)
        w.segment(ep)
        w.p_dev = 0.0
        ep.run(REST_T / 2, hold)
        pm, Rm = port_rel(ep.c, ep.d, 'a', pa, 'b', pb)
        ep.run(REST_T / 2, hold)
        pe, Re = port_rel(ep.c, ep.d, 'a', pa, 'b', pb)
        row['drift'] = float(np.linalg.norm(pe - pm))
        row['drift_ang'] = rot_angle(Rm.T @ Re)
        passive = G.passive_joints(ep.c)
        row['passive'] = passive[:4]
        row['dP_rest'] = w.p_dev
        ev = _events(ep, n_ev)
        if ev:
            v.append(f"D7 limit event at rest: {ev[0]['kind']} {ev[0]['key']}")
        if not passive and (row['drift'] > DRIFT_LIN or row['drift_ang'] > DRIFT_ANG):
            v.append(f"D7 drift {1e3 * row['drift']:.3f} mm, {math.degrees(row['drift_ang']):.3f} deg at rest")
    e = _energy(hook)
    row.update(residual_max=e['residual_max'], gain_max=e['gain_max'], topo_dE=e['topo_dE'][:4], pen_max=w.pen, pen_at=w.pen_at,
               warnings=dict(w.warn), nonfinite=w.nonfinite)
    if not e['ok']:
        v.append(f"D6 energy residual {e['residual_max']:.4g} J, gain {e['gain_max']:.4g} J")
    if w.nonfinite:
        v.append('D8 state not finite')
    if w.warn:
        v.append(f'D8 MuJoCo warning {w.warn}')
    if w.pen > PEN_LIMIT:
        v.append(f'D8 contact {1e3 * w.pen:.3f} mm deep at {w.pen_at}')
    if not e['clean'] or e['unsanctioned'] or e['mutations']:
        v.append(f"D8 audit not clean (unsanctioned {e['unsanctioned']}, mutations {e['mutations']})")
    S.ledger(hook.a, f'topo_mate_all {A}:{pa}/{B}:{pb} r{r} {tier}')
    if seated:
        v += gravity_rest(ctx, A, pa, B, pb, r, tier, row)
    row['violations'] = v
    return row


def gravity_rest(ctx, A, pa, B, pb, r, tier, row):
    cat, opts = ctx.cat, TIERS[tier]
    c = build(Scene(two_morph(A, pa, B, pb, r), fixed={'a': (BASE, I4)}, cat=cat, opts=opts))
    d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
    hook, w = S.AuditHook(energy=True), Watch(track_p=False)
    hold = Hold(c, d)
    ep = Episode(c, d, hooks=[hook, w])
    ep.run(GRAV_T, hold)
    e = _energy(hook)
    S.ledger(hook.a, f'topo_mate_all gravity {A}:{pa}/{B}:{pb} r{r} {tier}')
    row.update(g_residual=e['residual_max'], g_gain=e['gain_max'], g_pen=w.pen, g_pen_at=w.pen_at, g_events=_events(ep)[:3])
    v = []
    if w.nonfinite:
        v.append('G1 state not finite')
    if w.warn:
        v.append(f'G1 MuJoCo warning {w.warn}')
    if w.pen > PEN_LIMIT:
        v.append(f'G2 contact {1e3 * w.pen:.3f} mm deep at {w.pen_at}')
    if not e['ok']:
        v.append(f"G3 energy residual {e['residual_max']:.4g} J, gain {e['gain_max']:.4g} J")
    return v


def mate_case(ctx, case, tiers, memo):
    k, A, pa, B, pb, r = case
    t0 = time.time()
    try:
        crow, _ = compile_checks(ctx, A, pa, B, pb, r, memo)
    except Exception as ex:                                                  # noqa: BLE001
        import traceback
        crow = dict(refused=None, violations=[f'C error {type(ex).__name__}: {str(ex)[:200]}'], trace=traceback.format_exc()[-800:])
    row = dict(k=k, a=A, pa=pa, b=B, pb=pb, roll=r, compile=crow, tiers={})
    viol = list(crow['violations'])
    if crow.get('refused') is not None:
        for tier in tiers:
            try:
                tr = latch_episode(ctx, A, pa, B, pb, r, tier, crow['refused'])
            except Exception as ex:                                          # noqa: BLE001
                import traceback
                tr = dict(tier=tier, violations=[f'episode error {type(ex).__name__}: {str(ex)[:200]}'], trace=traceback.format_exc()[-800:])
            row['tiers'][tier] = tr
            viol += [f'{tier} {x}' for x in tr['violations']]
    row['violations'] = viol
    row['seconds'] = round(time.time() - t0, 2)
    return row


@probe('topo_mate_all', 'Topology')
def topo_mate_all(ctx):
    """NEED_PROBES_TOPO.md probe 1: every F100 port pair and roll of catalogue v1 compiles as a tree and as a loop weld
    or is refused on both (D0069), with the catalogue's faces, mass and CoM; latches from the axial zone centre, merges
    and rests in zero g without energy gain, momentum change, penetration or drift; the merged body rests under gravity.
    FORGE_TOPO_SHARD=i/n runs the cases with k % n == i."""
    si, sn = _shard('FORGE_TOPO_SHARD')
    tiers = _tiers('FORGE_TOPO_TIERS')
    cases = mate_cases(ctx.cat)
    lim = int(os.environ.get('FORGE_TOPO_LIMIT', '0') or 0)
    mine = [c for c in cases if c[0] % sn == si]
    if lim:
        mine = mine[:lim]
    memo, rows = {}, []
    for case in mine:
        rows.append(mate_case(ctx, case, tiers, memo))
    bad = [r for r in rows if r['violations']]
    refused = [r for r in rows if r['compile'].get('refused')]
    seated = {t: sum(1 for r in rows if r['tiers'].get(t, {}).get('state') == 'seated') for t in tiers}
    kinds = {}
    for r in bad:
        for x in r['violations']:
            key = x.split(' ')[0] if not x.startswith('T') else x.split(' ')[1]
            kinds[key] = kinds.get(key, 0) + 1
    num = lambda f: [f(r) for r in rows if f(r) is not None]
    secs = [r['seconds'] for r in rows]
    txt = (f"{len(rows)} mates (shard {si}/{sn} of {len(cases)}{', limited ' + str(lim) if lim else ''}; tiers {','.join(tiers)}); "
           f"refused by D0069 {len(refused)}; seated {seated}; mates with a violation {len(bad)} by line {kinds or 'none'}; "
           f"deepest contact after t = 0 {1e3 * max(num(lambda r: max([t.get('pen_max', 0.0) for t in r['tiers'].values()] or [0.0])) or [0.0]):.3f} mm; "
           f"merge jump max {max(num(lambda r: max([t.get('jump_ratio', 0.0) for t in r['tiers'].values()] or [0.0])) or [0.0]):.3f} x line; "
           f"s per mate mean {np.mean(secs) if secs else 0:.2f} max {max(secs) if secs else 0:.2f}")
    if bad:
        txt += '; first: ' + ' | '.join(f"{r['a']}:{r['pa']}/{r['b']}:{r['pb']} r{r['roll']}: {r['violations'][0]}" for r in bad[:3])
    return Result('', '', 'FAIL' if bad else 'PASS', txt,
                  dict(rows=rows, n_total=len(cases), shard=[si, sn], tiers=tiers, limited=lim, refused=len(refused), seated=seated,
                       violation_lines=kinds, uncovered_blank_ports=blank_ports(ctx.cat),
                       lines=dict(t0_depth=T0_DEPTH, pen=PEN_LIMIT, drift_lin=DRIFT_LIN, drift_ang=DRIFT_ANG, c3_tol=C3_TOL, p_tol=P_TOL,
                                  e_jump=E_JUMP, e_tol=E_TOL, g_tol=G_TOL, overlap_limit=OVERLAP_LIMIT)))


# ====================================================================== probe 2: topo_attach_seq
def _pick(rng, n):
    return int(rng.integers(n))


def draw_sequence(cat, s, seed=SEQ_SEED, opts=None):
    """The sequence s of NEED_PROBES_TOPO.md probe 2 (deterministic in seed, s and this code)."""
    from forge.spec.catalog_v1 import CATALOG
    opts = _zero_g(opts or T1)
    sp = dock_latch()
    rng = np.random.default_rng([seed, s])
    types = [v.key for v in CATALOG.variants]
    host = Morph().add('core', 'core')
    n_arm = 1 + _pick(rng, 2)
    ports = list(rng.permutation([p.name for p in cat['core'].ports if p.kind == 'F100']))[:n_arm]
    joints = []
    for i, cp in enumerate(ports):
        jt, lt = SEQ_JOINTS[_pick(rng, len(SEQ_JOINTS))], SEQ_LINKS[_pick(rng, len(SEQ_LINKS))]
        host.add(f'j{i}', jt, to=('core', str(cp), 'x-'))
        host.add(f'l{i}', lt, to=(f'j{i}', 'x+', 'x-'))
        joints.append(f'j{i}')
    K = 2 + _pick(rng, 3)
    used = host.used_ports()
    free_host = [(u, p.name) for u in host.units for p in cat[host.units[u]].ports if p.kind == 'F100' and (u, p.name) not in used]
    parts, dropped = [], 0
    for kk in range(K):
        placed = None
        for _ in range(50):
            T = types[_pick(rng, len(types))]
            tp = [p.name for p in cat[T].ports if p.kind == 'F100']
            pp = tp[_pick(rng, len(tp))]
            avail = [h for h in free_host if h not in [x['target'] for x in parts]]
            if not avail:
                break
            tgt = avail[_pick(rng, len(avail))]
            roll = _pick(rng, 4)
            gap = (0.25 + 0.5 * rng.random()) * sp.cap_gap
            lat = 0.5 * rng.random() * sp.cap_lat
            phi = 2 * math.pi * rng.random()
            ang = 0.5 * rng.random() * sp.cap_ang
            psi = 2 * math.pi * rng.random()
            cand = dict(uid=f'p{kk}', type=T, port=pp, target=tgt, roll=roll,
                        dp=(gap, lat * math.cos(phi), lat * math.sin(phi)), rv=(0.0, ang * math.cos(psi), ang * math.sin(psi)))
            # buildability of the mate (D0069) on the host as it stands
            mo = host.copy(); mo.add('x', T, to=(tgt[0], tgt[1], pp), roll=roll)
            try:
                build(Scene(mo, poses={'core': (BASE, I4)}, cat=cat, opts=opts))
            except Unbuildable:
                continue
            trial = parts + [cand]
            sc = seq_scene(cat, host, trial, opts)
            dd = mujoco.MjData(sc.model); mujoco.mj_forward(sc.model, dd)
            if dd.ncon == 0:
                placed = cand
                break
        if placed is None:
            dropped += 1
        else:
            parts.append(placed)
    ops = []
    kinds, wts = [k for k, _ in SEQ_W], np.array([w for _, w in SEQ_W])
    for _ in range(SEQ_OPS):
        kind = kinds[int(rng.choice(len(kinds), p=wts / wts.sum()))]
        ops.append(dict(kind=kind, u=float(rng.random()), q=float(rng.uniform(-0.3, 0.3))))
    return dict(s=s, seed=seed, host=dict(units=dict(host.units), mates=[(m.a, m.pa, m.b, m.pb, m.roll) for m in host.mates]),
                joints=joints, parts=parts, dropped=dropped, ops=ops)


def attainable(seq):
    """(seats, releases) the drawn ops allow if every latch seats and every release opens (Amendment A2)."""
    free, mated, L, R = {p['uid'] for p in seq['parts']}, set(), 0, 0
    for o in seq['ops']:
        if o['kind'] == 'latch' and free:
            u = sorted(free)[int(o['u'] * len(free))]
            free.discard(u); mated.add(u); L += 1
        elif o['kind'] == 'release' and mated:
            u = sorted(mated)[int(o['u'] * len(mated))]
            mated.discard(u); free.add(u); R += 1
    return L, R


def seq_scene(cat, host, parts, opts):
    """Host free at BASE (zero joint pose); each part free at its start pose on its target port."""
    mo = host.copy()
    poses = {'core': (BASE, I4)}
    for p in parts:
        fr = mate_frame(cat, host, {'core': (BASE, I4)}, {}, p['target'][0], p['target'][1], p['type'], p['port'], p['roll'], opts)
        mo.add(p['uid'], p['type'])
        poses[p['uid']] = displaced(fr, p['dp'], p['rv'])
    return build(Scene(mo, poses=poses, cat=cat, opts=opts))


def _digest(c, d):
    h = hashlib.sha1()
    h.update(np.round(d.qpos, 9).tobytes()); h.update(np.round(d.qvel, 9).tobytes())
    return h.hexdigest()[:12]


def run_sequence(ctx, seq, tier, twin=False):
    """Run one drawn sequence at one tier; returns the row (outcomes, measures, violations of S1-S8)."""
    cat, opts = ctx.cat, _zero_g(TIERS[tier])
    sp = dock_latch()
    from forge.spec.catalog_v1 import masses
    mc = masses()
    host = Morph(dict(seq['host']['units']), [])
    for (a, pa, b, pb, r) in seq['host']['mates']:
        host.attach(a, pa, b, pb, r)
    c = seq_scene(cat, host, seq['parts'], opts)
    d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
    v, ops_out = [], []
    t0d = t0_depth(c.model, d)
    if t0d > T0_DEPTH:
        v.append(f'S1 contact {1e3 * t0d:.3f} mm deep at t = 0')
    hook, w = S.AuditHook(energy=True), Watch()
    hold = Hold(c, d)
    ep = Episode(c, d, hooks=[hook, w])
    expect = {m.key() + (m.roll,) for m in host.mates}
    parts = {p['uid']: p for p in seq['parts']}
    mated = set()
    noop = (lambda: ep.edit(lambda m: None)) if twin else (lambda: None)

    def check_ledgers(tag):
        mo = ep.c.scene.morph
        mt = float(ep.c.model.body_mass.sum())
        mcat = sum(mc[t] for t in mo.units.values())
        if abs(mt - mcat) > C5_MASS * max(1.0, mt):
            v.append(f'S2 {tag}: mass {mt:.6f} kg, catalogue {mcat:.6f}')
        have = {m.key() + (m.roll,) for m in mo.mates}
        if have != expect:
            v.append(f'S3 {tag}: mates {sorted(have ^ expect)[:3]} differ from the op record')
        comp = set(ep.c.mates) | set(ep.c.loops)
        if comp != {m.key() for m in mo.mates}:
            v.append(f'S3 {tag}: compiled mates differ from the morphology')

    def drive_ctrl(u, q):
        def f(ep):
            ep.ctrl(u, q)
        return f
    for i, op in enumerate(seq['ops']):
        noop()
        kind, tag = op['kind'], f'op{i}'
        n_ev = len(ep.events)
        out = dict(kind=kind)
        w.segment(ep); w.p_dev = 0.0
        if kind == 'latch':
            el = sorted(u for u in parts if u not in mated)
            if not el:
                kind = out['kind'] = 'idle*'
            else:
                u = el[int(op['u'] * len(el))]
                p = parts[u]
                pre = _Pre()
                s_a = snap(ep.c, ep.d)
                info = ep.latch(p['target'][0], p['target'][1], u, p['port'], p['roll'], control=both(hold, pre))
                out.update(part=u, state=info['state'], peak_f=float(info.get('peak_f', 0.0)), work=float(info.get('work', 0.0)))
                if pre.s is not None:            # reported (Amendment A1 (1))
                    out['dP_draw'] = max(float(np.linalg.norm(measure_snap(pre.s)['P'] - measure_snap(s_a)['P'])), w.p_dev)
                if info['state'] == 'seated':
                    a1, a2 = measure_snap(pre.s), measure_snap(snap(ep.c, ep.d))
                    cpre = pre.s[0]
                    dpre = mujoco.MjData(cpre.model); dpre.qpos[:] = pre.s[1]; mujoco.mj_kinematics(cpre.model, dpre)
                    port = dpre.site_xpos[cpre.model.site(f"{u}:{p['port']}").id].copy()
                    mP = float(sum(cpre.model.body_mass[b] for b in range(1, cpre.model.nbody) if cpre.model.body(b).name.startswith(f'{u}/')))
                    worst = 0.0
                    for n, x in a1['bodies'].items():
                        if n.startswith(f'{u}/') and n in a2['bodies']:
                            rb = float(np.linalg.norm(x['pos'] - port))
                            worst = max(worst, float(np.linalg.norm(a2['bodies'][n]['pos'] - x['pos'])) / (sp.seat_lat + rb * sp.seat_ang + 1e-5))
                    dP, dE = float(np.linalg.norm(a2['P'] - a1['P'])), float(a2['E'] - a1['E'])
                    dvs, dws = seat_rel(pre.s, p['target'][0], p['target'][1], u, p['port'])
                    out.update(jump_ratio=worst, dP=dP, dE=dE, m_part=mP, dv_seat=dvs, dw_seat=dws)
                    if worst > 1.0:
                        v.append(f'S5 {tag}: merge jump {worst:.2f} x the seat line')
                    if dP > mP * sp.seat_speed + P_TOL:
                        v.append(f'S5 {tag}: merge momentum change {dP:.3g}')
                    if dE > 0.5 * mP * sp.seat_speed ** 2 + E_JUMP:
                        v.append(f'S5 {tag}: merge energy {dE:+.3g} J')
                    mated.add(u)
                    tu, tp = p['target']
                    from forge.sim.morph import Mate
                    expect.add(Mate(tu, tp, u, p['port'], p['roll']).key() + (p['roll'],))
        elif kind == 'release':
            el = sorted(mated)
            if not el:
                kind = out['kind'] = 'idle*'
            else:
                u = el[int(op['u'] * len(el))]
                p = parts[u]
                last = {}

                class _Last:
                    def post(self, ep):
                        last['s'] = snap(ep.c, ep.d)
                lh = _Last()
                ep.hooks.append(lh)
                last['s'] = snap(ep.c, ep.d)
                ok = ep.release(p['target'][0], u, control=hold)
                ep.hooks.remove(lh)
                out.update(part=u, ok=bool(ok))
                if ok:
                    from .probes_g1b import jumps
                    a1, a2 = measure_snap(last['s']), measure_snap(snap(ep.c, ep.d))
                    j = jumps(a1, a2)
                    dP = float(np.linalg.norm(a2['P'] - a1['P']))
                    out.update(pos=j['pos'], rot=j['rot'], vel=max(j['v'], j['w']), dE=j['dE'], dP=dP)
                    if j['pos'] > RC_POS or j['rot'] > RC_ROT or max(j['v'], j['w']) > RC_V or abs(j['dE']) > E_JUMP or dP > P_TOL:
                        v.append(f"S4 {tag}: release jump pose {j['pos']:.3g} m / {j['rot']:.3g} rad, vel {max(j['v'], j['w']):.3g}, dE {j['dE']:+.3g}, dP {dP:.3g}")
                    mated.discard(u)
                    tu, tp = p['target']
                    from forge.sim.morph import Mate
                    expect.discard(Mate(tu, tp, u, p['port'], p['roll']).key() + (p['roll'],))
        if kind == 'drive':
            js = seq['joints']
            u = js[int(op['u'] * len(js))]
            q = op['q'] * (0.1 if ep.c.scene.morph.units[u] == 'lin' else 1.0)
            out.update(joint=u, q=q)
            ep.run(DRIVE_T, both(hold, drive_ctrl(u, q)))
            ep.run(DRIVE_BACK_T, both(hold, drive_ctrl(u, 0.0)))
        elif kind in ('idle', 'idle*'):
            ep.run(IDLE_T, hold)
        if kind in ('drive', 'idle', 'idle*'):
            out['dP_seg'] = w.p_dev              # reported (Amendment A1 (1))
        ev = _events(ep, n_ev)
        if ev:
            v.append(f"S7 {tag}: limit event {ev[0]['kind']} {ev[0]['key']}")
        noop()
        check_ledgers(tag)
        ops_out.append(out)
    e = _energy(hook)
    S.ledger(hook.a, f"topo_attach_seq s{seq['s']} {tier}{' twin' if twin else ''}")
    if w.nonfinite:
        v.append('S1 state not finite')
    if w.warn:
        v.append(f'S1 MuJoCo warning {w.warn}')
    if w.pen > PEN_LIMIT:
        v.append(f'S1 contact {1e3 * w.pen:.3f} mm deep at {w.pen_at}')
    if not e['ok']:
        v.append(f"S8 energy residual {e['residual_max']:.4g} J, gain {e['gain_max']:.4g} J")
    if not e['clean'] or e['unsanctioned'] or e['mutations'] or e['state_breaks']:
        v.append(f"S8 audit not clean (unsanctioned {e['unsanctioned']}, mutations {e['mutations']}, state breaks {e['state_breaks']})")
    roots = {}
    for u in ep.c.scene.morph.units:
        b = ep.c.model.body(f'{u}/p0').id
        roots[u] = (ep.d.xpos[b].copy(), ep.d.xquat[b].copy())
    return dict(s=seq['s'], tier=tier, twin=twin, ops=ops_out, pen_max=w.pen, residual_max=e['residual_max'], gain_max=e['gain_max'],
                t_end=float(ep.d.time), digest=_digest(ep.c, ep.d), violations=v), roots


def sequence_case(ctx, s, tiers):
    t0 = time.time()
    seq = draw_sequence(ctx.cat, s)
    row = dict(s=s, parts=[dict(uid=p['uid'], type=p['type'], port=p['port'], target=list(p['target']), roll=p['roll']) for p in seq['parts']],
               dropped=seq['dropped'], host=seq['host']['units'], ops=[o['kind'] for o in seq['ops']], attainable=attainable(seq), tiers={})
    viol = []
    for tier in tiers:
        try:
            r0, roots0 = run_sequence(ctx, seq, tier, twin=False)
            r1, roots1 = run_sequence(ctx, seq, tier, twin=True)
            tv = list(r0['violations']) + [f'twin {x}' for x in r1['violations']]
            same = [(a.get('state'), a.get('ok')) for a in r0['ops']] == [(b.get('state'), b.get('ok')) for b in r1['ops']]
            dpos = max([float(np.linalg.norm(roots0[u][0] - roots1[u][0])) for u in roots0 if u in roots1] or [0.0])
            drot = max([2.0 * float(min(np.linalg.norm(roots0[u][1] - roots1[u][1]), np.linalg.norm(roots0[u][1] + roots1[u][1])))
                        for u in roots0 if u in roots1] or [0.0])
            if not same:
                tv.append('S9 twin op outcomes differ')
            if dpos > TWIN_POS or drot > TWIN_ROT:
                tv.append(f'S9 twin {1e3 * dpos:.3f} mm, {math.degrees(drot):.3f} deg apart at the end')
            row['tiers'][tier] = dict(run=r0, twin=dict(digest=r1['digest'], violations=r1['violations']), twin_pos=dpos, twin_rot=drot,
                                      seated=sum(1 for o in r0['ops'] if o.get('state') == 'seated'),
                                      released=sum(1 for o in r0['ops'] if o.get('ok')), violations=tv)
        except Exception as ex:                                              # noqa: BLE001
            import traceback
            tv = [f'episode error {type(ex).__name__}: {str(ex)[:200]}']
            row['tiers'][tier] = dict(violations=tv, trace=traceback.format_exc()[-1200:], seated=0, released=0)
        viol += [f'{tier} {x}' for x in tv]
    row['violations'] = viol
    row['seconds'] = round(time.time() - t0, 2)
    return row


@probe('topo_attach_seq', 'Topology')
def topo_attach_seq(ctx):
    """NEED_PROBES_TOPO.md probe 2: 100 seeded random latch / release / drive sequences (seed 20261203) on a free host
    in zero g; mass, topology, continuity, momentum, energy and twin lines S1-S9; exercise line on the union.
    FORGE_SEQ_SHARD=i/n runs the sequences with s % n == i."""
    si, sn = _shard('FORGE_SEQ_SHARD')
    tiers = _tiers('FORGE_SEQ_TIERS')
    n = int(os.environ.get('FORGE_SEQ_N', SEQ_N))
    rows = [sequence_case(ctx, s, tiers) for s in range(n) if s % sn == si]
    bad = [r for r in rows if r['violations']]
    seated = {t: sum(r['tiers'].get(t, {}).get('seated', 0) for r in rows) for t in tiers}
    released = {t: sum(r['tiers'].get(t, {}).get('released', 0) for r in rows) for t in tiers}
    complete = (sn == 1 and n == SEQ_N)
    att = (sum(r['attainable'][0] for r in rows), sum(r['attainable'][1] for r in rows))
    need = (math.ceil(SEQ_EXERCISE * att[0]), math.ceil(SEQ_EXERCISE * att[1]))
    exercised = {t: seated[t] >= need[0] and released[t] >= need[1] for t in tiers}
    kinds = {}
    for r in bad:
        for x in r['violations']:
            k = next((y for y in x.split(' ') if y[:1] == 'S' and y[1:].isdigit()), 'error')
            kinds[k] = kinds.get(k, 0) + 1
    fail = bool(bad) or (complete and not all(exercised.values()))
    txt = (f"{len(rows)} sequences (shard {si}/{sn} of {n}, seed {SEQ_SEED}; tiers {','.join(tiers)}); seated {seated}, released {released} "
           f"(attainable {att[0]} / {att[1]}, exercise line {need[0]} / {need[1]} per tier, judged on the union{': ' + str(exercised) if complete else ''}); sequences with a violation "
           f"{len(bad)} by line {kinds or 'none'}; twin max {1e3 * max([t.get('twin_pos', 0.0) for r in rows for t in r['tiers'].values()] or [0.0]):.4f} mm; "
           f"s per sequence mean {np.mean([r['seconds'] for r in rows]) if rows else 0:.1f}")
    if bad:
        txt += '; first: ' + ' | '.join(f"s{r['s']}: {r['violations'][0]}" for r in bad[:3])
    return Result('', '', 'FAIL' if fail else 'PASS', txt,
                  dict(rows=rows, n_total=n, shard=[si, sn], tiers=tiers, seed=SEQ_SEED, seated=seated, released=released, attainable=att, exercise_need=need, exercised=exercised,
                       violation_lines=kinds, digests={f"{r['s']}/{t}": r['tiers'][t].get('run', {}).get('digest') for r in rows for t in r['tiers']}))


for _n in TOPO_NAMES:
    if _n in ORDER:
        ORDER.remove(_n)
    ORDER.insert(len(ORDER) - len(LAST), _n)
