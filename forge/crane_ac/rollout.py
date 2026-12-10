"""Batched rollouts of catalogue-v2 bodies along terrain routes: what forge/cap predicts against what the physics
(CRANE-AC) observes, the data the learned embodiment-value residual trains on (owner #24: "learn from the difference
between predicted and observed execution").

    jobs = [Job([Body.row(3)], [Segment(1.5, 8.0, 0.6), Segment(1.0, 0.0, 0.4, gap=0.3)], v_cmd=0.6), ...]
    rows = run(jobs)                      # one dict per (job, segment): features, prediction, observation, variance

Job: one body (cells -> base keys, attachments, items with continuous pos / mass, forge.cap.body.Body) or a
coalition (two bodies in tandem under one plank resting on their decks by contact), a route (segments: length,
slope, surface mu, optional gap) and a commanded speed.

Physics: each job is its own model row (its unit variance makes it a distinct robot), one GPU thread per job
(forge.crane_ac.gpu.warp_step, float32; Warp's CPU device for small batches).  The route is laid along world x;
a segment's slope tilts gravity (climb toward +x), its mu is the contact mu of every ground geom plus the unit's
tread offset, a gap is a trench in the ground.  The body starts on a flat run-up (v^2 / 2a + 0.3 m) so the timed
traversal starts at the commanded speed.  Segment changes act on the body centroid's x (slope transitions are not
modelled as geometry).

Unit variance per base (catalog_v1.UnitVariance): mass +-3 % (every part), actuator peak +-8 % (stall torque and
the continuous rating with it), tread mu +-0.1 minus wear U(0, 0.25), and each gearmotor worn (-25 %) with
probability 0.10.  Drawn per job from its seed; recorded with the outcome (all four are self-testable).

Controller (per body, every CHUNK steps = 50 ms, algorithmic): commanded forward speed with a 0.5 m/s^2 ramp, an
integral term on the measured forward speed (the wheel drivers are P-only speed loops), heading and lateral
P-control, mecanum inverse kinematics about the body centroid; in a coalition the rear body also holds the spacing.

Observed per segment: time, energy (DC gearmotor electrical energy on the torque-speed line, no regeneration,
1/eta_drive, plus every core's idle power), max latch utilisation (F-100 rule, spanning-tree cut of each body,
50 ms boxcar instead of the 30 ms low-pass), slip (1 - travel / wheel-rolled distance), continuous-torque flag
(max over wheels of the 1 s mean |tau| / tau_cont), and failure: stall (< 3 cm in 2 s, or timeout), tip (body
tilt > 10 deg), wheel_drop (a wheel centre sinks below r/2 at a gap), item_slide (coalition plank shifts > 0.1 m
on a carrier or falls); these end the job.  A latch break (u > 1) is recorded (segment, time) but does not end it: the
simulated latches hold, so time and energy are still observed (obs_ok is False from that segment on).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import numpy as np

from forge.cap import mech
from forge.cap.body import Body, Item
from forge.crane_ac import model as Md
from forge.crane_ac import params as P
from forge.crane_ac import v2
from forge.crane_ac.latch import utilisation
from forge.crane_ac.model import BOX, Assembly, Geom, Module, Part, box_inertia
from forge.crane_ac.modules import WHEELS
from forge.spec import catalog_v1 as v1
from forge.spec.catalog_v2 import ATTACH, BASES, G

UV = v1.UnitVariance()
CHUNK = 25                                       # steps per launch = control / measurement period (50 ms)
A_RAMP = mech.A_BRAKE                            # m/s^2 speed ramp of the controller (the planner's accel, 0.5)
K_INT, K_Y, K_PSI, K_F = 2.0, 2.0, 3.0, 2.0      # 1/s: speed integral, lateral, heading, spacing gains (A)
STALL_WIN, STALL_DX = 2.0, 0.03                  # s, m
T_MAX = 60.0                                     # s cap on a job's simulated time
TILT_MAX = 10.0                                  # deg (the cap_check B3 failure test)
SLIDE_MAX = 0.10                                 # m plank shift on a carrier
PLANK_H, PLANK_W = 0.05, 0.25
MU_MIN = 0.05
CONT_WIN = P.V2_CONT_WINDOW
SOLVER = dict(k=P.V2_CONTACT_K, c=P.V2_CONTACT_C)
FAIL_MODES = ('stall', 'tip', 'wheel_drop', 'latch_break', 'item_slide')


@dataclass
class Segment:
    length: float                                # m
    slope: float = 0.0                           # deg, climb toward +x (negative: descent)
    mu: float = 0.6                              # surface mu for the nominal tread
    gap: float = 0.0                             # m trench width (0: none)
    gap_at: float = 0.5                          # where in the segment the gap starts (fraction; placement adjusts)


@dataclass
class Plank:
    mass: float
    length: float
    offset: float = 0.0                          # plank centre - midpoint of the two carriers' centroids (x, m)


@dataclass
class Job:
    bodies: list                                 # [Body] (2: coalition, front first)
    route: list                                  # [Segment]
    v_cmd: float                                 # m/s
    plank: Plank | None = None
    spacing: float = 0.3                         # m between the coalition bodies' footprints
    seed: int = 0
    variance: list = None                        # per body, per cell: dict (draw_variance)
    meta: dict = field(default_factory=dict)     # sampler's labels (shape, ...)


# --------------------------------------------------------------------------------------------- unit variance
def draw_variance(job: Job, uv=UV):
    rng = np.random.default_rng(job.seed)
    out = []
    for body in job.bodies:
        d = {}
        for c in sorted(body.cells):
            worn = rng.random(4) < uv.worn_share
            peak = 1.0 + rng.uniform(-uv.actuator_peak, uv.actuator_peak)
            d[c] = dict(mass=1.0 + rng.uniform(-uv.mass, uv.mass), peak=peak,
                        tread=rng.uniform(-uv.wheel_mu, uv.wheel_mu), wear=rng.uniform(0.0, uv.tread_wear_max),
                        worn=worn.tolist(), tau=(peak * np.where(worn, 1.0 - uv.worn_derate, 1.0)).tolist())
        out.append(d)
    job.variance = out
    return out


def nominal_variance(job: Job):
    job.variance = [{c: dict(mass=1.0, peak=1.0, tread=0.0, wear=0.0, worn=[False] * 4, tau=[1.0] * 4)
                     for c in b.cells} for b in job.bodies]
    return job.variance


# --------------------------------------------------------------------------------------------- geometry
def _footprint(body: Body):
    p = body.pitch
    xs = [i for i, _ in body.cells]
    ys = [j for _, j in body.cells]
    return (min(xs) - 0.5) * p, (max(xs) + 0.5) * p, (min(ys) - 0.5) * p, (max(ys) + 0.5) * p


def layout(job: Job):
    """World (x, y) of each body's cell (0, 0) centre at t = 0 with the (mean) centroid at x = -runup, y = 0."""
    runup = job.v_cmd ** 2 / (2 * A_RAMP) + 0.3
    out = []
    b0 = job.bodies[0]
    c0 = b0.centroid()
    out.append(np.array([-c0[0], -c0[1]]))
    if len(job.bodies) == 2:
        b1 = job.bodies[1]
        x0lo = _footprint(b0)[0] + out[0][0]
        c1 = b1.centroid()
        out.append(np.array([x0lo - job.spacing - _footprint(b1)[1], -c1[1]]))
        cm = np.mean([out[k] + job.bodies[k].centroid() for k in range(2)], axis=0)
        out = [o - np.array([cm[0], 0.0]) for o in out]
    return [o - np.array([runup, 0.0]) for o in out], runup


def plank_geometry(job: Job, origin):
    """Plank centre x (world, t = 0) and its x-range."""
    cx = [origin[k][0] + job.bodies[k].centroid()[0] for k in range(2)]
    xc = 0.5 * (cx[0] + cx[1]) + job.plank.offset
    return xc, (xc - job.plank.length / 2, xc + job.plank.length / 2)


def item_pieces(body: Body, it: Item):
    """Per-cell pieces of an item resting on several decks (forge.cap.body.Body.item_pieces: mech's face loads use
    the same split). Returns [(cell, mass, x, y, z_deck)]."""
    return body.item_pieces(it)


def _mass_module(name, mass, size=(0.2, 0.2, 0.05)):
    return v2.payload_module(name, mass, (0, 0, 0), size)


def build(job: Job):
    """Assembly + pairs + per-body bookkeeping for one job (variance already drawn)."""
    origin, runup = layout(job)
    zc_box, hz = v2.box_z()
    asm = Assembly()
    pairs = []
    info = dict(bodies=[], runup=runup, origin=origin)
    for bi, (body, var) in enumerate(zip(job.bodies, job.variance)):
        pre = f'b{bi}'
        cells = sorted(body.cells)
        name = {c: f'{pre}C{c[0]}_{c[1]}'.replace('-', 'm') for c in cells}
        p = body.pitch
        for c in cells:
            vv = var[c]
            asm.add(v2.vbase(name[c], body.cells[c], mu=0.0, mass_scale=vv['mass'], tau_scale=vv['tau']),
                    pose=(np.eye(3), (origin[bi][0] + c[0] * p, origin[bi][1] + c[1] * p, zc_box)))
        for c in cells:
            if (c[0] + 1, c[1]) in body.cells:
                asm.latch(name[c], 'x+', name[(c[0] + 1, c[1])], 'x-')
            if (c[0], c[1] + 1) in body.cells:
                asm.latch(name[c], 'y+', name[(c[0], c[1] + 1)], 'y-')
        owner = {name[c]: c for c in cells}
        for c in cells:                                    # attachments: rigid masses stacked on the deck
            z = BASES[body.cells[c]].height
            for k, a in enumerate(body.attach.get(c, [])):
                A = ATTACH[a]
                nm = f'{name[c]}A{k}'
                v2.add_payload(asm, name[c], A.mass * var[c]['mass'], (0.0, 0.0, z + A.com_z - zc_box), name=nm)
                owner[nm] = c
                z += A.height
        for ii, it in enumerate(body.items):
            for k, (c, m, x, y, zd) in enumerate(item_pieces(body, it)):
                nm = f'{name[c]}I{ii}_{k}'
                v2.add_payload(asm, name[c], m, (x - c[0] * p, y - c[1] * p, zd + it.z - zc_box), name=nm)
                owner[nm] = c
        info['bodies'].append(dict(name=name, owner=owner, root=name[cells[0]]))
    if job.plank is not None:
        xc, _ = plank_geometry(job, origin)
        m, L = job.plank.mass, job.plank.length
        part = Part('body', m, (0, 0, 0), box_inertia(m, (L, PLANK_W, PLANK_H)),
                    [Geom(BOX, size=(L / 2, PLANK_W / 2, PLANK_H / 2), mu=P.V2_ITEM_MU, ground=False, pairable=True,
                          name='box')])
        asm.add(Module('XP', [part], {}, kind='item'),
                pose=(np.eye(3), (xc, 0.0, max(BASES[k].height for b in job.bodies for k in b.cells.values())
                                  + PLANK_H / 2 + 0.002)))
        for bd in info['bodies']:
            for c, nm in bd['name'].items():
                pairs.append(('XP', 'body', 'box', nm, 'chassis', 'box', P.V2_ITEM_MU))
    return asm, pairs, info


# --------------------------------------------------------------------------------------------- prediction
def cap_bodies(job: Job):
    """The bodies forge/cap reasons about: one body, or each coalition carrier with its share of the plank (lever rule
    about the centroids of the plank-deck contact patches, as results/crane_ac/cap_check.csv B5)."""
    if job.plank is None:
        return [job.bodies[0]]
    origin, _ = layout(job)
    xc, (x0, x1) = plank_geometry(job, origin)
    pcs = []
    for k, b in enumerate(job.bodies):
        lo, hi, _, _ = _footprint(b)
        lo, hi = max(lo + origin[k][0], x0), min(hi + origin[k][0], x1)
        pcs.append(0.5 * (lo + hi) if hi > lo else 0.5 * (x0 + x1))
    if abs(pcs[1] - pcs[0]) < 1e-6:
        sh = [0.5, 0.5]
    else:
        s0 = (xc - pcs[1]) / (pcs[0] - pcs[1])
        sh = [s0, 1.0 - s0]
    out = []
    for k, b in enumerate(job.bodies):
        it = Item(job.plank.mass * sh[k], None, PLANK_H / 2, length=job.plank.length, width=PLANK_W,
                  pos=(pcs[k] - origin[k][0], -origin[k][1]))
        out.append(Body(dict(b.cells), {c: list(a) for c, a in b.attach.items()}, list(b.items) + [it]))
    return out


def predict(job: Job, gap_npos=200):
    """Per segment: forge/cap's speed (min(v_cmd, mech.speed on the line)), time, energy (mech.power x time), tip
    margin (static on the slope, and braking at A_BRAKE), gap_ok, the sustained (continuous-rating) verdict, the
    descent braking-traction verdict, and the mated-face (latch) utilisation of mech.face_u (static and under planned
    braking) with its verdicts on the slope and over the gap.  pred_v is the drive's (face loads are reported apart,
    so a learner sees both); pred_ok requires every verdict."""
    bodies = cap_bodies(job)
    out = []
    for s in job.route:
        th = math.radians(s.slope)
        vline = min(mech.speed(b, th, mu=s.mu, sustained=False, faces=False) for b in bodies)
        sus = all(mech.speed(b, th, mu=s.mu, sustained=True, faces=False) > 0 for b in bodies)
        desc = th >= 0 or all(b.mass * (G * math.sin(-th) + mech.A_BRAKE) <= mech.traction_cap(b, th, mu=s.mu)
                              for b in bodies)
        fu0 = max(mech.face_u(b, th, (1, 0), 0.0) for b in bodies)
        fub = max(mech.face_u(b, th, (1, 0)) for b in bodies)
        v = min(job.v_cmd, vline)
        t = s.length / v if v > 0 else math.inf
        e = sum(mech.power(b, v, th) for b in bodies) * t if v > 0 else math.inf
        tip = min(mech.tip_margin(b, th) for b in bodies)
        tipb = min(min(mech.tip_margin(b, th, (1, 0), -mech.A_BRAKE), mech.tip_margin(b, th, (1, 0), mech.A_BRAKE))
                   for b in bodies)
        gok = all(mech.gap_ok(b, s.gap, n_pos=gap_npos, faces=False) for b in bodies) if s.gap > 0 else True
        gfok = all(mech.gap_ok(b, s.gap, n_pos=gap_npos) for b in bodies) if s.gap > 0 and gok else gok
        trac = max(mech.required_force(b, th, 0.0, 0.0) / max(mech.traction_cap(b, th, mu=s.mu), 1e-9) for b in bodies)
        stall = max(mech.required_force(b, th) / sum(BASES[k].motor.tau_stall / BASES[k].wheel.radius
                                                      for _, _, k in b.wheel_contacts()) for b in bodies)
        out.append(dict(pred_v=v, pred_vline=vline, pred_time=t, pred_energy=e, pred_tip=tip, pred_tip_brake=tipb,
                        pred_gap_ok=gok, pred_sustained=sus, pred_traction_ratio=trac, pred_stall_ratio=stall,
                        pred_wheel_load_ok=all(mech.wheel_load_ok(b, th) for b in bodies),
                        pred_descent_ok=bool(desc), pred_face_u=fu0, pred_face_u_brake=fub,
                        pred_faces_ok=bool(fub <= mech.FACE_LOAD_FRAC), pred_gap_faces_ok=bool(gfok),
                        pred_ok=bool(v > 0 and gok and tip >= mech.TIP_MARGIN and desc
                                     and fub <= mech.FACE_LOAD_FRAC and gfok)))
    return out


# --------------------------------------------------------------------------------------------- per-job tables
def _quat_R(qw):
    w, x, y, z = qw[..., 0], qw[..., 1], qw[..., 2], qw[..., 3]
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    R = np.empty(qw.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - z * w)
    R[..., 0, 2] = 2 * (x * z + y * w)
    R[..., 1, 0] = 2 * (x * y + z * w)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - x * w)
    R[..., 2, 0] = 2 * (x * z - y * w)
    R[..., 2, 1] = 2 * (y * z + x * w)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


class Prepared:
    """A compiled job and the constant tables its measurement needs."""

    def __init__(self, job: Job):
        if job.variance is None:
            draw_variance(job)
        self.job = job
        asm, pairs, info = build(job)
        self.asm, self.info = asm, info
        comp = Md.compile_assembly(asm, pairs=pairs)
        self.comp = comp
        A = comp.arrays
        for k, nm in enumerate(comp.geom_names):              # ground mu = surface mu (musurf) + tread offset
            mod, part, g = nm.split('/')[:3]
            if g == 'tyre':
                bi = int(mod[1:mod.index('C')])
                c = info['bodies'][bi]['owner'][mod]
                vv = job.variance[bi][c]
                A['gmu'][0, k] = vv['tread'] - vv['wear']
            else:
                A['gmu'][0, k] = 0.0
        from forge.crane_ac.validate.common import mecanum_ik
        q0 = comp.q0
        pp = Md.part_poses(comp, q0)
        self.r = BASES[next(iter(job.bodies[0].cells.values()))].wheel.radius
        # bodies: root link, centroid and IK in the root frame, wheels
        self.bodies = []
        for bi, (body, bd) in enumerate(zip(job.bodies, info['bodies'])):
            root = comp.link_of_part[(bd['root'], 'chassis')]
            qa, va = int(A['qadr'][0, root]), int(A['vadr'][0, root])
            R0, p0 = _quat_R(q0[qa + 3:qa + 7]), q0[qa:qa + 3]
            cw = np.array([np.mean([pp[(nm, 'chassis')][1][k] for nm in bd['name'].values()]) for k in range(3)])
            c_link = R0.T @ (cw - p0)
            wl, ik, wq, wpos, elec = [], [], [], [], []
            for c, nm in bd['name'].items():
                key = body.cells[c]
                m = BASES[key].motor
                vv = job.variance[bi][c]
                for k, (wn, _, _, hand) in enumerate(WHEELS):
                    li = comp.link_of_part[(nm, wn)]
                    L = comp.links[li]
                    ax = L.jrot @ np.asarray(L.joint.axis, float)
                    rad = BASES[key].wheel.radius
                    cols = []
                    for tw in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
                        cols.append(mecanum_ik(comp, [(li, L.jpos[0], L.jpos[1], (ax[0], ax[1]), hand)], *tw,
                                               about=(c_link[0], c_link[1]), r=rad)[li])
                    wl.append(li)
                    ik.append(cols)
                    wq.append(int(A['qadr'][0, li]))
                    wpos.append(np.asarray(L.jpos, float))
                    tau_s = m.tau_stall * vv['tau'][k]
                    elec.append((li, (m.volt, tau_s / (m.i_stall - m.i_nl), m.i_nl, 1.0 / BASES[key].eta_drive),
                                 m.cont_frac * tau_s))
            self.bodies.append(dict(root=root, qa=qa, va=va, c_link=c_link, wl=np.array(wl), ik=np.array(ik),
                                    wq=np.array(wq), wpos=np.array(wpos), elec=elec,
                                    p_idle=sum(BASES[k].p_idle for k in body.cells.values())))
        self.plank_q = None
        if job.plank is not None:
            li = comp.link_of_part[('XP', 'body')]
            self.plank_q = int(A['qadr'][0, li])
            self.plank_rel0 = [self._rel_plank(q0, k) for k in range(2)]
        self.latches = self._latches(pp)
        # route in world x: segment boundaries and gaps (start at x = 0, the run-up before)
        X = [0.0]
        for s in job.route:
            X.append(X[-1] + s.length)
        self.X = np.array(X)
        self.gaps = []
        for k, s in enumerate(job.route):
            if s.gap > 0:
                g0 = X[k] + s.gap_at * s.length
                self.gaps.append((g0, g0 + s.gap, k))
        self.idle = sum(b['p_idle'] for b in self.bodies)

    def _rel_plank(self, q, k):
        b = self.bodies[k]
        R = _quat_R(q[b['qa'] + 3:b['qa'] + 7])
        return R.T @ (q[self.plank_q:self.plank_q + 3] - q[b['qa']:b['qa'] + 3])

    def _latches(self, pp):
        """Spanning-tree latches of every body: child-side mass, first moment and inertia about the root origin (root
        frame), its ground geoms, and the child's port pose (root frame)."""
        comp, asm = self.comp, self.asm
        out = []
        for bi, bd in enumerate(self.info['bodies']):
            b = self.bodies[bi]
            root = b['root']
            mods = set(bd['owner'])
            chassis = [nm for nm in bd['name'].values()]
            kids = {nm: [] for nm in chassis}
            for nm in chassis:
                pr = comp.pred.get((nm, 'chassis'))
                if pr is not None and pr[1] == 'chassis' and pr[0] in kids:
                    kids[pr[0]].append(nm)
            par = {k: p for p, ks in kids.items() for k in ks}
            Rr, pr0 = _quat_R(comp.q0[b['qa'] + 3:b['qa'] + 7]), comp.q0[b['qa']:b['qa'] + 3]
            for child, parent in par.items():
                sub, todo = set(), [child]
                while todo:
                    x = todo.pop()
                    sub.add(x)
                    todo += kids[x]
                cells = {bd['owner'][x] for x in sub}
                side = {m for m in mods if bd['owner'][m] in cells}
                ms, s, J = 0.0, np.zeros(3), np.zeros((3, 3))
                for (mn, pn), (R, p) in pp.items():
                    if mn not in side:
                        continue
                    part = asm.modules[mn].part(pn)
                    c = Rr.T @ (R @ np.asarray(part.com, float) + p - pr0)
                    I = (Rr.T @ R) @ part.inertia @ (Rr.T @ R).T
                    ms += part.mass
                    s += part.mass * c
                    J += I + part.mass * (c @ c * np.eye(3) - np.outer(c, c))
                gm = np.array([nm.split('/')[0] in side for nm in comp.geom_names])
                lt = next(l for l in asm.latches if {l.a[0], l.b[0]} == {child, parent})
                port = lt.a[1] if lt.a[0] == child else lt.b[1]
                prt = asm.modules[child].ports[port]
                R, p = pp[(child, prt.part)]
                Rp = Rr.T @ R @ prt.rot
                ppos = Rr.T @ (R @ np.asarray(prt.pos, float) + p - pr0)
                out.append(dict(body=bi, m=ms, s=s, J=J, gmask=gm, Rp=Rp, pp=ppos))
        return out


# --------------------------------------------------------------------------------------------- harness
class _Tables:
    """Padded per-batch arrays over envs."""

    def __init__(self, preps, NG, NB):
        E = len(preps)
        self.NBOD = max(len(p.bodies) for p in preps)
        self.NW = max(len(b['wl']) for p in preps for b in p.bodies)
        self.NL = max(1, max(len(p.latches) for p in preps))
        z = np.zeros
        nb, nw, nl = self.NBOD, self.NW, self.NL
        self.has = z((E, nb), bool)
        self.qa, self.va = z((E, nb), int), z((E, nb), int)
        self.c_link = z((E, nb, 3))
        self.wl = z((E, nb, nw), int)
        self.wmask = z((E, nb, nw), bool)
        self.ik = z((E, nb, nw, 3))
        self.wq = z((E, nb, nw), int)
        self.wpos = z((E, nb, nw, 3))
        self.tauc = np.ones((E, NB))
        self.wheel_link = z((E, NB), bool)
        self.lmask = z((E, nl), bool)
        self.lbody = z((E, nl), int)
        self.lm = z((E, nl))
        self.ls = z((E, nl, 3))
        self.lJ = z((E, nl, 3, 3))
        self.lg = z((E, nl, NG), bool)
        self.lRp = np.tile(np.eye(3), (E, nl, 1, 1))
        self.lpp = z((E, nl, 3))
        for e, p in enumerate(preps):
            for k, b in enumerate(p.bodies):
                n = len(b['wl'])
                self.has[e, k] = True
                self.qa[e, k], self.va[e, k] = b['qa'], b['va']
                self.c_link[e, k] = b['c_link']
                self.wl[e, k, :n] = b['wl']
                self.wmask[e, k, :n] = True
                self.ik[e, k, :n] = b['ik']
                self.wq[e, k, :n] = b['wq']
                self.wpos[e, k, :n] = b['wpos']
                for li, _, tc in b['elec']:
                    self.tauc[e, li] = tc
                    self.wheel_link[e, li] = True
            for j, lt in enumerate(p.latches):
                self.lmask[e, j] = True
                self.lbody[e, j] = lt['body']
                self.lm[e, j], self.ls[e, j], self.lJ[e, j] = lt['m'], lt['s'], lt['J']
                self.lg[e, j, :len(lt['gmask'])] = lt['gmask']
                self.lRp[e, j], self.lpp[e, j] = lt['Rp'], lt['pp']


def _device_for(E):
    import warp as wp
    return 'cuda:0' if E >= 64 and wp.get_cuda_device_count() > 0 else 'cpu'


def simulate(preps, device=None, real=None, log=None, trace=None):
    """Run the prepared jobs in one batch.  Returns one list of per-segment observation dicts per job."""
    import warp as wp
    from forge.crane_ac.gpu.warp_step import GpuBatch
    real = real or wp.float32
    E = len(preps)
    device = device or _device_for(E)
    gb = GpuBatch([p.comp for p in preps], E=E, midx=np.arange(E), real=real, device=device, **SOLVER)
    T = _Tables(preps, gb.NG, gb.NB)
    dt = gb.dt
    Tc = CHUNK * dt
    for e, p in enumerate(preps):
        for b in p.bodies:
            for li, el, _ in b['elec']:
                gb.elec[e, li] = el
    S = max(len(p.job.route) for p in preps)
    route_mu = np.array([[p.job.route[min(k, len(p.job.route) - 1)].mu for k in range(S)] for p in preps])
    route_slope = np.radians([[p.job.route[min(k, len(p.job.route) - 1)].slope for k in range(S)] for p in preps])
    nseg = np.array([len(p.job.route) for p in preps])
    Xb = np.full((E, S + 1), np.inf)
    for e, p in enumerate(preps):
        Xb[e, :len(p.X)] = p.X
    vcmd = np.array([p.job.v_cmd for p in preps])
    idle = np.array([p.idle for p in preps])
    t_end = np.array([min(T_MAX, math.sqrt(2 * p.info['runup'] / A_RAMP) + 3 * p.X[-1] / p.job.v_cmd + 5.0)
                      for p in preps])                # timeout (counted as a stall)
    NGAP = max(1, max(len(p.gaps) for p in preps))
    gaps = np.zeros((E, NGAP, 3))
    gaps[:, :, 0], gaps[:, :, 1], gaps[:, :, 2] = 0.0, -np.inf, -1
    for e, p in enumerate(preps):
        for k, g in enumerate(p.gaps):
            gaps[e, k] = g
    co = np.array([e for e, p in enumerate(preps) if p.plank_q is not None], int)
    if len(co):
        co_q = np.array([preps[e].plank_q for e in co])
        co_rel0 = np.array([preps[e].plank_rel0 for e in co])                 # n, 2, 3
    rr = np.array([p.r for p in preps])
    gb.musurf[:] = route_mu[:, 0]
    gb.grav[:] = [0.0, 0.0, -G]
    gb.gapx[:] = [0.0, -1.0]
    gb.push()
    # state
    seg = np.full(E, -1)                          # -1: run-up
    far = np.full(E, -1)
    gap_seg = np.full(E, -1)                      # segment of the gap the body is crossing (wheel drops charged to it)
    t = 0.0
    x_hist = []
    integ = np.zeros((E, T.NBOD))
    spacing0 = None
    fail = np.array([''] * E, dtype=object)
    fail_seg = np.full(E, -1)
    t_cross = np.full((E, S + 1), np.nan)
    latch_seg = np.full(E, -1)
    latch_t = np.full(E, np.nan)
    fail_t = np.full(E, np.nan)
    fail_x = np.full(E, np.nan)
    e_cross = np.full((E, S + 1), np.nan)
    th_cross = np.full((E, S + 1), np.nan)         # mean wheel angle (rad) at crossings
    xw_cross = np.full((E, S + 1), np.nan)
    seg_u = np.zeros((E, S))
    seg_cont = np.zeros((E, S))
    seg_tilt = np.zeros((E, S))
    tau_hist = []
    prev_v = None
    x_prev = None
    E_prev = np.zeros(E)
    done = np.zeros(E, bool)
    ar = np.arange(E)
    while not done.all():
        gb.step(CHUNK)
        t += Tc
        gb.pull()
        energy, tauabs, gw = gb.pull_meters()
        gw = gw / CHUNK
        q, v = gb.q, gb.v
        etot = energy + idle * t
        # bodies
        R = np.zeros((E, T.NBOD, 3, 3))
        pz = np.zeros((E, T.NBOD, 3))
        for k in range(T.NBOD):
            qa = T.qa[:, k]
            R[:, k] = _quat_R(q[ar[:, None], qa[:, None] + np.arange(3, 7)])
            pz[:, k] = q[ar[:, None], qa[:, None] + np.arange(3)]
        cw = (R @ T.c_link[..., None])[..., 0] + pz
        nbod = T.has.sum(1)
        x = np.where(T.has, cw[..., 0], 0.0).sum(1) / nbod
        # wheels: world positions and mean angle
        wworld = (R[:, :, None] @ T.wpos[..., None])[..., 0] + pz[:, :, None, :]
        wang = q[ar[:, None, None], T.wq]
        thm = np.where(T.wmask, wang, 0.0).sum((1, 2)) / T.wmask.sum((1, 2))
        if x_prev is None:
            x_prev = x.copy()
            E_prev = etot.copy()
            th_prev = thm.copy()
        # segment crossings (interpolated within the chunk)
        for kb in range(S + 1):
            cr = (~done) & (x_prev < Xb[:, kb]) & (x >= Xb[:, kb]) & np.isnan(t_cross[:, kb])
            if cr.any():
                f = (Xb[cr, kb] - x_prev[cr]) / np.maximum(x[cr] - x_prev[cr], 1e-12)
                t_cross[cr, kb] = t - Tc + f * Tc
                e_cross[cr, kb] = E_prev[cr] + f * (etot[cr] - E_prev[cr])
                th_cross[cr, kb] = th_prev[cr] + f * (thm[cr] - th_prev[cr])
                xw_cross[cr, kb] = Xb[cr, kb]
        new_seg = np.minimum((x[:, None] >= Xb).sum(1) - 1, nseg)
        new_seg = np.where(done, seg, new_seg)
        finished = (~done) & (new_seg >= nseg)
        far = np.where(done, far, np.maximum(far, new_seg))   # furthest segment reached: what a failure is charged to
        # terrain: slope and mu of the current segment, the next gap not yet passed by the rearmost wheel
        sidx = np.clip(new_seg, 0, S - 1)
        slope = np.where(new_seg >= 0, route_slope[ar, sidx], 0.0)
        grav_used = gb.grav.copy()                 # gravity of the chunk just stepped (for the latch balance)
        gb.grav[:] = np.stack([-G * np.sin(slope), np.zeros(E), -G * np.cos(slope)], 1)
        gb.musurf[:] = route_mu[ar, sidx]
        xrear = np.where(T.wmask, wworld[..., 0], np.inf).min((1, 2))
        ahead = gaps[:, :, 1] + 0.05 > xrear[:, None]
        has_g = ahead.any(1)
        gi = np.argmax(ahead, 1)
        gsel = gaps[ar, gi]
        gb.gapx[:] = np.where(has_g[:, None], gsel[:, :2], [0.0, -1.0])
        gap_seg[:] = np.where(has_g, gsel[:, 2], -1)
        # failures
        zax = R[..., :, 2]
        tilt = np.degrees(np.arccos(np.clip(zax[..., 2], -1, 1)))
        tilt = np.where(T.has, tilt, 0.0).max(1)
        drop = np.where(T.wmask, wworld[..., 2], np.inf).min((1, 2)) < 0.5 * rr
        u = np.zeros(E)
        act = np.flatnonzero(~done)
        if prev_v is not None and len(act):
            u[act] = _latch_u(T, act, R[act], 0.5 * (pz + prev_pz)[act], v[act], prev_v[act], gw[act], grav_used[act], Tc)
        slide = np.zeros(E, bool)
        if len(co):
            pq = q[co[:, None], co_q[:, None] + np.arange(3)]
            rel = np.einsum('ekji,ekj->eki', R[co, :2], pq[:, None, :] - pz[co, :2])
            sh = np.linalg.norm((rel - co_rel0)[..., :2], axis=-1).max(1)
            slide[co] = (sh > SLIDE_MAX) | (pq[:, 2] < BASES['Bm312'].height - 0.03)
        x_hist.append(x.copy())
        tau_hist.append(tauabs.copy())
        nwin = int(round(STALL_WIN / Tc))
        stalled = np.zeros(E, bool)
        if len(x_hist) > nwin and t > 1.0:
            stalled = (x - x_hist[-nwin - 1]) < STALL_DX
        stalled |= t > t_end
        nc = int(round(CONT_WIN / Tc))
        cont = np.zeros(E)
        if len(tau_hist) > nc:
            mt = (tauabs - tau_hist[-nc - 1]) / CONT_WIN
            cont = np.where(T.wheel_link, mt / T.tauc, 0.0).max(1)
        live = (~done) & (far < nseg)                 # the run-up counts toward segment 0
        sk = np.clip(far, 0, S - 1)
        seg_u[ar[live], sk[live]] = np.maximum(seg_u[ar[live], sk[live]], u[live])
        seg_cont[ar[live], sk[live]] = np.maximum(seg_cont[ar[live], sk[live]], cont[live])
        seg_tilt[ar[live], sk[live]] = np.maximum(seg_tilt[ar[live], sk[live]], tilt[live])
        lb = (~done) & (u > 1.0) & (latch_seg < 0)       # recorded, not terminating: the latches hold in the sim
        latch_seg[lb] = np.maximum(far[lb], 0)
        latch_t[lb] = t
        for mode, flag in (('wheel_drop', drop), ('tip', tilt > TILT_MAX), ('item_slide', slide), ('stall', stalled)):
            f = (~done) & (~finished) & flag & (fail == '')
            fail[f] = mode
            fail_seg[f] = np.maximum(far[f], 0) if mode != 'wheel_drop' else np.maximum(gap_seg[f], far[f])
            fail_t[f] = t
            fail_x[f] = x[f]
        stop = finished | (fail != '')
        done |= stop
        seg = new_seg
        # control
        vdes = np.minimum(vcmd, A_RAMP * t)
        ctrl = np.zeros((E, gb.NB))
        if spacing0 is None and T.NBOD == 2:
            spacing0 = cw[:, 0, 0] - cw[:, 1, 0]
        for k in range(T.NBOD):
            vb = v[ar[:, None], T.va[:, k][:, None] + np.arange(3)]
            w = v[ar[:, None], T.va[:, k][:, None] + np.arange(3, 6)]
            Rk = R[:, k]
            vc = vb + np.cross(w, np.einsum('eij,ej->ei', Rk, T.c_link[:, k]))
            fwd = vc[:, 0]
            target = vdes.copy()
            if k == 1:
                target = target + np.clip(K_F * (cw[:, 0, 0] - cw[:, 1, 0] - spacing0), -0.2, 0.2)
            integ[:, k] = np.clip(integ[:, k] + K_INT * (target - fwd) * Tc, -0.2, 0.5 * vcmd)
            psi = np.arctan2(Rk[:, 1, 0], Rk[:, 0, 0])
            vx = target + integ[:, k]
            vy = np.clip(-K_Y * cw[:, k, 1], -0.1, 0.1) * np.cos(psi)
            wz = np.clip(-K_PSI * psi, -0.5, 0.5)
            cmd = np.stack([vx, vy, wz], 1)
            rates = np.einsum('ewj,ej->ew', T.ik[:, k], cmd)
            for j in range(T.NW):
                m = T.wmask[:, k, j] & T.has[:, k]
                ctrl[ar[m], T.wl[m, k, j]] = rates[m, j]
        gb.ctrl[:] = ctrl
        gb.active[:] = (~done).astype(np.int32)
        gb.push_ctrl()
        gb.push_env()
        prev_v = v.copy()
        prev_pz = pz.copy()
        x_prev = x.copy()
        E_prev = etot.copy()
        th_prev = thm.copy()
        if trace is not None:
            psi0 = np.arctan2(R[:, 0, 1, 0], R[:, 0, 0, 0])
            trace.append(dict(t=t, x=x.copy(), y=cw[:, 0, 1].copy(), psi=psi0, tilt=tilt.copy(), u=u.copy(),
                              seg=new_seg.copy(), ctrl=ctrl.copy(), gfn=gb.gfn.copy(), integ=integ.copy()))
        if log and int(round(t / Tc)) % 200 == 0:
            log(f't={t:.1f}s active {int((~done).sum())}/{E}')
    out = []
    for e, p in enumerate(preps):
        rows = []
        for k, s in enumerate(p.job.route):
            t0, t1 = t_cross[e, k], t_cross[e, k + 1]
            reached = (not np.isnan(t0)) or fail_seg[e] == k
            ok = reached and not np.isnan(t1)
            dth = th_cross[e, k + 1] - th_cross[e, k] if ok else np.nan
            rows.append(dict(
                obs_reached=reached, obs_completed=ok,
                obs_time=float(t1 - t0) if ok else np.nan,
                obs_energy=float(e_cross[e, k + 1] - e_cross[e, k]) if ok else np.nan,
                obs_speed=float(s.length / (t1 - t0)) if ok else np.nan,
                obs_slip=float(1.0 - s.length / (p.r * dth)) if ok and abs(dth) > 1e-6 else np.nan,
                obs_latch_u=float(seg_u[e, k]) if reached else np.nan,
                obs_cont_ratio=float(seg_cont[e, k]) if reached else np.nan,
                obs_tilt=float(seg_tilt[e, k]) if reached else np.nan,
                obs_fail=fail[e] if fail_seg[e] == k else '',
                obs_latch_break=bool(latch_seg[e] == k),
                obs_ok=bool(ok and fail_seg[e] != k and not (0 <= latch_seg[e] <= k)),
                job_fail=fail[e], job_fail_seg=int(fail_seg[e]), job_fail_t=float(fail_t[e]),
                job_fail_x=float(fail_x[e]), job_latch_break_seg=int(latch_seg[e]), job_latch_break_t=float(latch_t[e])))
        out.append(rows)
    return out


def _latch_u(T: _Tables, a, R, pz, v, v_prev, gw, grav, Tc):
    """Max F-100 utilisation over each env's spanning-tree latches from the chunk-mean motion and contact wrenches.
    pz: root origins at the chunk midpoint (the contact wrenches are chunk means about the world origin: moving them
    with the end-of-chunk origin would add v Tc / 2 x the body weight)."""
    E = len(a)
    lmask = T.lmask[a]
    if not lmask.any():
        return np.zeros(E)
    ar = np.arange(E)
    bi = T.lbody[a]
    va_all = T.va[a]
    lm, ls, lJ, lg, lpp, lRp = T.lm[a], T.ls[a], T.lJ[a], T.lg[a], T.lpp[a], T.lRp[a]
    mv = lambda M_, x: (M_ @ x[..., None])[..., 0]
    Rb = R[ar[:, None], bi]                                        # E, NL, 3, 3
    pb = pz[ar[:, None], bi]
    va = va_all[ar[:, None], bi]
    vl = v[ar[:, None, None], va[..., None] + np.arange(3)]       # E, NL, 3 (origin velocity)
    w = v[ar[:, None, None], va[..., None] + np.arange(3, 6)]
    vlp = v_prev[ar[:, None, None], va[..., None] + np.arange(3)]
    wp_ = v_prev[ar[:, None, None], va[..., None] + np.arange(3, 6)]
    ao = (vl - vlp) / Tc
    al = (w - wp_) / Tc
    m = lm[..., None]
    rc = mv(Rb, ls) / np.maximum(m, 1e-9)                          # CoM - origin, world
    Jo = Rb @ lJ @ np.swapaxes(Rb, -1, -2)
    g = grav[:, None, :]
    F = m * (ao + np.cross(al, rc) + np.cross(w, np.cross(w, rc))) - m * g
    tau = mv(Jo, al) + np.cross(w, mv(Jo, w)) + np.cross(m * rc, ao) - np.cross(rc, m * g)
    gws = lg.astype(float) @ gw                                    # contact wrench about the world origin
    fc = gws[..., 3:]
    tc = gws[..., :3] - np.cross(pb, fc)                           # about the root origin
    F = F - fc
    tau = tau - tc
    pw = mv(Rb, lpp)                                               # port - origin
    M = tau - np.cross(pw, F)
    RwT = np.swapaxes(Rb @ lRp, -1, -2)
    Fp = mv(RwT, F)
    Mp = mv(RwT, M)
    tension = Fp[..., 0]
    shear = np.hypot(Fp[..., 1], Fp[..., 2])
    u = np.maximum.reduce([np.maximum(tension, 0) / P.FACE_TENSION + np.hypot(Mp[..., 1], Mp[..., 2]) / P.FACE_BENDING
                           + np.abs(Mp[..., 0]) / P.FACE_TORSION, shear / P.FACE_SHEAR, np.maximum(-tension, 0) / 3000.0])
    return np.where(lmask, u, 0.0).max(1)


def run(jobs, device=None, batch=2048, log=None, npos=200, preds=None, ids=None):
    """Prepare, predict (unless preds are given) and simulate jobs, batched by model size.  Returns one dict per
    (job, segment)."""
    preps = [Prepared(j) for j in jobs]
    ids = list(range(len(jobs))) if ids is None else ids
    order = sorted(range(len(jobs)), key=lambda i: (preps[i].comp.nv, len(preps[i].comp.geom_names)))
    obs = [None] * len(jobs)
    for b0 in range(0, len(order), batch):
        idx = order[b0:b0 + batch]
        res = simulate([preps[i] for i in idx], device=device, log=log)
        for i, r in zip(idx, res):
            obs[i] = r
    rows = []
    for i, (j, p) in enumerate(zip(jobs, preps)):
        pr = predict(j, npos) if preds is None else preds[i]
        for k, (s, a, o) in enumerate(zip(j.route, pr, obs[i])):
            rows.append(dict(job=ids[i], seg=k, **features(j, k), **a, **o, **variance_columns(j)))
    return rows


# --------------------------------------------------------------------------------------------- columns
def features(job: Job, k):
    bodies = job.bodies
    s = job.route[k]
    keys = [kk for b in bodies for kk in b.cells.values()]
    att = [a for b in bodies for v in b.attach.values() for a in v]
    items = [it for b in bodies for it in b.items]
    pay = sum(it.mass for it in items) + (job.plank.mass if job.plank else 0.0)
    b0 = bodies[0]
    lx, ly, h = b0.extent()
    com = np.mean([b.com() for b in cap_bodies(job)], axis=0)
    cen = b0.centroid()
    if items:
        ix = sum(it.mass * (b0.item_xyz(it)[0] - cen[0]) for it in items) / max(sum(it.mass for it in items), 1e-9)
        iy = sum(it.mass * (b0.item_xyz(it)[1] - cen[1]) for it in items) / max(sum(it.mass for it in items), 1e-9)
        iz = sum(it.mass * it.z for it in items) / max(sum(it.mass for it in items), 1e-9)
    else:
        ix = iy = iz = 0.0
    return dict(
        shape=job.meta.get('shape', ''), coalition=len(bodies) > 1, n_bodies=len(bodies),
        n_bases=sum(b.n_bases for b in bodies), n_Bm312=keys.count('Bm312'), n_Bm435=keys.count('Bm435'),
        n_Bm117=keys.count('Bm117'), length=lx, width=ly, height=h,
        mass=sum(b.mass for b in bodies) + (job.plank.mass if job.plank else 0.0), payload=pay,
        item_dx=ix, item_dy=iy, item_z=iz, com_z=float(com[2]),
        plank_len=job.plank.length if job.plank else 0.0, plank_offset=job.plank.offset if job.plank else 0.0,
        spacing=job.spacing if job.plank else 0.0,
        **{f'n_{a}': att.count(a) for a in ATTACH},
        v_cmd=job.v_cmd, n_seg=len(job.route), seg_length=s.length, slope=s.slope, mu=s.mu, gap=s.gap,
        prev_slope=job.route[k - 1].slope if k else 0.0, seed=job.seed)


def variance_columns(job: Job):
    vs = [d for bv in job.variance for d in bv.values()]
    taus = [t for d in vs for t in d['tau']]
    mu_off = [d['tread'] - d['wear'] for d in vs]
    return dict(uv_mass_mean=float(np.mean([d['mass'] for d in vs])), uv_peak_mean=float(np.mean([d['peak'] for d in vs])),
                uv_tau_mean=float(np.mean(taus)), uv_tau_min=float(np.min(taus)),
                uv_n_worn=int(sum(sum(d['worn']) for d in vs)), uv_mu_off_mean=float(np.mean(mu_off)),
                uv_mu_off_min=float(np.min(mu_off)), uv_wear_mean=float(np.mean([d['wear'] for d in vs])),
                uv_per_base=repr([[round(d['mass'], 4), round(d['peak'], 4), round(d['tread'], 4), round(d['wear'], 4),
                                   [int(w) for w in d['worn']]] for d in vs]))
