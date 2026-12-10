"""Planar composition LP of the CE: the S1LP queries hold / carry / brace / traverse / slope (analytic tier v2).

Every body here is sagittal (limbs on F, T, Sk; bases symmetric about y = 0; loads in the x-z plane), so the 3-D
statics reduces exactly to the plane: a symmetric 3-D solution exists whenever any does (average it with its
mirror), and its contact pairs act as one line.  One LP per query composes
  * each limb's constraint rows, taken from arm.Statics at its port (ArmModel.fk at the pose q): moment at every
    constraint point (face / joint / rod side moment), face shear, compression and tension-bending, rod axial force;
    gravity may be tilted (slope);
  * each robot's rigid-body equilibrium with its base masses and stowed limbs (R7 stance: unilateral contacts),
  * contact lines with Coulomb friction and drive caps (R6: sum_i min(mu N_i, thrust_i) emerges from the rows),
  * limb-tip contacts (R9 brace closure), objects held by several attachments (R5: closed loops; bounds below),
  * R16 power bus as a gate.
Rigid limbs: the J-H series spring (P.JH_SPRING) is NOT applied (the S1LP LP is rigid; the family evaluator keeps
it).  Rows, limits, binding class, relaxation LP and carry bounds follow S1LP SCHEMA_V2 (D0174, sha 2e1590bc).
Yaw braces (S1LP v2 P8) need out-of-plane statics: the LP then carries (Fy, Mx, Mz) at the tips, per-point ground
contacts with friction cones, roll and yaw balance, and norm rows (bending, shear, tension) as polygon cuts."""
from __future__ import annotations
import math
from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import linprog
from forge.analytic.params import P3, TI, INV, inv_vec
from forge.analytic.base import TYRE_RIM
from forge.analytic.arm import PITCH_KINDS
from . import body as Bd
from . import rules
from . import TIER

BIG = 1e7
INF_OUT = 1e30


# ----------------------------------------------------------------------------------------------- body geometry
def contacts(spec, P=P3, rating='pk'):
    """Ground contact lines of a base (body frame): list of dict(id, x, ys, mu, cap (per contact, None = Coulomb),
    kind).  ys = lateral positions of the contacts on that line (a line acts as one planar contact)."""
    b = Bd.base(spec, P)
    out = []
    zc = P.CORE_Z
    if spec.drive == 'T2':
        cap = (P.TRACK_F if rating == 'pk' else P.TRACK_CT) / 2
        for nm, x in (('tf', P.TRACK_XF), ('tr', -P.TRACK_XR)):
            out.append(dict(id=nm, x=x, ys=(0.10, -0.10), mu=P.MU_TRACK, cap=cap, kind='track'))
    else:
        cap = (P.WHEEL_PK if rating == 'pk' else P.WHEEL_CT) / P.WHEEL_R
        out.append(dict(id='w', x=0.0, ys=(0.09, -0.09), mu=P.MU_TRACTION, cap=cap, kind='wheel'))
        n_rear = spec.nE + spec.nP + spec.ballast
        if spec.drive in ('W4h', 'W4b'):
            out.append(dict(id='w2', x=-0.10 * (min(P.AXLE_SLOT, n_rear) + 1), ys=(0.09, -0.09), mu=P.MU_TRACTION,
                            cap=cap, kind='wheel'))
        elif P.CASTER:
            out.append(dict(id='caster', x=-b['caster_x'], ys=(0.0,), mu=P.MU_TRACTION, cap=0.0, kind='caster'))
    stack = Bd.stack_size(spec)
    if spec.of:
        out.append(dict(id='footF', x=0.15 + spec.of, ys=(0.0,), mu=P.MU_FOOT, cap=None, kind='foot'))
    if spec.orr:
        out.append(dict(id='footR', x=-(0.05 + 0.10 * stack + 0.10 + spec.orr), ys=(0.0,), mu=P.MU_FOOT, cap=None,
                        kind='foot'))
    if spec.os:
        bs = 0.15 + min(spec.os)
        out.append(dict(id='footS', x=-0.10, ys=(bs, -bs), mu=P.MU_FOOT, cap=None, kind='foot'))
    return out


def base_masses(spec, P=P3):
    """(id, m, x, z) of the base (core first), from base_props' mass list."""
    ms = Bd.base(spec, P)['masses']
    return [(('core' if i == 0 else f'm{i}'), m, x, z) for i, (m, x, z) in enumerate(ms)]


def limb_fk(limb, P=P3):
    """arm.Statics of the limb at its pose (q in degrees, ext in m), translated to its port."""
    a = Bd.arm(limb, P)
    th = np.radians(np.asarray(limb.q, float))[None, :] if a.nj else np.zeros((1, 0))
    ex = np.asarray(limb.ext, float)[None, :] if a.nl else np.zeros((1, 0))
    if a.nl and ex.shape[1] != a.nl:
        ex = np.zeros((1, a.nl))
    s = a.fk(th, ex)
    pk, ct, jface, tags = [], [], [], []
    E = a.elems
    for i, e in enumerate(E):                                      # replay arm.py fk's constraint order
        k = e[0]; prev = E[i - 1][0] if i else None
        lim = P.CONN_M
        if k == 'KW' or prev == 'KW':
            lim = min(lim, P.WRIST_M)
        if k == 'JLt' or prev == 'JLt':
            lim = min(lim, P.JLT_M)
        if prev == 'TW':
            lim = 2 * P.CONN_M if k == 'LAD' else P.CONN_M
        if k == 'TW':
            lim = 2 * P.CONN_M
        if k not in PITCH_KINDS:
            tags.append(k)
        if k == 'BOOM':
            tags += ['BOOMj', 'BOOMhub']
            h = P.boom()[0]; pk.append(h); ct.append(h); jface.append(None)
        elif k in PITCH_KINDS:
            if P.FACE_AT_PAD:
                tags.append('pad')
            tags.append('joint')
            if k == 'JH':
                r_ = P.jh(e[1]); pk.append(r_[0]); ct.append(r_[1])
            elif k == 'JLb':
                pk.append(min(P.JL_PK, P.JL_DUTY)); ct.append(P.JL_CT)
            else:
                a_, b_ = P.jh(e[1]), P.jh(e[2]); pk.append(a_[0] + b_[0]); ct.append(a_[1] + b_[1])
            jface.append(lim)
        elif k == 'LIN':
            tags.append('lin')
    tags.append('tip')
    assert len(tags) == s.kind.size, (tags, s.kind)
    s.ce_jrate, s.ce_jface, s.ce_tags = (pk, ct), jface, tags
    dx = limb.dx
    if dx:
        s.tipx = s.tipx + dx; s.kx = s.kx + dx; s.MX = s.MX + dx; s.Sx = s.Sx + s.mass * dx; s.facex = s.facex + dx
    return s


# ----------------------------------------------------------------------------------------------- problem
SCHEMA = 'S1LP SCHEMA_V2.md @8fd46f38 sha256 2e1590bc81d75afc1dd8a78ebcebcc40c8b196deb9b52c86e369ea09846b4e90'
K_CUT = 128                       # polygon cuts of every norm (exact on the axes; <= 0.03 % outer error elsewhere)
ORDER = ['power', 'anchor', 'attach', 'face', 'joint', 'lin', 'tip', 'slip', 'traction', 'traction0']


@dataclass
class Robot:
    body: Bd.BodySpec
    X: float = 0.0           # world x of the body origin
    yaw: int = 0             # 0 or 180
    id: str = 'r0'


@dataclass
class Case:
    robots: list
    query: dict               # S1LP query object (type, ...)
    id: str = ''
    stratum: dict = field(default_factory=dict)


class _LP:
    def __init__(s):
        s.nv = 0; s.ub = []; s.eq = []; s.meta = []

    def var(s):
        s.nv += 1
        return s.nv - 1

    def le(s, expr, b, cls, limit, cid, **x):
        """Row expr <= b of a binding class with its S1LP v2 limit (loosening unit; scale = 1 % of it)."""
        s.ub.append((dict(expr), float(b))); s.meta.append((cls, float(limit), cid, x))

    def eqc(s, expr, b):
        s.eq.append((dict(expr), float(b)))


def _add(e, k, c):
    if c != 0.0:
        e[k] = e.get(k, 0.0) + c


def _lin(*terms):
    """Sum of (coef, expr) into one expr; a constant lives under key 'c'."""
    out = {}
    for c, ex in terms:
        for k, v in ex.items():
            _add(out, k, c * v)
    return out


_DIRS = [(math.cos(2 * math.pi * k / K_CUT), math.sin(2 * math.pi * k / K_CUT)) for k in range(K_CUT)]


def _norm_rows(lp, a, b, lim, cls, cid, oop, **x):
    """|(a, b)| <= lim: two rows when b is identically zero (planar), K_CUT polygon cuts otherwise."""
    if not oop:
        _row(lp, a, lim, cls, cid, **x); _row(lp, _lin((-1.0, a)), lim, cls, cid, **x)
        return
    for c, sn in _DIRS:
        _row(lp, _lin((c, a), (sn, b)), lim, cls, cid, **x)


def _row(lp, expr, b, cls, cid, limit=None, **x):
    e = dict(expr); c = e.pop('c', 0.0)
    lp.le(e, b - c, cls, b if limit is None else limit, cid, **x)


def is_oop(q):
    """Out-of-plane statics needed: a brace about a non-pitch axis (yaw: S1LP v2 P8)."""
    if q['type'] != 'brace':
        return False
    a = q.get('axis', [0, -1, 0])
    return abs(a[0]) > 1e-12 or abs(a[2]) > 1e-12


def build(case, P=P3, fix=None, slope_deg=None, pull=None, pin=None):
    """Assemble the LP of a case.  Returns (lp, info).  fix: {attachment var: coef on the value} (closed-loop lower
    bound); slope_deg / pull override the query; pin: fix the value variable (relaxation / feasibility LPs)."""
    q = case.query
    typ = q['type']; rating = q.get('rating', 'pk')
    oop = is_oop(q)
    th = math.radians(q.get('slope_deg', 0.0) if slope_deg is None else slope_deg)
    up = q.get('uphill', [1.0, 0.0])
    g = P.g
    gvec = (-g * math.sin(th) * up[0], -g * math.cos(th))          # body frame (uphill along x)
    lp = _LP()
    W = lp.var()
    names = {'W': W}
    robots = case.robots
    tipF = {}                    # (robot, limb) -> [Fx, Fy, Fz, Mx (std), My (arm sign = about -y), Mz (std)]
    for r in robots:
        for li, _ in enumerate(r.body.limbs):
            tipF[r.id, f'L{li}'] = [{}, {}, {}, {}, {}, {}]
    if typ == 'hold':
        rid, lid = q['limb'].split('/')
        u = q.get('u')
        if u is None:
            n = math.hypot(*gvec); ux, uz = gvec[0] / n, gvec[1] / n
        else:
            ux, uz = u[0], u[2]
        F = tipF[rid, lid]; _add(F[0], W, ux); _add(F[2], W, uz)
    elif typ == 'brace':                                           # the tool carries -tau a (S1LP s4, D0173 1)
        rid, lid = q['limb'].split('/')
        a = q.get('axis', [0, -1, 0])
        F = tipF[rid, lid]
        _add(F[3], W, -a[0]); _add(F[4], W, a[1]); _add(F[5], W, -a[2])     # arm sign about -y: -(-tau a_y)
    attach = []
    if typ == 'carry':
        xc, _, zc = q['com']
        obj = [{}, {}, {}]
        for a in q['attachments']:
            rid, lid = a['limb'].split('/')
            r = next(rr for rr in robots if rr.id == rid)
            s = _fk_cache(r.body.limbs[int(lid[1:])], P)
            xw = r.X + (s.tipx[0] if r.yaw == 0 else -s.tipx[0]); zw = float(s.tipz[0])
            fx, fz = lp.var(), lp.var()
            fm = lp.var() if a.get('type', 'rigid') == 'rigid' else None
            attach.append((a, fx, fz, fm, xw, zw))
            names[f"{a['id']}/fx"], names[f"{a['id']}/fz"] = fx, fz
            if fm is not None:
                names[f"{a['id']}/m"] = fm
            _add(obj[0], fx, 1.0); _add(obj[1], fz, 1.0)
            _add(obj[2], fz, xw - xc); _add(obj[2], fx, -(zw - zc))
            if fm is not None:
                _add(obj[2], fm, 1.0)
            sg = 1.0 if r.yaw == 0 else -1.0
            F = tipF[rid, lid]
            _add(F[0], fx, -sg); _add(F[2], fz, -1.0)
            if fm is not None:
                _add(F[4], fm, -sg)
            if a.get('force_max') is not None:
                for c, sn in _DIRS:
                    lp.le({fx: c, fz: sn}, a['force_max'], 'attach', a['force_max'], f"obj/{a['id']}/force")
            if fm is not None and a.get('moment_max') is not None:
                lp.le({fm: 1.0}, a['moment_max'], 'attach', a['moment_max'], f"obj/{a['id']}/moment")
                lp.le({fm: -1.0}, a['moment_max'], 'attach', a['moment_max'], f"obj/{a['id']}/moment")
        lp.eqc(obj[0], 0.0); _add(obj[1], W, -g); lp.eqc(obj[1], 0.0); lp.eqc(obj[2], 0.0)
        if fix:
            for nm, coef in fix.items():
                e = {names[nm]: 1.0}; _add(e, W, -coef); lp.eqc(e, 0.0)
    mtot = {r.id: sum(m for _, m, _, _ in base_masses(r.body.base, P)) + sum(Bd.arm(l, P).grid['mass'] for l in r.body.limbs)
            for r in robots}
    WS = sum(mtot.values()) * g                                    # m_tot g of the whole scene (v2 notation)

    def contact(cid, F_on, mu, n_mult=1, cap=None, pos=None, eq=None):
        """One contact (planar: a line of n_mult points acting as one; oop: one point).  F_on: callback adding the
        contact's force components (Fx, Fy, Fz exprs) where they act.  Returns nothing; rows per S1LP v2 P1."""
        N = lp.var(); Tx = lp.var(); Ty = lp.var() if oop else None
        lp.le({N: -1.0}, 0.0, 'tip', WS, cid + '/tip', n=n_mult)
        dirs = _DIRS if oop else [(1.0, 0.0), (-1.0, 0.0)]
        for c, sn in dirs:
            e = {Tx: c, N: -mu}
            if oop:
                _add(e, Ty, sn)
            lp.le(e, 0.0, 'slip', WS, cid + '/slip', u=(c, sn), mu=mu, tip=cid + '/tip', n=n_mult)
        if cap is not None:
            lim = cap if cap > 0 else WS
            lp.le({Tx: 1.0}, n_mult * cap, 'traction', lim, cid + '/traction', cap0=cap <= 0, n=n_mult)
            lp.le({Tx: -1.0}, n_mult * cap, 'traction', lim, cid + '/traction', cap0=cap <= 0, n=n_mult)
        F_on(Tx, Ty, N)

    for r in robots:
        b = r.body
        eq = dict(x={}, y={}, z={}, m={}, mx={}, mz={})            # m: arm sign about -y; mx, mz: standard
        for _, m, x, z in base_masses(b.base, P):
            _add(eq['x'], 'c', m * gvec[0]); _add(eq['z'], 'c', m * gvec[1]); _add(eq['m'], 'c', m * (x * gvec[1] - z * gvec[0]))
        for c in q.get('limb_contacts', []):                      # limb-tip contacts (grounded brace feet)
            if c['robot'] != r.id:
                continue
            Ft = tipF[r.id, c['limb']]
            nx, nz = c['n'][0], c['n'][2]

            def on(Tx, Ty, N, Ft=Ft, nx=nx, nz=nz):
                _add(Ft[0], N, nx); _add(Ft[0], Tx, nz); _add(Ft[2], N, nz); _add(Ft[2], Tx, -nx)
                if Ty is not None:
                    _add(Ft[1], Ty, 1.0)
            contact(f"{r.id}/c/{c['id']}", on, c['mu'])
            if c.get('fn_max') is not None:
                pass                                               # (no anchors in this export)
        for li, l in enumerate(b.limbs):
            s = _fk_cache(l, P)
            Ft = tipF[r.id, f'L{li}']
            _limb_rows(lp, s, Ft, gvec, rating, P, f'{r.id}/L{li}', oop)
            for k in range(s.m.size):
                m, x, z = float(s.m[k]), float(s.MX[0, k]), float(s.MZ[0, k])
                _add(eq['x'], 'c', m * gvec[0]); _add(eq['z'], 'c', m * gvec[1]); _add(eq['m'], 'c', m * (x * gvec[1] - z * gvec[0]))
            tx_, tz_ = float(s.tipx[0]), float(s.tipz[0])
            for k, v in Ft[0].items():
                _add(eq['x'], k, v); _add(eq['m'], k, -tz_ * v)
            for k, v in Ft[2].items():
                _add(eq['z'], k, v); _add(eq['m'], k, tx_ * v)
            for k, v in Ft[4].items():
                _add(eq['m'], k, v)
            for k, v in Ft[1].items():
                _add(eq['y'], k, v); _add(eq['mx'], k, -tz_ * v); _add(eq['mz'], k, tx_ * v)
            for k, v in Ft[3].items():
                _add(eq['mx'], k, v)
            for k, v in Ft[5].items():
                _add(eq['mz'], k, v)
        if typ in ('traverse', 'slope') and r.id == robots[0].id:
            d = q.get('pull_dir', [up[0], 0.0, 0.0]); pp = q.get('pull_point', [0.0, 0.0, P.CORE_Z])
            Pe = {W: 1.0} if typ == 'traverse' else {'c': q.get('required_pull', 0.0) if pull is None else pull}
            for k, v in Pe.items():                                # force (-d0 v, -d2 v) at pp
                _add(eq['x'], k, -d[0] * v); _add(eq['z'], k, -d[2] * v)
                _add(eq['m'], k, pp[0] * (-d[2] * v) - pp[2] * (-d[0] * v))
        for c in contacts(b.base, P, rating):
            pts = [(c['id'], c['x'], c['ys'][0] if len(c['ys']) == 1 else None, len(c['ys']))] if not oop else \
                [(f"{c['id']}{k}", c['x'], y, 1) for k, y in enumerate(c['ys'])]
            for nm, x, y, nmult in pts:
                def on(Tx, Ty, N, x=x, y=y):
                    _add(eq['x'], Tx, 1.0); _add(eq['z'], N, 1.0); _add(eq['m'], N, x)
                    if oop:
                        _add(eq['y'], Ty, 1.0); _add(eq['mx'], N, y); _add(eq['mz'], Ty, x); _add(eq['mz'], Tx, -y)
                contact(f"{r.id}/c/{nm}", on, c['mu'], nmult, c['cap'])
        for k in (('x', 'z', 'm', 'y', 'mx', 'mz') if oop else ('x', 'z', 'm')):
            e = eq[k]; cst = e.pop('c', 0.0)
            lp.eqc(e, -cst)
    lp.le({W: 1.0}, BIG, 'none', 1.0, 'cap')
    lp.le({W: -1.0}, 0.0, 'none', 0.0, 'nonneg')
    if pin is not None:
        lp.eqc({W: 1.0}, pin)
    return lp, dict(mtot=mtot, names=names, attach=attach, WS=WS, oop=oop)


_FK = {}


def _fk_cache(limb, P):
    k = (limb, P)
    if k not in _FK:
        _FK[k] = limb_fk(limb, P)
    return _FK[k]


def _limb_rows(lp, s, Ft, gvec, rating, P, lid, oop):
    """Rows of one limb per S1LP v2 P1 (arm.Statics.ok generalised: tilted gravity, tip moments, out-of-plane loads).
    In-plane bending Mj (arm sign), out-of-plane bending b and torsion t from (Fy, Mx, Mz) at the tip."""
    gx, gz = gvec
    Fx, Fy, Fz, Mx, Mt, Mz = Ft
    kx, kz = s.kx[0], s.kz[0]; kc, ks = s.kc[0], s.ks[0]
    MX, MZ, m = s.MX[0], s.MZ[0], s.m
    tipx, tipz = float(s.tipx[0]), float(s.tipz[0])
    jl = (min(P.JL_PK, P.JL_DUTY) if rating == 'pk' else P.JL_CT)
    ji = 0
    for j in range(len(kx)):
        A = float((s.after[j] * m * ((MX - kx[j]) * gz - (MZ - kz[j]) * gx)).sum())
        md = float(s.md[j])
        rx, rz = tipx - kx[j], tipz - kz[j]
        Mj = _lin((rx, Fz), (-rz, Fx), (1.0, Mt)); _add(Mj, 'c', A)
        fx = dict(Fx); _add(fx, 'c', gx * md)
        fz = dict(Fz); _add(fz, 'c', gz * md)
        ax = _lin((kc[j], fx), (ks[j], fz))
        sh = _lin((-ks[j], fx), (kc[j], fz))
        Mox = _lin((1.0, Mx), (-rz, Fy)); Moz = _lin((1.0, Mz), (rx, Fy))
        tor = _lin((kc[j], Mox), (ks[j], Moz))
        bo = _lin((-ks[j], Mox), (kc[j], Moz))
        kind = int(s.kind[j]); tag = s.ce_tags[j]
        cid = f'{lid}/k{j}'
        if kind == 0:
            lim = float(s.lim_pk[j])
            _norm_rows(lp, Mj, bo, lim, 'face', cid + '/face/bend', oop)
            if oop:
                _row(lp, tor, P.CONN_T, 'face', cid + '/face/torsion'); _row(lp, _lin((-1.0, tor)), P.CONN_T, 'face', cid + '/face/torsion')
            _norm_rows(lp, sh, Fy, P.CONN_SH, 'face', cid + '/face/shear', oop)
            _row(lp, _lin((-1.0, ax)), P.CONN_C, 'face', cid + '/face/comp')
            if oop:
                for c, sn in _DIRS:
                    _row(lp, _lin((1.0 / P.CONN_AX, ax), (c / lim, Mj), (sn / lim, bo)), 1.0, 'face', cid + '/face/tension')
            else:
                _row(lp, _lin((1.0 / P.CONN_AX, ax), (1.0 / lim, Mj)), 1.0, 'face', cid + '/face/tension')
                _row(lp, _lin((1.0 / P.CONN_AX, ax), (-1.0 / lim, Mj)), 1.0, 'face', cid + '/face/tension')
            if tag == 'JLt' and oop:                                # twist joint roll torque
                _row(lp, tor, jl, 'joint', cid + '/joint/roll'); _row(lp, _lin((-1.0, tor)), jl, 'joint', cid + '/joint/roll')
        elif kind == 1:
            rt = s.ce_jrate[0 if rating == 'pk' else 1][ji]; flim = s.ce_jface[ji]; ji += 1
            _row(lp, Mj, rt, 'joint', cid + '/joint'); _row(lp, _lin((-1.0, Mj)), rt, 'joint', cid + '/joint')
            if flim is not None:                                   # P7: the connector cap at the axis is a face row
                _norm_rows(lp, Mj, bo, flim, 'face', cid + '/face/bend', oop)
        else:
            _norm_rows(lp, Mj, bo, P.LIN_SIDE_M, 'lin', cid + '/lin/side', oop)
            _row(lp, ax, P.LIN_F, 'lin', cid + '/lin/axial'); _row(lp, _lin((-1.0, ax)), P.LIN_F, 'lin', cid + '/lin/axial')


def solve(lp, obj=0, sense=-1):
    n = lp.nv
    Aub = np.zeros((len(lp.ub), n)); bub = np.zeros(len(lp.ub))
    for i, (e, b) in enumerate(lp.ub):
        for k, v in e.items():
            Aub[i, k] += v
        bub[i] = b
    Aeq = np.zeros((len(lp.eq), n)); beq = np.zeros(len(lp.eq))
    for i, (e, b) in enumerate(lp.eq):
        for k, v in e.items():
            Aeq[i, k] += v
        beq[i] = b
    c = np.zeros(n); c[obj] = float(sense)
    return linprog(c, A_ub=Aub, b_ub=bub, A_eq=Aeq if len(lp.eq) else None, b_eq=beq if len(lp.eq) else None,
                   bounds=[(None, None)] * n, method='highs')


def _binding(lp, res, y=None):
    """S1LP v2 P2: w = dual x limit summed per id; friction cuts of a contact split into slip |sum y u| and a tip
    credit mu (sum y - |sum y u|); primary = largest; near-ties (1e-6 relative) by ORDER, then smallest id."""
    if y is None:
        y = -np.asarray(res.ineqlin.marginals)
    dual, meta, fr = {}, {}, {}
    for i, (cls, lim, cid, x) in enumerate(lp.meta):
        if cls == 'none':
            continue
        yi = max(float(y[i]), 0.0)
        meta[cid] = ('traction0' if x.get('cap0') else cls, lim)
        if cls == 'slip':
            f = fr.setdefault(cid, [0.0, 0.0, 0.0, x['mu'], x['tip']])
            f[0] += yi; f[1] += yi * x['u'][0]; f[2] += yi * x['u'][1]
        else:
            dual[cid] = dual.get(cid, 0.0) + yi
    for cid, (Y, sx, sy, mu, tcid) in fr.items():
        S_ = math.hypot(sx, sy)
        dual[cid] = dual.get(cid, 0.0) + S_
        dual[tcid] = dual.get(tcid, 0.0) + mu * (Y - S_)
    w = {cid: dual[cid] * meta[cid][1] for cid in dual if dual[cid] * meta[cid][1] > 1e-12}
    if not w:
        return None, []
    top = max(w.values())
    near = [cid for cid, v in w.items() if v >= top * (1 - 1e-6)]
    cid = min(near, key=lambda c: (ORDER.index(meta[c][0]), c))
    fix = lambda k: 'traction' if k == 'traction0' else k
    return (top, fix(meta[cid][0]), cid), sorted({fix(meta[c][0]) for c in w})


def _relax(lp):
    """S1LP v2 P3: loosen every classed row by t x its limit (x the points a planar line stands for), minimise t."""
    t = lp.var()
    for i, (cls, lim, cid, x) in enumerate(lp.meta):
        if cls != 'none':
            lp.ub[i][0][t] = -lim * x.get('n', 1)
    lp.le({t: -1.0}, 0.0, 'none', 0.0, 'tnonneg')
    res = solve(lp, obj=t, sense=1)
    return res


def power_ok(r, P=P3):
    return rules.r16_power_ok(Bd.bill(r.body, P), Bd.base(r.body.base, P)['power'])


def _feasible(case, P, **kw):
    lp, _ = build(case, P, pin=0.0, **kw)
    return solve(lp).status == 0


def _relax_class(case, P, **kw):
    lp, _ = build(case, P, pin=0.0, **kw)
    res = _relax(lp)
    if res.status != 0:
        return None, []
    return _binding(lp, res)


def run(case, P=P3):
    """CE result of one case in the S1LP output format (SCHEMA s5 + SCHEMA_V2)."""
    q = case.query; typ = q['type']
    out = dict(id=case.id, query=typ, solver=f'ce-statics ({TIER}) schema v2', schema=SCHEMA, tier=TIER)
    pw = all(power_ok(r, P) for r in case.robots)
    unit = dict(hold='N', carry='kg', brace='N m', traverse='N', slope='deg')[typ]
    req = q.get('required')
    if typ == 'slope':
        return _slope(case, P, out, pw, unit)
    lp, info = build(case, P)
    res = solve(lp)
    if res.status == 2:                                            # unloaded body infeasible (P3)
        best, allc = _relax_class(case, P)
        return _finish(out, case, P, pw, unit, 0.0, best, allc, False, 0.0, 0.0, 'infeasible_unloaded')
    if res.status not in (0, 3):
        out.update(status=f'error:{res.message}', feasible=False, value=0.0, unit=unit, power_ok=pw)
        return out
    val = float(res.x[0]) if res.status == 0 else BIG
    best, allc = _binding(lp, res) if res.status == 0 else (None, [])
    if val >= BIG * (1 - 1e-9):
        val, best = INF_OUT, (0, 'none', '')
    lo = hi = val
    if typ == 'carry' and len(q['attachments']) >= 2 and val < INF_OUT:
        lo = _carry_lo(case, P, info)
    feas = (val >= req - 1e-9) if req is not None else True
    return _finish(out, case, P, pw, unit, val, best, allc, feas, lo, hi, 'ok', req)


def _finish(out, case, P, pw, unit, val, best, allc, feas, lo, hi, status, req=None):
    bcls = best[1] if best else 'none'; bid = best[2] if best else ''
    if not pw:
        feas = False; bcls = 'power'; bid = ','.join(f'{r.id}/power' for r in case.robots if not power_ok(r, P))
    out.update(feasible=bool(feas), value=float(val), unit=unit, margin=(None if req is None else float(val - req)),
               binding={'id': bid, 'class': bcls}, binding_all=allc,
               indeterminate=bool(hi - lo > 0.02 * hi) if status == 'ok' else False,
               bounds=[float(lo), float(hi)], power_ok=bool(pw), status=status)
    return out


def _carry_lo(case, P, info):
    """S1LP v2 P9: attachment wrenches fixed to the minimum-norm solution of the object equilibrium with moments
    divided by 0.1 m; ground contacts free; 0 if that split cannot balance the object."""
    q = case.query
    xc, _, zc = q['com']
    cols, keys = [], []
    for a, fx, fz, fm, xw, zw in info['attach']:
        cols.append([1.0, 0.0, -(zw - zc)]); keys.append(f"{a['id']}/fx")
        cols.append([0.0, 1.0, xw - xc]); keys.append(f"{a['id']}/fz")
        if fm is not None:
            cols.append([0.0, 0.0, 0.1]); keys.append(f"{a['id']}/m")
    E = np.array(cols).T
    x = np.linalg.pinv(E) @ np.array([0.0, P.g, 0.0])
    if np.abs(E @ x - np.array([0.0, P.g, 0.0])).max() > 1e-9 * P.g:
        return 0.0
    x = np.where([k.endswith('/m') for k in keys], 0.1 * x, x)
    lp, _ = build(case, P, fix=dict(zip(keys, x)))
    res = solve(lp)
    return float(min(res.x[0], BIG)) if res.status == 0 else 0.0


def _slope(case, P, out, pw, unit):
    """S1LP v2 P3 / P6: bisection over [0, 60] deg (tol 0.01); class from the relaxation LP at the first infeasible
    point (hi of the final bracket), with the required pull."""
    q = case.query
    rp = q.get('required_pull', 0.0); req = q.get('required')
    stand0 = _feasible(case, P, slope_deg=0.0, pull=0.0)
    if not stand0:
        best, allc = _relax_class(case, P, slope_deg=0.0, pull=0.0)
        return _finish(out, case, P, pw, unit, 0.0, best, allc, False, 0.0, 0.0, 'infeasible_unloaded')
    if not _feasible(case, P, slope_deg=0.0, pull=rp):
        best, allc = _relax_class(case, P, slope_deg=0.0, pull=rp)
        feas = req is None or 0.0 >= req - 1e-9
        return _finish(out, case, P, pw, unit, 0.0, best, allc, feas, 0.0, 0.0, 'ok', req)
    lo, hi = 0.0, 60.0
    if _feasible(case, P, slope_deg=hi, pull=rp):
        best, allc = (0, 'none', ''), []
        lo = hi
    else:
        while hi - lo > 0.01:
            m = 0.5 * (lo + hi)
            lo, hi = (m, hi) if _feasible(case, P, slope_deg=m, pull=rp) else (lo, m)
        best, allc = _relax_class(case, P, slope_deg=hi, pull=rp)
    feas = req is None or lo >= req - 1e-9
    return _finish(out, case, P, pw, unit, lo, best, allc, feas, lo, lo, 'ok', req)
