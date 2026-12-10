"""Planar (sagittal x-z) serial / twin-shoulder / ladder appendage: kinematics and quasi-statics.

An arm is a root->tip tuple of element codes plus a terminal tool, mounted on the core front port ('F', origin
(0.05, 0.15), pointing +x) or top port ('T', origin (0, 0.20), pointing +z).  Geometry follows P3: every cube
module is 100 mm, a pitch joint's axis is at its centre, a beam is its length, the gripper is 150 mm with the
payload at its tip.  All checks are quasi-static:
  * gravity + tip-load moment at every pitch joint vs its peak / continuous torque,
  * the same moment at every F-100 face vs the bending rating (10 N m next to a K-wrist, 2 faces after a twin
    shoulder, 72 N m inside a ladder),
  * linear-actuator rod side moment and axial force,
  * face shear, tension (linear interaction with bending) and compression.
"""
from __future__ import annotations
import math
import numpy as np
from .params import P3, TI, TYPES

D2R = math.pi / 180
# tool: (v0 mass [the evaluator reads P.mass(type)], CoM offset, load-point offset, inventory type, cross-section m)
# Gripper load point 0.135 m: P3's examples use 0.12 (E1, E7) and 0.15 (E2, E12); the midpoint reproduces all four.
# CARRY is a massless stand-in for a part held by its port (CoM 0.15 m beyond the tip face, P3 E14).
TOOLS = dict(NONE=(0.0, 0.0, 0.0, None, 0.04), G=(0.62, 0.075, 0.135, 'grip', 0.10),
             Gs=(0.62, 0.075, 0.135, 'gripS', 0.10), HK=(0.12, 0.03, 0.06, 'hook', 0.06),
             CARRY=(0.0, 0.0, 0.15, None, 0.10), FK=(0.35, 0.05, 0.05, 'fork', 0.12), BL=(0.30, 0.02, 0.02, 'blade', 0.15),
             FT=(0.15, 0.025, 0.05, 'foot', 0.08), CAM=(0.19, 0.03, 0.06, 'cam', 0.10),
             # C-winch (v1): cube on the tip face, fairlead on its far face = the load point of the line.  WNH carries
             # a hook latched on the line-end blank; reeled in, the hook sits at the fairlead (mass lumped with the cube)
             WN=(0.575, 0.05, 0.10, 'winch', 0.10), WNH=(0.795, 0.05, 0.10, 'winch', 0.10))
TOOL_EXTRA = {'WNH': ('hook',)}          # further inventory types a tool consumes
LINE_TOOLS = ('WN', 'WNH')
CODES = {'JH16': ('JH', 16), 'JH9': ('JH', 9), 'JH3': ('JH', 3), 'JLb': ('JLb',), 'JLt': ('JLt',),
         'B200': ('B', 0.2), 'B300': ('B', 0.3), 'B400': ('B', 0.4), 'LIN': ('LIN',), 'KW': ('KW',),
         'TWh': ('TW', 16, 9, 'H'), 'TWb': ('TW', 16, 9, 'B'), 'LAD': ('LAD', 0.3), 'HUBh': ('HUB', 'H'),
         'HUBb': ('HUB', 'B'), 'BOOM': ('BOOM',)}
ELEM_BILL = {'JH16': {'JH16': 1}, 'JH9': {'JH9': 1}, 'JLb': {'JLb': 1}, 'JLt': {'JLt': 1}, 'B200': {'B200': 1},
             'B300': {'B300': 1}, 'B400': {'B400': 1}, 'LIN': {'lin': 1}, 'KW': {'wrist': 1},
             'TWh': {'JH16': 1, 'JH9': 1, 'hubH': 1}, 'TWb': {'JH16': 1, 'JH9': 1, 'hubB': 1},
             'LAD': {'B300': 2, 'hubH': 1}, 'HUBh': {'hubH': 1}, 'HUBb': {'hubB': 1},
             'BOOM': {'lin': 1, 'pivot': 3, 'hubH': 1}}
CROSS = {'JH': 0.10, 'JLb': 0.10, 'JLt': 0.10, 'B': 0.04, 'LIN': 0.06, 'KW': 0.10, 'TW': 0.20, 'LAD': 0.14,
         'HUB': 0.10, 'BOOM': 0.20}
PITCH_KINDS = ('JH', 'JLb', 'TW', 'BOOM')


def elem_len(e, P=P3):
    """Port-to-port length of an element (retracted)."""
    k = e[0]
    return (e[1] if k == 'B' else e[1] + 0.1 if k == 'LAD' else P.LIN_LEN if k == 'LIN' else 2 * P.JH_HALF
            if k in ('JH', 'TW') else 0.2 if k == 'BOOM' else 0.1)


def tool_mass(tool, P=P3):
    t = TOOLS[tool][3]
    return (P.mass(t) + sum(P.mass(x) for x in TOOL_EXTRA.get(tool, ()))) if t else 0.0


def norm(e):
    return CODES[e] if isinstance(e, str) else tuple(e)


class Statics:
    """Statics of an arm in n poses. Moments are counter-clockwise positive about +y(out of plane)."""

    def __init__(s, P):
        s.P = P

    def moments(s, Fx=0.0, Fz=0.0):
        """Moment carried at every constraint point for a force (Fx, Fz) applied to the tool point."""
        rx = s.tipx[:, None] - s.kx
        rz = s.tipz[:, None] - s.kz
        return s.A + rx * Fz - rz * Fx

    def ok(s, Fx=0.0, Fz=0.0, rating='pk', M=None):
        P = s.P
        M = s.moments(Fx, Fz) if M is None else M
        lim = s.lim_pk if rating == 'pk' else s.lim_ct
        good = (np.abs(M) <= lim + 1e-9).all(1)
        # forces through each constraint point: tip load plus distal weight
        fz = Fz - P.g * s.md[None, :]
        ax = Fx * s.kc + fz * s.ks                     # + = tension on the face
        sh = np.abs(-Fx * s.ks + fz * s.kc)
        face = s.kind == 0
        good &= (sh[:, face] <= P.CONN_SH).all(1)
        good &= (-ax[:, face] <= P.CONN_C).all(1)
        ten = np.clip(ax[:, face], 0, None) / P.CONN_AX + np.abs(M[:, face]) / s.lim_pk[face]
        good &= (ten <= 1 + 1e-9).all(1)
        lin = s.kind == 2
        if lin.any():
            good &= (np.abs(ax[:, lin]) <= P.LIN_F).all(1)
        return good

    def cap(s, ux=0.0, uz=-1.0, rating='pk'):
        """Largest force magnitude along unit (ux, uz) at the tool point that keeps every moment within its limit
        (and the rod axial force within LIN_F). 0 where the unloaded arm already violates a limit."""
        P = s.P
        lim = s.lim_pk if rating == 'pk' else s.lim_ct
        c = (s.tipx[:, None] - s.kx) * uz - (s.tipz[:, None] - s.kz) * ux
        with np.errstate(divide='ignore', invalid='ignore'):
            hi = np.where(c > 1e-9, (lim - s.A) / c, np.where(c < -1e-9, (lim + s.A) / (-c), np.inf))
        hi = np.where(np.abs(s.A) <= lim + 1e-9, hi, 0.0)
        out = hi.min(1)
        lin = s.kind == 2
        if lin.any():
            along = np.abs(ux * s.kc[:, lin] + uz * s.ks[:, lin])
            w = P.g * s.md[lin][None, :] * np.abs(s.ks[:, lin])
            with np.errstate(divide='ignore'):
                out = np.minimum(out, np.where(along > 1e-9, (P.LIN_F - w) / along, np.inf).min(1))
        return np.clip(out, 0, None)

    def overturn(s, bf, Fx=0.0, Fz=0.0, M=None):
        """Forward overturning moment of the arm and its tool-point force about the support edge x = bf, per pose.
        With P.JH_SPRING the series spring of every J-H joint yields by M / k under the moment it carries, which
        moves everything distal to it (first order): a loaded arm sags and its reach grows (S1 E3).  Fx, Fz are
        scalars or one value per pose."""
        P = s.P
        Fx = np.asarray(Fx, float); Fz = np.asarray(Fz, float)
        O = P.g * (s.Sx - s.mass * bf) - Fz * (s.tipx - bf) + Fx * s.tipz
        if P.JH_SPRING > 0 and s.jcol.size and np.isfinite(s.jk).any():
            if M is None:
                M = s.moments(Fx[:, None] if Fx.ndim else float(Fx), Fz[:, None] if Fz.ndim else float(Fz))
            for n, c in enumerate(s.jcol):
                if not np.isfinite(s.jk[n]):
                    continue
                dth = M[:, c] / s.jk[n]
                mz = (s.MZ * s.m) @ s.after[c] - s.kz[:, c] * s.md[c]          # sum of distal m (z - z_joint)
                O = O + dth * (-P.g * mz + Fz * (s.tipz - s.kz[:, c]) + Fx * (s.tipx - s.kx[:, c]))
        return O

    def tmove(s, M, sweep=math.pi / 2):
        """Time to sweep `sweep` rad at every pitch joint against the torque it carries (linear torque-speed)."""
        if s.jcol.size == 0:
            return np.zeros(M.shape[0])
        u = np.abs(M[:, s.jcol]) / s.jpk[None, :]
        with np.errstate(divide='ignore'):
            t = np.where(u < 1, sweep / (s.jw0[None, :] * (1 - u)), np.inf)
        return t.max(1)

    def sag(s, M):
        """Tip deflection from face compliance (P3 s2.3): sum over faces of M/k times distance face->tip."""
        face = s.kind == 0
        d = np.hypot(s.tipx[:, None] - s.kx[:, face], s.tipz[:, None] - s.kz[:, face])
        return (np.abs(M[:, face]) / s.P.FACE_K * d).sum(1)


class ArmModel:
    def __init__(self, elems, tool='NONE', mount='F', P=P3):
        self.codes = tuple(elems)
        self.elems = tuple(norm(e) for e in elems)
        self.tool, self.mount, self.P = tool, mount, P
        self.nj = sum(e[0] in PITCH_KINDS for e in self.elems)
        self.nl = sum(e[0] == 'LIN' for e in self.elems)
        self._grid = None

    # ---- bill of materials -------------------------------------------------
    @property
    def bill(self):
        v = np.zeros(len(TYPES), dtype=np.int16)
        for c in self.codes:
            for k, n in ELEM_BILL[c].items():
                v[TI[k]] += n
        t = TOOLS[self.tool][3]
        if t:
            v[TI[t]] += 1
        for x in TOOL_EXTRA.get(self.tool, ()):
            v[TI[x]] += 1
        return v

    # ---- kinematics + statics ------------------------------------------------
    def fk(self, th=None, ext=None, tilt=0.0):
        P = self.P
        g = P.g
        n = 1 if th is None else len(th)
        th = np.zeros((n, self.nj)) if th is None else np.asarray(th, float)
        ext = np.zeros((n, self.nl)) if ext is None else np.asarray(ext, float)
        if self.mount == 'F':
            x, z, d = np.full(n, 0.05), np.full(n, P.CORE_Z), np.zeros(n)
        else:
            x, z, d = np.zeros(n), np.full(n, round(P.CORE_Z + 0.05, 6)), np.full(n, math.pi / 2)
        if tilt:                                   # base standing on a slope: rotate the mount about the origin
            ct, st = math.cos(tilt), math.sin(tilt)
            x, z, d = x * ct - z * st, x * st + z * ct, d + tilt
        mx, mz, mm, cons = [], [], [], []      # masses; constraints (x, z, dir, pk, ct, kind, n_masses_before, jidx)

        def adv(L):
            nonlocal x, z
            x = x + L * np.cos(d)
            z = z + L * np.sin(d)

        def mass(m, off=0.0):
            mx.append(x + off * np.cos(d)); mz.append(z + off * np.sin(d)); mm.append(m)

        def con(pk, ct, kind, j=-1):
            cons.append((x.copy(), z.copy(), d.copy(), pk, ct, kind, len(mm), j))

        ji = li = 0
        jpk_true = []
        E = self.elems
        for i, e in enumerate(E):
            k = e[0]
            prev = E[i - 1][0] if i else None
            lim = P.CONN_M
            if k == 'KW' or prev == 'KW':
                lim = min(lim, P.WRIST_M)
            if k == 'JLt' or prev == 'JLt':
                lim = min(lim, P.JLT_M)             # slew ring of the twist joint (v1)
            if prev == 'TW':
                lim = 2 * P.CONN_M if k == 'LAD' else P.CONN_M
            if k == 'TW':
                lim = 2 * P.CONN_M
            if k not in PITCH_KINDS:
                con(lim, lim, 0)
            if k == 'BOOM':
                # linear actuator on a pivot (v1, E17): free hinge, then a hub whose side port takes the strut.  The
                # hinge carries no moment; the strut holds BOOM_F * BOOM_A about it (self-locking: holding = peak).
                # The strut (actuator + two pivots) hangs between the hub and the base, lumped behind the hinge.
                hold, pk_line, w0, _ = P.boom()
                mass(P.mass('lin') + 2 * P.mass('pivot'), -0.10)
                adv(0.05); mass(P.mass('pivot')); con(hold, hold, 1, ji); jpk_true.append(pk_line)
                d = d + th[:, ji]; ji += 1
                adv(0.10)
                con(P.CONN_M, P.CONN_M, 0)          # hub body at the strut attachment: the largest boom moment
                mass(P.mass('hubH')); adv(0.05)
            elif k in PITCH_KINDS:    # P3 convention: a joint cube's own faces are checked at its axis (min of both)
                if P.FACE_AT_PAD:     # A2: the root face is a pad `half` nearer the base and carries more moment (S1)
                    con(lim, lim, 0)
                if k == 'JH':
                    pk, ct, w0 = P.jh(e[1]); m = P.mass('JH16'); duty = pk
                elif k == 'JLb':
                    pk, ct, w0 = P.JL_PK, P.JL_CT, P.JL_W0; m = P.mass('JLb'); duty = min(pk, P.JL_DUTY)
                else:
                    a, b = P.jh(e[1]), P.jh(e[2])
                    pk, ct, w0 = a[0] + b[0], a[1] + b[1], min(a[2], b[2]); m = 2 * P.mass('JH16'); duty = pk
                half = P.JH_HALF if k in ('JH', 'TW') else 0.05
                adv(half); mass(m); con(min(duty, lim), min(ct, lim), 1, ji); jpk_true.append(pk)
                d = d + th[:, ji]; ji += 1
                adv(half)
            elif k == 'B':
                mass(P.beam_m(e[1]), e[1] / 2); adv(e[1])
            elif k in ('JLt', 'KW', 'HUB'):
                m = P.mass('JLt') if k == 'JLt' else P.mass('wrist') if k == 'KW' else P.mass('hub' + e[1])
                mass(m, 0.05); adv(0.10)
            elif k == 'LIN':
                ex = ext[:, li]; li += 1
                rod0 = round(P.LIN_LEN - P.LIN_BEARING, 6)
                mass(P.LIN_BODY_M, P.LIN_BODY_COM)   # body; rod bearing 0.14 m from the root in v0 (E7 fits 0.14-0.15)
                adv(P.LIN_BEARING); con(P.LIN_SIDE_M, P.LIN_SIDE_M, 2)
                ro = 0.10 * (rod0 + ex) / 0.16
                mx.append(x + ro * np.cos(d)); mz.append(z + ro * np.sin(d))
                mm.append(P.LIN_ROD_M)
                adv(rod0 + ex)
            elif k == 'LAD':
                L = e[1]
                mass(2 * P.beam_m(L), L / 2); mass(P.mass('hubH'), L + 0.05); adv(L + 0.10)
            else:
                raise ValueError(k)
        lim = min(P.CONN_M, P.WRIST_M) if (E and E[-1][0] == 'KW') else P.CONN_M
        con(lim, lim, 0)
        _, tc, tp, _, _ = TOOLS[self.tool]
        tm = tool_mass(self.tool, P)
        if tm:
            mass(tm, tc)
        s = Statics(P)
        s.tipx, s.tipz, s.tipdir = x + tp * np.cos(d), z + tp * np.sin(d), d
        s.facex, s.facez = x, z
        MX = np.stack(mx, 1) if mx else np.zeros((n, 0)); MZ = np.stack(mz, 1) if mz else np.zeros((n, 0))
        m = np.array(mm)
        s.mass = float(m.sum()); s.Sx = MX @ m; s.Sz = MZ @ m
        s.zmax = np.maximum(MZ.max(1) if mx else s.tipz, s.tipz)
        s.zmin = np.minimum(MZ.min(1) if mx else s.tipz, np.minimum(s.tipz, z))
        s.kx = np.stack([c[0] for c in cons], 1); s.kz = np.stack([c[1] for c in cons], 1)
        kd = np.stack([c[2] for c in cons], 1); s.kc, s.ks = np.cos(kd), np.sin(kd)
        s.lim_pk = np.array([c[3] for c in cons]); s.lim_ct = np.array([c[4] for c in cons])
        s.kind = np.array([c[5] for c in cons])
        after = np.array([[j >= c[6] for j in range(len(mm))] for c in cons], float).reshape(len(cons), len(mm))
        s.md = after @ m; s.after = after
        s.A = -g * ((MX * m) @ after.T - s.kx * s.md[None, :])
        jc = [(c[7], i) for i, c in enumerate(cons) if c[5] == 1]
        s.jcol = np.array([i for _, i in jc], int)
        s.jpk = np.array(jpk_true); s.jw0 = np.zeros(len(jc))
        s.jk = np.array([P.JH_SPRING * (2 if e[0] == 'TW' else 1) if (e[0] in ('JH', 'TW') and P.JH_SPRING > 0) else np.inf
                         for e in E if e[0] in PITCH_KINDS])
        ji = 0
        for e in E:
            if e[0] in PITCH_KINDS:
                s.jw0[ji] = (P.jh(e[1])[2] if e[0] == 'JH' else P.JL_W0 if e[0] == 'JLb' else P.boom()[2]
                             if e[0] == 'BOOM' else min(P.jh(e[1])[2], P.jh(e[2])[2])); ji += 1
        s.MX, s.MZ, s.m = MX, MZ, m
        return s

    # ---- pose grid -----------------------------------------------------------
    def pose_grid(self):
        step = {0: 0, 1: 5, 2: 10, 3: 22.5}[min(self.nj, 3)]
        ang = np.arange(-90, 90 + 1e-6, step) * D2R if self.nj else np.zeros(1)
        exts = (0.0, 0.05, 0.10) if self.nl == 1 else (0.0, 0.10)
        blo, bhi = self.P.boom_range()           # v0/A1: stroke / lever about the horizontal; A2: one-sided
        jk = [e[0] for e in self.elems if e[0] in PITCH_KINDS]
        axes = [ang[(ang >= blo - 1e-6) & (ang <= bhi + 1e-6)] if k == 'BOOM' else ang for k in jk] + [np.array(exts)] * self.nl
        if not axes:
            return np.zeros((1, 0)), np.zeros((1, 0))
        G = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, len(axes))
        return G[:, :self.nj], G[:, self.nj:]

    @property
    def grid(self):
        """Cached light summary of all ground-clear poses: (th, ext, tipx, tipz, tipdir, zmax, holds_ct)."""
        if self._grid is None:
            th, ext = self.pose_grid()
            s = self.fk(th, ext)
            keep = s.zmin >= 0.02
            M = s.moments()
            self._grid = dict(th=th[keep].astype(np.float32), ext=ext[keep].astype(np.float32),
                              tipx=s.tipx[keep].astype(np.float32), tipz=s.tipz[keep].astype(np.float32),
                              tipdir=s.tipdir[keep].astype(np.float32), zmax=s.zmax[keep].astype(np.float32),
                              facex=s.facex[keep].astype(np.float32), facez=s.facez[keep].astype(np.float32),
                              hold=s.ok(M=M, rating='ct')[keep], mass=s.mass,
                              Sx=s.Sx[keep].astype(np.float32), Sz=s.Sz[keep].astype(np.float32))
        return self._grid

    def at(self, idx):
        g = self.grid
        return self.fk(g['th'][idx].astype(float), g['ext'][idx].astype(float))

    # descriptors used for cross-section rules
    def distal_cross(self, depth):
        """Largest cross-section among elements (and tool) lying within `depth` of the tool point, arm straight."""
        c = TOOLS[self.tool][4]; run = TOOLS[self.tool][2]
        for e in reversed(self.elems):
            if run >= depth:
                break
            c = max(c, CROSS[e[0]])
            run += elem_len(e, self.P)
        return c

    def roll_at_tool(self):
        """True if a twist joint exists with only rigid, collinear elements between it and the tool."""
        for i, e in enumerate(self.elems):
            if e[0] == 'JLt' and not any(x[0] in PITCH_KINDS for x in self.elems[i + 1:]):
                return True
        return False
