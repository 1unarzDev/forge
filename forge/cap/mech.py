"""Capability from mechanics for catalogue-v2 bodies: normal loads, traction, speed under load on each gearmotor's
speed-torque line, energy, tipping margin (quasi-static ZMP), climbable slope, gap crossing, clearance, lift reach.

Conventions: body frame x forward, y left, z up; slope theta is a climb in direction `d` (unit xy in the body frame);
accel is the body's acceleration along d. Everything here is analytic; forge/crane_ac and MuJoCo check it.
"""

import functools
import math

import numpy as np
from numpy.linalg import _linalg as _npla
from scipy.spatial import ConvexHull

from forge.cap.body import Body, Item
from forge.spec.catalog_v2 import ATTACH, BASES, CONNECTORS, G, Connector

A_BRAKE = 0.5            # m/s^2 planned braking/acceleration for dynamic tipping (A, swept 0.2-1.0)
TIP_MARGIN = 0.02        # m: required ZMP distance from the support edge (A)
K_GAP = 0.7              # a wheel catches the far edge: a gap removes support only over (gap - K_GAP x D)
                         # (D: CRANE-AC and MuJoCo agree within 5 mm, results/crane_ac/cap_check.csv B3; the
                         # failure test is a wheel drop > r/2 or tilt > 10 deg, so swept 0.5-0.8)
PACK_WH = 146.0          # Wh of an extra P-pack E (D, catalogue v1)
OVERHANG = 0.35          # m an item may overhang the deck at each end (A, swept 0.15-0.6)
V_OPS = 1.0              # m/s operational speed cap indoors (A, swept 0.5-1.5)
CLEAR = 0.03             # m side clearance needed to pass an opening (A)
CONNECTOR = 'f100_assumed'   # connector class of every mated face (catalogue v2 CONNECTORS; swept over the classes)
FACE_LOAD_FRAC = 1.0     # share of the connector's break load a plan may use (A, swept 0.5-1.0; the catalogue v1
                         # planner works at 0.8 of break, DockSpec.work_fraction)


# --------------------------------------------------------------------------------------- support and loads
_LSTSQ_ERR = dict(call=_npla._raise_linalgerror_lstsq, invalid='call', over='ignore', divide='ignore', under='ignore')
_RCOND3 = np.finfo(np.float64).eps * 3


def _lstsq3(Q, b):
    """np.linalg.lstsq(Q, b, rcond=None)[0] for a float (3, 3) Q and a float (3,) b: the same call of numpy's LAPACK
    gufunc (gelsd, rcond = eps * 3, under the same errstate) without the wrapper's dispatch."""
    with np.errstate(**_LSTSQ_ERR):
        x = _npla._umath_linalg.lstsq(Q, b[:, np.newaxis], _RCOND3, signature='ddd->ddid')[0]
    return x[:, 0].copy()


def _dir(d):
    d = np.asarray(d, float)
    return d / np.sqrt(d.dot(d))                      # = np.linalg.norm(d) for a 1-D float d (its own branch)


_HULLS = {}


def support(body):
    """Wheel contact points and their convex hull. The hull depends only on the cells (in order), so it is memoised
    on them (qhull is deterministic: the same points give the same equations)."""
    key = tuple(body.cells.items())
    h = _HULLS.get(key)
    if h is None:
        pts = np.array([(x, y) for x, y, _ in body.wheel_contacts()])
        h = _HULLS[key] = (pts, ConvexHull(pts))
    return h


def zmp(body, slope=0.0, d=(1, 0), accel=0.0):
    """Centre of pressure in the body xy plane under a climb of `slope` rad along d and acceleration along d."""
    c = body.com()
    d = _dir(d)
    gn = G * math.cos(slope)
    shift = c[2] * (math.tan(slope) + accel / gn)
    return c[:2] - shift * d, gn


def edge_margin(p, hull_pts, hull):
    """Signed distance from p to the hull boundary (positive inside)."""
    eq = hull.equations                # a x + b y + c <= 0 inside, (a, b) unit
    return float(-(eq[:, :2] @ p + eq[:, 2]).max())


def tip_margin(body, slope=0.0, d=(1, 0), accel=0.0):
    pts, hull = support(body)
    p, _ = zmp(body, slope, d, accel)
    return edge_margin(p, pts, hull)


def tips_ok(body, slope=0.0, dirs=((1, 0),), accel=0.0, margin=None):
    """all(tip_margin(body, slope, d, accel) >= margin for d in dirs), computing the CoM and the support once (the
    same arithmetic as zmp and edge_margin, so the same answer)."""
    margin = TIP_MARGIN if margin is None else margin
    pts, hull = support(body)
    c = body.com()
    gn = G * math.cos(slope)
    shift = c[2] * (math.tan(slope) + accel / gn)
    for d in dirs:
        if edge_margin(c[:2] - shift * _dir(d), pts, hull) < margin:
            return False
    return True


def normal_loads(body, slope=0.0, d=(1, 0), accel=0.0, active=None):
    """Min-norm (equal-compliance) wheel normal loads with lift-off: sum N = M g cos(slope), moments about the ZMP.
    `active` masks wheels that have ground contact. Returns N per wheel (0 where lifted or inactive)."""
    pts = np.array([(x, y) for x, y, _ in body.wheel_contacts()])
    n = len(pts)
    act = np.ones(n, bool) if active is None else np.asarray(active, bool).copy()
    p, gn = zmp(body, slope, d, accel)
    W = body.mass * gn
    for _ in range(n):
        idx = np.flatnonzero(act)
        if len(idx) == 0:
            return np.zeros(n)
        A = np.empty((3, len(idx)))                # = np.vstack([ones, pts[idx, 0], pts[idx, 1]]) (C order)
        A[0] = 1.0
        A[1] = pts[idx, 0]
        A[2] = pts[idx, 1]
        b = np.array([1.0, p[0], p[1]])
        w = A.T @ _lstsq3(A @ A.T, b)
        if (w >= -1e-12).all():
            out = np.zeros(n)
            out[idx] = np.maximum(w, 0) * W
            return out
        act[idx[np.argmin(w)]] = False
    return np.zeros(n)


# --------------------------------------------------------------------------------------- latch (face) loads

MU_REF = 0.60   # dry mecanum roller mu the surface table (forge.mission.world.MU) is expressed in (Sonawane 2015)


def _mu_w(w, mu):
    """Wheel friction on a surface given as the mecanum-roller mu there: each wheel keeps its own dry mu scaled by the
    surface factor mu / MU_REF (A: wet/dusty factors equal across tread types; conventional big200 dry 0.8)."""
    return w.mu if mu is None else mu * w.mu / MU_REF

def connector(conn=None):
    return conn if isinstance(conn, Connector) else CONNECTORS[conn or CONNECTOR]


def _minnorm(pts, p, act):
    """Min-norm shares (sum 1, first moment p) over the active points with lift-off; None if none is feasible."""
    act = np.asarray(act, bool).copy()
    for _ in range(len(pts)):
        idx = np.flatnonzero(act)
        if len(idx) == 0:
            return None
        A = np.empty((3, len(idx)))                # = np.vstack([ones, pts[idx, 0], pts[idx, 1]]) (C order)
        A[0] = 1.0
        A[1] = pts[idx, 0]
        A[2] = pts[idx, 1]
        b = np.array([1.0, p[0], p[1]])
        w = A.T @ _lstsq3(A @ A.T, b)
        Aw = A @ w                            # np.allclose(Aw, b, atol=1e-7) with numpy's formula (b is finite)
        if not ((np.abs(Aw - b) <= 1e-7 + 1e-05 * np.abs(b)) | (Aw == b)).all():
            return None
        if (w >= -1e-12).all():
            out = np.zeros(len(pts))
            out[idx] = np.maximum(w, 0)
            return out
        act[idx[np.argmin(w)]] = False
    return None


def _skew(r):
    return np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])


def _frame_map(nodes, faces, conn):
    """Linear map from node wrenches (about the origin) to face wrenches (force, moment about the face point; exerted
    by cell a on cell b) for rigid cells joined by elastic faces: the least-complementary-energy solution of the
    node equilibria (the force method; unique on trees, split by face stiffness on loops)."""
    ix = {c: k for k, c in enumerate(nodes)}
    A = np.zeros((6 * len(nodes), 6 * len(faces)))
    Kd = np.zeros(6 * len(faces))
    st = np.array(conn.stiffness)
    for e, (a, b, ax, pt) in enumerate(faces):
        T = np.eye(6)
        T[3:, :3] = _skew(pt)                          # (F, M at pt) -> (F, M at the origin)
        A[6 * ix[b]:6 * ix[b] + 6, 6 * e:6 * e + 6] += T
        A[6 * ix[a]:6 * ix[a] + 6, 6 * e:6 * e + 6] -= T
        n = np.eye(3)[ax]
        kf = np.where(n > 0, st[0], st[1])
        km = np.where(n > 0, st[3], st[4])
        Kd[6 * e:6 * e + 6] = np.r_[kf, km]
    K = np.diag(Kd)
    return -K @ A.T @ np.linalg.pinv(A @ K @ A.T, rcond=1e-12)


def _cell_loads(body):
    """Point masses (cell, m, x, y, z) assigned to the cell that carries them: chassis, attachments, item pieces
    (Body.item_pieces), stacked bodies (on their lifter's cell)."""
    out = []
    for (i, j), k in body.cells.items():
        b = BASES[k]
        cx, cy = i * b.pitch, j * b.pitch
        out.append(((i, j), b.mass, cx, cy, b.com_z))
        z = b.height
        for a in body.attach.get((i, j), []):
            A = ATTACH[a]
            out.append(((i, j), A.mass, cx, cy, z + A.com_z))
            z += A.height
    for it in body.items:
        for c, m, x, y, zd in body.item_pieces(it):
            out.append((c, m, x, y, zd + it.z))
    for c, (sb, lift) in body.stack.items():
        for m, x, y, z in _stack_points(body, c, sb, lift):
            out.append((c, m, x, y, z))
    return out


def _stack_points(body, c, sb, lift):
    b = BASES[body.cells[c]]
    ox, oy, oz = c[0] * b.pitch, c[1] * b.pitch, body.deck_z(c) + lift
    sc = np.mean([[ci * b.pitch, cj * b.pitch] for ci, cj in sb.cells], axis=0)
    return [(m, ox + x - sc[0], oy + y - sc[1], oz + z) for m, x, y, z in sb.masses()]


def mated_faces(body):
    """Mated side faces (cell a, cell b = a + unit step along axis, axis 0|1, face point (x, y, z) at the side-face
    centre)."""
    out = []
    for (i, j), k in body.cells.items():
        for ax, (di, dj) in ((0, (1, 0)), (1, (0, 1))):
            nb = (i + di, j + dj)
            if nb in body.cells:
                b, b2 = BASES[k], BASES[body.cells[nb]]
                p = max(b.pitch, b2.pitch)
                out.append(((i, j), nb, ax, np.array([(i + di / 2) * p, (j + dj / 2) * p,
                                                      0.5 * min(b.height, b2.height)])))
    return out


def _components(cells):
    cells, comps = set(cells), []
    while cells:
        todo, seen = [cells.pop()], set()
        while todo:
            c = todo.pop()
            seen.add(c)
            for n in ((c[0] + 1, c[1]), (c[0] - 1, c[1]), (c[0], c[1] + 1), (c[0], c[1] - 1)):
                if n in cells:
                    cells.discard(n)
                    todo.append(n)
        comps.append(seen)
    return comps


def _norm_last(x):
    """np.linalg.norm(x, axis=-1) for real float x: numpy's own branch (sqrt of add.reduce of x * x over the last
    axis) without its argument dispatch."""
    return np.sqrt(np.add.reduce(x * x, axis=-1))


def _wrench_u(F, M, n, conn):
    """Face-frame loads and utilisation of a wrench exerted by a on b (n: unit normal from a to b)."""
    fn = F @ n
    mn = M @ n
    shear = _norm_last(F - np.outer(fn, n) if F.ndim > 1 else F - fn * n)
    bend = _norm_last(M - np.outer(mn, n) if M.ndim > 1 else M - mn * n)
    return conn.utilisation(-fn, shear, bend, mn, fn), dict(tension=-fn, compression=fn, shear=shear, bending=bend,
                                                           torsion=mn)


def face_loads(body, slope=0.0, d=(1, 0), accel=0.0, active=None, conn=None):
    """Quasi-static free-body cut at every mated face of the body: side faces between latched cells, the lifter face
    under each stacked body and that body's own side faces. Loads: every point mass under gravity on a climb of
    `slope` along d with acceleration `accel` along d (planned braking is accel = -+A_BRAKE); the ground carries them
    on the equal-compliance (min-norm) wheel normal loads of each connected group of cells about its ZMP, and on equal
    ground forces along d over its loaded wheels (one speed command, the same torque on every motor; the rolling-
    resistance redistribution c (N_i - N_mean) is left out). `active` masks wheels with ground contact (gap crossing).
    A body of several unlatched groups (a coalition under one item) is cut per group, each carrying its item pieces.
    Returns [(kind, a, b, utilisation, loads)]; utilisation inf where a group cannot stand (no feasible support)."""
    conn = connector(conn)
    fkg, groups = _group_wrenches(body, slope, d, accel, active, conn)
    out = []
    for cf, X in groups:
        if X is None:
            out += [('side', a, b, math.inf, {}) for a, b, _, _ in cf]
            continue
        for (a, b, ax, _), x in zip(cf, X):
            u, ld = _wrench_u(x[:3], x[3:], _EYE3[ax], conn)
            out.append(('side', a, b, float(u), ld))
    for c, (sb, lift) in body.stack.items():
        out += _stack_faces(body, c, sb, lift, fkg, conn)
    return out


def _group_wrenches(body, slope, d, accel, active, conn):
    """face_loads' free-body cut: (load per kg, iterator of (mated side faces, face wrenches X (n_faces, 6) or None
    where the group cannot stand)) per connected group with faces, in face_loads' order."""
    d = _dir(d)
    d3 = np.array([d[0], d[1], 0.0])
    gn, q = G * math.cos(slope), G * math.sin(slope) + accel
    fkg = -q * d3 - np.array([0.0, 0.0, gn])          # load per kg, body frame
    wxy, comps = _face_prep(body)
    act = np.ones(len(wxy), bool) if active is None else np.asarray(active, bool)

    def groups():
        for cf, m, r, M, c, wi, wxy_i, nodes, kp, kw in comps:
            if not cf:                                # (the shares are only needed for faces)
                continue
            z = c[:2] - c[2] * (math.tan(slope) + accel / gn) * d
            sh = _minnorm(wxy_i, z, act[wi])
            if sh is None:
                yield cf, None
                continue
            N = sh * M * gn
            loaded = N > 1e-9
            t = np.where(loaded, M * q / max(loaded.sum(), 1), 0.0)
            bw = np.zeros((len(nodes), 6))
            F = m[:, None] * fkg
            C = _cross3(r, F)                         # row-wise: the same IEEE operations as one cross per point
            np.add.at(bw, kp, np.concatenate((F, C), 1))  # unbuffered, in point order: the same sums as a loop of +=
            Z = np.zeros((len(N), 3))
            Z[:, 2] = N
            FW = t[:, None] * d3 + Z
            P = np.zeros((len(wi), 3))
            P[:, :2] = wxy_i
            CW = _cross3(P, FW)
            np.add.at(bw, kw, np.concatenate((FW, CW), 1))
            yield cf, (_cached_map(body, nodes, conn) @ bw.reshape(-1)).reshape(-1, 6)
    return fkg, groups()


def _side_u(cf, X, conn):
    """Utilisations of the side faces cf under face wrenches X (rows of face_loads' X), vectorised over faces: the
    values _wrench_u gives, up to the sign of zero terms. For a finite x and the unit normal e_ax, x[:3] @ e_ax is
    x[ax] (products by 0 / 1 are exact, adding zeros is exact); x[:3] - fn e_ax has 0 at ax and x[k] elsewhere, so
    its squared norm is the same left-to-right sum of the same squares (numpy's add.reduce of 3 elements is
    sequential). The utilisation formula is elementwise, so comparisons with a bound are unchanged. None when X is
    not finite (the caller then uses _wrench_u)."""
    if not np.isfinite(X).all():
        return None
    k = np.arange(len(cf))
    ax = np.array([f[2] for f in cf])
    fn = X[k, ax] + 0.0
    mn = X[k, 3 + ax] + 0.0
    S = X * X
    S[k, ax] = 0.0
    S[k, 3 + ax] = 0.0
    shear = np.sqrt(np.add.reduce(S[:, :3], axis=-1))
    bend = np.sqrt(np.add.reduce(S[:, 3:], axis=-1))
    return conn.utilisation(-fn, shear, bend, mn, fn)


def _faces_over(body, slope, d, accel, active, conn, thr):
    """Some face of face_loads(body, slope, d, accel, active, conn) has utilisation > thr (inf for a group that
    cannot stand)."""
    conn = connector(conn)
    fkg, groups = _group_wrenches(body, slope, d, accel, active, conn)
    for cf, X in groups:
        if X is None:
            return True
        u = _side_u(cf, X, conn)
        if u is None:
            if any(float(_wrench_u(x[:3], x[3:], _EYE3[ax], conn)[0]) > thr for (_, _, ax, _), x in zip(cf, X)):
                return True
        elif (u > thr).any():
            return True
    for c, (sb, lift) in body.stack.items():
        if any(f[3] > thr for f in _stack_faces(body, c, sb, lift, fkg, conn)):
            return True
    return False


_EYE3 = np.eye(3)
_PREP = {}


def _cross3(a, b):
    """np.cross of (n, 3) float rows: numpy's multiplies and subtractions in numpy's order (same bits), without its
    broadcasting / moveaxis dispatch."""
    out = np.empty(a.shape)
    a0, a1, a2 = a[:, 0], a[:, 1], a[:, 2]
    b0, b1, b2 = b[:, 0], b[:, 1], b[:, 2]
    out[:, 0] = a1 * b2 - a2 * b1
    out[:, 1] = a2 * b0 - a0 * b2
    out[:, 2] = a0 * b1 - a1 * b0
    return out


def _face_prep(body):
    """The load-independent part of face_loads, memoised on the exact body content: wheel points, and per connected
    group of cells its mated faces, point masses (m, r), mass, CoM, wheels and the node index of every point and
    wheel."""
    key = body_key(body)
    pr = _PREP.get(key)
    if pr is not None:
        return pr
    pts = _cell_loads(body)
    wcell, wxy = [], []
    for (i, j), k in body.cells.items():
        b = BASES[k]
        for wx, wy in b.wheels_xy:
            wcell.append((i, j))
            wxy.append((i * b.pitch + wx, j * b.pitch + wy))
    wxy = np.array(wxy)
    faces = mated_faces(body)
    comps = []
    for comp in _components(body.cells):
        cf = [f for f in faces if f[0] in comp]
        P = [p for p in pts if p[0] in comp]
        m = np.array([p[1] for p in P])
        r = np.array([p[2:] for p in P], float)
        M = m.sum()
        c = (m[:, None] * r).sum(0) / M
        wi = np.array([k for k in range(len(wxy)) if wcell[k] in comp])
        nodes = tuple(sorted(comp))
        ix = {cc: k for k, cc in enumerate(nodes)}
        kp = np.array([ix[p[0]] for p in P], int)
        kw = np.array([ix[wcell[k]] for k in wi], int)
        comps.append((cf, m, r, M, c, wi, wxy[wi], nodes, kp, kw))
    if len(_PREP) >= SPEED_MAX // 4:
        _PREP.clear()
    pr = _PREP[key] = (wxy, comps)
    return pr


_MAPS = {}


def _cached_map(body, nodes, conn):
    key = (tuple((n, body.cells[n]) for n in nodes), conn.key, conn.stiffness)
    if key not in _MAPS:
        sub = Body({n: body.cells[n] for n in nodes})
        _MAPS[key] = _frame_map(list(nodes), mated_faces(sub), conn)
    return _MAPS[key]


def _stack_faces(body, c, sb, lift, fkg, conn):
    """The lifter face under a stacked body (normal +z) and the stacked body's own side faces, the stacked body
    resting on its cell nearest the lifter."""
    b = BASES[body.cells[c]]
    po = np.array([c[0] * b.pitch, c[1] * b.pitch, body.deck_z(c) + lift])
    sp = _stack_points(body, c, sb, lift)
    m = np.array([p[0] for p in sp])
    r = np.array([p[1:] for p in sp], float)
    F = m[:, None] * fkg
    Ft, Mt = F.sum(0), np.cross(r - po, F).sum(0)
    u, ld = _wrench_u(-Ft, -Mt, np.array([0.0, 0.0, 1.0]), conn)
    out = [('stack', c, None, float(u), ld)]
    faces = mated_faces(sb)
    if faces:
        sc = np.mean([[ci * b.pitch, cj * b.pitch] for ci, cj in sb.cells], axis=0)
        off = po - np.r_[sc, 0.0]
        nodes = sorted(sb.cells)
        sup = min(nodes, key=lambda n: (n[0] * b.pitch - sc[0]) ** 2 + (n[1] * b.pitch - sc[1]) ** 2)
        ix = {n: k for k, n in enumerate(nodes)}
        bw = np.zeros(6 * len(nodes))
        for (cc, mm, x, y, zz) in _cell_loads(sb):
            f = mm * fkg
            rr = np.array([x, y, zz]) + off
            k = ix[cc]
            bw[6 * k:6 * k + 3] += f
            bw[6 * k + 3:6 * k + 6] += np.cross(rr, f)
        k = ix[sup]                                   # lifter reaction: -(total) about the lifter point
        bw[6 * k:6 * k + 3] += -Ft
        bw[6 * k + 3:6 * k + 6] += -Mt - np.cross(po, Ft)
        X = (_cached_map(sb, tuple(nodes), conn) @ bw).reshape(-1, 6)
        for (a, bb, ax, _), x in zip(faces, X):
            u, ld = _wrench_u(x[:3], x[3:], np.eye(3)[ax], conn)
            out.append(('stack-side', a, bb, float(u), ld))
    return out


def face_u(body, slope=0.0, d=(1, 0), accel=None, active=None, conn=None):
    """Highest face utilisation (0 with no mated face), under planned braking both ways along d unless accel given."""
    acc = (A_BRAKE, -A_BRAKE) if accel is None else (accel,)
    u = 0.0
    for a in acc:
        for f in face_loads(body, slope, d, a, active, conn):
            u = max(u, f[3])
    return u


def faces_ok(body, slope=0.0, d=(1, 0), conn=None, active=None):
    """Every mated face within FACE_LOAD_FRAC of its connector's break load on `slope` along d under planned braking."""
    if not body.stack and len(body.cells) < 2:
        return True
    try:                                          # exact memo (callers vary mu / drawbar / speed, not the face check)
        k = (body_key(body), float(slope), tuple(np.round(_dir(d), 12)), conn,
             None if active is None else np.asarray(active, bool).tobytes(), FACE_LOAD_FRAC, _knobs())
        hash(k)
    except TypeError:
        k = None
    r = _FACEOK.get(k) if k is not None else None
    if r is None:
        # face_u(...) <= FACE_LOAD_FRAC + 1e-12, stopping at the first face above it (the running max of face_u
        # exceeds the bound iff some face does; NaN is skipped by both), so a failing body skips the second braking
        # direction
        thr = FACE_LOAD_FRAC + 1e-12
        r = True
        for a in (A_BRAKE, -A_BRAKE):
            if _faces_over(body, slope, d, a, active, conn, thr):
                r = False
                break
        if k is not None:
            if len(_FACEOK) >= SPEED_MAX:
                _FACEOK.clear()
            _FACEOK[k] = r
    return r


_FACEOK = {}


# --------------------------------------------------------------------------------------- drive
def _wheels(body):
    out = []
    for x, y, k in body.wheel_contacts():
        b = BASES[k]
        out.append((b.motor, b.wheel, b))
    return out


def traction_cap(body, slope=0.0, d=(1, 0), strafe=False, mu=None):
    """Largest total ground force along d the wheels can transmit (N), with load-weighted torque allocation."""
    N = normal_loads(body, slope, d)
    cap = 0.0
    for (m, w, _), n in zip(_wheels(body), N):
        mu_w = _mu_w(w, mu) * w.mu_scale
        if w.kind == 'mecanum':
            f = mu_w * n / math.sqrt(2)                       # contact force along the roller axis (45 deg)
            cap += f * (w.eta_strafe if strafe else 1.0)
        else:
            cap += 0.0 if strafe else mu_w * n
    return cap


def required_force(body, slope=0.0, accel=0.0, c_rr=None, drawbar=0.0):
    M = body.mass
    crr = np.mean([w.c_rr for _, w, _ in _wheels(body)]) if c_rr is None else c_rr
    return M * (G * (crr * math.cos(slope) + math.sin(slope)) + accel) + drawbar


def wheel_load_ok(body, slope=0.0):
    """Every wheel's normal load within its (retailer) load rating, flat and on `slope` both ways."""
    rate = np.array([BASES[k].wheel.load_rating * G for _, _, k in body.wheel_contacts()])
    return all((normal_loads(body, slope, d) <= rate + 1e-9).all() for d in ((1, 0), (-1, 0), (0, 1), (0, -1)))


def carry_ok(body, item, overhang=None, conn=None):
    """A rigid item rests on the deck: its footprint spans at most the deck plus OVERHANG at each end, the body's
    support holds the loaded CoM with TIP_MARGIN, no wheel exceeds its rating, and every mated face holds the load on
    the flat under planned braking along x and y (faces_ok)."""
    oh = OVERHANG if overhang is None else overhang
    p = body.pitch
    xs = [i for i, _ in body.cells]
    ys = [j for _, j in body.cells]
    lx, ly = (max(xs) - min(xs) + 1) * p, (max(ys) - min(ys) + 1) * p
    a, b = sorted((lx, ly), reverse=True)
    L, W = sorted((item.length, item.width), reverse=True)
    if L > a + 2 * oh or W > b + 2 * oh:
        return False
    from forge.cap.body import Body as _B
    trial = _B(dict(body.cells), body.attach, list(body.items) + [item], dict(body.stack))
    return (tip_margin(trial) >= TIP_MARGIN and wheel_load_ok(trial)
            and all(faces_ok(trial, 0.0, dd, conn) for dd in ((1, 0), (0, 1))))


def body_key(body):
    """Exact content key of a body. Insertion order is kept: it sets the order of the sums in the mechanics, so equal
    keys give bit-identical results."""
    return (tuple(body.cells.items()), tuple((c, tuple(a)) for c, a in body.attach.items()),
            tuple((i.mass, i.cell, i.z, i.length, i.width, i.pos) for i in body.items),
            tuple((c, body_key(sb), lift) for c, (sb, lift) in body.stack.items()))


def _knobs():
    return (CONNECTOR, FACE_LOAD_FRAC, A_BRAKE, V_OPS, TIP_MARGIN, K_GAP, OVERHANG, CLEAR)


_SPEED = {}
SPEED_MAX = 100_000


def speed(body, slope=0.0, d=(1, 0), strafe=False, mu=None, c_rr=None, sustained=True, drawbar=0.0, faces=True,
          conn=None):
    """speed_raw, memoised on the exact body content, the arguments and the swept module knobs (pure function)."""
    try:
        key = (body_key(body), slope, tuple(d), strafe, mu, c_rr, sustained, drawbar, faces, conn, _knobs())
        hash(key)
    except TypeError:
        return speed_raw(body, slope, d, strafe, mu, c_rr, sustained, drawbar, faces, conn)
    v = _SPEED.get(key)
    if v is None:
        v = speed_raw(body, slope, d, strafe, mu, c_rr, sustained, drawbar, faces, conn)
        if len(_SPEED) >= SPEED_MAX:
            _SPEED.clear()
        _SPEED[key] = v
    return v


def speed_raw(body, slope=0.0, d=(1, 0), strafe=False, mu=None, c_rr=None, sustained=True, drawbar=0.0, faces=True,
              conn=None):
    """Steady speed (m/s) at which the summed motor force on the speed-torque lines equals the required force,
    capped at V_OPS. 0 if traction, stall or (sustained) the continuous rating cannot carry the load, if on a descent
    (slope < 0) the wheels cannot transmit the force to hold the grade and stop at the planned A_BRAKE, or (faces)
    a mated face would exceed FACE_LOAD_FRAC of its break load on the slope under planned braking.
    `drawbar` is an extra pulling force (N), e.g. a towed sled. When strafing, conventional (non-mecanum) wheels
    cannot roll sideways: they slide and resist with mu N each (scrub, R10), which acts like a drawbar."""
    wh = _wheels(body)
    if strafe and any(w.kind != 'mecanum' for _, w, _ in wh):
        N = normal_loads(body, slope, d)
        drawbar = drawbar + sum(_mu_w(w, mu) * w.mu_scale * n
                                for (_, w, _), n in zip(wh, N) if w.kind != 'mecanum')
    F = required_force(body, slope, 0.0, c_rr, drawbar)
    eff = [(w.eta_strafe if strafe else 1.0) if w.kind == 'mecanum' else (0.0 if strafe else 1.0) for _, w, _ in wh]
    if sum(eff) == 0:
        return 0.0
    # traction: rolling resistance is a moment the motors supply at the wheel, not a ground force, so the contact
    # must only transmit the grade, inertial and drawbar forces (D: CRANE-AC and MuJoCo, cap_check B2)
    tc = traction_cap(body, slope, d, strafe, mu)
    if required_force(body, slope, 0.0, 0.0, drawbar) > tc:
        return 0.0
    # descent: gravity pulls the body down the grade; the wheels must hold it and brake at A_BRAKE (a body that
    # cannot slides: CRANE-AC rollouts ran 25 % fast on descents of 5 deg and more before this check)
    if slope < 0 and body.mass * (G * math.sin(-slope) + A_BRAKE) - drawbar > tc:
        return 0.0
    # every check returns 0: the cheap continuous-rating check runs before the face loads (same result)
    if sustained and F > sum(e * m.tau_cont / w.radius for (m, w, _), e in zip(wh, eff)):
        return 0.0
    if faces and not faces_ok(body, slope, d, conn):
        return 0.0
    a = sum(e * m.tau_stall / w.radius for (m, w, _), e in zip(wh, eff))
    b = sum(e * m.tau_stall / (w.radius ** 2 * m.w_nl) for (m, w, _), e in zip(wh, eff) if e > 0)
    v = (a - F) / b
    vmax = min(w.radius * m.w_nl for (m, w, _), e in zip(wh, eff) if e > 0)
    return float(np.clip(v, 0.0, min(vmax, V_OPS)))


def power(body, v, slope=0.0, strafe=False, c_rr=None, drawbar=0.0):
    """Electrical power (W) at steady speed v: each motor runs at its operating point on the speed-torque line,
    tau = tau_s (d - w / w0) with w = v / r, so the PWM duty is d = w / w0 + tau / tau_s; the motor current is
    i = tau / kt + i_nl and the supply draws V d i / eta_drive (no regeneration). Plus idle of every core.
    (Before 12-06 this used the full-voltage current V i at any speed; CRANE-AC rollouts drew a median 0.54 of it.)"""
    F = required_force(body, slope, 0.0, c_rr, drawbar)
    wh = _wheels(body)
    n = len(wh)
    P = 0.0
    for m, w, b in wh:
        tau = F * w.radius / n / ((w.eta_strafe if strafe else 1.0) if w.kind == 'mecanum' else 1.0)
        duty = min(1.0, abs(v) / w.radius / m.w_nl + tau / m.tau_stall)
        if duty <= 0:
            continue
        P += max(0.0, m.volt * duty * (tau / m.kt + m.i_nl)) / b.eta_drive
    P += sum(BASES[k].p_idle for k in body.cells.values())
    return P


def wh_per_m(body, slope=0.0, strafe=False, c_rr=None):
    v = speed(body, slope, strafe=strafe, c_rr=c_rr)
    return math.inf if v <= 0 else power(body, v, slope, strafe, c_rr) / v / 3600.0


def energy_wh(body):
    e = sum(BASES[k].pack_wh for k in body.cells.values())
    e += PACK_WH * sum(v.count('pack') for v in body.attach.values())
    return e + sum(energy_wh(sb) for sb, _ in body.stack.values())


def max_slope(body, d=(1, 0), strafe=False, accel=A_BRAKE, deg_max=45.0):
    """Steepest climb (deg) the body can drive (sustained) without breaching the tip margin while braking."""
    lo, hi = 0.0, math.radians(deg_max)

    def ok(t):
        return (speed(body, t, d, strafe) > 0 and tip_margin(body, t, d, -accel) >= TIP_MARGIN
                and tip_margin(body, t, (-np.asarray(d, float)), accel) >= TIP_MARGIN)
    if not ok(0.0):
        return 0.0
    for _ in range(30):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if ok(m) else (lo, m)
    return math.degrees(lo)


# --------------------------------------------------------------------------------------- terrain geometry
def gap_ok(body, gap, d=(1, 0), n_pos=200, faces=True, conn=None):
    """Can the body roll across a gap of width `gap` (m) along d (x or y axis) without a static tip?
    Wheels narrower than the bridging limit just roll over; otherwise every relative position is checked: the
    wheels still on ground must hold the CoM inside their support with TIP_MARGIN, and (faces) every mated face must
    hold the part cantilevered over the gap under planned braking along d (faces_ok with those wheels inactive)."""
    d = _dir(d)
    wc = body.wheel_contacts()
    r_min = min(BASES[k].wheel.radius for _, _, k in wc)
    gap = gap - K_GAP * 2 * r_min                 # effective span over which a wheel has no support
    if gap <= 0:
        return True
    pts = np.array([(x, y) for x, y, _ in wc])
    s = pts @ d
    com = body.com()[:2]
    lo, hi = s.min() - gap - 0.01, s.max() + 0.01
    seen = set()
    try:
        bk = (body_key(body), tuple(d), faces, conn, _knobs())
        hash(bk)
    except TypeError:
        bk = None
    g0 = np.linspace(lo, hi, n_pos)[:, None]
    for on in ~((s > g0) & (s < g0 + gap)):       # the wheel mask at every gap position (elementwise, as one by one)
        key = on.tobytes()
        if key in seen:                           # the checks depend on the wheel mask only, and it passed before
            continue
        seen.add(key)
        # memoised per (exact body, direction, mask): the same masks recur across gap widths, edges and missions
        r = _GAPMASK.get((bk, key)) if bk is not None else None
        if r is None:
            r = _mask_ok(body, pts, on, com, d, faces, conn)
            if bk is not None:
                if len(_GAPMASK) >= SPEED_MAX:
                    _GAPMASK.clear()
                _GAPMASK[(bk, key)] = r
        if not r:
            return False
    return True


# --------------------------------------------------------------------------------------- steps (NIST E2802/E2828)
STEP_NG = 120            # wheel heights sampled on the step corner per axle line (numeric sweep resolution)


def step_axles(body, d=(1, 0), mu=None):
    """Axle lines across d: wheels with the same coordinate along d act as one line in the vertical plane through d.
    Returns (s, r, mu_eff, F_motor, wheel indices) sorted by s. mu_eff is the friction available along d at the
    contact: a 45-deg roller transmits mu N / sqrt2 forward and eta mu N / sqrt2 sideways (as traction_cap); a
    conventional wheel mu N forward and nothing sideways. A line of mixed wheels takes the smallest radius and the
    mean mu_eff (equal shares of the line's load, A); F_motor = sum of stall torque / radius (a crawl over a step is
    short-duty)."""
    d = _dir(d)
    strafe = abs(d[1]) > abs(d[0])
    lines = {}
    for i, (x, y, k) in enumerate(body.wheel_contacts()):
        b = BASES[k]
        w = b.wheel
        m = _mu_w(w, mu) * w.mu_scale
        if w.kind == 'mecanum':
            me = m / math.sqrt(2) * (w.eta_strafe if strafe else 1.0)
        else:
            me = 0.0 if strafe else m
        lines.setdefault(round(float(np.dot((x, y), d)), 6), []).append((w.radius, me, b.motor.tau_stall / w.radius, i))
    out = []
    for s in sorted(lines):
        L = lines[s]
        out.append((s, min(a[0] for a in L), float(np.mean([a[1] for a in L])), sum(a[2] for a in L),
                    [a[3] for a in L]))
    return out


def _corner(s, r, h, x):
    """Wheel of radius r with its centre at s, step corner at x (floor z = 0 for X < x, top z = h beyond).
    Returns (ground height under the wheel g, contact point (X, Z), normal tilt alpha from vertical, + backward)."""
    dl = x - s
    if dl <= 0:
        return h, (s, h), 0.0
    if dl >= r:
        return 0.0, (s, 0.0), 0.0
    g = h - r + math.sqrt(r * r - dl * dl)
    if g <= 0:
        return 0.0, (s, 0.0), 0.0
    return g, (x, h), math.asin(dl / r)


def _upper_hull(pts):
    """Indices of the upper convex hull of (s, g) points sorted by s, collinear interior points dropped."""
    hull = []
    for i, p in enumerate(pts):
        while len(hull) >= 2:
            a, b = pts[hull[-2]], pts[hull[-1]]
            if (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= -1e-12:
                hull.pop()
            else:
                break
        hull.append(i)
    return hull


def two_contact_ok(W, xc, Pi, Pj, ai, aj, mui, muj, Fi, Fj):
    """Quasi-static in-plane statics of a rigid body on two contacts: weight W at horizontal position xc, contact
    points Pi (rear) and Pj (front), normals tilted backward by ai, aj from vertical (n = (-sin a, cos a), tangent
    t = (cos a, sin a)), friction cones mu, drive force limits F (|f . t| <= F). The one internal (push-pull) degree
    of freedom is the horizontal force at j, u; every cone and motor limit is linear in u, so the body holds iff the
    intervals intersect. Returns (ok, slack interval width)."""
    Dx, Dz = Pj[0] - Pi[0], Pj[1] - Pi[1]
    if Dx <= 1e-9:
        return False, 0.0
    ell = xc - Pi[0]
    # f_j = (u, (W ell + Dz u) / Dx);  f_i = (-u, W - f_jz)
    lo, hi = -math.inf, math.inf
    rows = []
    for a, mu_, F, side in ((ai, mui, Fi, 'i'), (aj, muj, Fj, 'j')):
        n = (-math.sin(a), math.cos(a))
        t = (math.cos(a), math.sin(a))
        if side == 'j':                       # f = (u, W ell / Dx + u Dz / Dx) = c0 + c1 u
            c0, c1 = (0.0, W * ell / Dx), (1.0, Dz / Dx)
        else:
            c0, c1 = (0.0, W - W * ell / Dx), (-1.0, -Dz / Dx)
        fn0, fn1 = c0[0] * n[0] + c0[1] * n[1], c1[0] * n[0] + c1[1] * n[1]
        ft0, ft1 = c0[0] * t[0] + c0[1] * t[1], c1[0] * t[0] + c1[1] * t[1]
        rows += [(mu_ * fn0 - ft0, mu_ * fn1 - ft1), (mu_ * fn0 + ft0, mu_ * fn1 + ft1), (fn0, fn1),
                 (F - ft0, -ft1), (F + ft0, ft1)]
    for b0, b1 in rows:                       # b0 + b1 u >= 0
        if abs(b1) < 1e-14:
            if b0 < -1e-9 * max(W, 1.0):
                return False, 0.0
            continue
        u = -b0 / b1
        if b1 > 0:
            lo = max(lo, u)
        else:
            hi = min(hi, u)
    return lo <= hi + 1e-9 * max(W, 1.0), hi - lo


def step_poses(body, h, d=(1, 0), mu=None, ng=None):
    """Every rest pose of a rigid body crossing a step of height h (m) upward along d. The step corner is placed so
    that each axle line in turn sits at ng heights on the corner (and between); for each placement the body rests on
    the upper convex hull of its wheels' ground heights (a rigid body pivots on its outermost supports: lines between
    them hang), on the hull edge under its CoM, the CoM shifted by its height x sin(pitch). Pitch enters only that
    shift (cos(pitch) ~ 1: 0.5 % at a 0.21 m wheelbase on 0.02 m). Yields dicts (x, contacts, xc, tip margin)."""
    ax = step_axles(body, d, mu)
    c = body.com()
    sc, zc = float(np.dot(c[:2], _dir(d))), float(c[2])
    for x, i, j, xc, tip, cs, hull in _poses(ax, sc, zc, h, ng):
        yield dict(x=x, i=i, j=j, xc=xc, tip=tip, ax=ax, cs=cs, hull=hull)


def _poses(ax, sc, zc, h, ng=None):
    """step_poses' sweep as tuples (x, i, j, xc, tip, cs, hull) for axle lines ax and CoM (sc, zc) along d. Scalar
    arithmetic in Python floats (the same IEEE operations, in the same order, as the numpy-scalar version it replaced:
    _corner inlined, the corner heights' linspace computed once instead of per line)."""
    s = np.array([a[0] for a in ax])
    r = np.array([a[1] for a in ax])
    ng = ng or STEP_NG
    xs = [s.max() + r.max() + 1e-3, s.min() - 1e-6]
    sl, rl = s.tolist(), r.tolist()
    gl = np.linspace(0.0, h, ng + 1)[1:].tolist()
    for sk, rk in zip(sl, rl):
        if h >= rk:
            continue
        for g in gl:
            zc_ = rk - h + g                  # centre height above the corner
            xs.append(sk + math.sqrt(max(rk * rk - zc_ * zc_, 0.0)) - 1e-12)
    xs += np.linspace(s.min() - 1e-6, s.max() + r.max(), 4 * len(s) + 1).tolist()
    sqrt, asin, atan2, sin = math.sqrt, math.asin, math.atan2, math.sin
    for x in sorted(set(xs), reverse=True):
        x = float(x)
        cs = []
        for sk, rk in zip(sl, rl):            # _corner(sk, rk, h, x)
            dl = x - sk
            if dl <= 0:
                cs.append((h, (sk, h), 0.0))
            elif dl >= rk:
                cs.append((0.0, (sk, 0.0), 0.0))
            else:
                g = h - rk + sqrt(rk * rk - dl * dl)
                if g <= 0:
                    cs.append((0.0, (sk, 0.0), 0.0))
                else:
                    cs.append((g, (x, h), asin(dl / rk)))
        pts = [(sk, cc[0]) for sk, cc in zip(sl, cs)]
        hull = []                             # _upper_hull(pts) inlined
        for ip, p in enumerate(pts):
            px, py = p
            while len(hull) >= 2:
                ax_, ay_ = pts[hull[-2]]
                bx_, by_ = pts[hull[-1]]
                if (bx_ - ax_) * (py - ay_) - (by_ - ay_) * (px - ax_) >= -1e-12:
                    hull.pop()
                else:
                    break
            hull.append(ip)
        best = None
        for e in range(len(hull) - 1):
            i, j = hull[e], hull[e + 1]
            beta = atan2(pts[j][1] - pts[i][1], pts[j][0] - pts[i][0])
            xc = sc - zc * sin(beta)
            lo, hi = cs[i][1][0], cs[j][1][0]
            dist = 0.0 if lo <= xc <= hi else min(abs(xc - lo), abs(xc - hi))
            if best is None or dist < best[0]:
                best = (dist, i, j, xc)
        if best is None:                      # a single line (one axle across d): no in-plane support
            yield x, None, None, sc, -math.inf, cs, hull
            continue
        _, i, j, xc = best
        first, last = cs[hull[0]][1][0], cs[hull[-1]][1][0]
        yield x, i, j, xc, min(xc - first, last - xc), cs, hull


def step_climb_ok(body, h, d=(1, 0), mu=None, traction=True, faces=True, conn=None, ng=None):
    """Climb a step of height h along d: in every rest pose (step_poses) the CoM keeps TIP_MARGIN inside the outermost
    supports (else the body tips while straddling), the two supporting lines hold it quasi-statically by friction and
    motor force (two_contact_ok; lines between them hang and add nothing), and (faces) every mated face holds the
    pose's cantilever under planned braking along d (faces_ok with only the supporting lines' wheels active, as
    gap_ok). A wheel never climbs a step at or above its axle (h >= r)."""
    if h <= 0:
        return True
    ax = step_axles(body, d, mu)
    if traction and any(h >= a[1] for a in ax):
        return False
    W = body.mass * G
    seen = set()
    multi = body.stack or len(body.cells) > 1
    cn = connector(conn)
    th_c = FACE_LOAD_FRAC * cn.bending / cn.k_bend
    c = body.com()                        # as step_poses (the axle lines are computed once, not twice)
    sc, zc = float(np.dot(c[:2], _dir(d))), float(c[2])
    ctx = {}

    def face(sup):
        """faces_ok with only the lines in sup on the ground, memoised per (exact body, direction, mask), as gap_ok's
        masks: the same supporting sets recur across step heights, edges and missions; faces_ok depends on nothing
        else."""
        if not ctx:                       # body-only parts of the memo key, once per call
            ctx['nw'] = len(body.wheel_contacts())
            try:
                fk0 = (body_key(body), tuple(np.round(d, 12)), conn, _knobs())
                hash(fk0)
            except TypeError:
                fk0 = None
            ctx['fk0'] = fk0
        act = np.zeros(ctx['nw'], bool)
        for k in sup:
            act[ax[k][4]] = True
        fk = None if ctx['fk0'] is None else ctx['fk0'] + (act.tobytes(),)
        r = _STEPFACE.get(fk) if fk is not None else None
        if r is None:
            r = faces_ok(body, 0.0, d, conn, act)
            if fk is not None:
                if len(_STEPFACE) >= SPEED_MAX:
                    _STEPFACE.clear()
                _STEPFACE[fk] = r
        return r

    nb = _stepnb() if STEP_NB and len(ax) <= 62 else None
    if nb is not None:                    # compiled sweep: tip and traction in every pose, then the owed face checks
        S = np.array([a[0] for a in ax])
        R = np.array([a[1] for a in ax])
        gl = np.linspace(0.0, h, (ng or STEP_NG) + 1)[1:]
        ext = np.concatenate(([S.max() + R.max() + 1e-3, S.min() - 1e-6],
                              np.linspace(S.min() - 1e-6, S.max() + R.max(), 4 * len(S) + 1)))
        ok, masks = nb.climb_sweep(S, R, np.array([a[2] for a in ax], float), np.array([a[3] for a in ax], float),
                                   float(h), sc, zc, gl, ext, float(W), bool(traction), bool(faces and multi),
                                   float(th_c), float(TIP_MARGIN))
        if not ok:
            return False
        for mask in masks.tolist():
            if not face([k for k in range(len(ax)) if mask >> k & 1]):
                return False
        return True
    for _x, i, j, xc, tip, cs, _hull in _poses(ax, sc, zc, h, ng):
        if i is None or tip < TIP_MARGIN:
            return False
        if traction and (cs[i][2] > 0 or cs[j][2] > 0):
            ok, _ = two_contact_ok(W, xc, cs[i][1], cs[j][1], cs[i][2], cs[j][2], ax[i][2], ax[j][2],
                                   ax[i][3], ax[j][3])
            if not ok:
                return False
        if faces and multi:
            sup = _conforming(cs, ax, i, j, th_c)
            key = tuple(sup)
            if key in seen or len(sup) == len(ax):
                continue
            if not ax[sup[0]][0] <= xc <= ax[sup[-1]][0]:
                continue                  # CoM over a corner contact ahead of its wheel: the body rocks onto the
                                          # neighbouring edge, whose poses are checked in turn
            seen.add(key)
            if not face(sup):
                return False
    return True


STEP_NB = True          # compiled sweep (forge/cap/_stepnb.py, numba); False: the Python reference path (same result)
_NB = []


def _stepnb():
    if not _NB:
        try:
            from forge.cap import _stepnb as m
        except Exception:                 # no numba: the Python path
            m = None
        _NB.append(m)
    return _NB[0]


_STEPFACE = {}


def _line_at(cs, ax, i, j, k):
    si, sj = ax[i][0], ax[j][0]
    return cs[i][0] + (cs[j][0] - cs[i][0]) * (ax[k][0] - si) / (sj - si)


def _conforming(cs, ax, i, j, th_c):
    """Axle lines that carry load in a straddle pose for the face check: the two supports, and every hanging line the
    latched faces can bend down onto within their rated moment, i.e. whose hang above its ground is at most
    th_c x its distance from the nearer support (th_c = rated bending / bending stiffness of a face pair: 0.017 rad
    for the F-100, so 5 mm at one pitch). The rigid-pivot traction check keeps only the two supports (conservative)."""
    out = []
    si, sj = ax[i][0], ax[j][0]                  # _line_at inlined: the same operations in the same order
    ci = cs[i][0]
    dc, den = cs[j][0] - ci, sj - si
    for k, a in enumerate(ax):
        sk = a[0]
        hang = ci + dc * (sk - si) / den - cs[k][0]
        dist = min(abs(sk - si), abs(sk - sj))
        if hang <= th_c * dist + 1e-9:
            out.append(k)
    return out


def step_ok(body, h, d=(1, 0), mu=None, faces=True, conn=None, ng=None):
    """Cross a step obstacle of height h (m) along d, NIST E2802 hurdle / E2828 step-field style: climb its near face
    (traction, tip, faces: step_climb_ok) and roll off its far face. Rolling off is a free drop (no traction asked);
    its poses are the climb poses of the reversed direction, so only tip and faces are checked there."""
    if h <= 0:
        return True
    d = _dir(d)
    try:                                          # exact memo: same body, height, surface recur across options
        k = (body_key(body), float(h), tuple(np.round(d, 12)), mu, faces, conn, ng, _knobs())
        hash(k)
    except TypeError:
        k = None
    r = _STEPOK.get(k) if k is not None else None
    if r is None:
        r = (step_climb_ok(body, h, d, mu, True, faces, conn, ng)
             and step_climb_ok(body, h, -d, mu, False, faces, conn, ng))
        if k is not None:
            if len(_STEPOK) >= SPEED_MAX:
                _STEPOK.clear()
            _STEPOK[k] = r
    return r


_STEPOK = {}


_GAPMASK = {}
_MHULL = {}


def _hull_of(sub):
    """ConvexHull(sub), None where qhull fails; memoised on the exact points (qhull is deterministic: the same points
    give the same hull, as in support()). The wheel subsets recur across bodies of the same layout."""
    k = (sub.shape, sub.tobytes())
    h = _MHULL.get(k, False)
    if h is False:
        try:
            h = ConvexHull(sub)
        except Exception:
            h = None
        if len(_MHULL) >= SPEED_MAX:
            _MHULL.clear()
        _MHULL[k] = h
    return h


def _mask_ok(body, pts, on, com, d, faces, conn):
    """gap_ok's checks for one set of wheels on the ground (`on`)."""
    if on.sum() < 3:
        return False
    sub = pts[on]
    hull = _hull_of(sub)
    if hull is None:
        return False
    if edge_margin(com, sub, hull) < TIP_MARGIN:
        return False
    if faces and (body.stack or len(body.cells) > 1) and (~on).any() and not faces_ok(body, 0.0, d, conn, on):
        return False
    return True


def fits(body, width, height):
    """Passes an opening of `width` x `height` (m), driving or strafing through its narrower side."""
    lx, ly, h = body.extent()
    return min(lx, ly) + CLEAR <= width and h <= height


@functools.lru_cache(maxsize=65536)
def corner_len(c1, c2, phi, w):
    """Longest rectangle of width w (m) that turns by `phi` rad from a corridor of width c1 into one of width c2
    (rigid motion, rotating as it goes). The binding position has the inner long side on the inner corner and the
    outer long side a chord between the two outer walls; the answer is the shortest such chord over orientations
    (ladder-with-width problem; equal widths at 90 deg: 2 (sqrt2 c - w)). inf when phi ~ 0."""
    if phi < 1e-3:
        return math.inf
    if w >= min(c1, c2):
        return 0.0
    th = np.linspace(0.0, phi, 721)[1:-1]
    n = np.stack([np.sin(th), np.cos(th)], 1)                   # outward normal of the outer long side
    m1, m2 = np.array([0.0, 1.0]), np.array([math.sin(phi), math.cos(phi)])   # outer-wall normals

    def meet(m, c):                                               # p . n = w and p . m = c
        det = n[:, 0] * m[1] - n[:, 1] * m[0]
        return np.stack([(w * m[1] - c * n[:, 1]) / det, (n[:, 0] * c - m[0] * w) / det], 1)
    return float(np.linalg.norm(meet(m1, c1) - meet(m2, c2), axis=1).min())


def turn_ok(extent, c1, c2, phi):
    """A body of bounding box `extent` (lx, ly, h) turns by `phi` rad between corridors of widths c1 -> c2 (m), with
    CLEAR side clearance. A body no longer than the narrower corridor is wide passes without rotating (mecanum
    strafes the corner; others pivot in the junction); a longer one must rotate through it (corner_len)."""
    lx, ly, _ = extent
    w, L = min(lx, ly), max(lx, ly)
    a, b = c1 - CLEAR, c2 - CLEAR
    if w > min(a, b):
        return False
    if L <= min(a, b):
        return True
    return L <= corner_len(round(a, 4), round(b, 4), round(phi, 4), round(w, 4))


# --------------------------------------------------------------------------------------- lifting and reach
def lift_reach(body, payload=0.0, slope=0.0):
    """Highest deck (m) any lifter on the body can raise `payload` kg (plus any stacked body) to, keeping the tip
    margin under braking on `slope`. Returns 0 if the body has no lifter or cannot lift the load."""
    best = 0.0
    for c, atts in body.attach.items():
        if 'lifter' not in atts:
            continue
        L = ATTACH['lifter']
        sb = body.stack.get(c, (None, 0.0))[0]
        load = payload + (sb.mass if sb else 0.0)
        if load * G > L.lift_force:
            continue
        for lift in np.linspace(L.lift_stroke, 0.0, 31):
            trial = Body(dict(body.cells), {k: list(v) for k, v in body.attach.items()}, list(body.items),
                         dict(body.stack))
            if sb is not None:
                trial.stack[c] = (sb, lift)
            if payload:
                trial.items.append(Item(payload, c, lift + 0.05 + (sb.extent()[2] if sb else 0.0)))
            if tips_ok(trial, slope, ((1, 0), (-1, 0), (0, 1), (0, -1)), A_BRAKE):
                top = trial.deck_z(c) + lift + (sb.extent()[2] if sb else 0.0)
                best = max(best, top)
                break
    return best


# --------------------------------------------------------------------------------------- summary record
def record(body, mu=None, c_rr=None):
    lx, ly, h = body.extent()
    return dict(
        n_bases=body.n_bases, mass=round(body.mass, 3), slots=body.slots(),
        v_flat=round(speed(body, mu=mu, c_rr=c_rr), 4), v_strafe=round(speed(body, strafe=True, mu=mu, c_rr=c_rr), 4),
        traction=round(traction_cap(body, mu=mu), 2), wh_per_m=round(wh_per_m(body, c_rr=c_rr), 5),
        energy_wh=energy_wh(body), max_slope=round(max_slope(body), 2), length=lx, width=ly, height=round(h, 3),
        tip_margin=round(tip_margin(body), 4), docks=body.n_dock_ops(),
    )
