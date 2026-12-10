"""Assemblies of modules, and their compilation into the kernel's link tree (rigid groups + joints).

    asm = Assembly(); asm.add(module, pose=(R, p)); asm.latch('A', 'y-', 'B', 'y+', state='welded')
    comp = compile_assembly(asm)          # Compiled: links, arrays (one model row), q0, names
    comp.recompile_us                     # wall time of the compile, microseconds

A module is a set of rigid parts; parts of one module are connected by joints (hinge / slide) declared on the child
part.  A welded latch is a rigid connection between parts of two modules.  Compilation merges every rigidly connected
set of parts into one link (a rigid group: summed mass, combined CoM and inertia, geoms re-expressed in the link
frame), roots each connected component with a free joint, and orders links parents-first.  Merging or splitting is a
recompile plus a state transfer (transfer()), which keeps every part's world pose and projects the old part
velocities onto the new model in the kinetic-energy metric (an inelastic merge: momentum kept, energy can only fall).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from forge.crane_ac import kernel as K

FREE, HINGE, SLIDE = K.FREE, K.HINGE, K.SLIDE
SPHERE, BOX, MECANUM = K.G_SPHERE, K.G_BOX, K.G_MECANUM
A_NONE, A_VEL, A_POS, A_MOTOR, A_DCM = K.A_NONE, K.A_VEL, K.A_POS, K.A_MOTOR, K.A_DCM
I3 = np.eye(3)


def rot(axis, ang):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    c, s = np.cos(ang), np.sin(ang)
    x, y, z = a
    return np.array([[c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
                     [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
                     [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)]])


def box_inertia(m, full):
    a, b, c = full
    return np.diag([m * (b * b + c * c) / 12, m * (a * a + c * c) / 12, m * (a * a + b * b) / 12])


def cyl_inertia(m, r, h, axis=1):
    I = np.full(3, m * (3 * r * r + h * h) / 12)
    I[axis] = 0.5 * m * r * r
    return np.diag(I)


def mat2quat(R):
    R = np.asarray(R)
    t = np.trace(R)
    if t > 0:
        s = 0.5 / np.sqrt(t + 1.0)
        q = np.array([0.25 / s, (R[2, 1] - R[1, 2]) * s, (R[0, 2] - R[2, 0]) * s, (R[1, 0] - R[0, 1]) * s])
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
        q = np.empty(4)
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    return q / np.linalg.norm(q) * (1 if q[0] >= 0 else -1)


def quat2mat(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


@dataclass
class Geom:
    kind: int                       # SPHERE | BOX | MECANUM
    pos: tuple = (0.0, 0.0, 0.0)
    rot: np.ndarray = field(default_factory=lambda: np.eye(3))
    size: tuple = (0.0, 0.0, 0.0)   # sphere (r,); box half-sizes; mecanum (r, handedness +-1, roller angle) axle = y
    mu: float = 0.5
    mu2: float = 0.0                # mecanum: viscous coefficient along the roller's free direction [N s/m]
    ground: bool = True             # collides with the floor
    pairable: bool = False          # may take part in box-box pairs (body-on-body contact)
    name: str = ''
    width: float = 0.0              # mecanum wheel width (for the MuJoCo roller build only)
    crr: float = 0.0                # mecanum: rolling-resistance coefficient (hub torque c_rr N r against the spin)


@dataclass
class Actuator:
    kind: int                       # A_VEL | A_POS | A_MOTOR | A_DCM (DC gearmotor: fmax = stall torque,
    #                                 kv = no-load speed, kp = speed-loop duty gain per rad/s)
    kp: float = 0.0
    kv: float = 0.0
    fmax: float = 1e9


@dataclass
class Joint:
    kind: int                       # HINGE | SLIDE
    pos: tuple                      # joint origin in the parent part frame
    axis: tuple                     # in the child part frame (= joint frame)
    rot: np.ndarray = field(default_factory=lambda: np.eye(3))   # parent part -> child part frame at q = 0
    lo: float = 0.0
    hi: float = 0.0
    limited: bool = False
    damping: float = 0.0
    armature: float = 0.0
    act: Actuator | None = None
    q0: float = 0.0


@dataclass
class Part:
    name: str
    mass: float
    com: tuple
    inertia: np.ndarray             # about the CoM, part frame
    geoms: list = field(default_factory=list)
    parent: str | None = None       # parent part within the module
    joint: Joint | None = None


@dataclass
class Port:
    part: str
    pos: tuple
    rot: np.ndarray                 # port frame: x out of the module


@dataclass
class Module:
    name: str
    parts: list
    ports: dict = field(default_factory=dict)
    kind: str = ''

    def part(self, name):
        for p in self.parts:
            if p.name == name:
                return p
        raise KeyError(name)


@dataclass
class Latch:
    a: tuple                        # (module, port)
    b: tuple
    state: str = 'welded'           # 'open' | 'captured' | 'welded'
    roll: int = 0                   # k x 90 deg about the mated x axis


def mate_transform(port_a: Port, port_b: Port, roll=0):
    """Pose of part b in part a's frame when the two ports are mated (x opposed, roll k x 90 deg)."""
    M = rot((0, 0, 1), np.pi) @ rot((1, 0, 0), roll * np.pi / 2)
    Rb_in_a = port_a.rot @ M @ port_b.rot.T
    pb_in_a = np.asarray(port_a.pos) - Rb_in_a @ np.asarray(port_b.pos)
    return Rb_in_a, pb_in_a


class Assembly:
    def __init__(self):
        self.modules: dict[str, Module] = {}
        self.poses: dict[str, tuple] = {}
        self.latches: list[Latch] = []

    def add(self, module: Module, pose=(I3, (0.0, 0.0, 0.0))):
        if module.name in self.modules:
            raise ValueError(module.name)
        self.modules[module.name] = module
        self.poses[module.name] = (np.asarray(pose[0], float), np.asarray(pose[1], float))
        return module

    def latch(self, ma, pa, mb, pb, state='welded', roll=0):
        lt = Latch((ma, pa), (mb, pb), state, roll)
        self.latches.append(lt)
        return lt


@dataclass
class Link:
    parts: list                     # [(module, part name, R_link_part, p_link_part)]
    parent: int
    joint: Joint | None             # None for a free root
    jname: str
    jpos: np.ndarray
    jrot: np.ndarray
    mass: float
    com: np.ndarray
    inertia: np.ndarray
    geoms: list                     # [(Geom in link frame, module, part)]
    parent_part: tuple | None = None  # (module, part) the joint hangs from (None for roots)


@dataclass
class Compiled:
    links: list
    arrays: dict                    # one model row, unpadded leading dim 1
    q0: np.ndarray
    nq: int
    nv: int
    joint_names: list               # per link (root: 'free:<module/part>')
    geom_names: list                # 'module/part/geomname'
    geom_index: dict
    link_of_part: dict              # (module, part) -> link index
    pairs: list
    pred: dict = None               # (module, part) -> predecessor part in its rigid group (None for a link's ref)
    recompile_us: float = 0.0

    def link(self, module, part):
        return self.link_of_part[(module, part)]


def _combine(items):
    """[(m, com, I_about_com, R, p)] -> (m, com, I about com) in the common frame."""
    mt = sum(it[0] for it in items)
    if mt <= 0:
        return 0.0, np.zeros(3), np.eye(3) * 1e-9
    cs = [it[3] @ np.asarray(it[1]) + it[4] for it in items]
    c = sum(it[0] * ci for it, ci in zip(items, cs)) / mt
    I = np.zeros((3, 3))
    for it, ci in zip(items, cs):
        d = ci - c
        I += it[3] @ it[2] @ it[3].T + it[0] * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return mt, c, I


def compile_assembly(asm: Assembly, qinit: dict | None = None, pairs=(), pad=None) -> Compiled:
    """pairs: [(module, part, geomname, module, part, geomname, mu)] box-box contact pairs."""
    t0 = time.perf_counter()
    qinit = qinit or {}
    nodes = [(mn, p.name) for mn, mod in asm.modules.items() for p in mod.parts]
    idx = {nd: i for i, nd in enumerate(nodes)}
    uf = list(range(len(nodes)))

    def find(i):
        while uf[i] != i:
            uf[i] = uf[uf[i]]
            i = uf[i]
        return i
    rigid = {}                      # node -> [(other node, R_other_in_node, p_other_in_node)]
    for lt in asm.latches:
        if lt.state != 'welded':
            continue
        ma, mb = asm.modules[lt.a[0]], asm.modules[lt.b[0]]
        pa, pb = ma.ports[lt.a[1]], mb.ports[lt.b[1]]
        Rab, pab = mate_transform(pa, pb, lt.roll)
        na, nb_ = (lt.a[0], pa.part), (lt.b[0], pb.part)
        rigid.setdefault(na, []).append((nb_, Rab, pab))
        rigid.setdefault(nb_, []).append((na, Rab.T, -Rab.T @ pab))
        uf[find(idx[na])] = find(idx[nb_])
    group = {nd: find(idx[nd]) for nd in nodes}
    # joint edges: parent part node -> child part node
    jedges = []
    for mn, mod in asm.modules.items():
        for p in mod.parts:
            if p.joint is not None:
                jedges.append(((mn, p.parent), (mn, p.name), p.joint))
    children = {}
    for e in jedges:
        children.setdefault(group[e[0]], []).append(e)
    # BFS over groups
    links: list[Link] = []
    link_of_group = {}
    link_of_part = {}
    seen_groups = set()
    pred = {}                        # part -> the part it hangs from inside its rigid group (BFS spanning tree)

    def group_layout(ref):
        """BFS through welded latches from the reference part: [(node, R, p)] in the ref frame."""
        out = {ref: (np.eye(3), np.zeros(3))}
        pred[ref] = None
        todo = [ref]
        while todo:
            a = todo.pop(0)
            Ra, pa = out[a]
            for (b, Rab, pab) in rigid.get(a, []):
                if b not in out:
                    out[b] = (Ra @ Rab, Ra @ pab + pa)
                    pred[b] = a
                    todo.append(b)
        return out

    def make_link(ref, parent, joint, jname, jpos, jrot, ppart):
        layout = group_layout(ref)
        items, geoms, parts = [], [], []
        for nd, (R, p) in layout.items():
            part = asm.modules[nd[0]].part(nd[1])
            items.append((part.mass, part.com, np.asarray(part.inertia, float), R, p))
            parts.append((nd[0], nd[1], R, p))
            for g in part.geoms:
                gl = Geom(**{**g.__dict__})
                gl.pos = tuple(R @ np.asarray(g.pos) + p)
                gl.rot = R @ np.asarray(g.rot)
                geoms.append((gl, nd[0], nd[1], g.name))
        m, c, I = _combine(items)
        li = len(links)
        links.append(Link(parts, parent, joint, jname, jpos, jrot, m, c, I, geoms, ppart))
        link_of_group[group[ref]] = li
        for nd in layout:
            link_of_part[nd] = li
        seen_groups.add(group[ref])
        return li, layout

    for mn, mod in asm.modules.items():
        root = (mn, mod.parts[0].name)
        if group[root] in seen_groups:
            continue
        queue = [(root, -1, None, f'free:{mn}/{mod.parts[0].name}', np.zeros(3), np.eye(3), None)]
        while queue:
            ref, parent, joint, jname, jpos, jrot, ppart = queue.pop(0)
            li, layout = make_link(ref, parent, joint, jname, jpos, jrot, ppart)
            for nd in layout:
                for (pn, cn, jt) in [e for e in jedges if e[0] == nd]:
                    if group[cn] in seen_groups:
                        raise NotImplementedError(f'closed kinematic loop through {cn}')
                    Rp, pp = layout[nd]
                    queue.append((cn, li, jt, f'{cn[0]}/{cn[1]}', Rp @ np.asarray(jt.pos) + pp, Rp @ jt.rot, nd))
            for nd in layout:
                for (pn, cn, jt) in [e for e in jedges if e[1] == nd]:
                    if group[pn] not in seen_groups and group[pn] != group[nd]:
                        raise NotImplementedError(f'joint {cn} would have to be re-rooted')
    # arrays
    nb = len(links)
    jtype = np.zeros(nb, np.int32)
    qadr = np.zeros(nb, np.int32)
    vadr = np.zeros(nb, np.int32)
    nq = nv = 0
    for i, L in enumerate(links):
        jtype[i] = FREE if L.joint is None else L.joint.kind
        qadr[i], vadr[i] = nq, nv
        nq += 7 if L.joint is None else 1
        nv += 6 if L.joint is None else 1
    dof_body = np.zeros(nv, np.int32)
    for i in range(nb):
        for d in range(vadr[i], vadr[i] + (6 if jtype[i] == FREE else 1)):
            dof_body[d] = i
    anc = np.zeros((nb, nb), bool)
    for i in range(nb):
        j = i
        while j >= 0:
            anc[i, j] = True
            j = links[j].parent
    geoms = [(g, mn, pn, gn, i) for i, L in enumerate(links) for (g, mn, pn, gn) in L.geoms]
    geom_names = [f'{mn}/{pn}/{gn}' for (g, mn, pn, gn, i) in geoms]
    geom_index = {n: k for k, n in enumerate(geom_names)}
    pl = []
    for (m1, p1, n1, m2, p2, n2, mu) in pairs:
        pl.append((geom_index[f'{m1}/{p1}/{n1}'], geom_index[f'{m2}/{p2}/{n2}'], mu))
    ng = len(geoms)
    A = dict(
        nb=np.array([nb], np.int32), nv=np.array([nv], np.int32), nq=np.array([nq], np.int32),
        ng=np.array([ng], np.int32), npair=np.array([len(pl)], np.int32),
        parent=np.array([[L.parent for L in links]], np.int32), jtype=jtype[None], qadr=qadr[None],
        vadr=vadr[None], anc=anc[None],
        jpos=np.array([[L.jpos for L in links]], float).reshape(1, nb, 3),
        jrot=np.array([[L.jrot for L in links]], float).reshape(1, nb, 3, 3),
        jaxis=np.array([[(L.joint.axis if L.joint else (0, 0, 1)) for L in links]], float).reshape(1, nb, 3),
        mass=np.array([[L.mass for L in links]], float), com=np.array([[L.com for L in links]], float),
        inert=np.array([[L.inertia for L in links]], float),
        jdamp=np.array([[(L.joint.damping if L.joint else 0) for L in links]], float),
        jarm=np.array([[(L.joint.armature if L.joint else 0) for L in links]], float),
        jlo=np.array([[(L.joint.lo if L.joint else 0) for L in links]], float),
        jhi=np.array([[(L.joint.hi if L.joint else 0) for L in links]], float),
        jlim=np.array([[(int(L.joint.limited) if L.joint else 0) for L in links]], np.int32),
        atype=np.array([[(L.joint.act.kind if L.joint and L.joint.act else 0) for L in links]], np.int32),
        akp=np.array([[(L.joint.act.kp if L.joint and L.joint.act else 0) for L in links]], float),
        akv=np.array([[(L.joint.act.kv if L.joint and L.joint.act else 0) for L in links]], float),
        afmax=np.array([[(L.joint.act.fmax if L.joint and L.joint.act else 0) for L in links]], float),
        gbody=np.array([[g[4] for g in geoms]], np.int32).reshape(1, ng),
        gtype=np.array([[g[0].kind for g in geoms]], np.int32).reshape(1, ng),
        gpos=np.array([[g[0].pos for g in geoms]], float).reshape(1, ng, 3),
        grot=np.array([[g[0].rot for g in geoms]], float).reshape(1, ng, 3, 3),
        gsize=np.array([[tuple(g[0].size) + (0.0,) * (3 - len(g[0].size)) for g in geoms]], float).reshape(1, ng, 3),
        gmu=np.array([[g[0].mu for g in geoms]], float).reshape(1, ng),
        gmu2=np.array([[g[0].mu2 for g in geoms]], float).reshape(1, ng),
        gground=np.array([[int(g[0].ground) for g in geoms]], np.int32).reshape(1, ng),
        pair=np.array([[(a, b) for (a, b, mu) in pl]], np.int32).reshape(1, len(pl), 2),
        pmu=np.array([[mu for (a, b, mu) in pl]], float).reshape(1, len(pl)),
        dof_body=dof_body[None],
        gcrr=np.array([[g[0].crr for g in geoms]], float).reshape(1, ng),
        gap=np.zeros((1, 2)),
    )
    # initial q: root poses from the module poses of their reference parts; joints from qinit / joint.q0
    q0 = np.zeros(nq)
    jnames = []
    for i, L in enumerate(links):
        if L.joint is None:
            mn, pn = L.parts[0][0], L.parts[0][1]
            R, p = asm.poses[mn]
            q0[qadr[i]:qadr[i] + 3] = p
            q0[qadr[i] + 3:qadr[i] + 7] = mat2quat(R)
        else:
            q0[qadr[i]] = qinit.get(L.jname, L.joint.q0)
        jnames.append(L.jname)
    comp = Compiled(links, A, q0, nq, nv, jnames, geom_names, geom_index, link_of_part, pl, pred)
    comp.recompile_us = (time.perf_counter() - t0) * 1e6
    return comp


# ---------------------------------------------------------------------------------------------------- model table
def set_gap(comp: Compiled, x0, x1):
    """Give the compiled model a ground gap (trench) for x0 < x < x1 (world x); x1 <= x0 removes it."""
    comp.arrays['gap'] = np.array([[float(x0), float(x1)]])
    return comp


def pad_arrays(rows: list[dict], NB=None, NV=None, NG=None, NP=None):
    """Stack model rows (dicts from compile_assembly) into one padded table (ModelArrays)."""
    NB = NB or max(int(r['nb'][0]) for r in rows)
    NV = NV or max(int(r['nv'][0]) for r in rows)
    NG = NG or max(max(int(r['ng'][0]) for r in rows), 1)
    NP = NP or max(max(int(r['npair'][0]) for r in rows), 1)
    dims = {'NB': NB, 'NV': NV, 'NG': NG, 'NP': NP}
    shapes = dict(parent=('NB',), jtype=('NB',), qadr=('NB',), vadr=('NB',), anc=('NB', 'NB'), jpos=('NB', 3),
                  jrot=('NB', 3, 3), jaxis=('NB', 3), mass=('NB',), com=('NB', 3), inert=('NB', 3, 3),
                  jdamp=('NB',), jarm=('NB',), jlo=('NB',), jhi=('NB',), jlim=('NB',), atype=('NB',), akp=('NB',),
                  akv=('NB',), afmax=('NB',), gbody=('NG',), gtype=('NG',), gpos=('NG', 3), grot=('NG', 3, 3),
                  gsize=('NG', 3), gmu=('NG',), gmu2=('NG',), gground=('NG',), pair=('NP', 2), pmu=('NP',),
                  dof_body=('NV',), gcrr=('NG',), gap=(2,))
    out = {}
    for f in K.MODEL_FIELDS:
        if f in ('nb', 'nv', 'nq', 'ng', 'npair'):
            out[f] = np.concatenate([r[f] for r in rows]).astype(np.int32)
            continue
        shp = tuple(dims[s] if isinstance(s, str) else s for s in shapes[f])
        arr = np.zeros((len(rows),) + shp, dtype=rows[0][f].dtype)
        for i, r in enumerate(rows):
            src = r[f][0]
            sl = tuple(slice(0, n) for n in src.shape)
            arr[(i,) + sl] = src
        out[f] = np.ascontiguousarray(arr)
    return K.ModelArrays(**out)


def set_row(MA: K.ModelArrays, i: int, row: dict):
    """Overwrite model-table row i in place with a newly compiled row (topology change of the envs using it)."""
    for f in K.MODEL_FIELDS:
        dst = getattr(MA, f)
        if f in ('nb', 'nv', 'nq', 'ng', 'npair'):
            dst[i] = row[f][0]
            continue
        src = row[f][0]
        dst[i] = 0
        sl = tuple(slice(0, n) for n in src.shape)
        if any(n > m for n, m in zip(src.shape, dst.shape[1:])):
            raise ValueError(f'{f}: row {src.shape} exceeds the table {dst.shape[1:]}')
        dst[(i,) + sl] = src


# ---------------------------------------------------------------------------------------------------- numpy kinematics
def link_poses(comp: Compiled, q):
    """World (R, p) of every link (numpy reference)."""
    out = []
    for i, L in enumerate(comp.links):
        qa = comp.arrays['qadr'][0, i]
        if L.joint is None:
            out.append((quat2mat(q[qa + 3:qa + 7]), np.array(q[qa:qa + 3])))
            continue
        Rp, pp = out[L.parent] if L.parent >= 0 else (np.eye(3), np.zeros(3))
        Rj = Rp @ L.jrot
        o = pp + Rp @ L.jpos
        ax = np.asarray(L.joint.axis, float)
        if L.joint.kind == HINGE:
            out.append((Rj @ rot(ax, q[qa]), o))
        else:
            out.append((Rj, o + Rj @ ax * q[qa]))
    return out


def part_poses(comp: Compiled, q):
    lp = link_poses(comp, q)
    out = {}
    for i, L in enumerate(comp.links):
        R, p = lp[i]
        for (mn, pn, Rl, pl) in L.parts:
            out[(mn, pn)] = (R @ Rl, R @ pl + p)
    return out


def _subspace(comp: Compiled, q):
    """S [nv, 6] world-origin Plucker (numpy twin of kernel.fk)."""
    lp = link_poses(comp, q)
    S = np.zeros((comp.nv, 6))
    for i, L in enumerate(comp.links):
        va = comp.arrays['vadr'][0, i]
        R, p = lp[i]
        if L.joint is None:
            for k in range(3):
                S[va + k, 3 + k] = 1.0
                e = np.zeros(3)
                e[k] = 1
                S[va + 3 + k, :3] = e
                S[va + 3 + k, 3:] = np.cross(p, e)
        else:
            Rp, pp = lp[L.parent] if L.parent >= 0 else (np.eye(3), np.zeros(3))
            Rj = Rp @ L.jrot
            o = pp + Rp @ L.jpos
            ax = Rj @ np.asarray(L.joint.axis, float)
            if L.joint.kind == HINGE:
                S[va, :3] = ax
                S[va, 3:] = np.cross(o, ax)
            else:
                S[va, 3:] = ax
    return S, lp


def part_twists(comp: Compiled, q, v):
    """World-origin spatial velocity (w, v_O) of every part."""
    S, lp = _subspace(comp, q)
    anc = comp.arrays['anc'][0]
    db = comp.arrays['dof_body'][0]
    out = {}
    for i, L in enumerate(comp.links):
        V = np.zeros(6)
        for d in range(comp.nv):
            if anc[i, db[d]]:
                V += S[d] * v[d]
        for (mn, pn, _, _) in L.parts:
            out[(mn, pn)] = V
    return out


def transfer(old: Compiled, q_old, v_old, new: Compiled, asm_new: Assembly):
    """State of the new model: part poses kept (root links take their reference part's world pose), joint positions
    by name, velocities = argmin sum_parts |J_part v - V_part_old|^2 in each part's spatial inertia (momentum
    projection)."""
    pp = part_poses(old, q_old)
    tw = part_twists(old, q_old, v_old)
    jq = {L.jname: q_old[old.arrays['qadr'][0, i]] for i, L in enumerate(old.links) if L.joint is not None}
    q = new.q0.copy()
    for i, L in enumerate(new.links):
        qa = new.arrays['qadr'][0, i]
        if L.joint is None:
            mn, pn, Rl, pl = L.parts[0]
            R, p = pp[(mn, pn)]
            Rlink = R @ Rl.T
            q[qa:qa + 3] = p - Rlink @ pl
            q[qa + 3:qa + 7] = mat2quat(Rlink)
        else:
            q[qa] = jq.get(L.jname, q[qa])
    # velocity projection
    S, lp = _subspace(new, q)
    anc = new.arrays['anc'][0]
    db = new.arrays['dof_body'][0]
    H = np.zeros((new.nv, new.nv))
    b = np.zeros(new.nv)
    for i, L in enumerate(new.links):
        Rlk, plk = lp[i]
        cols = [d for d in range(new.nv) if anc[i, db[d]]]
        for (mn, pn, Rl, pl) in L.parts:
            part = asm_new.modules[mn].part(pn)
            R = Rlk @ Rl
            c = R @ np.asarray(part.com) + Rlk @ pl + plk
            Iw = R @ part.inertia @ R.T
            m = part.mass
            cx = np.array([[0, -c[2], c[1]], [c[2], 0, -c[0]], [-c[1], c[0], 0]])
            Is = np.zeros((6, 6))
            Is[:3, :3] = Iw + m * cx @ cx.T
            Is[:3, 3:] = m * cx
            Is[3:, :3] = m * cx.T
            Is[3:, 3:] = m * np.eye(3)
            Sc = S[cols]                                  # only the dofs on this part's path to the root
            H[np.ix_(cols, cols)] += Sc @ Is @ Sc.T
            b[cols] += Sc @ Is @ tw[(mn, pn)]
    v = np.linalg.solve(H + 1e-12 * np.eye(new.nv), b)
    return q, v
