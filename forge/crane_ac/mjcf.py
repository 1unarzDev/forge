"""MuJoCo reference models built from the same compiled assembly (self-contained MJCF, no forge.sim dependency).

    mj = build(comp, asm)               # MJ: model, data, name maps
    mj.ctrl_of_link[i]                  # actuator index of CRANE link i's joint
    mj.qadr_of_link[i]                  # qpos address of link i's joint (free roots: 7 coordinates)

Each part is its own MuJoCo body (rigid parts of one group are nested jointless bodies, so a force/torque sensor at a
latch face reads the face load, as in forge/sim on branch sim-fix, sim_spec section 4).  Inertials are given
explicitly (mass, CoM, full inertia) so both engines see identical mass properties.

The mecanum wheel is modelled with explicit passive rollers: ROLLER_N ellipsoids on hinges along their axes (45 deg
to the axle), arranged so that the envelope is the wheel circle (ripple < 0.1 mm for 9 rollers of 12 mm radius and
34 mm semi-axis, computed by sampling the lowest point of every roller over one roller pitch).  MuJoCo's contact
frame tangents are world-aligned (checked: box, sphere, ellipsoid and cylinder on a plane all give t1 = world y), so
anisotropic friction cannot represent rollers; the explicit roller is MuJoCo's faithful form of the mechanism.

Collision filtering: the floor collides with robot geoms (contype 1 / conaffinity 1 on the floor, contype 0 /
conaffinity 1 on robot geoms); robot-robot contact only through explicit <pair>s (the box-box pairs CRANE has).
Friction: the floor's coefficient is 0, MuJoCo takes the max of the two geoms, so each robot geom's mu is the pair's.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from forge.crane_ac import params as P
from forge.crane_ac.model import (A_DCM, A_MOTOR, A_POS, A_VEL, BOX, HINGE, MECANUM, SLIDE, SPHERE, Assembly, Compiled,
                                  mat2quat, rot)


def _f(x):
    return ' '.join(f'{float(v):.10g}' for v in np.ravel(x))


def roller_layout(r=P.WHEEL_R, n=P.ROLLER_N, rho=P.ROLLER_R, a=P.ROLLER_A, hand=1, angle=P.ROLLER_ANGLE):
    """[(centre, axis)] of the rollers in the wheel frame (axle = y); the bottom roller's axis is
    cos(angle) y + hand sin(angle) x, the CRANE mecanum convention (roller axis at the contact)."""
    out = []
    for j in range(n):
        Ry = rot((0, 1, 0), 2 * np.pi * j / n)
        c = Ry @ np.array([0.0, 0.0, -(r - rho)])
        ax = Ry @ np.array([hand * np.sin(angle), np.cos(angle), 0.0])
        out.append((c, ax))
    return out


@dataclass
class MJ:
    model: mujoco.MjModel
    data: mujoco.MjData
    xml: str
    ctrl_of_link: dict
    qadr_of_link: dict
    dadr_of_link: dict
    body_of_part: dict
    wheel_geoms: dict = field(default_factory=dict)    # CRANE geom index -> [MuJoCo geom ids] (rollers)
    geom_of_cgeom: dict = field(default_factory=dict)   # CRANE geom index -> MuJoCo geom id (non-mecanum)
    sensors: dict = field(default_factory=dict)         # name -> (force adr, torque adr)
    actuator_group: dict = field(default_factory=dict)  # module -> actuator group


def build(comp: Compiled, asm: Assembly, dt=P.DT, gravity=(0, 0, -P.G), sensor_ports=(), extra_xml='',
          weld_pairs=(), roller_n=P.ROLLER_N, solref=P.MJ_SOLREF, solimp=P.MJ_SOLIMP, floor=True, terrain_xml=''):
    """sensor_ports: [(module, port)] -> a site + force/torque sensors in that port frame (the part must not be
    its link's reference part for the reading to be a face load).  weld_pairs: [(name, module, part, module, part)]
    inactive weld equalities between two parts (docking reference)."""
    mods = list(asm.modules)
    agroup = {mn: min(i + 1, 30) for i, mn in enumerate(mods)}
    L = []
    L.append('<mujoco model="crane_ac_reference">')
    L.append(f'<option timestep="{dt}" integrator="{P.MJ_INTEGRATOR}" cone="{P.MJ_CONE}" '
             f'impratio="{P.MJ_IMPRATIO}" gravity="{_f(gravity)}"/>')
    L.append('<compiler angle="radian" inertiafromgeom="false" autolimits="true"/>')
    L.append('<size memory="64M"/>')
    L.append(f'<default><geom contype="0" conaffinity="1" solref="{_f(solref)}" solimp="{_f(solimp)}" '
             f'condim="3"/></default>')
    L.append('<worldbody>')
    if floor:
        L.append('<geom name="floor" type="plane" size="0 0 0.05" contype="1" conaffinity="1" friction="0 0 0"/>')
    if terrain_xml:
        L.append(terrain_xml)
    sites = {(mn, asm.modules[mn].ports[pn].part): [] for (mn, pn) in sensor_ports}
    for (mn, pn) in sensor_ports:
        sites[(mn, asm.modules[mn].ports[pn].part)].append(pn)
    children_of_part = {}
    for i, lk in enumerate(comp.links):
        if lk.parent_part is not None:
            children_of_part.setdefault(lk.parent_part, []).append(i)
    pred = comp.pred or {}
    wheel_geom_names = {}
    geom_names = {}

    def emit_part(li, mn, pn, R_rel, p_rel, joint_xml, depth):
        lk = comp.links[li]
        part = asm.modules[mn].part(pn)
        ind = '  ' * depth
        L.append(f'{ind}<body name="{mn}/{pn}" pos="{_f(p_rel)}" quat="{_f(mat2quat(R_rel))}">')
        if joint_xml:
            L.append(ind + '  ' + joint_xml)
        # inertial: the part's own mass properties; for a mecanum wheel subtract the rollers
        m, com, I = part.mass, np.asarray(part.com, float), np.asarray(part.inertia, float)
        mec = [g for g in part.geoms if g.kind == MECANUM]
        if mec:
            g = mec[0]
            lay = roller_layout(r=g.size[0], n=roller_n, hand=int(g.size[1]), angle=P.ROLLER_ANGLE)
            mr = P.ROLLER_M
            Ir = np.zeros((3, 3))
            for (c, ax) in lay:
                c = np.asarray(g.pos) + g.rot @ c
                Ir += mr * (np.dot(c, c) * np.eye(3) - np.outer(c, c))
                Ir += mr * P.ROLLER_R ** 2 * 0.4 * np.eye(3)     # small solid-sphere-like self inertia
            m = m - mr * len(lay)
            I = I - Ir
        L.append(f'{ind}  <inertial pos="{_f(com)}" mass="{m:.10g}" fullinertia="{_f([I[0,0], I[1,1], I[2,2], I[0,1], I[0,2], I[1,2]])}"/>')
        for g in part.geoms:
            gname = f'{mn}/{pn}/{g.name}'
            ct = '' if g.ground else ' conaffinity="0"'
            if g.kind == BOX:
                L.append(f'{ind}  <geom name="{gname}" type="box" size="{_f(g.size)}" pos="{_f(g.pos)}" '
                         f'quat="{_f(mat2quat(g.rot))}" friction="{g.mu} 0.005 0.0001" mass="0"{ct}/>')
                geom_names[gname] = gname
            elif g.kind == SPHERE:
                L.append(f'{ind}  <geom name="{gname}" type="sphere" size="{g.size[0]}" pos="{_f(g.pos)}" '
                         f'friction="{g.mu} 0.005 0.0001" mass="0"{ct}/>')
                geom_names[gname] = gname
            elif g.kind == MECANUM:
                lay = roller_layout(r=g.size[0], n=roller_n, hand=int(g.size[1]), angle=P.ROLLER_ANGLE)
                wheel_geom_names[gname] = []
                for j, (c, ax) in enumerate(lay):
                    c = np.asarray(g.pos) + g.rot @ c
                    ax = g.rot @ ax
                    rn = f'{gname}/r{j}'
                    Is = P.ROLLER_M * P.ROLLER_R ** 2 * 0.4
                    L.append(f'{ind}  <body name="{rn}" pos="{_f(c)}">')
                    L.append(f'{ind}    <joint name="{rn}" type="hinge" axis="{_f(ax)}" damping="{P.ROLLER_DAMP}" '
                             f'armature="1e-6"/>')
                    L.append(f'{ind}    <inertial pos="0 0 0" mass="{P.ROLLER_M}" diaginertia="{Is} {Is} {Is}"/>')
                    L.append(f'{ind}    <geom name="{rn}" type="ellipsoid" size="{P.ROLLER_R} {P.ROLLER_R} '
                             f'{P.ROLLER_A}" zaxis="{_f(ax)}" friction="{g.mu} 0.005 0.0001" mass="0"{ct}/>')
                    L.append(f'{ind}  </body>')
                    wheel_geom_names[gname].append(rn)
        for pn_port in sites.get((mn, pn), []):
            port = asm.modules[mn].ports[pn_port]
            L.append(f'{ind}  <site name="{mn}:{pn_port}" pos="{_f(port.pos)}" quat="{_f(mat2quat(port.rot))}" '
                     f'size="0.005"/>')
        # rigid children (parts of the same link hanging from this part)
        for (mn2, pn2, R2, p2) in lk.parts:
            if pred.get((mn2, pn2)) == (mn, pn):
                # pose of part 2 relative to this part
                Rl, pl = next((R_, p_) for (a, b, R_, p_) in lk.parts if (a, b) == (mn, pn))
                emit_part(li, mn2, pn2, Rl.T @ R2, Rl.T @ (p2 - pl), '', depth + 1)
        # child links hanging from this part
        for ci in children_of_part.get((mn, pn), []):
            ck = comp.links[ci]
            Rl, pl = next((R_, p_) for (a, b, R_, p_) in lk.parts if (a, b) == (mn, pn))
            Rrel = Rl.T @ ck.jrot
            prel = Rl.T @ (ck.jpos - pl)
            j = ck.joint
            jt = 'hinge' if j.kind == HINGE else 'slide'
            rng = f' range="{j.lo} {j.hi}"' if j.limited else ''
            jx = (f'<joint name="{ck.jname}" type="{jt}" axis="{_f(j.axis)}" damping="{j.damping}" '
                  f'armature="{j.armature}"{rng} solreflimit="0.005 1"/>')
            mn3, pn3 = ck.parts[0][0], ck.parts[0][1]
            emit_part(ci, mn3, pn3, Rrel, prel, jx, depth + 1)
        L.append(f'{ind}</body>')

    for i, lk in enumerate(comp.links):
        if lk.joint is not None:
            continue
        mn, pn = lk.parts[0][0], lk.parts[0][1]
        R, p = asm.poses[mn]
        emit_part(i, mn, pn, R, p, f'<freejoint name="{lk.jname}"/>', 1)
    L.append('</worldbody>')
    # contact pairs (box-box)
    if comp.pairs:
        L.append('<contact>')
        for (a, b, mu) in comp.pairs:
            L.append(f'<pair geom1="{comp.geom_names[a]}" geom2="{comp.geom_names[b]}" condim="3" '
                     f'friction="{mu} {mu} 0.005 0.0001 0.0001"/>')
        L.append('</contact>')
    if weld_pairs:
        L.append('<equality>')
        for (nm, m1, p1, m2, p2) in weld_pairs:
            L.append(f'<weld name="{nm}" body1="{m1}/{p1}" body2="{m2}/{p2}" active="false" '
                     f'solref="{_f(P.MJ_WELD_SOLREF)}"/>')
        L.append('</equality>')
    # actuators
    acts = []
    L.append('<actuator>')
    for i, lk in enumerate(comp.links):
        j = lk.joint
        if j is None or j.act is None:
            continue
        a = j.act
        grp = agroup[lk.parts[0][0]]
        if a.kind == A_VEL:
            L.append(f'<velocity name="act:{lk.jname}" joint="{lk.jname}" kv="{a.kv}" forcerange="{-a.fmax} {a.fmax}" '
                     f'group="{grp}"/>')
        elif a.kind == A_POS:
            L.append(f'<position name="act:{lk.jname}" joint="{lk.jname}" kp="{a.kp}" kv="{a.kv}" '
                     f'forcerange="{-a.fmax} {a.fmax}" group="{grp}"/>')
        elif a.kind == A_DCM:
            # DC gearmotor line: force = tau_s * duty - (tau_s / w0) * w, |force| <= tau_s; the duty (ctrl) comes
            # from the driver's speed loop, evaluated by the caller each step (validate.common.Twin.mj_ctrl)
            L.append(f'<general name="act:{lk.jname}" joint="{lk.jname}" gaintype="fixed" gainprm="{a.fmax}" '
                     f'biastype="affine" biasprm="0 0 {-a.fmax / a.kv:.10g}" ctrlrange="-1 1" '
                     f'forcerange="{-a.fmax} {a.fmax}" group="{grp}"/>')
        else:
            L.append(f'<motor name="act:{lk.jname}" joint="{lk.jname}" forcerange="{-a.fmax} {a.fmax}" '
                     f'group="{grp}"/>')
        acts.append(i)
    L.append('</actuator>')
    if sensor_ports:
        L.append('<sensor>')
        for (mn, pn) in sensor_ports:
            L.append(f'<force name="F|{mn}:{pn}" site="{mn}:{pn}"/><torque name="T|{mn}:{pn}" site="{mn}:{pn}"/>')
        L.append('</sensor>')
    L.append(extra_xml)
    L.append('</mujoco>')
    xml = '\n'.join(L)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    ctrl_of_link = {i: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f'act:{comp.links[i].jname}')
                    for i in acts}
    qadr, dadr = {}, {}
    for i, lk in enumerate(comp.links):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, lk.jname)
        qadr[i] = int(model.jnt_qposadr[jid])
        dadr[i] = int(model.jnt_dofadr[jid])
    body_of_part = {(mn, pn): mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'{mn}/{pn}')
                    for lk in comp.links for (mn, pn, _, _) in lk.parts}
    wg = {comp.geom_index[n]: [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, r) for r in rs]
          for n, rs in wheel_geom_names.items()}
    gg = {comp.geom_index[n]: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in geom_names}
    sens = {}
    for (mn, pn) in sensor_ports:
        fs = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, f'F|{mn}:{pn}')
        ts = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, f'T|{mn}:{pn}')
        sens[(mn, pn)] = (int(model.sensor_adr[fs]), int(model.sensor_adr[ts]))
    mj = MJ(model, data, xml, ctrl_of_link, qadr, dadr, body_of_part, wg, gg, sens, agroup)
    set_state_from_crane(mj, comp, comp.q0)
    return mj


def gap_terrain_xml(x0, x1, half=20.0, depth=0.5, mu=0.0):
    """Ground with a trench x0 < x < x1: two boxes whose tops are at z = 0 (replaces the floor plane)."""
    out = []
    for nm, lo, hi in (('ground_a', x0 - 2 * half, x0), ('ground_b', x1, x1 + 2 * half)):
        c, h = 0.5 * (lo + hi), 0.5 * (hi - lo)
        out.append(f'<geom name="{nm}" type="box" size="{h:.10g} {half} {depth / 2}" pos="{c:.10g} 0 {-depth / 2}" '
                   f'contype="1" conaffinity="1" friction="{mu} 0 0"/>')
    return '\n'.join(out)


def set_state_from_crane(mj: MJ, comp: Compiled, q, v=None):
    d = mj.data
    mujoco.mj_resetData(mj.model, d)
    for i, lk in enumerate(comp.links):
        qa = comp.arrays['qadr'][0, i]
        if lk.joint is None:
            d.qpos[mj.qadr_of_link[i]:mj.qadr_of_link[i] + 7] = q[qa:qa + 7]
        else:
            d.qpos[mj.qadr_of_link[i]] = q[qa]
    mujoco.mj_forward(mj.model, d)


def crane_q(mj: MJ, comp: Compiled, qpos=None):
    """MuJoCo qpos -> CRANE q layout (rollers dropped)."""
    qpos = mj.data.qpos if qpos is None else qpos
    q = np.zeros(comp.nq)
    for i, lk in enumerate(comp.links):
        qa = comp.arrays['qadr'][0, i]
        if lk.joint is None:
            q[qa:qa + 7] = qpos[mj.qadr_of_link[i]:mj.qadr_of_link[i] + 7]
        else:
            q[qa] = qpos[mj.qadr_of_link[i]]
    return q


def wheel_normal_forces(mj: MJ, ngeom):
    """Normal force per CRANE geom index (mecanum: summed over its rollers; others: the geom), floor contacts and
    pairs alike."""
    m, d = mj.model, mj.data
    out = np.zeros(ngeom)
    owner = {}
    for cg, ids in mj.wheel_geoms.items():
        for gid in ids:
            owner[gid] = cg
    for cg, gid in mj.geom_of_cgeom.items():
        owner[gid] = cg
    f6 = np.zeros(6)
    for k in range(d.ncon):
        c = d.contact[k]
        mujoco.mj_contactForce(m, d, k, f6)
        for gid in (c.geom1, c.geom2):
            if gid in owner:
                out[owner[gid]] += f6[0]
    return out
