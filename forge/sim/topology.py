"""Dynamic topology. Primary mechanism: edit the Morph, recompile, carry the state over by unit-id names.
Secondary: a pool of weld slots retargeted at runtime (loop closure, latch draw-in), and plain pre-allocation."""
from __future__ import annotations
import numpy as np
import mujoco
from .compile import Scene, Compiled, build
from .morph import Mate

FREE, HINGE, SLIDE = int(mujoco.mjtJoint.mjJNT_FREE), int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)
BALL = int(mujoco.mjtJoint.mjJNT_BALL)


def _tether(name):
    """'<uid>/tether<i>' for any of the four joints of a line-held part, else None."""
    base = name.split(':')[0]
    return base if '/tether' in base else None


def place_tether(m, d, name, pos, quat, vel=None):
    """Set the six relative coordinates of the line-held part whose ball joint is `name` so that its body sits at world
    (pos, quat); vel = (angular, linear) world velocity of its origin, None = at rest relative to its parent.
    The coordinates of everything above it in the tree must already be set."""
    jb = m.joint(name)
    b = int(m.jnt_bodyid[jb.id]); par = int(m.body_parentid[b])
    mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); mujoco.mj_comVel(m, d)
    Rp, pp = d.xmat[par].reshape(3, 3), d.xpos[par]
    q0 = np.zeros(4); mujoco.mju_mulQuat(q0, d.xquat[par], m.body_quat[b])
    R0 = np.zeros(9); mujoco.mju_quat2Mat(R0, q0); R0 = R0.reshape(3, 3)
    xyz = R0.T @ (np.asarray(pos, float) - (pp + Rp @ m.body_pos[b]))
    qc, qb = np.zeros(4), np.zeros(4)
    mujoco.mju_negQuat(qc, q0); mujoco.mju_mulQuat(qb, qc, np.asarray(quat, float))
    for a, v in zip('xyz', xyz):
        d.qpos[m.joint(f'{name}:{a}').qposadr[0]] = v
    d.qpos[jb.qposadr[0]:jb.qposadr[0] + 4] = qb / np.linalg.norm(qb)
    lin, ang = np.zeros(3), np.zeros(3)
    if vel is not None:
        vp = np.zeros(6)
        if par > 0:
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, par, vp, 0)        # [ang, lin] at the parent origin
        Rb = np.zeros(9); mujoco.mju_quat2Mat(Rb, np.asarray(quat, float)); Rb = Rb.reshape(3, 3)
        lin = R0.T @ (np.asarray(vel[1], float) - (vp[3:] + np.cross(vp[:3], np.asarray(pos, float) - pp)))
        ang = Rb.T @ (np.asarray(vel[0], float) - vp[:3])
    for a, v in zip('xyz', lin):
        d.qvel[m.joint(f'{name}:{a}').dofadr[0]] = v
    d.qvel[jb.dofadr[0]:jb.dofadr[0] + 3] = ang


def fresh(c: Compiled, d: mujoco.MjData) -> mujoco.MjData:
    """Copy of `d` whose derived quantities (body poses, velocities, tendon lengths) belong to its qpos / qvel.
    After mj_step they belong to the state BEFORE the step: reading body poses from such data set every free body
    back by one timestep at each recompile while joints and the clock moved on (found by the S3E audit test: a
    falling assembly lost g dt of speed and the energy books jumped at every topology change).  `d` is not touched;
    applied forces are not copied (they do not enter positions or velocities)."""
    m = c.model
    s = mujoco.MjData(m)
    s.time = d.time
    s.qpos[:], s.qvel[:], s.act[:], s.ctrl[:] = d.qpos, d.qvel, d.act, d.ctrl
    s.eq_active[:] = d.eq_active
    if m.nmocap:
        s.mocap_pos[:], s.mocap_quat[:] = d.mocap_pos, d.mocap_quat
    mujoco.mj_fwdPosition(m, s)
    mujoco.mj_fwdVelocity(m, s)
    return s


def transfer(old: Compiled, d0: mujoco.MjData, new: Compiled, consistent=False) -> mujoco.MjData:
    """New MjData continuing d0 on a recompiled model. Joints and actuator states go by name; every free joint in
    the new model takes the world pose and velocity its body had in the old one (so a detached subtree keeps
    moving, and a re-rooted assembly stays in place). A body that was free and is now mated is placed at its nominal
    mated pose: its pose error (<= dock tolerance) and relative velocity are discarded, see sim_spec 'latch'.
    Body poses and velocities are read from d0's derived arrays (xpos, cvel).  Straight after mj_step those belong to
    the state before the step, so free bodies are set back by one step while joints and the clock are not;
    consistent=True reads them from a forward-consistent copy instead (`fresh`).  The episode loop always does; the
    default is kept as it was because tests/sim/test_sim_core.py::test_detach_keeps_pose_and_velocity pins it."""
    m0, m1 = old.model, new.model
    applied = d0.xfrc_applied
    if consistent:
        d0 = fresh(old, d0)
    d1 = mujoco.MjData(m1)
    d1.time = d0.time
    sign0 = {n: s for n, s in old.joints.values()}
    sign1 = {n: s for n, s in new.joints.values()}
    tethers = []
    for j in range(m1.njnt):
        name = m1.joint(j).name
        qa, da = m1.jnt_qposadr[j], m1.jnt_dofadr[j]
        jt = int(m1.jnt_type[j])
        if _tether(name):                # a part on a winch line: placed from its world pose once the rest is set
            if jt == BALL:
                tethers.append((int(m1.jnt_bodyid[j]), name))
        elif jt == FREE:
            bname = m1.body(m1.jnt_bodyid[j]).name
            b0 = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, bname)
            if b0 < 0:
                continue
            d1.qpos[qa:qa + 3] = d0.xpos[b0]; d1.qpos[qa + 3:qa + 7] = d0.xquat[b0]
            v = np.zeros(6)
            # [ang, lin], world axes, AT THE BODY FRAME ORIGIN (XBODY): a free joint's linear velocity is that of the
            # frame origin.  mjOBJ_BODY reads the velocity of the centre of mass, which differs by w x (xipos - xpos):
            # every body of a freed, turning assembly whose root has its centre of mass off the frame origin got the
            # same wrong velocity added, at every recompile, and the kinetic energy jumped (SIM-D T1: up to +2.20 J)
            mujoco.mj_objectVelocity(m0, d0, mujoco.mjtObj.mjOBJ_XBODY, b0, v, 0)
            d1.qvel[da:da + 3] = v[3:]
            d1.qvel[da + 3:da + 6] = d0.xmat[b0].reshape(3, 3).T @ v[:3]
        elif jt == BALL:                 # passive ball joints (pad foot) are never re-rooted: copy as is
            j0 = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_JOINT, name)
            if j0 >= 0:
                d1.qpos[qa:qa + 4] = d0.qpos[m0.jnt_qposadr[j0]:m0.jnt_qposadr[j0] + 4]
                d1.qvel[da:da + 3] = d0.qvel[m0.jnt_dofadr[j0]:m0.jnt_dofadr[j0] + 3]
        elif jt in (HINGE, SLIDE):
            j0 = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_JOINT, name)
            if j0 < 0:
                continue
            s = sign0.get(name, 1.0) * sign1.get(name, 1.0)
            d1.qpos[qa] = s * d0.qpos[m0.jnt_qposadr[j0]]; d1.qvel[da] = s * d0.qvel[m0.jnt_dofadr[j0]]
    for b1, name in sorted(tethers):     # parents before children
        b0 = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, m1.body(b1).name)
        if b0 < 0:
            continue
        v = np.zeros(6)
        mujoco.mj_objectVelocity(m0, d0, mujoco.mjtObj.mjOBJ_XBODY, b0, v, 0)
        place_tether(m1, d1, name, d0.xpos[b0], d0.xquat[b0], (v[:3], v[3:]))
    for a in range(m1.nu):
        a0 = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_ACTUATOR, m1.actuator(a).name)
        if a0 < 0:
            continue
        d1.ctrl[a] = d0.ctrl[a0]
        n1, n0 = m1.actuator_actnum[a], m0.actuator_actnum[a0]
        if n1 and n1 == n0:
            d1.act[m1.actuator_actadr[a]:m1.actuator_actadr[a] + n1] = d0.act[m0.actuator_actadr[a0]:m0.actuator_actadr[a0] + n0]
    heat = old.heat(d0)              # winding temperature of every drive, powered or not, goes with the drive
    for key, (aid, sign, mode) in new.acts.items():
        if aid is not None and m1.actuator_actnum[aid] > 0 and key in heat:
            d1.act[m1.actuator_actadr[aid] + m1.actuator_actnum[aid] - 1] = heat[key]
    for i in range(m1.neq):          # active flags of named equalities
        e0 = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_EQUALITY, m1.equality(i).name) if m1.equality(i).name else -1
        if e0 >= 0:
            d1.eq_active[i] = d0.eq_active[e0]
    for b1 in range(1, m1.nbody):    # external wrenches stay on the bodies they act on
        b0 = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, m1.body(b1).name)
        if b0 >= 0:
            d1.xfrc_applied[b1] = applied[b0]
    # ... and the world row with them.  It moves nothing, but it is the other half of a pair wrench between a body
    # and the ground (a pad holding the floor, forge.sim.grasp): the hooks undo a carried wrench by body name, and a
    # world row left behind here came back as minus the wrench, for good (SIM-D, D0056 defect 1).
    d1.xfrc_applied[0] = applied[0]
    if new.scene.opts.merge_momentum:
        merge_velocity(m0, d0, m1, d1)
    mujoco.mj_forward(m1, d1)
    return d1


def merge_velocity(m0, d0, m1, d1):
    """SimOptions.merge_momentum: set d1.qvel to the perfectly inelastic continuation of the motion in d0.

    A latch that locks, like any mate made rigid, acts through internal forces: it cannot change the total linear or
    angular momentum of the bodies it joins; it removes their relative motion and the kinetic energy of that motion.
    The new velocity is therefore the one that minimises sum over bodies of the kinetic energy of (new body twist -
    old body twist) over the degrees of freedom of the new model:

        M1 qvel1 = sum_b  Jp_b' m_b v_b + Jr_b' I_b w_b  +  armature x (joint speed carried over by name)

    (v_b, w_b: old velocity of body b at its centre of mass; Jp_b, Jr_b: its Jacobians in the new model at the new
    pose).  Where the old motion is possible in the new model (no change, a break, a power cut) the result is the
    old motion.  Rigid translation and rotation of a free assembly are among its new degrees of freedom, so its
    total momentum is kept; the result is a projection, so the kinetic energy cannot rise.  A body the old model
    does not have keeps the velocity `transfer` gave it.  d1 has its positions and the name-carried velocities
    set; d0's derived arrays are read as transfer reads them."""
    nv = m1.nv
    if not nv:
        return
    mujoco.mj_forward(m1, d1)
    rhs = m1.dof_armature * d1.qvel
    jp, jr, v = np.zeros((3, nv)), np.zeros((3, nv)), np.zeros(6)
    for b1 in range(1, m1.nbody):
        mass = float(m1.body_mass[b1])
        if mass <= 0.0:
            continue
        b0 = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, m1.body(b1).name)
        if b0 >= 0:
            mujoco.mj_objectVelocity(m0, d0, mujoco.mjtObj.mjOBJ_BODY, b0, v, 0)      # [ang, lin] at the centre of mass, world axes
        else:
            mujoco.mj_objectVelocity(m1, d1, mujoco.mjtObj.mjOBJ_BODY, b1, v, 0)
        R = d1.ximat[b1].reshape(3, 3)
        mujoco.mj_jacBodyCom(m1, d1, jp, jr, b1)
        rhs += jp.T @ (mass * v[3:]) + jr.T @ (R @ (m1.body_inertia[b1] * (R.T @ v[:3])))
    x = np.zeros((1, nv))
    mujoco.mj_solveM(m1, d1, x, rhs.reshape(1, nv))
    d1.qvel[:] = x[0]


def root_pose(c: Compiled, d, uid):
    b = c.model.body(f'{uid}/p0').id
    return d.xpos[b].copy(), d.xquat[b].copy()


def retopo(c: Compiled, d, edit, off=None, consistent=False, ghost=None):
    """Apply `edit(morph)` to a copy of the morphology, recompile, transfer state. Returns (compiled, data).
    Free assemblies are re-posed from the live state, so `edit` only has to change units and mates.
    consistent=True: poses, velocities and line lengths are those of d's qpos / qvel (see `fresh`); False reads d's
    derived arrays as they stand, which is one step old when the last call on d was mj_step."""
    s = c.scene
    morph = s.morph.copy()
    edit(morph)
    d_live = d                       # transfer reads applied wrenches from the live data
    if consistent:
        d = fresh(c, d)              # poses, line lengths and velocities of the live state, not of the step before
    poses = {}
    for comp in morph.components():
        if any(u in s.fixed for u in comp):
            continue
        root = next((u for u in comp if u in s.poses), None) or next((u for u in comp if morph.units[u] == 'core'), comp[0])
        poses[root] = root_pose(c, d, root)
    off = s.off if off is None else frozenset(off)
    line0 = {u: c.line(d, u, k) for (u, k) in c.tendons if u in morph.units}      # winch lines keep their length
    # a torque-off drive has no actuator to hold its winding state: record it with the time, it cools from there
    heat = {k: (T, float(d.time)) for k, T in c.heat(d).items() if k[0] in off and k[0] in morph.units}
    gh = s.ghost if ghost is None else ghost       # pairs still overlapping after their mate went (Scene.ghost)
    s2 = Scene(morph, poses, s.fixed, s.env, s.opts, s.pool, s.candidates, s.cat, off, line0, heat,
               {u: v for u, v in s.mount.items() if u in morph.units},
               frozenset(p for p in gh if all(u in morph.units for u in p)))
    c2 = build(s2, overlaps='flag')     # a running body is not refused: undeclared overlaps are listed in c2.overlaps
    return c2, transfer(c, d_live, c2, consistent=consistent)


def set_power(c: Compiled, d, uid, on=False):
    """Torque-off (or back on) for every drive of unit `uid`: recompile without (with) its actuators, state kept.
    A torque-off J-L is a free hinge (catalogue v1 s3); a torque-off L-lin stays self-locked."""
    off = set(c.scene.off)
    (off.discard if on else off.add)(uid)
    return retopo(c, d, lambda m: None, off=off)


def dock_error(c: Compiled, d, a, pa, b, pb, roll=0):
    """(lateral [m], axial gap [m], angle [rad]) between port a and the mating frame of port b."""
    m = c.model
    s1, s2 = m.site(f'{a}:{pa}').id, m.site(f'{b}:{pb}~{roll}').id
    dp = d.site_xmat[s1].reshape(3, 3).T @ (d.site_xpos[s2] - d.site_xpos[s1])
    Rrel = d.site_xmat[s1].reshape(3, 3).T @ d.site_xmat[s2].reshape(3, 3)
    ang = float(np.arccos(np.clip((np.trace(Rrel) - 1) / 2, -1, 1)))
    return float(np.hypot(dp[1], dp[2])), float(dp[0]), ang


def best_roll(c: Compiled, d, a, pa, b, pb):
    """The face is four-fold symmetric: the roll (0..3) at which port b currently sits closest to port a."""
    return int(np.argmin([dock_error(c, d, a, pa, b, pb, k)[2] for k in range(4)]))


class WeldPool:
    """K weld slots compiled once (Scene.pool=K) and retargeted to any pair of port sites at runtime by rewriting
    eq_obj1id / eq_obj2id. Step cost grows with active slots only; no O(ports^2) pre-allocation."""

    def __init__(self, c: Compiled):
        self.c, self.m = c, c.model
        self.slots = [c.model.equality(f'pool|{i}').id for i in range(c.scene.pool)]
        self.used = {}

    def latch(self, d, a, pa, b, pb, roll=0):
        i = next(s for s in self.slots if s not in self.used.values())
        self.m.eq_obj1id[i] = self.m.site(f'{a}:{pa}').id
        self.m.eq_obj2id[i] = self.m.site(f'{b}:{pb}~{roll}').id
        d.eq_active[i] = 1
        self.used[Mate(a, pa, b, pb, roll).key()] = i
        return i

    def release(self, d, a, pa, b, pb):
        i = self.used.pop(Mate(a, pa, b, pb).key())
        self.m.eq_obj1id[i] = self.m.site('pool/s').id; self.m.eq_obj2id[i] = self.m.site('pool/t').id
        d.eq_active[i] = 0
        return i
