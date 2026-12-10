"""Module builders used by the validation scenarios: M-base (4-mecanum base), L-lin lifter, 2-joint arm.

All numbers come from forge.crane_ac.params.  Module frames follow the catalogue: origin at the geometric centre,
ports with x pointing out.  The M-base frame has z up and x forward; its chassis centre sits on the 100 mm datum.
"""
from __future__ import annotations

import numpy as np

from forge.crane_ac import params as P
from forge.crane_ac.model import (A_POS, A_VEL, BOX, HINGE, MECANUM, SLIDE, Actuator, Geom, Joint, Module, Part,
                                  Port, _combine, box_inertia, cyl_inertia, rot)

RZ = lambda a: rot((0, 0, 1), a)
RY = lambda a: rot((0, 1, 0), a)

# wheel name, x sign, y sign, roller handedness: X pattern seen at the contact (rank-3 inverse kinematics)
WHEELS = (('w_fl', 1, 1, -1), ('w_fr', 1, -1, 1), ('w_rl', -1, 1, 1), ('w_rr', -1, -1, -1))


def side_ports(part, hx, hy, hz):
    return {'x+': Port(part, (hx, 0, 0), np.eye(3)), 'x-': Port(part, (-hx, 0, 0), RZ(np.pi)),
            'y+': Port(part, (0, hy, 0), RZ(np.pi / 2)), 'y-': Port(part, (0, -hy, 0), RZ(-np.pi / 2)),
            'z+': Port(part, (0, 0, hz), RY(-np.pi / 2)), 'z-': Port(part, (0, 0, -hz), RY(np.pi / 2))}


def mbase(name, mu=P.MU_DRY, wheel_kv=P.WHEEL_KV):
    """The M-base module: chassis part + four mecanum wheel parts on velocity-servoed hinges."""
    hx, hy, hz = P.BASE_L / 2, P.BASE_W / 2, P.BASE_H / 2
    r = P.BOX_RECESS
    chassis = Part('chassis', P.BASE_M, (0.0, 0.0, 0.0), box_inertia(P.BASE_M, (P.BASE_L, P.BASE_W, P.BASE_H)),
                   [Geom(BOX, size=(hx - r, hy - r, hz - r), mu=P.MU_BOX, pairable=True, name='box')])
    parts = [chassis]
    zc = P.WHEEL_R - P.BASE_Z                        # wheel centre relative to the chassis centre
    for wn, sx, sy, hand in WHEELS:
        act = Actuator(A_VEL, kv=wheel_kv, fmax=P.WHEEL_STALL)
        j = Joint(HINGE, (sx * P.WHEEL_X, sy * P.WHEEL_Y, zc), (0, 1, 0), damping=P.WHEEL_DAMP,
                  armature=P.WHEEL_ARMATURE, act=act)
        g = Geom(MECANUM, size=(P.WHEEL_R, hand, P.ROLLER_ANGLE_EFF), mu=mu, mu2=P.ROLLER_C, name='tyre',
                 width=P.WHEEL_W)
        parts.append(Part(wn, P.WHEEL_M, (0.0, 0.0, 0.0), cyl_inertia(P.WHEEL_M, P.WHEEL_R, P.WHEEL_W, 1), [g],
                          parent='chassis', joint=j))
    return Module(name, parts, side_ports('chassis', hx, hy, hz), kind='mbase')


def wheel_positions(module_name='m'):
    """[(name, x, y, handedness)] in the M-base frame."""
    return [(wn, sx * P.WHEEL_X, sy * P.WHEEL_Y, h) for wn, sx, sy, h in WHEELS]


def lifter(name, q0=0.0):
    """L-lin as a vertical lifter: body part (port x-) and rod part on a slide along x (port x+)."""
    L = P.LIN_LEN
    s = P.LIN_SEC
    body = Part('body', P.LIN_BODY_M, (P.LIN_BODY_COM, 0, 0), box_inertia(P.LIN_BODY_M, (L, s, s)),
                [Geom(BOX, size=(L / 2, s / 2, s / 2), mu=P.MU_BOX, ground=True, name='box')])
    act = Actuator(A_VEL, kv=P.LIN_KV, fmax=P.LIN_F)
    j = Joint(SLIDE, (0, 0, 0), (1, 0, 0), lo=0.0, hi=P.LIN_STROKE, limited=True, act=act, q0=q0)
    rod = Part('rod', P.LIN_ROD_M, (P.LIN_ROD_COM, 0, 0), box_inertia(P.LIN_ROD_M, (0.2, 0.02, 0.02)), [],
               parent='body', joint=j)
    ports = {'x-': Port('body', (-L / 2, 0, 0), RZ(np.pi)), 'x+': Port('rod', (L / 2, 0, 0), np.eye(3))}
    return Module(name, [body, rod], ports, kind='lin')


# arm geometry along the module x axis (catalogue lattice): J-H 0.2 m (axis at its centre), B300, J-L 0.1 m cube
# (axis at its centre), B100, gripper 0.15 m holding the payload
ARM_L1 = P.JH_LEN / 2 + 0.300 + 0.050          # shoulder axis -> elbow axis: 0.45 m
ARM_L2 = 0.050 + 0.100 + 0.110                  # elbow axis -> payload centre: 0.26 m (payload 0.11 m into the gripper)


def arm2(name, payload=P.PAYLOAD_M, q_sh=0.0, q_el=0.0):
    """2-joint pitch arm: J-H16 shoulder, B300, J-L elbow, B100, gripper + payload (lumped, rigidly held)."""
    I3 = np.eye(3)
    jh, jl = P.JH_M, P.JL_M
    # proximal J-H half, centred 0.05 m below the shoulder axis
    sh = Part('sh', jh / 2, (-0.05, 0, 0), box_inertia(jh / 2, (0.1, 0.1, 0.1)),
              [Geom(BOX, size=(0.05, 0.05, 0.05), pos=(-0.05, 0, 0), mu=P.MU_BOX, ground=True, name='box')])
    l1_items = [(jh / 2, (0.05, 0, 0), box_inertia(jh / 2, (0.1, 0.1, 0.1)), I3, np.zeros(3)),
                (P.B300_M, (0.25, 0, 0), box_inertia(P.B300_M, (0.3, 0.04, 0.04)), I3, np.zeros(3)),
                (jl / 2, (0.425, 0, 0), box_inertia(jl / 2, (0.05, 0.1, 0.1)), I3, np.zeros(3))]
    m1, c1, I1 = _combine(l1_items)
    l1 = Part('l1', m1, tuple(c1), I1, [], parent='sh',
              joint=Joint(HINGE, (0, 0, 0), (0, 1, 0), damping=P.ARM_DAMP, armature=P.ARM_ARMATURE,
                          act=Actuator(A_POS, kp=P.ARM_KP[0], kv=P.ARM_KV[0], fmax=P.JH_PEAK), q0=q_sh))
    l2_items = [(jl / 2, (0.025, 0, 0), box_inertia(jl / 2, (0.05, 0.1, 0.1)), I3, np.zeros(3)),
                (P.B100_M, (0.10, 0, 0), box_inertia(P.B100_M, (0.1, 0.04, 0.04)), I3, np.zeros(3)),
                (P.GRIP_M, (0.21, 0, 0), box_inertia(P.GRIP_M, (0.15, 0.1, 0.1)), I3, np.zeros(3))]
    if payload > 0:
        l2_items.append((payload, (ARM_L2, 0, 0), box_inertia(payload, (0.08, 0.08, 0.08)), I3, np.zeros(3)))
    m2, c2, I2 = _combine(l2_items)
    l2 = Part('l2', m2, tuple(c2), I2, [], parent='l1',
              joint=Joint(HINGE, (ARM_L1, 0, 0), (0, 1, 0), damping=P.ARM_DAMP, armature=P.ARM_ARMATURE,
                          act=Actuator(A_POS, kp=P.ARM_KP[1], kv=P.ARM_KV[1], fmax=P.JL_PEAK), q0=q_el))
    ports = {'x-': Port('sh', (-0.1, 0, 0), RZ(np.pi))}
    return Module(name, [sh, l1, l2], ports, kind='arm2')
