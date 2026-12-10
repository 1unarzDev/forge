"""Catalogue-v2 modules for CRANE-AC and its MuJoCo twin: the self-mobile mecanum base (forge.spec.catalog_v2.BASES),
payload items, and the assemblies the capability checks use.

Everything mechanical is read from the catalogue: pitch (footprint side), wheel contact half-spacing wx / wy, wheel
radius and mass, base mass and CoM height, roller mu, rolling resistance c_rr, and each wheel's gearmotor line
(no-load speed w0, stall torque tau_s, continuous torque tau_c = cont_frac tau_s).  The few CRANE-side choices
(wheel width, armature, speed-loop gain, collision box) are in params.py (V2_*).

Wheel drive: each wheel's DC gearmotor sits on its line tau = tau_s (duty - w / w0), |tau| <= tau_s, with the
driver's speed loop duty = clip(w_ref / w0 + kp (w_ref - w), -1, 1).  A command of FULL saturates the duty at +1:
the motor then runs on the line itself (the analytic layer's assumption).
"""
from __future__ import annotations

import math

import numpy as np

from forge.crane_ac import params as P
from forge.crane_ac.model import (A_DCM, BOX, HINGE, MECANUM, Actuator, Assembly, Geom, Joint, Module, Part, Port,
                                  box_inertia, cyl_inertia, link_poses, mate_transform, rot)
from forge.crane_ac.modules import WHEELS, side_ports
from forge.spec.catalog_v2 import BASES

FULL = 1.0e3                                     # rad/s wheel command that saturates the duty at +1 (full voltage)
RY = lambda a: rot((0, 1, 0), a)


def box_z():
    z0, z1 = P.V2_BOX_Z
    return 0.5 * (z0 + z1), 0.5 * (z1 - z0)      # module origin height above the floor, chassis half-height


def vbase(name, key='Bm312', mu=None, crr=None, mass_scale=1.0, tau_scale=(1.0, 1.0, 1.0, 1.0)):
    """A catalogue-v2 base: chassis (frame, controller, pack, motors, faces) + four mecanum wheels on DC gearmotors.
    Module origin at the chassis box centre, x forward, z up; the deck (top face, port z+) at the catalogue height.
    Unit variance: mass_scale on every part's mass; tau_scale per wheel on the gearmotor's stall torque (the line's
    no-load speed kept); mu a number or one value per wheel (order of modules.WHEELS)."""
    b = BASES[key]
    p, r, mw, M = b.pitch, b.wheel.radius, b.wheel.mass * mass_scale, b.mass * mass_scale
    zc_box, hz = box_z()
    mc = M - 4 * mw
    zc = (b.com_z * M - r * 4 * mw) / mc - zc_box             # chassis CoM so the base's CoM is at com_z
    rec = P.BOX_RECESS
    chassis = Part('chassis', mc, (0.0, 0.0, zc), box_inertia(mc, (p, p, 2 * hz)),
                   [Geom(BOX, size=(p / 2 - rec, p / 2 - rec, hz), mu=P.MU_BOX, pairable=True, name='box')])
    parts = [chassis]
    m = b.motor
    for k, (wn, sx, sy, hand) in enumerate(WHEELS):
        act = Actuator(A_DCM, kp=P.V2_KP_DUTY, kv=m.w_nl, fmax=m.tau_stall * tau_scale[k])
        j = Joint(HINGE, (sx * b.wx, sy * b.wy, r - zc_box), (0, 1, 0), armature=P.V2_ARMATURE, act=act)
        mu_k = b.wheel.mu if mu is None else (mu[k] if np.ndim(mu) else mu)
        g = Geom(MECANUM, size=(r, hand, P.ROLLER_ANGLE_EFF), mu=mu_k, mu2=P.ROLLER_C,
                 name='tyre', width=P.V2_WHEEL_W, crr=b.wheel.c_rr if crr is None else crr)
        parts.append(Part(wn, mw, (0.0, 0.0, 0.0), cyl_inertia(mw, r, P.V2_WHEEL_W, 1), [g], parent='chassis',
                          joint=j))
    return Module(name, parts, side_ports('chassis', p / 2, p / 2, hz), kind='vbase')


def payload_module(name, mass, com, size=(0.2, 0.2, 0.1)):
    """A rigid payload (tote, mast-carried mass) as one part whose port z- is the mounting point; no collision."""
    part = Part('body', mass, tuple(com), box_inertia(mass, size), [])
    return Module(name, [part], {'z-': Port('body', (0.0, 0.0, 0.0), RY(np.pi / 2))}, kind='payload')


def add_payload(asm, base, mass, target, name='PL', size=(0.2, 0.2, 0.1)):
    """Latch a payload of `mass` on `base`'s deck with its CoM at `target` (in the base module frame)."""
    pa = asm.modules[base].ports['z+']
    tmp = payload_module(name, mass, (0, 0, 0), size)
    Rb, pb = mate_transform(pa, tmp.ports['z-'])
    com = Rb.T @ (np.asarray(target, float) - pb)
    asm.add(payload_module(name, mass, com, size))
    asm.latch(base, 'z+', name, 'z-')
    return asm


def row(n, key='Bm312', payload=0.0, z_item=0.1, mu=None, x0=0.0, crr=None, axis=0):
    """n bases latched in a row along x (axis 0) at pitch p, payload centred on the row's footprint with its CoM
    z_item above the deck (the analytic layer's Item(P, None, z_item))."""
    b = BASES[key]
    p = b.pitch
    zc_box, hz = box_z()
    asm = Assembly()
    for k in range(n):
        asm.add(vbase(f'B{k}', key, mu, crr), pose=(np.eye(3), (x0 + k * p, 0.0, zc_box)))
    for k in range(n - 1):
        asm.latch(f'B{k}', 'x+', f'B{k + 1}', 'x-')
    if payload > 0:
        j = (n - 1) // 2
        add_payload(asm, f'B{j}', payload, ((n - 1) * p / 2 - j * p, 0.0, hz + z_item))
    return asm


def wheel_links(comp):
    return [i for i, L in enumerate(comp.links) if L.joint is not None and L.joint.act is not None
            and L.joint.act.kind == A_DCM]


def wheel_geoms(comp):
    return [k for k, nm in enumerate(comp.geom_names) if nm.endswith('/tyre')]


def wheel_xy(comp, q):
    """World (x, y, z) of every wheel centre (order of wheel_geoms)."""
    lp = link_poses(comp, q)
    out = []
    for k in wheel_geoms(comp):
        b = comp.arrays['gbody'][0, k]
        R, p = lp[b]
        out.append(R @ comp.arrays['gpos'][0, k] + p)
    return np.array(out)


class ContinuousFlag:
    """Continuous-torque flag per wheel: mean |tau| over the last V2_CONT_WINDOW seconds against tau_cont."""

    def __init__(self, tau_cont, dt_rec, window=P.V2_CONT_WINDOW):
        self.tau_c = tau_cont
        self.k = max(1, int(round(window / dt_rec)))

    def __call__(self, act):
        """act [T, nwheel] actuator torques -> (max over wheels of the window-mean |tau|, flag)."""
        a = np.abs(np.asarray(act)[-self.k:]).mean(0)
        return float(a.max()), bool(a.max() > self.tau_c)
