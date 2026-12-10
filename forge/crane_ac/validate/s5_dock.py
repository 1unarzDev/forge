"""Scenario 5: self-docking.  B strafes toward A (wheels held) to mate B's y+ face with A's y- face, from lateral
(x) and yaw offsets inside and outside the acceptance zone (5 mm lateral, 6 mm axial, 5 deg).

Episode: B starts 30 mm short of contact and strafes at 20 mm/s through its own inverse kinematics (open loop: the
offsets are not corrected, as a blind final approach).  The DockLatch state machine (latch.py) captures inside the
zone, B's wheels go limp (coast) and the force-limited draw-in (35 N cap, 35 N/mm) pulls the faces together; the weld
closes when seated (0.5 mm, 0.5 deg for 50 ms).  CRANE then recompiles the two groups into one (load transfer, state
transferred by momentum projection); MuJoCo activates a weld equality at the mated relative pose.  Without capture,
B stops when the faces are 1 mm apart.  Both engines run the same state machine on their own state.
"""
from __future__ import annotations

import math
import time

import mujoco
import numpy as np

from forge.crane_ac import params as P
from forge.crane_ac.latch import ARMED, CAPTURED, SEATED, DockLatch, wrench_from_points
from forge.crane_ac.model import Assembly, Latch, compile_assembly, link_poses, mate_transform, mat2quat, part_poses, \
    part_twists, rot, transfer
from forge.crane_ac.modules import mbase
from forge.crane_ac.validate.common import Twin, fmt_rows, group_wheels, mecanum_ik

GAP0 = 0.030
T_RUN = 5.0
CASES = ((0.0, 0.0), (3.0, 0.0), (0.0, 3.0), (3.0, 3.0), (4.5, 4.5), (7.0, 0.0), (0.0, 7.0), (6.0, 6.0))


def make(dx_mm, dpsi_deg):
    asm = Assembly()
    asm.add(mbase('A', wheel_kv=P.WHEEL_KV_HOLD), pose=(np.eye(3), (0.0, 0.0, P.BASE_Z)))
    # B's pose such that its y+ port sits GAP0 short of A's y- port, offset by dx along the face and yawed
    ma = asm.modules['A']
    mb = mbase('B')
    Rab, pab = mate_transform(ma.ports['y-'], mb.ports['y+'])
    Ry = rot((0, 0, 1), math.radians(dpsi_deg))
    port_b = mb.ports['y+']
    # pose of B so that its port is at A's port + (dx, -GAP0) in world, rotated by dpsi about the port centre
    pA = np.asarray(ma.ports['y-'].pos) + np.array([0.0, 0.0, P.BASE_Z])
    target_port = pA + np.array([dx_mm * 1e-3, -GAP0, 0.0])
    RB = Ry @ Rab
    pB = target_port - RB @ np.asarray(port_b.pos)
    asm.add(mb, pose=(RB, pB))
    return asm


def port_frame_crane(comp, asm, q, mn, pn):
    prt = asm.modules[mn].ports[pn]
    R, p = part_poses(comp, q)[(mn, prt.part)]
    return R @ prt.rot, R @ np.asarray(prt.pos) + p


def port_frame_mj(mj, asm, mn, pn):
    prt = asm.modules[mn].ports[pn]
    bid = mj.body_of_part[(mn, prt.part)]
    R = mj.data.xmat[bid].reshape(3, 3)
    return R @ prt.rot, R @ np.asarray(prt.pos) + mj.data.xpos[bid]


def run_case(dx_mm, dpsi_deg, every=5):
    asm = make(dx_mm, dpsi_deg)
    tw = Twin(asm, weld_pairs=[('dock', 'A', 'chassis', 'B', 'chassis')])
    comp0 = tw.comp
    lb = comp0.link('B', 'chassis')
    la = comp0.link('A', 'chassis')
    m_b = P.MODULE_M
    lat = {'crane': DockLatch(m_b), 'mujoco': DockLatch(m_b)}
    stopped = {'crane': False, 'mujoco': False}
    welded = {'crane': False, 'mujoco': False}
    info = {'recompile_us': float('nan')}
    # B's strafe command in its own frame (+y toward A)
    wheels_b = [w for w in group_wheels(comp0, lb)]
    ik = mecanum_ik(comp0, wheels_b, 0.0, P.DOCK_APPROACH_V, 0.0)
    m, d = tw.mj.model, tw.mj.data
    eq = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, 'dock')
    Rab, pab = mate_transform(asm.modules['A'].ports['y-'], asm.modules['B'].ports['y+'])
    ba, bb = tw.mj.body_of_part[('A', 'chassis')], tw.mj.body_of_part[('B', 'chassis')]
    jacp = np.zeros((3, m.nv))
    agrp = tw.mj.actuator_group['B']
    cmd = {'crane': dict(ik), 'mujoco': dict(ik)}

    def hook(tw_, t, k):
        # ---- CRANE
        if not welded['crane']:
            comp = tw_.b.comps[tw_.b.midx[0]]
            q = tw_.b.q[0, :comp.nq]
            v = tw_.b.v[0, :comp.nv]
            Ra, pa = port_frame_crane(comp, asm, q, 'A', 'y-')
            Rb, pb = port_frame_crane(comp, asm, q, 'B', 'y+')
            tws = part_twists(comp, q, v)
            Va, Vb = tws[('A', 'chassis')], tws[('B', 'chassis')]
            fa = lambda x: Va[3:] + np.cross(Va[:3], x)
            fb = lambda x: Vb[3:] + np.cross(Vb[:3], x)
            L = lat['crane']
            forces = L.update(t, Ra, pa, Rb, pb, fa, fb)
            tw_.b.xfrc[0] = 0.0
            if L.state in (CAPTURED, SEATED):
                for i, w in cmd['crane'].items():
                    tw_.b.act_on[0, i] = 0                # B's wheels coast
                lp = link_poses(comp, q)
                for li_, sgn in ((lb, 1.0), (la, -1.0)):
                    R, p = lp[li_]
                    c = R @ comp.links[li_].com + p
                    F, T = wrench_from_points([(x, sgn * f) for x, f in forces], c)
                    tw_.b.xfrc[0, li_, :3] = F
                    tw_.b.xfrc[0, li_, 3:] = T
            elif not stopped['crane'] and L.errors(Ra, pa, Rb, pb)[0] < 0.001:
                stopped['crane'] = True
            if L.state == SEATED:
                welded['crane'] = True
                t0 = time.perf_counter()
                lt = Latch(('A', 'y-'), ('B', 'y+'), 'welded')
                asm.latches.append(lt)
                newc = compile_assembly(asm)
                asm.latches.remove(lt)                    # the shared assembly stays as built for MuJoCo's maps
                qn, vn = transfer(comp, q, v, newc, asm)
                info['recompile_us'] = (time.perf_counter() - t0) * 1e6
                tw_.b.recompile(0, newc, qn, vn)
        # ---- MuJoCo
        if not welded['mujoco']:
            Ra, pa = port_frame_mj(tw_.mj, asm, 'A', 'y-')
            Rb, pb = port_frame_mj(tw_.mj, asm, 'B', 'y+')

            def vel(body):
                def f(x):
                    mujoco.mj_jac(m, d, jacp, None, x, body)
                    return jacp @ d.qvel
                return f
            L = lat['mujoco']
            forces = L.update(t, Ra, pa, Rb, pb, vel(ba), vel(bb))
            d.xfrc_applied[:] = 0.0
            if L.state in (CAPTURED, SEATED):
                m.opt.disableactuator = 1 << agrp
                for body, sgn in ((bb, 1.0), (ba, -1.0)):
                    F, T = wrench_from_points([(x, sgn * f) for x, f in forces], d.xipos[body])
                    d.xfrc_applied[body, :3] = F
                    d.xfrc_applied[body, 3:] = T
            elif not stopped['mujoco'] and L.errors(Ra, pa, Rb, pb)[0] < 0.001:
                stopped['mujoco'] = True
            if L.state == SEATED:
                welded['mujoco'] = True
                d.xfrc_applied[:] = 0.0
                m.eq_data[eq, 3:6] = pab
                m.eq_data[eq, 6:10] = mat2quat(Rab)
                d.eq_active[eq] = 1
                m.opt.disableactuator = 0

    rec = run_masked(tw, T_RUN, ik, lat, stopped, hook, every)
    out = {}
    for e in ('crane', 'mujoco'):
        L = lat[e]
        out[e] = dict(state=L.state, t_capture=L.t_capture, t_seat=L.t_seat,
                      seat_time=(L.t_seat - L.t_capture) if L.t_seat is not None else float('nan'),
                      capture_err=getattr(L, 'capture_err', None))
    # final relative pose error between the two chassis (mated pose)
    qf = tw.b.q[0, :tw.b.comps[tw.b.midx[0]].nq]
    pp = part_poses(tw.b.comps[tw.b.midx[0]], qf)
    RA, pA = pp[('A', 'chassis')]
    RB, pB = pp[('B', 'chassis')]
    out['crane']['final_rel'] = (np.linalg.norm(RA.T @ (pB - pA) - pab),)
    RA_m, pA_m = d.xmat[ba].reshape(3, 3), d.xpos[ba]
    out['mujoco']['final_rel'] = (np.linalg.norm(RA_m.T @ (d.xpos[bb] - pA_m) - pab),)
    out['recompile_us'] = info['recompile_us']
    return out, rec


def run_masked(tw, T, ik, lat, stopped, hook, every):
    """Twin.run with per-engine command masks (each engine's B stops on its own capture / contact)."""
    n = int(round(T / tw.dt))
    m, d = tw.mj.model, tw.mj.data
    for k in range(n):
        t = tw.b.time
        hook(tw, t, k)
        comp = tw.b.comps[tw.b.midx[0]]
        row = np.zeros(tw.b.NB)
        if lat['crane'].state == ARMED and not stopped['crane']:
            for i, w in ik.items():
                row[i] = w
        tw.b.ctrl[0] = row
        tw.b.step(1)
        u = np.zeros(m.nu)
        if lat['mujoco'].state == ARMED and not stopped['mujoco']:
            for i, w in ik.items():
                u[tw.mj.ctrl_of_link[i]] = w
        d.ctrl[:] = u
        mujoco.mj_step(m, d)
    return None


def run():
    rows = []
    for dx, dpsi in CASES:
        out, _ = run_case(dx, dpsi)
        inside = dx <= P.TOL_LATERAL * 1e3 and dpsi <= math.degrees(P.TOL_ANGLE)
        lab = f's5 dock dx={dx:g}mm dpsi={dpsi:g}deg'
        oc = {e: {SEATED: 2, CAPTURED: 1, ARMED: 0}.get(out[e]['state'], -1) for e in ('crane', 'mujoco')}
        rows.append(dict(scenario=lab, metric='outcome', crane=oc['crane'], mujoco=oc['mujoco'], unit='code',
                         note=f"2 seated, 1 captured not seated, 0 no capture, -1 failed; start offsets "
                              f"{'inside' if inside else 'outside'} the zone"))
        rows.append(dict(scenario=lab, metric='time_to_seat', crane=1e3 * out['crane']['seat_time'],
                         mujoco=1e3 * out['mujoco']['seat_time'], unit='ms', note='capture -> weld'))
        ce = {e: out[e]['capture_err'] for e in ('crane', 'mujoco')}
        rows.append(dict(scenario=lab, metric='lateral_at_capture',
                         crane=1e3 * ce['crane'][1] if ce['crane'] else float('nan'),
                         mujoco=1e3 * ce['mujoco'][1] if ce['mujoco'] else float('nan'), unit='mm', note=''))
        rows.append(dict(scenario=lab, metric='final_rel_pos_err', crane=1e3 * out['crane']['final_rel'][0],
                         mujoco=1e3 * out['mujoco']['final_rel'][0], unit='mm',
                         note='B relative to A vs the nominal mated pose at the end'))
        if out['crane']['state'] == SEATED:
            rows.append(dict(scenario=lab, metric='merge_recompile', crane=out['recompile_us'], mujoco='', unit='us',
                             note='CRANE compile of the merged group + state transfer at the weld'))
    return rows


if __name__ == '__main__':
    print(fmt_rows(run()))
