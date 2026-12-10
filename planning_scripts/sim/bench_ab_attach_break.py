"""(a) 6-module arm on a wheeled base docks to a second assembly mid-episode via a pre-allocated
weld (eq_active toggle); (b) same with a connector-break rule on the weld wrench.
Also measures the alternative: MjSpec edit + recompile with state carry-over.

Run: nice -n 15 env OMP_NUM_THREADS=4 python bench_ab_attach_break.py
"""
import json, os, sys, time
import numpy as np
import mujoco
sys.path.insert(0, os.path.dirname(__file__))
from scout_models import wheeled_arm_scene, Q_HOVER, Q_DOCK, G

DT = 0.002
T_DRIVE0, T_DRIVE1, T_LOWER, T_ATTACH, T_LIFT, T_BACK0, T_BACK1, T_END = 1.0, 2.5, 2.8, 4.3, 4.8, 6.3, 7.8, 8.5
V_WHEEL = 0.1 / 0.06  # rad/s for 0.1 m/s


def ctrl_at(t, attached_lift=True):
    u = np.zeros(10)
    if T_DRIVE0 <= t < T_DRIVE1:
        u[:4] = V_WHEEL
    if T_BACK0 <= t < T_BACK1:
        u[:4] = -V_WHEEL
    if t < T_LOWER:
        q = Q_HOVER
    elif t < T_ATTACH:
        a = min(1.0, (t - T_LOWER) / 1.0)
        q = (1 - a) * Q_HOVER + a * Q_DOCK
    elif t < T_LIFT:
        q = Q_DOCK
    else:
        a = min(1.0, (t - T_LIFT) / 1.0)
        q = (1 - a) * Q_DOCK + a * Q_HOVER
    u[4:] = q
    return u


def weld_wrench(m, d, eq_id):
    """World-frame force [N] and torque [N m] carried by an active weld (from efc rows)."""
    rows = np.where((d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id == eq_id))[0]
    if len(rows) < 6:
        return np.zeros(3), np.zeros(3)
    f = d.efc_force[rows]
    return f[:3].copy(), f[3:6].copy()


def run(b_mass, dry=False, b_pos=None, b_quat=(1, 0, 0, 0), ped_h=0.0, misalign=(0.003, 0.002, 0.0),
        break_F=None, break_T=None, break_hold=5, weld_solref="0.02 1", tol=0.015, log=False):
    xml = wheeled_arm_scene(b_mass=b_mass, b_pos=b_pos, b_site_quat=b_quat, with_b=not dry,
                            dt=DT, weld_solref=weld_solref, ped_h=ped_h)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    ee = m.site("aee").id
    out = dict(b_mass=b_mass, attached=False, broke=False)
    if dry:
        d.qpos[7 + 4:7 + 4 + 6] = Q_HOVER
    else:
        d.qpos[7 + 4:7 + 4 + 6] = Q_HOVER
        eq = m.equality("dock").id
        bs = m.site("bconn").id
        bid = m.body("B").id
    over = 0
    peakF = peakT = 0.0
    trace = []
    n = int(T_END / DT)
    t_wall = time.perf_counter()
    for k in range(n):
        t = k * DT
        d.ctrl[:] = ctrl_at(t)
        if not dry and not out["attached"] and not out["broke"] and t >= T_ATTACH:
            dist = float(np.linalg.norm(d.site_xpos[ee] - d.site_xpos[bs]))
            out["dock_dist_mm"] = 1e3 * dist
            if dist < tol:
                t0 = time.perf_counter_ns()
                d.eq_active[eq] = 1
                out["toggle_ns"] = time.perf_counter_ns() - t0
                out["attached"] = True
                out["t_attach"] = t
                out["nefc_before"] = int(d.nefc)
            else:
                out["dock_fail"] = True
                break
        mujoco.mj_step(m, d)
        if dry:
            if abs(t - T_ATTACH) < DT / 2:
                out["ee_pos"] = d.site_xpos[ee].copy()
                out["ee_mat"] = d.site_xmat[ee].copy()
            continue
        if out["attached"] and not out["broke"]:
            F, Tq = weld_wrench(m, d, eq)
            fn, tn = float(np.linalg.norm(F)), float(np.linalg.norm(Tq))
            if t - out["t_attach"] < 0.05:
                out["transient_peak_F"] = max(out.get("transient_peak_F", 0), fn)
                out["transient_peak_T"] = max(out.get("transient_peak_T", 0), tn)
            else:
                peakF, peakT = max(peakF, fn), max(peakT, tn)
            if abs(t - (T_LIFT + 1.4)) < DT / 2:  # static hold in the air, before driving back
                out["hold_F_N"] = fn
                out["hold_Fz_N"] = float(F[2])
                out["hold_T_Nm"] = tn
                out["hold_analytic_mg"] = b_mass * G
                out["hold_site_gap_mm"] = 1e3 * float(np.linalg.norm(d.site_xpos[ee] - d.site_xpos[bs]))
                out["hold_B_z"] = float(d.xpos[bid][2])
                out["root_torque_sensor"] = [float(x) for x in d.sensordata[3:6]]
            if break_F is not None:
                over = over + 1 if (fn > break_F or tn > break_T) else 0
                if over >= break_hold:
                    d.eq_active[eq] = 0
                    out.update(broke=True, t_break=t, F_at_break=fn, T_at_break=tn)
        if log and k % 50 == 0:
            trace.append((t, float(d.xpos[bid][2])))
    out["wall_s"] = time.perf_counter() - t_wall
    out["steps_per_s"] = n / out["wall_s"]
    if not dry:
        out["peak_F_after_transient"] = peakF
        out["peak_T_after_transient"] = peakT
        out["B_z_final"] = float(d.xpos[bid][2])
        out["B_z_start"] = float(b_pos[2])
        # tilt of base: angle between base z and world z
        zb = d.xmat[m.body("base").id].reshape(3, 3)[:, 2]
        out["base_tilt_deg"] = float(np.degrees(np.arccos(np.clip(zb[2], -1, 1))))
        out["warnings"] = int(sum(w.number for w in d.warning))
        out["nan"] = bool(np.isnan(d.qpos).any())
    return out, m, d


def mat2quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R)
    return q


def main():
    res = {}
    dry, _, _ = run(0.5, dry=True)
    ee_pos, ee_quat = dry["ee_pos"], mat2quat(dry["ee_mat"])
    print("dry-run EE pose at dock time:", ee_pos, ee_quat)
    mis = np.array([0.003, 0.002, 0.0])
    b_pos = ee_pos + mis - np.array([0, 0, 0.04])
    ped_h = b_pos[2] - 0.04
    assert ped_h > 0.005, ped_h
    print("pedestal height", ped_h)
    common = dict(b_pos=b_pos, b_quat=ee_quat, ped_h=ped_h)

    # (a) attach + lift + carry
    for solref in ["0.02 1", "0.005 1"]:
        o, m, d = run(0.5, weld_solref=solref, **common)
        res[f"a_attach_solref_{solref.split()[0]}"] = o
        print("(a)", solref, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()}))

    # (b) break rule: limits F=15 N, T=2 N m, must be exceeded 5 consecutive steps (10 ms)
    for bm in [0.5, 1.0, 2.5]:
        o, m, d = run(bm, break_F=15.0, break_T=2.0, **common)
        res[f"b_break_mass_{bm}"] = o
        print("(b) m=", bm, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()}))
    # (b') naive rule without the persistence filter, to expose activation-transient false breaks
    o, m, d = run(0.5, break_F=15.0, break_T=2.0, break_hold=1, **common)
    res["b_break_nofilter_mass_0.5"] = o
    print("(b') nofilter m=0.5", o["broke"], o.get("t_break"), o.get("F_at_break"), o.get("transient_peak_F"))

    # headless render of the held pose (agent inspection path)
    try:
        os.environ.setdefault("MUJOCO_GL", "egl")
        o, m, d = run(0.5, **common)
        r = mujoco.Renderer(m, 480, 640)
        r.update_scene(d, camera="side")
        img = r.render()
        r.close()
        res["render"] = dict(ok=True, shape=list(img.shape), mean=float(img.mean()))
        try:
            import struct, zlib
            def png(path, a):
                h, w, _ = a.shape
                raw = b"".join(b"\x00" + a[i].tobytes() for i in range(h))
                def ch(t, dta):
                    c = struct.pack(">I", len(dta)) + t + dta
                    return c + struct.pack(">I", zlib.crc32(t + dta) & 0xffffffff)
                open(path, "wb").write(b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                                       + ch(b"IDAT", zlib.compress(raw)) + ch(b"IEND", b""))
            png(os.path.join(os.path.dirname(__file__), "out_attach_final.png"), img)
        except Exception as e:
            print("png write failed", e)
    except Exception as e:
        res["render"] = dict(ok=False, err=repr(e)[:300])
    print("render:", res["render"])

    # recompile path: MjSpec edit (delete free B, add B rigidly under the EE link) + recompile keeping state
    xml = wheeled_arm_scene(b_mass=0.5, b_pos=b_pos, b_site_quat=ee_quat, ped_h=ped_h, dt=DT)
    t0 = time.perf_counter(); spec = mujoco.MjSpec.from_string(xml); m = spec.compile(); t_compile = time.perf_counter() - t0
    d = mujoco.MjData(m)
    d.qpos[11:17] = Q_HOVER
    for _ in range(500):
        mujoco.mj_step(m, d)
    q_before = d.qpos[11:17].copy(); nq0, nv0, nb0 = m.nq, m.nv, m.nbody
    rec = dict(compile_from_xml_ms=1e3 * t_compile, nq_before=nq0, nv_before=nv0)
    try:
        t0 = time.perf_counter()
        for e in list(spec.equalities):
            spec.delete(e)
        spec.delete(spec.body("B"))
        ee_body = spec.body("a5")
        nb = ee_body.add_body(name="B_fused", pos=[0, 0, 0.12 + 0.026 + 0.04])
        nb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.04, 0.04, 0.04], mass=0.5)
        m2, d2 = spec.recompile(m, d)
        rec["edit_recompile_ms"] = 1e3 * (time.perf_counter() - t0)
        rec.update(nq_after=m2.nq, nv_after=m2.nv,
                   arm_q_carried_max_err=float(np.abs(d2.qpos[11:17] - q_before).max()))
        for _ in range(500):
            mujoco.mj_step(m2, d2)
        rec["stable_after"] = bool(np.isfinite(d2.qpos).all())
        # repeat timing
        ts = []
        for i in range(20):
            t0 = time.perf_counter(); spec.recompile(m2, d2); ts.append(time.perf_counter() - t0)
        rec["recompile_only_ms_median"] = 1e3 * float(np.median(ts))
    except Exception as e:
        rec["error"] = repr(e)[:400]
    res["recompile_path"] = rec
    print("recompile path:", rec)

    json.dump(res, open(os.path.join(os.path.dirname(__file__), "out_ab.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
