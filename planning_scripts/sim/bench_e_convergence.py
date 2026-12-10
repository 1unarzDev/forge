"""(e) Analytic acceptance checks.
 e1 static holding torque of a horizontal 6-module arm vs sum(m g r), across timestep and integrator
 e2 actuator saturation flip: torque limit 0.9x / 1.1x of the required holding torque
 e3 timestep convergence of a free pendulum (angle at t=1 s vs a fine reference; energy drift)
 e4 tipping threshold of a base+boom vs analytic moment balance
 e5 DC-motor actuator torque-speed line (MuJoCo 4.x <dcmotor>) vs K V / R and V / K

Run: nice -n 15 env OMP_NUM_THREADS=4 python bench_e_convergence.py
"""
import json, os, sys
import numpy as np
import mujoco
sys.path.insert(0, os.path.dirname(__file__))
from scout_models import fixed_arm_scene, L_LINK, M_LINK, G

res = {}

# ---- e1: horizontal arm, shoulder pitch (joint 1) holds everything outboard of it
n = 6
# joint1 is at height L above mount; links 1..5 lie horizontal; link i COM at (i-1)*L + L/2 from joint 1
analytic = sum(M_LINK * G * ((i - 1) * L_LINK + L_LINK / 2) for i in range(1, n))
print(f"e1 analytic shoulder holding torque = {analytic:.6f} N m")
res["e1_analytic"] = analytic
rows = []
for integ in ["Euler", "implicitfast", "RK4"]:
    for dt in [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02]:
        m = mujoco.MjModel.from_xml_string(fixed_arm_scene(dt=dt, integrator=integ, floor=False))
        d = mujoco.MjData(m)
        q = np.array([0, np.pi / 2, 0, 0, 0, 0.0])
        d.qpos[:] = q; d.ctrl[:] = q
        for _ in range(int(3.0 / dt)):
            mujoco.mj_step(m, d)
        ok = bool(np.isfinite(d.qpos).all())
        tau = float(d.actuator_force[1]) if ok else float("nan")
        rows.append(dict(integ=integ, dt=dt, tau=tau, rel_err=abs(abs(tau) - analytic) / analytic if ok else None,
                         sag_mrad=1e3 * float(d.qpos[1] - np.pi / 2) if ok else None, finite=ok))
        print(f"  {integ:12s} dt={dt * 1e3:5.2f} ms tau={tau:9.5f} rel_err={rows[-1]['rel_err']} sag={rows[-1]['sag_mrad']} mrad")
res["e1"] = rows

# ---- e2: saturation flip
rows = []
for frac in [0.8, 0.95, 1.05, 1.2]:
    m = mujoco.MjModel.from_xml_string(fixed_arm_scene(tau_max=frac * analytic, floor=False))
    d = mujoco.MjData(m)
    q = np.array([0, np.pi / 2, 0, 0, 0, 0.0]); d.qpos[:] = q; d.ctrl[:] = q
    for _ in range(1500):
        mujoco.mj_step(m, d)
    rows.append(dict(limit_frac=frac, drop_rad=float(d.qpos[1] - np.pi / 2), holds=bool(abs(d.qpos[1] - np.pi / 2) < 0.05)))
    print(f"e2 torque limit {frac:.2f}x required: drop={rows[-1]['drop_rad']:.4f} rad holds={rows[-1]['holds']}")
res["e2"] = rows

# ---- e3: free pendulum convergence
PEND = """<mujoco><option timestep="{dt}" integrator="{integ}"><flag energy="enable"/></option>
<worldbody><body pos="0 0 1"><joint type="hinge" axis="0 1 0"/>
<geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.02" mass="1"/></body></worldbody></mujoco>"""


def pend(dt, integ, T=1.0):
    m = mujoco.MjModel.from_xml_string(PEND.format(dt=dt, integ=integ))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d); e0 = d.energy.sum()
    for _ in range(int(round(T / dt))):
        mujoco.mj_step(m, d)
    return float(d.qpos[0]), float(d.energy.sum() - e0)


ref, _ = pend(2e-5, "RK4")
rows = []
for integ in ["Euler", "implicitfast", "RK4"]:
    for dt in [0.0005, 0.001, 0.002, 0.005, 0.01]:
        q, de = pend(dt, integ)
        rows.append(dict(integ=integ, dt=dt, angle_err_rad=abs(q - ref), energy_drift_J=de))
        print(f"e3 {integ:12s} dt={dt * 1e3:5.2f} ms angle_err@1s={abs(q - ref):.3e} rad  dE={de:+.3e} J")
res["e3"] = rows

# ---- e4: tipping. Base box mass M half-length a; rigid boom puts point mass mp at x=R. Tips about the
# front edge x=a when mp (R - a) > M a.
M, a, R = 8.0, 0.2, 0.6
mp_star = M * a / (R - a)
rows = []
for frac in [0.90, 0.97, 1.03, 1.10]:
    mp = frac * mp_star
    x = f"""<mujoco><option timestep="0.002" integrator="implicitfast"/>
    <worldbody><geom type="plane" size="3 3 .1" friction="1"/>
    <body pos="0 0 0.05"><freejoint/>
      <geom type="box" size="{a} 0.15 0.05" mass="{M}"/>
      <geom type="sphere" pos="{R} 0 0.3" size="0.03" mass="{mp}" contype="0" conaffinity="0"/>
    </body></worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(x); d = mujoco.MjData(m)
    for _ in range(1500):
        mujoco.mj_step(m, d)
    zb = d.xmat[1].reshape(3, 3)[:, 2]
    tilt = float(np.degrees(np.arccos(np.clip(zb[2], -1, 1))))
    rows.append(dict(frac=frac, tilt_deg=tilt, tipped=bool(tilt > 5)))
    print(f"e4 payload {frac:.2f}x tipping mass ({mp:.3f} kg): tilt after 3 s = {tilt:.2f} deg tipped={tilt > 5}")
res["e4"] = dict(mp_star=mp_star, rows=rows)

# ---- e5: dcmotor torque-speed
try:
    K, Rm, V = 0.5, 2.0, 12.0
    x = f"""<mujoco><option timestep="0.001" gravity="0 0 0"/>
    <worldbody><body><joint name="j" type="hinge" axis="0 0 1" damping="{{damp}}"/>
    <geom type="cylinder" size="0.1 0.02" mass="1"/></body></worldbody>
    <actuator><dcmotor name="m" joint="j" motorconst="{K}" resistance="{Rm}"/></actuator></mujoco>"""
    rows = []
    for damp in [0.0, 0.05, 0.2, 1.0]:
        m = mujoco.MjModel.from_xml_string(x.format(damp=damp)); d = mujoco.MjData(m)
        d.ctrl[0] = V
        mujoco.mj_forward(m, d)
        stall = float(d.actuator_force[0])
        for _ in range(20000):
            mujoco.mj_step(m, d)
        w = float(d.qvel[0]); tau = float(d.actuator_force[0])
        w_an = (K * V / Rm) / (damp + K * K / Rm)   # steady state: K(V-Kw)/R = damp*w
        rows.append(dict(damp=damp, stall=stall, stall_analytic=K * V / Rm, w=w, w_analytic=w_an, tau=tau,
                         tau_line=K * (V - K * w) / Rm))
        print(f"e5 damp={damp}: stall={stall:.4f} (KV/R={K * V / Rm:.4f})  w_ss={w:.4f} (analytic {w_an:.4f})  "
              f"tau_ss={tau:.4f} (line {K * (V - K * w) / Rm:.4f})")
    res["e5"] = rows
except Exception as e:
    res["e5"] = dict(error=repr(e)[:400]); print("e5 FAILED", repr(e)[:400])

json.dump(res, open(os.path.join(os.path.dirname(__file__), "out_e.json"), "w"), indent=1, default=float)
