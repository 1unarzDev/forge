"""(c) parallel gripper lifts a box. Sweep grip force across the analytic friction-hold threshold
N* = m g / (2 mu) and report lift success + creep slip for several MuJoCo contact settings.

Run: nice -n 15 env OMP_NUM_THREADS=4 python bench_c_grip.py
"""
import json, os, time
import numpy as np
import mujoco

G, MU, M_BOX = 9.81, 1.0, 0.5
N_STAR = M_BOX * G / (2 * MU)


def xml(opt):
    return f"""
<mujoco>
  <option timestep="0.002" integrator="implicitfast" {opt}/>
  <default><geom friction="{MU} 0.005 0.0001"/></default>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 .1"/>
    <body name="box" pos="0 0 0.025"><freejoint/>
      <geom name="boxg" type="box" size="0.025 0.025 0.025" mass="{M_BOX}"/></body>
    <body name="hand" pos="0 0 0.10">
      <joint name="lift" type="slide" axis="0 0 1" damping="20"/>
      <geom type="box" size="0.03 0.08 0.01" mass="0.5" contype="0" conaffinity="0"/>
      <body name="fl" pos="0 0.045 -0.07">
        <joint name="fl" type="slide" axis="0 -1 0" range="-0.01 0.03" damping="5"/>
        <geom name="flg" type="box" size="0.02 0.005 0.03" mass="0.05"/></body>
      <body name="fr" pos="0 -0.045 -0.07">
        <joint name="fr" type="slide" axis="0 1 0" range="-0.01 0.03" damping="5"/>
        <geom name="frg" type="box" size="0.02 0.005 0.03" mass="0.05"/></body>
    </body>
  </worldbody>
  <actuator>
    <position name="lift" joint="lift" kp="5000" kv="200" forcerange="-100 100"/>
    <motor name="fl" joint="fl"/><motor name="fr" joint="fr"/>
  </actuator>
</mujoco>"""


def run(N, opt):
    m = mujoco.MjModel.from_xml_string(xml(opt))
    d = mujoco.MjData(m)
    box = m.body("box").id; hand = m.body("hand").id
    rel = {}
    n = int(5.0 / m.opt.timestep)
    t0 = time.perf_counter()
    for k in range(n):
        t = k * m.opt.timestep
        d.ctrl[1] = d.ctrl[2] = N if t > 0.3 else -1.0
        d.ctrl[0] = 0.15 * np.clip((t - 1.0) / 1.0, 0, 1)
        mujoco.mj_step(m, d)
        for tag, tt in (("t2.5", 2.5), ("t5", 5.0 - m.opt.timestep)):
            if abs(t - tt) < m.opt.timestep / 2:
                rel[tag] = d.xpos[box][2] - d.xpos[hand][2]
    wall = time.perf_counter() - t0
    lifted = d.xpos[box][2] > 0.10
    creep = (rel["t2.5"] - rel["t5"]) / 2.5 * 1e3 if lifted else float("nan")  # mm/s downward
    return dict(N=N, lifted=bool(lifted), box_z=float(d.xpos[box][2]), creep_mm_s=float(creep),
                steps_per_s=n / wall, ncon=int(d.ncon))


def main():
    print(f"analytic hold threshold N* = m g/(2 mu) = {N_STAR:.3f} N per finger")
    cfgs = {
        "default(pyramidal)": "",
        "elliptic": 'cone="elliptic"',
        "elliptic+impratio10": 'cone="elliptic" impratio="10"',
        "elliptic+impratio100": 'cone="elliptic" impratio="100"',
        "pyramidal+noslip5": 'noslip_iterations="5"',
    }
    res = {}
    for name, opt in cfgs.items():
        rows = [run(N, opt) for N in [1.5, 2.0, 2.3, 2.6, 3.0, 5.0, 10.0, 20.0]]
        res[name] = rows
        print(f"\n{name}")
        for r in rows:
            print(f"  N={r['N']:5.1f} ({r['N'] / N_STAR:4.2f} N*) lifted={r['lifted']!s:5} box_z={r['box_z']:.4f} "
                  f"creep={r['creep_mm_s']:8.4f} mm/s  {r['steps_per_s']:.0f} steps/s")
    json.dump(res, open(os.path.join(os.path.dirname(__file__), "out_c.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
