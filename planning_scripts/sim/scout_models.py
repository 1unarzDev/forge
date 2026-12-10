"""Shared MJCF generators for the forge sim scouting pass (P6).

Everything here is throwaway scouting code: one generator, parameterised by a tiny
"module list", so the benchmarks exercise the same shape of pipeline the real study
would use (spec -> MJCF -> engine).
"""
import numpy as np

G = 9.81
# default arm: axis per module, in the module's own frame (link runs along +z)
ARM_AXES = ["0 0 1", "0 1 0", "0 1 0", "0 0 1", "0 1 0", "0 0 1"]
L_LINK = 0.12
M_LINK = 0.40
R_LINK = 0.025
EE_CLEAR = R_LINK + 0.001  # connector face sits just past the capsule end


def arm_xml(axes=ARM_AXES, L=L_LINK, m=M_LINK, kp=2000.0, kv=100.0, tau_max=40.0,
            prefix="a", lengths=None, masses=None):
    """Nested-body arm, returns (body_xml, actuator_xml, sensor_xml)."""
    n = len(axes)
    lengths = lengths or [L] * n
    masses = masses or [m] * n
    body_open, body_close, act = "", "", ""
    for i, ax in enumerate(axes):
        z = 0.0 if i == 0 else lengths[i - 1]
        Li = lengths[i]
        body_open += (
            f'<body name="{prefix}{i}" pos="0 0 {z}">'
            f'<joint name="{prefix}j{i}" type="hinge" axis="{ax}" armature="0.01" damping="0.5"/>'
            f'<geom name="{prefix}g{i}" type="capsule" fromto="0 0 0 0 0 {Li}" size="{R_LINK}" mass="{masses[i]}" rgba=".3 .5 .8 1"/>'
        )
        if i == n - 1:
            body_open += f'<site name="{prefix}ee" pos="0 0 {Li + EE_CLEAR}" size="0.01" rgba="1 0 0 1"/>'
        body_close += "</body>"
        act += (f'<position name="{prefix}act{i}" joint="{prefix}j{i}" kp="{kp}" kv="{kv}" '
                f'forcerange="{-tau_max} {tau_max}"/>')
    return body_open + body_close, act


def wheeled_arm_scene(b_mass=0.5, b_pos=None, b_site_quat=(1, 0, 0, 0), with_b=True,
                      dt=0.002, weld_solref="0.02 1", integrator="implicitfast",
                      axes=ARM_AXES, lengths=None, masses=None, ped_h=0.0, extra_opt=""):
    """4-wheel base + N-module arm (assembly A) and a free payload module B with a connector site.

    A site-to-site weld 'dock' exists from compile time but is inactive (pre-allocated constraint).
    """
    arm_body, arm_act = arm_xml(axes=axes, lengths=lengths, masses=masses)
    wheels, wact = "", ""
    for k, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
        wheels += (
            f'<body name="w{k}" pos="{0.15 * sx} {0.17 * sy} -0.02">'
            f'<joint name="wj{k}" type="hinge" axis="0 1 0" damping="0.05"/>'
            f'<geom type="cylinder" fromto="0 -0.015 0 0 0.015 0" size="0.06" mass="0.3" friction="1.0 0.005 0.0001" rgba=".1 .1 .1 1"/>'
            f'</body>')
        wact += f'<velocity name="wact{k}" joint="wj{k}" kv="5" forcerange="-3 3"/>'
    b_xml, eq_xml, ped = "", "", ""
    if with_b:
        bx, by, bz = b_pos
        q = " ".join(f"{v:.9f}" for v in b_site_quat)
        b_xml = (
            f'<body name="B" pos="{bx:.6f} {by:.6f} {bz:.6f}"><freejoint name="Bfree"/>'
            f'<geom name="Bg" type="box" size="0.04 0.04 0.04" mass="{b_mass}" rgba=".9 .6 .1 1"/>'
            f'<site name="bconn" pos="0 0 0.04" quat="{q}" size="0.01" rgba="0 1 0 1"/></body>')
        eq_xml = (f'<equality><weld name="dock" site1="aee" site2="bconn" active="false" '
                  f'solref="{weld_solref}"/></equality>')
        if ped_h > 1e-4:
            ped = (f'<geom name="ped" type="box" pos="{bx:.6f} {by:.6f} {ped_h / 2:.6f}" '
                   f'size="0.06 0.06 {ped_h / 2:.6f}" rgba=".5 .5 .5 1"/>')
    return f"""
<mujoco model="forge_scout_wheeled_arm">
  <option timestep="{dt}" integrator="{integrator}" {extra_opt}/>
  <visual><global offwidth="640" offheight="480"/></visual>
  <worldbody>
    <light pos="0 0 3"/>
    <geom name="floor" type="plane" size="5 5 .1" friction="1.0 0.005 0.0001" rgba=".8 .8 .8 1"/>
    {ped}
    <camera name="side" pos="0.3 -1.4 0.5" xyaxes="1 0 0 0 0.3 1"/>
    <body name="base" pos="0 0 0.08">
      <freejoint name="basefree"/>
      <geom name="baseg" type="box" size="0.2 0.14 0.04" mass="8" rgba=".4 .4 .4 1"/>
      {wheels}
      <body name="mount" pos="0.1 0 0.04">
        <site name="armroot" pos="0 0 0"/>
        {arm_body}
      </body>
    </body>
    {b_xml}
  </worldbody>
  <actuator>{wact}{arm_act}</actuator>
  {eq_xml}
  <sensor>
    <force name="root_f" site="armroot"/><torque name="root_t" site="armroot"/>
  </sensor>
</mujoco>"""


def fixed_arm_scene(axes=ARM_AXES, lengths=None, masses=None, dt=0.002, integrator="implicitfast",
                    kp=2000.0, kv=100.0, tau_max=40.0, floor=True):
    arm_body, arm_act = arm_xml(axes=axes, lengths=lengths, masses=masses, kp=kp, kv=kv, tau_max=tau_max)
    fl = '<geom name="floor" type="plane" size="5 5 .1"/>' if floor else ""
    return f"""
<mujoco model="forge_scout_fixed_arm">
  <option timestep="{dt}" integrator="{integrator}"/>
  <worldbody>{fl}
    <body name="mount" pos="0 0 0.5">{arm_body}</body>
  </worldbody>
  <actuator>{arm_act}</actuator>
</mujoco>"""


# joint targets (rad) for the 6-module arm
Q_HOVER = np.array([0.0, 0.25, 1.0, 0.0, 1.54, 0.0])   # EE high, roughly pointing down-forward
Q_DOCK = np.array([0.0, 0.42, 1.0, 0.0, 1.54, 0.0])    # EE pointing straight down in front of base
