"""PyBullet comparison: true runtime constraint creation/removal (no pre-allocation), wrench readout for
a break rule, single-env throughput, static holding torque.

Run: nice -n 15 env OMP_NUM_THREADS=4 python bench_pybullet.py
"""
import json, os, time
import numpy as np
import pybullet as p

G = 9.81
res = {}
c = p.connect(p.DIRECT)
p.setGravity(0, 0, -G)
DT = 0.002
p.setTimeStep(DT)

# 6-link arm as a fixed-base multibody (all pitch joints for simplicity), links 0.12 m, 0.4 kg
n, L, m = 6, 0.12, 0.4
col = p.createCollisionShape(p.GEOM_CAPSULE, radius=0.025, height=L)
arm = p.createMultiBody(
    baseMass=0, basePosition=[0, 0, 0.5],
    linkMasses=[m] * n, linkCollisionShapeIndices=[col] * n, linkVisualShapeIndices=[-1] * n,
    linkPositions=[[0, 0, 0]] + [[0, 0, L]] * (n - 1), linkOrientations=[[0, 0, 0, 1]] * n,
    linkInertialFramePositions=[[0, 0, L / 2]] * n, linkInertialFrameOrientations=[[0, 0, 0, 1]] * n,
    linkParentIndices=list(range(n)), linkJointTypes=[p.JOINT_REVOLUTE] * n,
    linkJointAxis=[[0, 1, 0]] * n)
for j in range(n):
    p.changeDynamics(arm, j, linearDamping=0, angularDamping=0)
target = [np.pi / 2] + [0.0] * (n - 1)
for j in range(n):
    p.resetJointState(arm, j, target[j])


def hold(steps):
    for _ in range(steps):
        p.setJointMotorControlArray(arm, list(range(n)), p.POSITION_CONTROL, targetPositions=target,
                                    forces=[60] * n, positionGains=[0.3] * n, velocityGains=[1.0] * n)
        p.stepSimulation()


hold(1500)
tau = p.getJointState(arm, 0)[3]
analytic = sum(m * G * (i * L + L / 2) for i in range(n))
res["hold_torque"] = dict(sim=tau, analytic=analytic, rel_err=abs(abs(tau) - analytic) / analytic,
                          sag_mrad=1e3 * (p.getJointState(arm, 0)[0] - np.pi / 2))
print(f"static hold (all 6 links horizontal): sim {tau:.4f} vs analytic {analytic:.4f} N m "
      f"rel_err {res['hold_torque']['rel_err']:.2e} sag {res['hold_torque']['sag_mrad']:.3f} mrad")

# payload spawned at the EE; create a fixed constraint at runtime
ee = p.getLinkState(arm, n - 1)
ee_tip = np.array(p.multiplyTransforms(ee[4], ee[5], [0, 0, L + 0.03 + 0.04], [0, 0, 0, 1])[0])
for mass in [0.5, 2.5]:
    box = p.createMultiBody(mass, p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.04] * 3), basePosition=ee_tip.tolist())
    t0 = time.perf_counter_ns()
    cid = p.createConstraint(arm, n - 1, box, -1, p.JOINT_FIXED, [0, 0, 0], [0, 0, L + 0.03 + 0.04], [0, 0, 0])
    t_create = time.perf_counter_ns() - t0
    p.changeConstraint(cid, maxForce=500)
    hold(1500)
    st = p.getConstraintState(cid)
    F = float(np.linalg.norm(st[:3]))
    gap = float(np.linalg.norm(np.array(p.getBasePositionAndOrientation(box)[0]) - np.array(
        p.multiplyTransforms(*p.getLinkState(arm, n - 1)[4:6], [0, 0, L + 0.07], [0, 0, 0, 1])[0])))
    t0 = time.perf_counter_ns(); p.removeConstraint(cid); t_remove = time.perf_counter_ns() - t0
    z0 = p.getBasePositionAndOrientation(box)[0][2]
    hold(250)
    z1 = p.getBasePositionAndOrientation(box)[0][2]
    r = dict(mass=mass, create_us=t_create / 1e3, remove_us=t_remove / 1e3, constraint_state=[float(x) for x in st],
             F_norm=F, analytic_mg=mass * G, gap_mm=1e3 * gap, fell_after_remove_m=z0 - z1,
             arm_sag_mrad=1e3 * (p.getJointState(arm, 0)[0] - np.pi / 2))
    res[f"runtime_constraint_m{mass}"] = r
    print(f"runtime fixed constraint m={mass}: create {t_create / 1e3:.1f} us, remove {t_remove / 1e3:.1f} us, "
          f"|F|={F:.3f} N vs mg={mass * G:.3f}, gap {1e3 * gap:.3f} mm, dropped {z0 - z1:.3f} m after removal, "
          f"dof-state len={len(st)}")
    p.removeBody(box)

N = 20000
t0 = time.perf_counter()
for _ in range(N):
    p.stepSimulation()
w = time.perf_counter() - t0
res["single_env_steps_per_s"] = N / w
print(f"pybullet 1 env fixed 6-link arm: {N / w:,.0f} steps/s")
p.disconnect()
json.dump(res, open(os.path.join(os.path.dirname(__file__), "out_pybullet.json"), "w"), indent=1)
