"""(d) steps/s: single env, batched homogeneous, batched heterogeneous.
 sections (argv): cpu | warp | mjx      (run separately so one failure does not hide the others)

Run: nice -n 15 env OMP_NUM_THREADS=4 python bench_d_throughput.py cpu
"""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import mujoco
sys.path.insert(0, os.path.dirname(__file__))
from scout_models import wheeled_arm_scene, fixed_arm_scene, Q_HOVER, Q_DOCK, ARM_AXES
import bench_ab_attach_break as ab

HERE = os.path.dirname(__file__)
NTHREAD = 4


def docked_scene():
    """The (a) scene advanced on CPU to the docking instant; returns model, data, xml."""
    dry, _, _ = ab.run(0.5, dry=True)
    q = ab.mat2quat(dry["ee_mat"])
    b_pos = dry["ee_pos"] + np.array([0.003, 0.002, 0.0]) - np.array([0, 0, 0.04])
    xml = wheeled_arm_scene(b_mass=0.5, b_pos=b_pos, b_site_quat=q, ped_h=b_pos[2] - 0.04, dt=ab.DT)
    m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m)
    d.qpos[11:17] = Q_HOVER
    for k in range(int(ab.T_ATTACH / ab.DT)):
        d.ctrl[:] = ab.ctrl_at(k * ab.DT)
        mujoco.mj_step(m, d)
    return m, d, xml


def morph(rng, n):
    axes = [ARM_AXES[i % 6] for i in range(n)]
    lengths = [float(rng.uniform(0.08, 0.18)) for _ in range(n)]
    masses = [float(rng.uniform(0.2, 0.6)) for _ in range(n)]
    return axes, lengths, masses


def cpu():
    res = {}
    m, d, xml = docked_scene()
    # single env, single thread, scene (a) while lifting (contacts + active weld)
    d.eq_active[0] = 1
    N = 20000
    d.ctrl[4:] = Q_HOVER
    t0 = time.perf_counter(); mujoco.mj_step(m, d, nstep=N); w = time.perf_counter() - t0
    res["single_env_scene_a_steps_per_s"] = N / w
    res["scene_a_nv"] = m.nv; res["scene_a_nefc_end"] = int(d.nefc)
    print(f"CPU 1 env 1 thread scene(a) nv={m.nv}: {N / w:,.0f} steps/s  ({N / w * m.opt.timestep:.0f}x realtime)")

    # homogeneous batch, 4 threads, mujoco.rollout
    from mujoco import rollout
    for nbatch in [16, 64, 256]:
        nstep = 1000
        datas = [mujoco.MjData(m) for _ in range(NTHREAD)]
        s0 = np.zeros((nbatch, mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_FULLPHYSICS)))
        mujoco.mj_getState(m, d, s0[0], mujoco.mjtState.mjSTATE_FULLPHYSICS); s0[:] = s0[0]
        ctrl = np.tile(d.ctrl, (nbatch, 1, 1))
        t0 = time.perf_counter()
        rollout.rollout(m, datas, s0, ctrl, nstep=nstep)
        w = time.perf_counter() - t0
        res[f"rollout_homog_b{nbatch}_steps_per_s"] = nbatch * nstep / w
        print(f"CPU rollout homogeneous batch={nbatch} threads={NTHREAD}: {nbatch * nstep / w:,.0f} steps/s")

    # same topology, different parameters per env (link masses) through rollout's model list
    try:
        models = []
        rng = np.random.default_rng(0)
        for i in range(64):
            mi = mujoco.MjModel.from_xml_string(xml)
            mi.body_mass[:] *= rng.uniform(0.7, 1.3, mi.nbody)
            mujoco.mj_setConst(mi, mujoco.MjData(mi))
            models.append(mi)
        t0 = time.perf_counter()
        rollout.rollout(models, datas, s0[:64], ctrl[:64], nstep=1000)
        w = time.perf_counter() - t0
        res["rollout_param_hetero_b64_steps_per_s"] = 64 * 1000 / w
        print(f"CPU rollout same-topology/different-params batch=64: {64 * 1000 / w:,.0f} steps/s")
    except Exception as e:
        res["rollout_param_hetero_error"] = repr(e)[:300]; print("rollout param-hetero FAILED", repr(e)[:300])

    # truly heterogeneous morphologies (3..8 modules) -> rollout refuses; thread pool over mj_step works
    rng = np.random.default_rng(1)
    hm = []
    t0 = time.perf_counter()
    for i in range(64):
        axes, lengths, masses = morph(rng, 3 + i % 6)
        hm.append(mujoco.MjModel.from_xml_string(wheeled_arm_scene(with_b=False, axes=axes, lengths=lengths, masses=masses)))
    res["hetero_compile_ms_per_model"] = 1e3 * (time.perf_counter() - t0) / 64
    print(f"compile 64 distinct morphologies: {res['hetero_compile_ms_per_model']:.2f} ms/model, nv range "
          f"{min(x.nv for x in hm)}..{max(x.nv for x in hm)}")
    try:
        rollout.rollout(hm[:8], [mujoco.MjData(hm[0]) for _ in range(NTHREAD)],
                        np.zeros((8, 1)), np.zeros((8, 1, 1)), nstep=10)
        res["rollout_true_hetero"] = "accepted (unexpected)"
    except Exception as e:
        res["rollout_true_hetero"] = "rejected: " + repr(e)[:200]
    print("rollout with different-topology models:", res["rollout_true_hetero"])
    hd = [mujoco.MjData(x) for x in hm]
    rng2 = np.random.default_rng(2)
    for x, dd in zip(hm, hd):
        dd.ctrl[4:] = rng2.uniform(-0.5, 0.5, x.nu - 4); dd.ctrl[:4] = 1.0
    nstep = 2000
    for nthread in [1, NTHREAD]:
        t0 = time.perf_counter()
        with ThreadPoolExecutor(nthread) as ex:
            list(ex.map(lambda p: mujoco.mj_step(p[0], p[1], nstep=nstep), zip(hm, hd)))
        w = time.perf_counter() - t0
        res[f"hetero_threadpool_t{nthread}_steps_per_s"] = 64 * nstep / w
        print(f"CPU heterogeneous 64 morphologies (3-8 modules), threads={nthread}: {64 * nstep / w:,.0f} steps/s")
    res["hetero_all_finite"] = bool(all(np.isfinite(dd.qpos).all() for dd in hd))
    # determinism: repeat one env twice, bitwise compare
    a = mujoco.MjData(hm[5]); b = mujoco.MjData(hm[5])
    mujoco.mj_step(hm[5], a, nstep=3000); mujoco.mj_step(hm[5], b, nstep=3000)
    res["cpu_bitwise_repeatable"] = bool(np.array_equal(a.qpos, b.qpos))
    print("CPU bitwise repeatable:", res["cpu_bitwise_repeatable"])
    json.dump(res, open(os.path.join(HERE, "out_d_cpu.json"), "w"), indent=1)


def warp_gpu():
    import warp as wp
    import mujoco_warp as mjw
    wp.config.quiet = True
    res = {}
    m, d, xml = docked_scene()
    cpu_ref = mujoco.MjData(m); cpu_ref.qpos[:] = d.qpos; cpu_ref.qvel[:] = d.qvel; cpu_ref.act[:] = d.act
    cpu_ref.eq_active[0] = 1; cpu_ref.ctrl[:] = d.ctrl; cpu_ref.ctrl[4:] = Q_HOVER
    mujoco.mj_step(m, cpu_ref, nstep=750)
    bid = m.body("B").id
    t0 = time.perf_counter(); wm = mjw.put_model(m); res["put_model_s"] = time.perf_counter() - t0
    for nworld in [1, 256, 1024, 4096]:
        try:
            t0 = time.perf_counter()
            wd = mjw.put_data(m, d, nworld=nworld, nconmax=24, njmax=96)
            # weld active in even worlds only; everyone commands the lift
            act = np.zeros((nworld, m.neq), dtype=bool); act[::2] = True
            wd.eq_active = wp.array(act, dtype=wp.bool)
            ctrl = np.tile(d.ctrl, (nworld, 1)).astype(np.float32); ctrl[:, 4:] = Q_HOVER
            wd.ctrl = wp.array(ctrl, dtype=wp.float32)
            mjw.step(wm, wd); wp.synchronize()
            first = time.perf_counter() - t0
            nstep = 749
            t0 = time.perf_counter()
            for _ in range(nstep):
                mjw.step(wm, wd)
            wp.synchronize()
            w = time.perf_counter() - t0
            bz = wd.xpos.numpy()[:, bid, 2]
            r = dict(nworld=nworld, first_step_incl_compile_s=first, steps_per_s=nworld * nstep / w,
                     Bz_weld_on_mean=float(bz[::2].mean()), Bz_weld_on_std=float(bz[::2].std()),
                     Bz_weld_off_mean=float(bz[1::2].mean()) if nworld > 1 else None,
                     Bz_cpu_ref=float(cpu_ref.xpos[bid][2]),
                     finite=bool(np.isfinite(wd.qpos.numpy()).all()),
                     nefc_max=int(wd.nefc.numpy().max()), nacon=int(wd.nacon.numpy()[0]))
            res[f"nworld_{nworld}"] = r
            print("MJWarp", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}))
            del wd
        except Exception as e:
            res[f"nworld_{nworld}"] = dict(error=repr(e)[:500]); print("MJWarp nworld", nworld, "FAILED", repr(e)[:500])
    # morphology swap cost on GPU: new model = new put_model/make_data (+ any kernel recompilation)
    rng = np.random.default_rng(3)
    for n in [4, 7, 5]:
        try:
            axes, lengths, masses = morph(rng, n)
            mm = mujoco.MjModel.from_xml_string(wheeled_arm_scene(with_b=False, axes=axes, lengths=lengths, masses=masses))
            t0 = time.perf_counter()
            wm2 = mjw.put_model(mm); wd2 = mjw.make_data(mm, nworld=256, nconmax=24, njmax=96)
            mjw.step(wm2, wd2); wp.synchronize()
            first = time.perf_counter() - t0
            t0 = time.perf_counter()
            for _ in range(200):
                mjw.step(wm2, wd2)
            wp.synchronize()
            w = time.perf_counter() - t0
            res[f"swap_to_{n}_modules"] = dict(nv=mm.nv, setup_plus_first_step_s=first, steps_per_s=256 * 200 / w)
            print(f"MJWarp swap to {n}-module morphology (nv={mm.nv}): setup+first step {first:.2f} s, then {256 * 200 / w:,.0f} steps/s @256")
            del wd2, wm2
        except Exception as e:
            res[f"swap_to_{n}_modules"] = dict(error=repr(e)[:500]); print("swap FAILED", repr(e)[:500])
    # per-world parameter heterogeneity (same topology): batched body_mass
    try:
        print("body_mass shape on device:", wm.body_mass.shape)
        res["body_mass_shape"] = list(wm.body_mass.shape)
    except Exception as e:
        res["body_mass_shape"] = repr(e)[:200]
    json.dump(res, open(os.path.join(HERE, "out_d_warp.json"), "w"), indent=1)


def mjx_cpu():
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import jax
    from mujoco import mjx
    res = dict(jax_devices=str(jax.devices()))
    rng = np.random.default_rng(4)
    for n in [6, 4]:
        try:
            axes, lengths, masses = morph(rng, n)
            mm = mujoco.MjModel.from_xml_string(fixed_arm_scene(axes=axes, lengths=lengths, masses=masses, floor=False))
            mx = mjx.put_model(mm)
            dx = mjx.make_data(mm)
            B = 64
            batch = jax.vmap(lambda i: dx.replace(qpos=dx.qpos + 0.01 * i))(jax.numpy.arange(B))
            step = jax.jit(jax.vmap(mjx.step, in_axes=(None, 0)))
            t0 = time.perf_counter(); batch = step(mx, batch); batch.qpos.block_until_ready(); jit_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            for _ in range(100):
                batch = step(mx, batch)
            batch.qpos.block_until_ready(); w = time.perf_counter() - t0
            res[f"arm_{n}"] = dict(jit_s=jit_s, steps_per_s=B * 100 / w)
            print(f"MJX-JAX (CPU jaxlib) fixed {n}-module arm, no contacts: jit {jit_s:.1f} s, {B * 100 / w:,.0f} steps/s @ batch {B}")
        except Exception as e:
            res[f"arm_{n}"] = dict(error=repr(e)[:500]); print("MJX FAILED", repr(e)[:500])
    json.dump(res, open(os.path.join(HERE, "out_d_mjx.json"), "w"), indent=1)


if __name__ == "__main__":
    {"cpu": cpu, "warp": warp_gpu, "mjx": mjx_cpu}[sys.argv[1]]()
