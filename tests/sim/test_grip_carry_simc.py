"""SIM-C (D0056 R2): the carried part does not drift in the hand.

The engine constrains J qacc of a contact row and leaves out the velocity-product term Jdot v; a friction row has no
position term, so a part carried on a turning gripper drifts at a_c (1 / b - dt / 2), a_c = t . (Jdot_2 - Jdot_1) v
(forge.sim.grasp, 'carry').  PadStiction.mid completes the reference of the pad friction rows between mj_step1 and
mj_step2.  These tests pin (1) that the split step is the engine's own step, (2) the row convention the term relies
on, (3) the defect without the term and its absence with it, at the 8 ms contact reference and at 4 ms, (4) that a
scene without a gripper never takes the split step.  Pinned to catalogue v1."""
import math
from dataclasses import replace
import numpy as np
import mujoco
import pytest
from forge.sim import spec as S
from forge.sim.compile import T1
from forge.sim.episode import Episode
from forge.sim.grasp import PadStiction
from forge.sim.bodies import rover, ride_height
from forge.sim.compile import Scene, build
from forge.sim import env
from forge.validate import scenes as V
from forge.validate.audit import Load

I4 = (1, 0, 0, 0)
F = 19.62           # N per jaw: twice the holding force of the 1 kg box


@pytest.fixture(autouse=True)
def _catalogue_v1(monkeypatch):
    monkeypatch.setattr(S, 'DEFAULT', 'v1')


class Probe:
    """mid-hook that changes nothing: forces the split step and compares the row velocity with its definition."""
    mid_active = True

    def __init__(self):
        self.err, self.n = 0.0, 0

    def mid(self, ep):
        m, d, ps = ep.c.model, ep.d, ep.pad_stiction
        fing, own = ps.masks
        j = np.zeros((3, m.nv))
        for i in range(d.ncon):
            k = d.contact[i]
            b1, b2 = m.geom_bodyid[k.geom1], m.geom_bodyid[k.geom2]
            if k.efc_address < 0 or not ((fing[b1] and own[b2] != own[b1]) or (fing[b2] and own[b1] != own[b2])):
                continue
            mujoco.mj_jac(m, d, j, None, k.pos, int(b2)); v = j @ d.qvel
            mujoco.mj_jac(m, d, j, None, k.pos, int(b1)); v -= j @ d.qvel
            self.err = max(self.err, float(np.abs(k.frame.reshape(3, 3) @ v - d.efc_vel[k.efc_address:k.efc_address + 3]).max()))
            self.n += 1


def carried(T, freq, convective=True, pad_tc=None, extra=(), opts=T1, rest=0.0):
    """The grip_creep carry scene (1 kg box, wrist swinging +-0.5 rad at `freq`), stepped here so that the hook under
    test can be chosen.  After T the wrist is commanded back to zero and held for `rest` seconds, so that the reading
    is taken at standstill (while it moves the part trails the pads by a reversible lag).
    Returns (in-hand displacement at the end [m], episode, final qpos)."""
    ctx = V.Ctx()
    c, d, gu = V.grip_scene(ctx, replace(opts, pad_tc=pad_tc), 1.0, carry=True)
    M = c.model
    bb, gb = M.body('bx').id, M.body(f'{gu}/p0').id
    ld = Load(M, 'bx')
    ps = PadStiction(convective=convective)
    ep = Episode(c, d, hooks=[ps, *extra])
    rel = lambda: d.xmat[gb].reshape(3, 3).T @ (d.xpos[bb] - d.xpos[gb])
    r0 = None
    t0 = 1.5
    while d.time < t0 + T + rest:
        for k in (0, 1):
            c.ctrl(d, gu, F, k)
        ld.set(d, force=(0, 0, 9.81 * (1 - float(np.clip((d.time - 1.0) / 0.5, 0, 1)))))
        if d.time > t0:
            c.ctrl(d, 'a0', 0.5 * math.sin(2 * math.pi * freq * (d.time - t0)) if d.time < t0 + T else 0.0)
        ep.step()
        if r0 is None and d.time >= t0:
            r0 = rel()
    return float(np.linalg.norm((rel() - r0)[[0, 2]])), ep, d.qpos.copy()


def test_split_step_is_the_engine_step_and_the_row_velocity_is_geom2_minus_geom1_in_the_contact_frame():
    s0, ep0, q0 = carried(2.0, 0.3, convective=False)
    assert not ep0.pad_stiction.mid_active and ep0.pad_stiction.aref_n == 0
    pr = Probe()
    s1, ep1, q1 = carried(2.0, 0.3, convective=False, extra=[pr])
    assert np.array_equal(q0, q1) and s0 == s1          # mj_step1 + mj_step2 with nothing in between = mj_step, bit for bit
    assert pr.n > 1000 and pr.err < 1e-12


def test_carried_part_drifts_without_the_velocity_product_term_and_stays_with_it():
    """Two swing periods at 0.5 Hz (wrist peak about 1.5 rad/s, a_c about 0.3 m/s2: the level of a base turn in a real
    attach), then the wrist stops and the in-hand displacement is read at rest."""
    for pad_tc, floor in ((None, 1.0e-3), (0.004, 3.0e-4)):
        off, ep, _ = carried(4.0, 0.5, convective=False, pad_tc=pad_tc, rest=1.0)
        on, ep, _ = carried(4.0, 0.5, convective=True, pad_tc=pad_tc, rest=1.0)
        assert ep.pad_stiction.mid_active and ep.pad_stiction.aref_n > 0 and 0.05 < ep.pad_stiction.aref_peak < 1.0
        assert off > floor, (pad_tc, off)               # the bare rows: a_c (1 / b - dt / 2), about 2 mm at 8 ms, 0.7 mm at 4 ms
        assert on < 1.0e-4 and off > 8 * on, (pad_tc, off, on)


def test_scene_without_a_gripper_never_takes_the_split_step():
    c = build(Scene(rover('W4'), poses={'core': ((0, 0, ride_height()), I4)}, env=[env.Ground()], opts=T1))
    ep = Episode(c)
    assert ep.pad_stiction is not None and not ep.pad_stiction.mid_active
    ep.step(5)
    assert ep.pad_stiction.aref_n == 0
