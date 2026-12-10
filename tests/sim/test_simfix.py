"""SIM-FIX flags (gate p2b, docs/experiments/S3E/SIMFIX_REPORT.md).  Each test fails with its flag off."""
import os
from dataclasses import replace
import numpy as np, mujoco, pytest
from forge.sim.compile import Scene, build, T1
from forge.sim.episode import Episode
from forge.sim.morph import Morph

pytestmark = pytest.mark.skipif(os.environ.get('FORGE_CATALOG', 'v1') != 'v1', reason='catalogue v1 scenes')


def _release_jump(opts):
    """A winch on a core, free in zero g, at rest; the mate is removed (the recompile of a release).  Largest change of
    any body's world position across the recompile [m]."""
    from forge.validate.scenes import Ctx
    ctx = Ctx()
    mo = Morph().add('a', 'core').add('b', 'winch', to=('a', 'y-', 'x-'), roll=3)
    c = build(Scene(mo, poses={'a': ((0.0, 0.0, 1.0), (1, 0, 0, 0))}, cat=ctx.cat, opts=replace(opts, gravity=(0.0, 0.0, 0.0))))
    d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
    ep = Episode(c, d)
    ep.run(0.05, lambda e: None)
    mujoco.mj_forward(ep.c.model, ep.d)
    before = {ep.c.model.body(i).name: ep.d.xpos[i].copy() for i in range(1, ep.c.model.nbody)}
    ep.edit(lambda m: m.detach('a', 'b'))
    mujoco.mj_forward(ep.c.model, ep.d)
    return max(float(np.linalg.norm(ep.d.xpos[ep.c.model.body(n).id] - x)) for n, x in before.items() if n in
               {ep.c.model.body(i).name for i in range(1, ep.c.model.nbody)})


def test_xml_exact_makes_a_winch_release_recompile_exact():
    """topo_attach_seq S4 (release jump of a winch over the recompile line 1e-9 m): with xml_exact the jump is below
    1e-9 m; as compiled (7 significant digits in the MJCF) it is above."""
    assert _release_jump(replace(T1, xml_exact=True)) < 1e-9
    assert _release_jump(T1) > 1e-9


def test_xml_exact_is_off_by_default():
    assert T1.xml_exact is False
