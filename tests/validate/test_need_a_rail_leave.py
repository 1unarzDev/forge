"""Gate p2b CODE-BUG row need_a_pair_rail_leave (pin 2f0db02): the infeasible instance crashed with
'TypeError: must be real number, not NoneType'.  Cause: the chain's core-rail face breaks while the scene settles
(hub_moment, t = 0.04 s), Sim.release finds no mate and returns util None, and rail_leave formatted None with %.2f.
Fixes: rail_leave refuses with a reason when there is no mate; the probe reports the instance as an invalid scene
(a violation, so the row cannot pass on an instance that never exercised the primitive)."""
import pytest
from forge.analytic.params import CATALOG_VERSION

pytestmark = pytest.mark.skipif(CATALOG_VERSION != 'v1', reason='catalogue v1 scene')


def _chain():
    from forge.sim.assembly.depot import Depot
    from forge.sim.assembly.sim import Sim
    from forge.sim.morph import Morph
    D = Depot()
    m = Morph().add('core', 'core').add('h1', 'hubB', to=('core', 'x-', 'x+')).add('h2', 'hubB', to=('h1', 'x-', 'x+'))
    m.add('pk', 'packE', to=('h2', 'x-', 'x+')).add('h3', 'hubB', to=('pk', 'x-', 'x+'))
    D.plate('rail', (0.0, 0.0, 0.6), (-1, 0, 0))
    D.morph = D.morph.merged(m); D.morph.attach('rail', 'x-', 'core', 'x+')
    sim = Sim(D.scene()); sim.run(0.3)
    return sim


def test_rail_leave_without_a_mate_is_a_refusal_not_a_crash():
    from forge.sim.assembly.base import Base
    from forge.sim.assembly import primitives as pr
    sim = _chain()
    assert sim.util('core', 'rail') is None                     # the face is gone at this pin
    r = pr.rail_leave(sim, Base(sim), 'core', 'rail')
    assert r['ok'] is False and r['util'] is None and 'no mate' in r['cause']


def test_the_probe_reports_the_broken_scene_as_invalid_not_as_an_expected_failure():
    from forge.validate.probes_need_a import rail_leave_pair, _pair_result
    rows = rail_leave_pair(None)
    inf = next(r for r in rows if r['expect'] == 'infeasible')
    assert 'traceback' not in inf and inf['judged'] is None
    assert inf['violations'] and inf['violations'][0].startswith('scene invalid')
    assert _pair_result(rows).status == 'FAIL'
