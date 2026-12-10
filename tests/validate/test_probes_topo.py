"""Unit tests of the NEED-B topology probes (forge.validate.probes_topo; lines in docs/experiments/S3E/NEED_PROBES_TOPO.md):
registration, the exhaustive mate enumeration, the deterministic sequence draw, and one short pass through each episode
function so that an API slip shows here and not on the cluster.  The probes themselves run sharded on the cluster."""
import os
import pytest

pytestmark = pytest.mark.skipif(os.environ.get('FORGE_CATALOG', 'v0') != 'v1', reason='the topology probes are catalogue v1')


@pytest.fixture(scope='module')
def PT():
    from forge.validate import probes_topo
    return probes_topo


@pytest.fixture(scope='module')
def ctx():
    from forge.validate.scenes import Ctx
    return Ctx()


def test_registered_before_the_bookkeeping_probes(PT):
    from forge.validate.probes import PROBES, ORDER, LAST, CLASS
    for n in PT.TOPO_NAMES:
        assert n in PROBES and CLASS[n] == 'Topology' and ORDER.count(n) == 1
        assert ORDER.index(n) < min(ORDER.index(x) for x in LAST)
        assert n in PT.SHARDED


def test_run_g1_imports_the_topology_probes():
    import forge.validate.run_g1  # noqa: F401
    from forge.validate.probes import PROBES
    assert 'topo_mate_all' in PROBES and 'topo_attach_seq' in PROBES


def test_enumeration_is_the_need_row(PT, ctx):
    ports = PT.active_ports(ctx.cat)
    assert len(ports) == 62 and len({t for t, _ in ports}) == 30
    cases = PT.mate_cases(ctx.cat)
    assert len(cases) == 7812 and [c[0] for c in cases] == list(range(7812))
    assert len({(c[1], c[2], c[3], c[4]) for c in cases}) == 1953


def test_draw_is_deterministic_and_attainable_counts(PT, ctx):
    a, b = PT.draw_sequence(ctx.cat, 3), PT.draw_sequence(ctx.cat, 3)
    assert a == b and len(a['ops']) == PT.SEQ_OPS and 2 <= len(a['parts']) <= 4
    L, R = PT.attainable(a)
    assert 0 <= R <= L <= sum(o['kind'] == 'latch' for o in a['ops'])


def test_one_mate_case_runs_clean(PT, ctx):
    r = PT.mate_case(ctx, PT.mate_cases(ctx.cat)[0], ['T1'], {})          # core x- on core x-, roll 0
    assert r['compile']['refused'] is False and r['tiers']['T1']['state'] == 'seated'
    assert r['violations'] == []


def test_winch_holds_its_line(PT, ctx):
    """Amendment A1 (2): with the hold, a free winch in zero g does not reel in and stays in the capture zone."""
    cases = PT.mate_cases(ctx.cat)
    k = next(c for c in cases if c[1:5] == ('wheel', 'y-', 'winch', 'x-') and c[5] == 0)
    tr = PT.latch_episode(ctx, *k[1:], 'T1', False)
    assert tr['state'] == 'seated'
