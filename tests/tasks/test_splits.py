"""The sealed-split gate. No real sealed instance is created here: the gate is exercised on a dummy family 'FX'."""
import numpy as np
import pytest
from forge.tasks import splits, registry
from forge.tasks.registry import Family


@pytest.fixture
def dummy(monkeypatch):
    """A dummy family FX with a sealed band on 'load' (H2a 4-6), an H2b edge, and a sealed subtype 'b'."""
    fam = Family('FX', 'dummy', 'X', 10.0, ('a', 'b'), lambda st: dict(load=('log', 1.0, 100.0), k=('u', 0.0, 1.0), flag=('bool',)),
                 lambda inst, body, **kw: (splits.require_open(inst), 'built')[1], {}, [])
    monkeypatch.setitem(registry._REG, 'FX', fam)
    monkeypatch.setitem(splits.H2A, ('FX', None), ('load', lambda p: p['load'], 4.0, 6.0))
    monkeypatch.setitem(splits.H2B, ('FX', None), ('load', 'load', 1.0, 100.0, True))
    monkeypatch.setitem(splits.SEALED_SUBTYPES, ('FX', 'b'), 'H4t dummy')
    return fam


def test_classify_and_open_instance(dummy):
    inst = splits.instance('FX', dict(load=2.0, k=0.5), 'a')
    assert not inst.sealed and inst.split['h0'] == 'manual' and inst.origin == 'manual' and len(inst.id) == 16
    assert splits.instance('FX', dict(load=2.0, k=0.5), 'a').id == inst.id               # deterministic id
    assert splits.classify('FX', 'a', dict(load=5.0))['tags'][0].startswith('H2a')
    assert splits.classify('FX', 'a', dict(load=50.0))['tags'][0].startswith('H2b')
    assert splits.h2b_edge(1.0, 100.0, True) == pytest.approx(100 ** 0.7)
    assert splits.h2b_edge(0.0, 10.0, False) == pytest.approx(7.0)


@pytest.mark.parametrize('params,subtype', [(dict(load=5.0), 'a'), (dict(load=4.0), 'a'), (dict(load=6.0), 'a'),
                                            (dict(load=30.0), 'a'), (dict(load=2.0), 'b')])
def test_dev_door_refuses_sealed_regions(dummy, params, subtype):
    with pytest.raises(splits.SealedError):
        splits.instance('FX', params, subtype)


def test_heldout_needs_phrase_and_purpose_and_logs_every_call(dummy):
    p = dict(load=5.0)
    with pytest.raises(splits.SealedError):
        splits.heldout_instance('FX', p, 'a')
    with pytest.raises(splits.SealedError):
        splits.heldout_instance('FX', p, 'a', unseal='please', purpose='x')
    with pytest.raises(splits.SealedError):
        splits.heldout_instance('FX', p, 'a', unseal=splits.UNSEAL, purpose='  ')
    inst = splits.heldout_instance('FX', p, 'a', unseal=splits.UNSEAL, purpose='unit test of the gate (dummy family)')
    assert inst.sealed and inst.origin == 'heldout'
    log = splits.read_log()
    assert [r['allowed'] for r in log] == [False, False, False, True]                  # refused calls are logged too
    assert all(r['fn'] == 'heldout_instance' and r['family'] == 'FX' and 'test_splits.py' in r['caller'] for r in log)
    assert log[-1]['purpose'].startswith('unit test') and log[-1]['id'] == inst.id


def test_builder_refuses_tampered_instance_and_logs_heldout_use(dummy):
    open_inst = splits.instance('FX', dict(load=2.0), 'a')
    assert dummy.build(open_inst, 'B4') == 'built'
    open_inst.params['load'] = 5.0                                   # edit after creation: re-classified at build
    with pytest.raises(splits.SealedError):
        dummy.build(open_inst, 'B4')
    held = splits.heldout_instance('FX', dict(load=5.0), 'a', unseal=splits.UNSEAL, purpose='unit test of the gate (dummy family)')
    n = len(splits.read_log())
    assert dummy.build(held, 'B4') == 'built'
    log = splits.read_log()
    assert len(log) == n + 1 and log[-1]['fn'] == 'build' and log[-1]['id'] == held.id


def test_generators_are_disjoint_and_gated(dummy):
    dev, st = splits.sample_dev('FX', 40, seed=1)
    assert len(dev) == 40 and st['skipped']                           # some draws fell in sealed regions and were dropped
    assert all(not i.sealed and i.split['h0'] in ('train', 'dev') and i.subtype == 'a' for i in dev)
    assert not any(4.0 <= i.params['load'] <= 6.0 or i.params['load'] > 100 ** 0.7 for i in dev)
    assert {i.split['h0'] for i in dev} == {'train', 'dev'}
    with pytest.raises(splits.SealedError):
        splits.sample_heldout('FX', 5, seed=1)
    held = splits.sample_heldout('FX', 20, seed=1, unseal=splits.UNSEAL, purpose='unit test of the gate (dummy family)')
    assert len(held) == 20 and all(i.origin == 'heldout' for i in held)
    assert all(i.sealed or i.split['h0'] == 'test' for i in held)
    assert not {i.id for i in held} & {i.id for i in dev}
    log = splits.read_log()
    assert [(r['fn'], r['allowed'], r['n']) for r in log] == [('sample_heldout', False, 5), ('sample_heldout', True, 20)]


def test_real_sealed_families_and_subtypes_are_closed_to_dev_code():
    """Only the refusals are exercised: nothing sealed is built."""
    for fid in ('F7', 'F12'):
        with pytest.raises(splits.SealedError):
            splits.sample_dev(fid, 1)
        with pytest.raises(splits.SealedError):
            splits.instance(fid, dict(W=100.0, m=1.0, H=1.0, c0=0.1, rise=0.05))
    with pytest.raises(splits.SealedError):
        splits.instance('F6', dict(closer=1), 'door')
    with pytest.raises(splits.SealedError):
        splits.instance('F5', dict(g=0.1, mu=0.9), 'gap')
    for fid, st, p in (('F1', None, dict(m=1.8, h=0.4, d=0.1)), ('F3', None, dict(M=13.0, mu_o=0.4, D=1.0)),
                       ('F5', 'step_up', dict(h=0.034, mu=0.9)), ('F6', 'valve', dict(tau=5.2, turns=1.0)),
                       ('F6', 'drawer', dict(force=50.0)), ('F11', None, dict(M=2.0, w=0.3, H=0.6, mu_o=0.6)),
                       ('F13', None, dict(D=5.0, payload=3.0, sill=0.019)), ('F4', None, dict(m=0.3, Fc=23.0)),
                       ('F2', None, dict(w=0.12, d=0.3, m=1.0)), ('F8', None, dict(Hw=0.7, x2=1.0, lintel=1.0)),
                       ('F10', None, dict(clearance=0.5e-3, chamfer=0.5e-3, Fi=5.0)), ('F3', None, dict(M=30.0, mu_o=0.2, D=1.0))):
        with pytest.raises(splits.SealedError):
            splits.instance(fid, p, st)
    assert splits.read_log() == []                                    # refusals of the dev door are not held-out calls


def test_dev_sampler_on_open_families_never_returns_sealed():
    for fid in ('F3', 'F5', 'F6', 'F11', 'F13', 'F1', 'F2', 'F4', 'F8', 'F10'):
        dev, st = splits.sample_dev(fid, 25, seed=3)
        assert len(dev) == 25, (fid, st)
        for i in dev:
            assert not splits.classify(i.family, i.subtype, i.params)['sealed']
            assert (i.family, i.subtype) not in splits.SEALED_SUBTYPES and i.split['h0'] != 'test'
    assert splits.read_log() == []


def test_every_reference_instance_is_in_an_open_region():
    for fam in registry.all_families():
        if fam.id in splits.SEALED_FAMILIES:
            assert fam.refs == [] and fam.controllers == {}
        for r in fam.refs:
            inst = splits.instance(fam.id, r.params, r.subtype)       # raises if a reference sat in a sealed region
            assert not inst.sealed


def test_the_f6_door_range_never_draws_a_door_without_a_closer():
    """D0020 (c), D0080: every sampled F6 door has an EN 1154 closer (sizes 1-4).  Only the range and the draw are
    exercised: nothing sealed is built."""
    import numpy as np
    from forge.tasks import f06_mechanism as f6
    r = f6.ranges('door')
    assert r['closer'] == ('choice', [1, 2, 3, 4])
    rng = np.random.default_rng(0)
    seen = {splits.draw(r, rng)['closer'] for _ in range(2000)}
    assert seen == {1, 2, 3, 4}
    for u in np.linspace(0.0, 1.0, 101):
        assert splits._unit_to_params(r, [float(min(u, 1.0 - 1e-12))] * splits._n_free(r))['closer'] in (1, 2, 3, 4)

