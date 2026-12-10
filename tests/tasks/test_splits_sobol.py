"""sample_dev(mode='sobol'), G2 PREREG P10. Exercised on dummy families and on the open dev families; nothing sealed
is created (rejected points never become an Instance)."""
import logging
import math
import numpy as np
import pytest
from scipy.stats import qmc
from forge.tasks import splits, registry
from forge.tasks.registry import Family

EDGE = 100 ** 0.7                                  # H2b edge of the dummy 'load'
DEV9 = ('F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F8', 'F11', 'F13')
GOLDEN_IID = ['d73a3c2ceea10031', '834005b571333869', '26f0b5d3e32ab895']      # iid stream before the Sobol mode existed


@pytest.fixture
def dummy(monkeypatch):
    """FX: sealed band on 'load' (H2a 4-6), H2b edge, sealed subtype 'b'.  FU: four uniform coordinates, nothing sealed
    but the H0 bucket."""
    fx = Family('FX', 'dummy', 'X', 10.0, ('a', 'b'),
                lambda st: dict(load=('log', 1.0, 100.0), k=('u', 0.0, 1.0), flag=('bool',), c=('fix', 7)),
                lambda inst, body, **kw: 'built', {}, [])
    fu = Family('FU', 'dummy', 'X', 10.0, (), lambda st: {f'x{j}': ('u', 0.0, 1.0) for j in range(4)},
                lambda inst, body, **kw: 'built', {}, [])
    monkeypatch.setitem(registry._REG, 'FX', fx)
    monkeypatch.setitem(registry._REG, 'FU', fu)
    monkeypatch.setitem(splits.H2A, ('FX', None), ('load', lambda p: p['load'], 4.0, 6.0))
    monkeypatch.setitem(splits.H2B, ('FX', None), ('load', 'load', 1.0, 100.0, True))
    monkeypatch.setitem(splits.SEALED_SUBTYPES, ('FX', 'b'), 'H4t dummy')
    return fx


def _ids(insts):
    return [i.id for i in insts]


def _is_dev(i):
    return (not splits.classify(i.family, i.subtype, i.params)['sealed'] and i.split['h0'] in ('train', 'dev')
            and (i.family, i.subtype) not in splits.SEALED_SUBTYPES and i.origin == 'generated' and not i.sealed)


def test_deterministic_given_seed_and_seed_matters(dummy):
    a, sa = splits.sample_dev('FX', 64, seed=1401, mode='sobol')
    b, sb = splits.sample_dev('FX', 64, seed=1401, mode='sobol')
    c, _ = splits.sample_dev('FX', 64, seed=1402, mode='sobol')
    assert _ids(a) == _ids(b) and [i.params for i in a] == [i.params for i in b] and sa == sb
    assert not set(_ids(a)) & set(_ids(c))
    assert len(set(_ids(a))) == 64 and all(i.params['c'] == 7 for i in a)


def test_sequence_order_and_prefix_property(dummy):
    """Points are taken in sequence order: a shorter stream is a prefix of a longer one (PREREG index ranges)."""
    full, st = splits.sample_dev('FX', 512, seed=1401, mode='sobol')
    for m in (10, 64, 128, 256):
        part, sp = splits.sample_dev('FX', m, seed=1401, mode='sobol')
        assert _ids(part) == _ids(full[:m]) and sp['accepted_index'] == st['accepted_index'][:m]
    acc, rej = st['accepted_index'], [i for i, _ in st['rejected']]
    assert acc == sorted(acc) and rej == sorted(rej) and not set(acc) & set(rej)
    assert sorted(acc + rej) == list(range(st['draws'])) and st['draws'] == acc[-1] + 1     # stops at the n-th accept


def test_accounting_and_stats(dummy):
    dev, st = splits.sample_dev('FX', 256, seed=1401, mode='sobol')
    assert len(dev) == 256 and st['mode'] == 'sobol' and st['seed'] == 1401 and st['dim'] == 4 and st['scipy']
    assert st['draws'] == 256 + sum(st['skipped'].values()) == 256 + len(st['rejected'])
    assert set(st['skipped']) == {'H4t', 'H2a', 'H2b', 'H0'}
    for kind, cnt in st['skipped'].items():
        assert cnt == sum(1 for _, k in st['rejected'] if k == kind)
    # the rejected shares are those of the generator: 1/2 sealed subtype; of the rest 30 % H2b, log(6/4)/log(100) H2a
    N = st['draws']
    assert st['skipped']['H4t'] / N == pytest.approx(0.5, abs=0.03)
    assert st['skipped']['H2b'] / N == pytest.approx(0.15, abs=0.03)
    assert st['skipped']['H2a'] / N == pytest.approx(0.5 * math.log(1.5) / math.log(100), abs=0.02)


@pytest.mark.parametrize('block', range(4))
def test_no_sealed_point_is_ever_returned_over_many_seeds(dummy, block):
    for seed in range(block * 50, block * 50 + 50):
        dev, st = splits.sample_dev('FX', 48, seed=seed, mode='sobol')
        assert len(dev) == 48 and st['rejected']
        for i in dev:
            assert _is_dev(i) and i.subtype == 'a'
            assert not 4.0 <= i.params['load'] <= 6.0 and 1.0 <= i.params['load'] <= EDGE
    assert splits.read_log() == []                              # no held-out door was used


def test_real_dev_families_stream_u1_shape(monkeypatch):
    """The nine G2 families: accepted points are dev points; sealed subtypes never appear; prefix holds."""
    for fid in DEV9:
        for seed in (1400, 1401, 7):
            dev, st = splits.sample_dev(fid, 32, seed=seed, mode='sobol')
            assert len(dev) == 32 and all(_is_dev(i) and i.family == fid for i in dev), (fid, st)
            assert _ids(splits.sample_dev(fid, 10, seed=seed, mode='sobol')[0]) == _ids(dev[:10])
    f5 = {i.subtype for i in splits.sample_dev('F5', 64, seed=1401, mode='sobol')[0]}
    f6 = {i.subtype for i in splits.sample_dev('F6', 64, seed=1401, mode='sobol')[0]}
    assert f5 == {'step_up', 'step_down', 'slope'} and f6 == {'valve', 'drawer'}
    assert splits.read_log() == []


def test_refusals(dummy):
    for fid in ('F7', 'F12'):
        with pytest.raises(splits.SealedError):
            splits.sample_dev(fid, 1, seed=1401, mode='sobol')
    for fid, st in (('F6', 'door'), ('F5', 'gap'), ('FX', 'b')):
        with pytest.raises(splits.SealedError):
            splits.sample_dev(fid, 1, seed=1401, mode='sobol', subtype=st)
    with pytest.raises(ValueError):
        splits.sample_dev('FX', 4, seed=1, mode='halton')
    for bad in (-1, 1.5, None, True):
        with pytest.raises(ValueError):
            splits.sample_dev('FX', 4, seed=bad, mode='sobol')
    with pytest.raises(RuntimeError):                            # a short stream is an error, not a short list
        splits.sample_dev('FX', 64, seed=1, mode='sobol', max_draws=70)


def test_default_mode_is_unchanged(dummy):
    """Existing call sites: positional signature, iid stream and stats keys as before."""
    a, sa = splits.sample_dev('FX', 20, 3)
    b, sb = splits.sample_dev('FX', 20, seed=3, mode='iid')
    assert _ids(a) == _ids(b) and sa == sb and set(sa) == {'draws', 'skipped'}
    assert _ids(a)[:3] == GOLDEN_IID                             # ids from the pre-Sobol implementation
    assert _ids(a) != _ids(splits.sample_dev('FX', 20, seed=3, mode='sobol')[0])


def test_rejections_are_logged(dummy, caplog):
    with caplog.at_level(logging.DEBUG, logger='forge.tasks.splits'):
        dev, st = splits.sample_dev('FX', 32, seed=1401, mode='sobol')
    info = [r for r in caplog.records if r.levelno == logging.INFO]
    dbg = [r for r in caplog.records if r.levelno == logging.DEBUG]
    assert len(info) == 1 and len(dbg) == len(st['rejected']) > 0
    msg = info[0].getMessage()
    assert 'FX' in msg and 'seed=1401' in msg and f'accepted 32 of {st["draws"]}' in msg
    assert f'rejected {len(st["rejected"])}' in msg and all(k in msg for k in st['skipped'])
    assert [int(r.getMessage().split('point ')[1].split()[0]) for r in dbg] == [i for i, _ in st['rejected']]
    for r in caplog.records:                                     # index and kind only: no sealed parameter values
        assert 'load' not in r.getMessage()
    assert splits.read_log() == []                               # the sealed-access log is for the held-out doors
    with caplog.at_level(logging.INFO, logger='forge.tasks.splits'):
        caplog.clear()
        splits.sample_dev('FX', 8, seed=1)                       # iid mode logs nothing new
    assert caplog.records == []


def _dev_unit(insts):
    """FX dev points in unit coordinates of the dev region: the open part of the 'load' axis, [0, u(4)) and
    (u(6), 0.7], is glued into [0, 1]; k is already uniform."""
    L = math.log(100.0)
    a, b = math.log(4.0) / L, math.log(6.0) / L
    x = np.array([math.log(i.params['load']) / L for i in insts])
    x = np.where(x < a, x, x - (b - a)) / (0.7 - (b - a))
    return np.clip(np.c_[x, [i.params['k'] for i in insts]], 0.0, 1.0)


def test_discrepancy_no_worse_than_iid(dummy):
    """Centred L2 discrepancy of n = 256 accepted points, Sobol mode against the iid mode, 12 seeds each.
    FU: the whole cube (only the H0 thinning).  FX: the dev region after rejection, mapped to the unit square."""
    seeds = range(100, 112)
    for fid, to_unit in (('FU', lambda v: np.array([[i.params[f'x{j}'] for j in range(4)] for i in v])), ('FX', _dev_unit)):
        ds = [qmc.discrepancy(to_unit(splits.sample_dev(fid, 256, seed=s, mode='sobol')[0])) for s in seeds]
        di = [qmc.discrepancy(to_unit(splits.sample_dev(fid, 256, seed=s)[0])) for s in seeds]
        assert np.mean(ds) < np.mean(di), (fid, np.mean(ds), np.mean(di))
        assert np.median(ds) < np.median(di) and max(ds) < np.quantile(di, 0.75), (fid, ds, di)


def test_marginals_follow_the_generator(dummy):
    """Unit-coordinate mapping gives the same marginals as `draw`: fair coin, equal choice cells, log-uniform."""
    dev, _ = splits.sample_dev('FX', 512, seed=5, mode='sobol')
    assert np.mean([i.params['flag'] for i in dev]) == pytest.approx(0.5, abs=0.05)
    assert np.mean([i.params['k'] for i in dev]) == pytest.approx(0.5, abs=0.03)
    p = splits._unit_to_params(dict(a=('int', 1, 4), b=('choice', ['x', 'y', 'z']), c=('log', 1.0, 100.0), d=('fix', None),
                                    e=('u', -1.0, 1.0), f=('bool',)), [0.999999, 0.34, 0.5, 0.25, 0.5])
    assert p == dict(a=4, b='y', c=pytest.approx(10.0), d=None, e=pytest.approx(-0.5), f=False)
    assert splits._unit_to_params(dict(a=('int', 1, 4), b=('choice', ['x', 'y', 'z'])), [0.0, 0.0]) == dict(a=1, b='x')


def test_scramble_seed_is_per_family_so_equal_dimension_families_do_not_share_unit_points():
    """F1 and F4 both use 7 coordinates; with one scramble for all families they would get the same unit points."""
    import hashlib
    s1, s4 = splits._scramble_seed(1401, 'F1'), splits._scramble_seed(1401, 'F4')
    assert s1 == int(hashlib.sha256(b'1401:F1').hexdigest(), 16) and s1 != s4
    assert s1 != splits._scramble_seed(1402, 'F1') and s1 == splits._scramble_seed(np.int64(1401), 'F1')
    a1, st1 = splits.sample_dev('F1', 64, seed=1401, mode='sobol')
    a4, st4 = splits.sample_dev('F4', 64, seed=1401, mode='sobol')
    assert st1['dim'] == st4['dim'] == 7 and (st1['scramble_seed'], st4['scramble_seed']) == (s1, s4)
    u1, u4 = splits._sobol_engine(7, s1).random(256), splits._sobol_engine(7, s4).random(256)
    assert not np.isclose(u1[:, None, :], u4[None, :, :], atol=1e-9).all(axis=2).any()      # no point in common
    # the returned instances come from those points: 'm' is coordinate 2 in F1 and coordinate 0 in F4
    um1 = np.array([np.log(i.params['m'] / 0.1) / np.log(80.0) for i in a1])
    um4 = np.array([np.log(i.params['m'] / 0.03) / np.log(200.0) for i in a4])
    assert np.allclose(um1, u1[st1['accepted_index'], 2]) and np.allclose(um4, u4[st4['accepted_index'], 0])
    assert not np.isclose(um1[:, None], um4[None, :], atol=1e-9).any()
    assert splits.read_log() == []
