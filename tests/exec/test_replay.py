"""The opt-in replay log (Fleet.replay, used by scripts/viz) is read-only: with it on, decisions, the decision log and
the run result are identical to a run without it, for split-merge greedy, SSI on frozen bodies and the ALNS planner
(small budget, light load) on the frozen paper world. One replay record per commit; clones never record."""
import pytest

from forge.exec import fleet as F
from forge.exec.baselines import SSIFleet
from forge.exec.fleet import Fleet
from forge.mission.world import generate_v2
from forge.plan.alns import ALNSFleet

KW = dict(premerge=True, prune=True, r1=True, lam=0.01657)


def cold():
    for c in (F.EDGE_CAP, F.TOTES, F.REACH, F.ROUTERS, F.GRASP):
        c.clear()


def make(name, w, s):
    if name == 'greedy':
        return Fleet(w, 'splitmerge', s, score='lam', **KW)
    if name == 'ssi':
        return SSIFleet(w, partition=(2, 2, 2, 1, 1), lam=0.005, seed=s)
    if name == 'alns':
        return ALNSFleet(w, budget=4, temp=0.01, seeds=1, base='greedy', seed=s, rseed=s, **KW)
    raise KeyError(name)


def run(name, s, replay, load):
    cold()
    keep, Fleet.EXACT_KEYS = Fleet.EXACT_KEYS, True
    try:
        f = make(name, generate_v2(s, n_bases=8, load=load, scale=3), s)
        if replay:
            f.replay = []
        r = f.run()
    finally:
        Fleet.EXACT_KEYS = keep
    return r, [tuple(e) for e in f.log], f.replay


@pytest.mark.parametrize('name,s,load', [('greedy', 3, 4), ('ssi', 3, 4), ('alns', 7, 1.5)])
def test_replay_log_does_not_change_results(name, s, load):
    r0, log0, rep0 = run(name, s, False, load)
    r1, log1, rep1 = run(name, s, True, load)
    assert rep0 is None
    assert r1 == r0 and log1 == log0
    jobs = [e for e in rep1 if e['ev'] == 'job']
    assert len(jobs) == len(log1)
    for e, l in zip(jobs, log1):
        assert (e['t'], e['t_end'], e['task']) == (l[0], l[1], l[2])
