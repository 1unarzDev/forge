"""Fleet.ALLSETS (decision-changing, default off; bench arms splitmerge-greedy-all / alns-greedy-all set it per fleet):
splitmerge also proposes every subset of the ALLSETS_N nearest idle bases as a member set. Off is exactly the option
generation before; on, the subsets are all evaluated (2^8 - 1 at 8 idle bases) and runs stay valid."""
import pytest

from forge.exec.fleet import Fleet
from forge.mission.world import generate

KW = dict(premerge=True, prune=True, r1=True, lam=0.01657, score='lam', exact_keys=True)


def _key(o):
    return (tuple(o.members), o.n, o.value, o.t_end, o.shape if hasattr(o, 'shape') else None)


def test_subset_count_at_8_bases_and_off_is_a_prefix_of_on():
    w = generate(0, n_bases=8, load=3, scale=3)
    f = Fleet(w, 'splitmerge', 0, **KW)
    f.ALLSETS = True
    idle = list(f.bodies)
    assert sum(len(f.us(b)) for b in idle) == 8
    seen = []
    ev = f._eval

    def rec(task, members, units, shape, t, latched, mounts=None):
        seen.append((tuple(u.id for u in units), shape))
        return ev(task, members, units, shape, t, latched, mounts)
    f._eval = rec
    f._all_sets(w.tasks[0], idle, None, 0.0)
    del f._eval
    assert len({u for u, _ in seen}) == 255                       # every non-empty subset of the 8 bases
    assert len(seen) == len(set(seen)) == 8 + 2 * (255 - 8)       # singles as rows; larger sets row and block
    f2 = Fleet(w, 'splitmerge', 0, **KW)
    f2.ALLSETS = False
    for tk in [tk for tk in w.tasks if tk.release <= 0.0]:
        on, off = f.options(tk, idle, 0.0), f2.options(tk, idle, 0.0)
        assert [_key(o) for o in on[:len(off)]] == [_key(o) for o in off]     # the old list, then the subsets


def test_allsets_off_reproduces_the_old_run():
    w = generate(1, n_bases=6, load=3, scale=3)
    a = Fleet(w, 'splitmerge', 1, **KW)
    assert a.ALLSETS is False                                     # the default

    class Old(Fleet):
        def _all_sets(self, task, cand, need, t):
            return []
    b = Old(w, 'splitmerge', 1, **KW)
    b.ALLSETS = True
    assert (a.run(), a.log) == (b.run(), b.log)


@pytest.mark.parametrize('n', [6, 12])
def test_allsets_runs_are_valid(n):
    w = generate(2, n_bases=n, load=3, scale=3)
    on = Fleet(w, 'splitmerge', 2, **KW)
    on.ALLSETS = True
    r = on.run()
    assert 0.0 <= r['frac'] <= 1.0 and r['tasks_done'] <= r['n_tasks']
    off = Fleet(w, 'splitmerge', 2, **KW)
    off.ALLSETS = False
    assert off.run()['n_tasks'] == r['n_tasks']


def test_instance_flag_reaches_clones_and_leaves_the_class_alone():
    f = Fleet(generate(0, n_bases=4, load=1, scale=3), 'splitmerge', 0, **KW)
    f.ALLSETS = True
    assert f.clone().ALLSETS is True and Fleet.ALLSETS is False
