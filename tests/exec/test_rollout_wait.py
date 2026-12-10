"""Rollout's WAIT candidate (forge/exec/fleet.py Rollout.WAIT): the base greedy's own choice, an option or WAIT, is
always among the candidates; wherever WAIT does not win, the decision is exactly the one of the code before WAIT
(always commit the best of the top-K); WAIT is valued by a clone that resumes at the next event."""
import math

from forge.exec.fleet import Fleet, Rollout
from forge.mission.world import generate

KW = dict(premerge=True, prune=True, r1=True, lam=0.01657, score='lam')


class Checked(Rollout):
    """Rollout that, at every decision, also computes the pre-WAIT choice and greedy's choice on the same state."""

    def choose(self, opts, t):
        new = Rollout.choose(self, opts, t)
        self.WAIT = False
        try:
            old = Rollout.choose(self, opts, t)
        finally:
            del self.WAIT
        g = Fleet.choose(self, opts, t)
        ranked = sorted(opts, key=lambda o: -self.score_of(o, t))[:self.K]
        self.stats['n'] += 1
        if opts:
            assert g is None or g in ranked                     # greedy's option is a candidate (WAIT always is)
        if new is not None:
            assert new is old                                   # WAIT did not win: the pre-WAIT decision
        elif opts:
            self.stats['wait'] += 1
            self.stats['greedy_waits'] += g is None
        return new


def _run(cls, s, K=3, n=6, load=3, **x):
    w = generate(s, n_bases=n, load=load, scale=3)
    f = cls(w, K=K, seed=s, exact_keys=True, **KW, **x)
    f.stats = dict(n=0, wait=0, greedy_waits=0)
    return f, f.run()


def test_wait_only_changes_decisions_where_it_wins_and_greedy_is_a_candidate():
    tot = dict(n=0, wait=0, greedy_waits=0)
    for s in (0, 1, 2):
        f, _ = _run(Checked, s)
        for k in tot:
            tot[k] += f.stats[k]
    assert tot['n'] > 20 and tot['wait'] > 0, tot


def test_wait_off_reproduces_the_old_rollout_run():
    """Rollout.WAIT = False is the code before WAIT: the same run as a rollout whose WAIT is never valued."""
    class NoWait(Rollout):
        def wait_value(self, t, until=math.inf):
            return -math.inf
    for s in (0, 1):
        w = generate(s, n_bases=6, load=3, scale=3)
        old = Rollout(w, K=3, seed=s, exact_keys=True, **KW)
        old.WAIT = False
        ref = NoWait(w, K=3, seed=s, exact_keys=True, **KW)
        assert (old.run(), old.log) == (ref.run(), ref.log)


def test_wait_value_without_a_next_event_is_the_current_value():
    w = generate(0, n_bases=4, load=1, scale=3)
    f = Rollout(w, K=2, seed=0, exact_keys=True, **KW)
    for s in f.bodies.values():
        s.free = 0.0
    assert f.wait_value(0.0) == f.value
    assert f.wait_value(0.0, until=-1.0) == f.value
    assert math.isfinite(f.wait_value(0.0))
