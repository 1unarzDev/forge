"""Fleet.PARALLEL_RELEASE (on by default since 52a06b3f): units leaving one body in the same event round release in parallel."""
from forge.exec.fleet import T_SPLIT, BodyS, Fleet
from forge.mission.world import generate_v2


def test_rest_idle_at_once_and_whole_rest_waits_for_release():
    w = generate_v2(3, n_bases=8, load=4, scale=3)
    prev = Fleet.PARALLEL_RELEASE
    try:
        Fleet.PARALLEL_RELEASE = True
        f = Fleet(w, 'splitmerge', 0, score='lam', lam=0.02, prune=True, r1=True, premerge=True)
        units = [u for s in f.bodies.values() for u in s.units]
        f.bodies = {0: BodyS(0, units[:4], w.depot, 0.0)}
        f.next_id = 1
        task = next(tk for tk in w.tasks if tk.kind == 'move' and tk.divisible)
        job = next(j for j in f.options(task, [0], 0.0) if j.n == 1)
        f.commit(job, 0.0)
        rest = [s for s in f.bodies.values() if len(s.units) == 3]
        assert len(rest) == 1 and rest[0].free == 0.0 and rest[0].rel == T_SPLIT
        def ref_ends(free, t, n):
            ref = Fleet(w, 'splitmerge', 0, score='lam', lam=0.02, prune=True, r1=True, premerge=True)
            ref.bodies, ref.remaining = {9: BodyS(9, list(rest[0].units), w.depot, free)}, dict(f.remaining)
            return sorted(j.t_end for j in ref.options(task, [9], t) if j.n == n)
        # a job peeling another unit off the rest starts now, as off a body with no release pending (one T_SPLIT)
        peel = sorted(j.t_end for j in f.options(task, [rest[0].id], 0.0) if j.n == 1)
        assert peel and peel == ref_ends(0.0, 0.0, 1)
        # a job taking the rest whole cannot start before the release ends
        whole = sorted(j.t_end for j in f.options(task, [rest[0].id], 0.0) if j.n == 3)
        assert whole and whole == ref_ends(T_SPLIT, T_SPLIT, 3)
    finally:
        Fleet.PARALLEL_RELEASE = prev


def test_runs_valid():
    w = generate_v2(3, n_bases=8, load=4, scale=3)
    prev = Fleet.PARALLEL_RELEASE
    try:
        Fleet.PARALLEL_RELEASE = True
        f = Fleet(w, 'splitmerge', 0, score='lam', lam=0.02184, prune=True, r1=True, premerge=True)
        r = f.run()
    finally:
        Fleet.PARALLEL_RELEASE = prev
    assert 0.0 <= r['value'] <= r['worth'] + 1e-9
    assert sorted(u for s in f.bodies.values() for u in s.units) == list(range(8))
