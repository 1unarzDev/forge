"""Fleet.UNMOUNT: a split/merge base carrying an arm or gripper may unmount it at the depot to serve a tote order."""
from forge.exec.fleet import T_MOUNT, Fleet
from forge.mission.world import generate_v2


def _fleet(w, **kw):
    return Fleet(w, 'splitmerge', 0, score='lam', lam=0.02, prune=True, r1=True, premerge=True, **kw)


def test_unmount_option_restores_slot_and_pool():
    w = generate_v2(9, n_bases=8, load=4, scale=3)
    task = next(tk for tk in w.tasks if tk.kind == 'move' and tk.divisible)
    try:
        for flag in (False, True):
            Fleet.UNMOUNT = flag
            f = _fleet(w)
            b = next(iter(f.bodies))
            u = f.units[f.bodies[b].units[0]]
            u.att.append('arm')
            f.pool['arm'] -= 1
            opts = f.options(task, [b], 0.0)
            un = [o for o in opts if any(v.startswith('-') for v in o.mounts.values())]
            if not flag:
                assert not un
                continue
            assert un and all(o.mounts == {u.id: '-arm'} for o in un)
            pool0 = f.pool['arm']
            f.commit(un[0], 0.0)
            assert 'arm' not in f.units[u.id].att and f.pool['arm'] == pool0 + 1
    finally:
        Fleet.UNMOUNT = False


def test_unmount_runs_exact_and_valid():
    w = generate_v2(9, n_bases=8, load=4, scale=3)
    try:
        Fleet.UNMOUNT = True
        a, b = _fleet(w), _fleet(w, incremental=False)
        ra, rb = a.run(), b.run()
    finally:
        Fleet.UNMOUNT = False
    assert ra == rb and a.log == b.log                      # incremental option cache stays exact (pool in context)
    assert 0.0 <= ra['value'] <= ra['worth'] + 1e-9
    assert all(v >= 0 for v in a.pool.values())
    assert sorted(u for s in a.bodies.values() for u in s.units) == list(range(8))
    assert T_MOUNT > 0
