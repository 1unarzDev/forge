"""GEN-REP property test: random-grammar bodies compile in MuJoCo (catalogue v1) and settle.

A COMPILE CHECK, NOT A RESULT (the simulator is used before its v1.0 gate): it says the grammar's bodies are
well-formed models.  Size: GEN_REP_N bodies (default 150 here); the 10 000-body run is
docs/experiments/GEN/rep/compile_check.py (summary kept in docs/experiments/GEN/rep/data/compile10k.log)."""
import os
os.environ.setdefault('FORGE_CATALOG', 'v1')

import copy

import numpy as np
import pytest

from forge.gen import bodyspec as B, canon, checker as C, grammar as Gm

N = int(os.environ.get('GEN_REP_N', '150'))


def test_sampled_bodies_compile_and_settle():
    pytest.importorskip('mujoco')
    stock = Gm.inventory('large')
    bodies, tries = canon.sample(N, seed=1701, grammar=Gm.Grammar(stock=stock))
    slow = []
    for b in bodies:
        assert B.validate(b, stock=stock, max_units=16) == []
        r = C.sim_settle(b)
        assert r['compiled'], (r['error'], b.types)
        assert r['finite'] and r['warnings'] == 0, b.types
        if not r['settled']:
            r = C.sim_settle(b, T=8.0)
        if not r['settled']:
            slow.append(b)
    # a body with a winch can keep moving: its line end is an undamped pendulum under a stiff position servo.
    # 10 000-body run: every body compiles and stays finite; the share at rest is in rep/data/compile10k.log.
    assert all('winch' in b.types for b in slow)
    assert len(slow) <= max(1, N // 100)


def test_library_and_loop_bodies_compile_and_stand():
    pytest.importorskip('mujoco')
    for arm, base in [(None, ('W2', 1, 0, 0, 0.0, 0.0, (), 0)), ((('B400',), 'G', 'T'), ('W4h', 2, 0, 1, 0.0, 0.0, (), 1)),
                      ((('JH16', 'B300', 'JLb'), 'G', 'T'), ('T2', 1, 1, 0, 0.0, 0.3, (), 0)),
                      (None, ('W4b', 1, 0, 1, 0.3, 0.3, (0.3, 0.3), 0))]:
        r = C.sim_settle(B.from_library_key(arm, base))
        assert r['compiled'] and r['settled'] and r['upright'], (arm, base, r)
    g = Gm.Grammar(stock=Gm.inventory('large'))
    s = g.reset()
    for u, port, typ in [(0, 'z+', 'hubH'), (0, 'x-', 'packE'), (2, 'z+', 'hubB')]:
        g.step(s, next(a for a in g.actions(s) if a[:4] == ('attach', u, port, typ)))
    g.step(s, g.closures(s)[0])
    for u, port in [(0, 'y+'), (0, 'y-')]:
        g.step(s, next(a for a in g.actions(s) if a[:4] == ('attach', u, port, 'wheel')))
    g.step(s, next(a for a in g.actions(s) if a[:5] == ('attach', 2, 'x+', 'caster', 'x-')       # the roll that puts it on the ground
              and g.legal(g.step(copy.deepcopy(s), a))[2]))
    g.step(s, ('stop',))
    r = C.sim_settle(g.spec(s))
    assert r['compiled'] and r['settled'] and r['upright'], r
    assert all(n == 0 for _, n in C.pose_collisions(B.from_library_key((('B400',), 'G', 'T'), ('W2', 1, 0, 0, 0.0, 0.0, (), 0))))
