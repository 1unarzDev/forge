"""Seed-block guards: runners refuse seeds outside the declared block, and fresh blocks need the method tag."""
import subprocess
import sys

import pytest

from forge import blocks


def test_blocks_disjoint_and_declared():
    rs = list(blocks.BLOCKS.values())
    for i, a in enumerate(rs):
        for b in rs[i + 1:]:
            assert not set(a) & set(b)
    assert len(blocks.BLOCKS['fresh8']) == 96 and len(blocks.BLOCKS['fresh20']) == 24


def test_wrong_block_raises():
    with pytest.raises(blocks.BlockError):
        blocks.check([29841], 'dev')
    with pytest.raises(blocks.BlockError):
        blocks.check([5], 'fresh8', tag_check=False)
    with pytest.raises(blocks.BlockError):
        blocks.check([29940], 'fresh8', tag_check=False)          # reserved, undeclared
    assert blocks.check([0, 23], 'dev') == [0, 23]
    assert blocks.check([29841, 29936], 'fresh8', tag_check=False) == [29841, 29936]


@pytest.mark.parametrize('script', ['scripts/bench_auction.py', 'scripts/bench_baselines.py'])
def test_runner_refuses_fresh_seed_on_dev_block(script):
    r = subprocess.run([sys.executable, script, '--seed-list', '29841', '--block', 'dev', '--train', '1'],
                       capture_output=True, text=True, env={'PYTHONPATH': '.', 'PATH': '/usr/bin:/bin'}, timeout=120)
    assert r.returncode != 0 and 'BlockError' in r.stderr
