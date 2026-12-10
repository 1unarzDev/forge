"""Seed blocks for evaluation runs, and the guard every runner calls before it builds a mission.

Blocks (declared 2026-12-07, before the method tag; fresh blocks follow the tag-hash rule of paper-world-v1):
  dev      0..999          method development, dev comparisons, power estimates
  train    1000..9999      tuning (1000+), design (2000+), learned-value val (5000+)
  fresh8   29841..29936    paper numbers, 8 bases (96 missions)
  fresh20  29941..29964    paper numbers, 20 bases (24)
  fresh50  29965..29976    paper numbers, 50 bases (12)
  fresh100 29977..29988    paper numbers, 100 bases (12)
  fresh8b  29989..30036    paper numbers, 8 bases, second block (48; F1-fixed runs fresh8 + fresh8b = 144; declared 06:15Z)
A fresh block may only be run from a commit that contains the method tag (git tag METHOD_TAG). Any seed in
29000..30999 outside the declared fresh blocks is refused. The guard raises; it never warns."""
import hashlib
import json
import os
import subprocess

METHOD_TAG = 'paper-method-v1'
BLOCKS = {'dev': range(0, 1000), 'train': range(1000, 10000), 'fresh8': range(29841, 29937),
          'fresh20': range(29941, 29965), 'fresh50': range(29965, 29977), 'fresh100': range(29977, 29989),
          'fresh8b': range(29989, 30037)}
FRESH = tuple(k for k in BLOCKS if k.startswith('fresh'))
RESERVED = range(29000, 31000)


class BlockError(RuntimeError):
    pass


def _tag_in_head():
    r = subprocess.run(['git', 'merge-base', '--is-ancestor', METHOD_TAG, 'HEAD'], capture_output=True)
    return r.returncode == 0


def _tag_clean():
    """HEAD's forge/ and scripts/ are identical to the tagged commit (only seeds may change after the tag)."""
    r = subprocess.run(['git', 'diff', '--quiet', METHOD_TAG, 'HEAD', '--', 'forge', 'scripts'], capture_output=True)
    return r.returncode == 0


ENV = 'FORGE_SEEDS_OK'          # reserved seeds a guarded runner declared; world.generate refuses any other reserved seed


def allow(seeds):
    """Declare reserved seeds this process (and its pool workers, via the environment) may generate."""
    ok = set(map(int, filter(None, os.environ.get(ENV, '').split(',')))) | {s for s in seeds if s in RESERVED}
    os.environ[ENV] = ','.join(map(str, sorted(ok)))


def world_ok(seed):
    """Called by forge.mission.world.generate: a reserved seed needs a guarded runner's declaration."""
    if int(seed) in RESERVED and str(int(seed)) not in os.environ.get(ENV, '').split(','):
        raise BlockError(f'seed {seed} is reserved (29000..30999); only a guarded runner with --block fresh* may '
                         f'generate it')


def check(seeds, block, tag_check=True):
    """Raise BlockError unless every seed lies in `block`, and (fresh blocks) HEAD contains the method tag."""
    if block not in BLOCKS:
        raise BlockError(f'unknown seed block {block!r}; declared: {sorted(BLOCKS)}')
    seeds = [int(s) for s in seeds]
    bad = [s for s in seeds if s not in BLOCKS[block]]
    if bad:
        raise BlockError(f'seeds {bad[:8]} are outside block {block} ({BLOCKS[block].start}..{BLOCKS[block].stop - 1})')
    if block not in FRESH and any(s in RESERVED for s in seeds):
        raise BlockError(f'block {block} may not use reserved seeds 29000..30999')
    if block in FRESH and tag_check and not _tag_in_head():
        raise BlockError(f'fresh block {block} requires a commit containing tag {METHOD_TAG}')
    if block in FRESH and tag_check and not _tag_clean():
        raise BlockError(f'fresh block {block}: forge/ or scripts/ differ from tag {METHOD_TAG} (only seeds may change)')
    if block in FRESH:
        allow(seeds)
    return seeds


def fresh_flags(a, block, tuned):
    """On a fresh block the headline settings are required, and nothing may be tuned: raise otherwise."""
    if block not in FRESH:
        return
    bad = []
    if getattr(a, 'world', 'v2') != 'v2':
        bad.append('--world v2')
    if getattr(a, 'faults', 'on') in (None, '', 'off') and not getattr(a, 'ablation', False):
        bad.append('--faults <condition> (or --ablation for the idealised rows)')
    if not getattr(a, 'exact_keys', True):
        bad.append('--exact-keys')
    if tuned:
        bad.append('--params (fresh runs never tune)')
    if bad:
        raise BlockError(f'fresh block {block} requires: ' + ', '.join(bad))


def meta(a, P=None):
    """Run settings written into every row (the analysis refuses a batch that mixes them)."""
    keys = ('world', 'faults', 'exact_keys', 'connector', 'world_kw', 't_dock', 'p_dock', 'block', 'alns', 'K')
    m = {k: getattr(a, k) for k in keys if hasattr(a, k)}
    if P is not None:
        m['params'] = hashlib.sha1(json.dumps(P, sort_keys=True, default=str).encode()).hexdigest()[:10]
    return json.dumps(m, sort_keys=True, default=str)


def add_arg(ap):
    ap.add_argument('--block', default='dev', choices=sorted(BLOCKS),
                    help='declared seed block (forge/blocks.py); the runner refuses seeds outside it')
    ap.add_argument('--ablation', action='store_true', help='fresh block, idealised execution (faults off) on purpose')
