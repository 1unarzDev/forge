"""Run one method on one mission of the frozen paper world with the executor's opt-in replay log on, and dump the
run (result, decision log, replay records) to JSON for scripts/viz/replay.py.

  python scripts/viz/run_replay.py --seed 3 --method alns-greedy
  python scripts/viz/run_replay.py --seed 3 --method ssi

Methods are built exactly as scripts/bench_auction.py builds them (same constructor arguments), with
Fleet.EXACT_KEYS = True. Params default to the frozen-world re-tune (RETUNE; W_A = the earlier W-a line) and the ALNS defaults
of bench_auction; pass --params / --alns to use another line. Dev seeds only (0-11): the final seeds are refused.
"""
import argparse
import json
import os
import subprocess
import sys
import time

from forge.exec.baselines import SSIFleet
from forge.exec.fleet import Fleet, Rollout
from forge.mission.world import generate_v2
from forge.plan.alns import OPS, ALNSFleet

W_A = {"greedy": {"lam": 0.01657, "premerge": True}, "ssi": {"partition": [2, 2, 2, 1, 1], "lam": 0.005}}
RETUNE_0 = {"greedy": {"lam": 0.02184, "premerge": True}, "ssi": {"partition": [3, 2, 2, 1], "lam": 0.01}}   # re-tune before the kit-aware SSI kit
RETUNE = {"greedy": {"lam": 0.02184, "premerge": True}, "ssi": {"partition": [3, 1, 1, 1, 1, 1], "lam": 0.02}}  # kit-aware SSI (main bc1a705e)
ALNS = {"budget": 256, "temp": 0.01, "ops": "all", "prefix": None, "seeds": 6}
OPT = dict(prune=True, r1=True)


def js(x):
    if isinstance(x, dict):
        return {str(k): js(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [js(v) for v in x]
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--method', required=True,
                    choices=['alns-greedy', 'ssi', 'splitmerge-greedy', 'splitmerge-rollout'])
    ap.add_argument("--params", default=json.dumps(RETUNE))
    ap.add_argument('--alns', default=json.dumps(ALNS))
    ap.add_argument('--K', type=int, default=6)
    ap.add_argument('--out', default='results/viz/runs')
    a = ap.parse_args()
    if not 0 <= a.seed <= 11:
        sys.exit('dev seeds 0-11 only (final seeds 29841+ are reserved)')
    Fleet.EXACT_KEYS = True
    P = json.loads(a.params)
    al = json.loads(a.alns)
    w = generate_v2(a.seed, n_bases=8, load=4, scale=3)
    g = P['greedy']
    if a.method == 'alns-greedy':
        f = ALNSFleet(w, budget=al['budget'], temp=al['temp'], ops=OPS, prefix=al['prefix'], seeds=al['seeds'],
                      base='greedy', seed=a.seed, rseed=a.seed, **g, **OPT)
    elif a.method == 'ssi':
        f = SSIFleet(w, seed=a.seed, partition=tuple(P['ssi']['partition']), lam=P['ssi']['lam'])
    elif a.method == 'splitmerge-greedy':
        f = Fleet(w, 'splitmerge', a.seed, score='lam', **g, **OPT)
    else:
        f = Rollout(w, K=a.K, seed=a.seed, **g, **OPT)
    f.replay = []
    init = [f._replay_body(b) for b in f.bodies]
    t0 = time.time()
    r = f.run()
    secs = time.time() - t0
    commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(['git', 'status', '--porcelain', 'forge'], capture_output=True,
                                text=True).stdout.strip())
    params = dict(P, alns=al) if a.method == 'alns-greedy' else (dict(P, K=a.K) if 'rollout' in a.method else P)
    out = dict(seed=a.seed, method=a.method, world=w.name,
               world_cfg='world.V2 (paper-world-v1): generate_v2(seed, n_bases=8, load=4, scale=3)',
               params=params, exact_keys=True, commit=commit + ('+dirty' if dirty else ''), secs=round(secs, 1),
               result=r, init_bodies=js(init), final_bodies=js([f._replay_body(b) for b in f.bodies]),
               parallel_release=bool(f.PARALLEL_RELEASE), frozen_kit=getattr(f, 'kit', Fleet.FROZEN_KIT),
               mount_premerge=bool(f.MOUNT_PREMERGE),
               policy=f.policy, premerge=bool(getattr(f, 'premerge', False)), log=[list(e) for e in f.log], replay=js(f.replay), stats=getattr(f, 'stats', None))
    os.makedirs(a.out, exist_ok=True)
    fn = os.path.join(a.out, f'{a.method}_s{a.seed}.json')
    with open(fn, 'w') as fh:
        json.dump(out, fh)
    print(fn, r, f'{secs:.0f} s', flush=True)


if __name__ == '__main__':
    main()
