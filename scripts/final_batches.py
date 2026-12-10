"""The fresh batches of the measurement plan (docs/BENCHMARKS.md §Final evaluation) as exact dist.py commands.

  python scripts/final_batches.py                 # print every batch, in plan order
  python scripts/final_batches.py --batch F1      # one batch

Tuned parameters come from results/final/paper-method-v1/params.json (committed with the method tag); nothing is tuned
here. Every command runs on a fresh block, so the runners also check the tag, a clean tree and the headline flags.
Outputs: results/dist/<batch tag>/ on the boxes; `dist.py pull <tag>` copies them to results/dist/<tag>/, and the lead
moves them under results/final/paper-method-v1/<batch>/ (one condition per directory) for scripts/analyze_final.py.
bench_fixed batches (F1-fixed) come from the fixed harness's own command file, results/fixed/final_commands.txt."""
import argparse
import json
import os
import shlex

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARAMS = os.path.join(ROOT, 'results', 'final', 'paper-method-v1', 'params.json')
HEAD = ['--world', 'v2', '--exact-keys', '--budget', '1056']
ALNS8 = '{"budget": 256, "temp": 0.01, "ops": "all", "prefix": null, "seeds": 6}'
ALNS20 = '{"budget": 16, "temp": 0.01, "ops": "all", "prefix": null, "seeds": 6}'
RSSI = '{"rounds": 2, "samples": 0}'
RSSI_BIG = '{"rounds": 2, "samples": 0, "useful": 1.0, "incremental": true}'
F1_ARMS = ('alns-greedy,reshape-ssi-known,splitmerge-greedy,splitmerge-rollout,ssi,alns-ssi-frozen,singles,'
           'alns-greedy-kit,splitmerge-greedy-kit')
FRESH8 = '29841-29936'
FIRST24 = '29841-29864'
FIRST12 = '29841-29852'


def auction(tag, seeds, block, P, methods, faults='on', extra=(), alns=ALNS8, rssi=RSSI, bases=8, oracle=True):
    args = HEAD + ['--bases', str(bases), '--block', block, '--methods', methods, '--params', json.dumps(P),
                   '--alns', alns, '--rssi', rssi] + (['--faults', faults] if faults != 'off' else ['--ablation']) \
        + ([] if oracle else ['--no-oracle']) + list(extra)
    return f'python scripts/dist.py run {tag} --seeds {seeds} -- ' + ' '.join(shlex.quote(x) for x in args)


def baselines(tag, seeds, block, BP, only, bases=8):
    args = HEAD + ['--bases', str(bases), '--block', block, '--faults', 'on', '--only', only, '--params',
                   json.dumps(BP), '--reps', '1']
    return (f'python scripts/dist.py run {tag} --seeds {seeds} --script bench_baselines.py -- '
            + ' '.join(shlex.quote(x) for x in args))


def batches(J):
    P8, P20, P50, P100, BP = J['auction8'], J['auction20'], J['auction50'], J['auction100'], J['baselines8']
    out = {}
    out['F1'] = [auction('F1a', FRESH8, 'fresh8', P8, F1_ARMS),
                 baselines('F1b', FRESH8, 'fresh8', BP, 'itags,price-sm,random-sm,menu')]
    out['F8'] = [auction('F8-20', '29941-29964', 'fresh20', P20, 'reshape-ssi-known,splitmerge-greedy,ssi', bases=20,
                         rssi=RSSI_BIG),
                 auction('F8-50', '29965-29976', 'fresh50', P50, 'reshape-ssi-known,splitmerge-greedy,ssi', bases=50,
                         rssi=RSSI_BIG, oracle=False),
                 auction('F8-100', '29977-29988', 'fresh100', P100, 'reshape-ssi-known,splitmerge-greedy,ssi',
                         bases=100, rssi=RSSI_BIG, oracle=False)]
    f9 = []
    for cond in ('on-h0', 'h0.05', 'h1.0', 'lowsoc'):
        f9.append(auction(f'F9-{cond}', FIRST24, 'fresh8', P8, 'alns-greedy,reshape-ssi-known,ssi', faults=cond,
                          oracle=False))
    for name, extra in (('tdock60', ['--t-dock', '60']), ('tdock120', ['--t-dock', '120']),
                        ('pdock90', ['--p-dock', '0.90']), ('smores', ['--connector', 'smores_ep'])):
        f9.append(auction(f'F9-{name}', FIRST24, 'fresh8', P8, 'alns-greedy,reshape-ssi-known,ssi', extra=extra,
                          oracle=False))
    out['F9'] = f9
    f9b = []
    for name, kw in (('heavy05', {'worth_scale': {'heavy': 0.5}}), ('heavy2', {'worth_scale': {'heavy': 2.0}}),
                     ('reach2', {'worth_scale': {'inspect': 2.0, 'reach': 2.0}}), ('dl05', {'deadline_scale': 0.5}),
                     ('dl2', {'deadline_scale': 2.0}), ('noheavysite', {'heavy_site': None})):
        f9b.append(auction(f'F9b-{name}', FIRST24, 'fresh8', P8, 'alns-greedy,splitmerge-greedy,ssi',
                           extra=['--world-kw', json.dumps(kw)], oracle=False))
    out['F9b'] = f9b
    out['F7'] = [f'python scripts/bench_oracle.py --world v2 --exact-keys --block fresh8 --seed-list '
                 f'{",".join(map(str, range(29841, 29853)))} --params {shlex.quote(json.dumps(P8))} '
                 f'--methods alns-greedy,splitmerge-greedy,ssi --workers 6 --out results/final/paper-method-v1/F7/oracle.csv']
    out['F4off'] = [auction('F4off', FRESH8, 'fresh8', P8, 'alns-greedy,splitmerge-greedy,ssi', faults='off',
                            oracle=False)]
    out['F3b'] = [auction('F3b', FRESH8, 'fresh8', P8, 'splitmerge-greedy-all,alns-greedy-all', oracle=False)]
    out['F8long'] = [auction('F8-20long', '29941-29964', 'fresh20', P20, 'alns-greedy,splitmerge-rollout', bases=20,
                             alns=ALNS20, oracle=False)]
    return out


ORDER = ('F1', 'F8', 'F9', 'F9b', 'F7', 'F4off', 'F3b', 'F8long')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch', default='')
    ap.add_argument('--params', default=PARAMS)
    a = ap.parse_args()
    with open(a.params) as f:
        J = json.load(f)
    B = batches(J)
    for k in ORDER:
        if a.batch and k != a.batch:
            continue
        print(f'# {k}')
        for c in B[k]:
            print(c)


if __name__ == '__main__':
    main()
