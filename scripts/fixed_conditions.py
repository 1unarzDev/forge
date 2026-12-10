"""Paper conditions of the equal-resource fleet comparison (forge vs designed fixed fleets) on the frozen world
(paper-world-v1, world.V2: phases off, manip on). Prints one scripts/bench_fixed.py command per (condition, side), or
writes N balanced lane scripts.

  python scripts/fixed_conditions.py --set paper --tune --lanes 2 --dir results/fixed/final8   # tune-only lanes
  python scripts/fixed_conditions.py --seeds 29841-29888 --set paper              # print evaluation commands
  python scripts/fixed_conditions.py --seeds 29841-29888 --set paper --lanes 2 --dir results/fixed/final8
  python scripts/fixed_conditions.py --list                                        # conditions and what they test

Two stages. Tuning (--tune) is never on test seeds. The headline is the sampled physical layer (--faults on, F0on):
it is tuned once on 48 training missions (2000-2047; tuning-noise rule), the modular grid exhaustively at budget
2112 (44 greedy configs x 48), the fixed designs to convergence at FIXED_DB = 8448, with the equal-budget (2112)
design kept as the controlled variant F0onb, evaluated next to every fixed row that uses F0on. Shift (S03, OFF,
SHV, map shifts) and overhead rows (o*) evaluate F0on's tuning under the layer, so they change only the test missions
or the hardware. Conditions with their own A world, connector or inventory (P3, SMAN, L1, A1, fConn, fBal, fMass,
fCost*, and the oracle designers POFF / PSHV; P3's fixed side is S03's oracle designer, F0on's is SFX's) are tuned
the same way under the layer. F0 (physical layer off, 24 missions; F0b its 528 design) is the design-condition
row, and SFX evaluates it under the layer. Each tuneset is stored as results/fixed/designs/<tuneset>.json;
evaluation reads it (--params @...) and tunes nothing. Seeds: --seed-list is explicit and checked against --block
(forge/blocks.py) by the runner.
"""
import argparse
import json
import shlex

MIX = {'move_small': 0.40, 'move_heavy': 0.20, 'reach': 0.15, 'inspect': 0.15, 'tow': 0.10}
NOMAN = {'share': 0.0}
FULL = 'alns-greedy,splitmerge-rollout,splitmerge-greedy,ssi,singles,alns-ssi-frozen,oracle'
LITE = 'alns-greedy,splitmerge-greedy,ssi,oracle'
OVM = 'alns-greedy,splitmerge-greedy'
PF0 = '@results/fixed/designs/F0.json'
PF0ON = '@results/fixed/designs/F0on.json'
OFFMENU = {'manip': {'share': 0.4}, 'tow_mass': [20, 80]}
HEAVY = {'crate_mass': [50, 110], 'heavy_site': [0.5, 0.5]}
FIXED_DB = 8448             # fixed designs are tuned to convergence (16x the modular budget; the modular grid saturates)
CONTROLLED = {'F0': 'F0b', 'F0on': 'F0onb'}    # equal-budget fixed design (= the modular budget), controlled variant
PRIMARY = {'F0on': 'F0on_alns'}   # designer stage 2: top-8 fixed-ssi designs of each budget re-scored under fixed-alns
RESCORE_K = 8
HEADLINE_TUNE = ['--train', '48', '--budget', '2112']     # tuning-noise rule: headline tuned once on >= 48 missions
HL = ['--faults', 'on']                                   # the headline condition: sampled physical layer
HLT = HL + HEADLINE_TUNE                                  # own tuneset under the headline (48 missions, layer on)


def tilt(cluster, f=3.0):
    return {k: round(v * (f if k in cluster else 1.0), 4) for k, v in MIX.items()}


# name: (sets, sides, A, B, extra args, what it tests)
C = {
    'F0on': ('paper,core', 'both', {}, None, ['--methods', FULL, '--faults', 'on'] + HEADLINE_TUNE,
             'headline: A = B = frozen V2 under the sampled physical layer (energy, docks, variance + wear, PCoE pack, '
             'hazard 0.2/h); monolithic robots: no dock stages or latch faults, a failed base stays degraded; tuned '
             'on 48 training missions (modular grid exhaustive at 2112 = 44 greedy configs x 48; fixed designs 8448, '
             'equal-budget variant F0onb at 2112)'),
    'F0': ('paper,core', 'both', {}, None, ['--methods', FULL, '--params', PF0],
           'A = B = frozen V2, physical layer off (reference for every faults-off condition below)'),
    'P3': ('paper,core', 'both', {'phases': [3, 3]}, None, ['--methods', FULL] + HLT,
           'A = B = V2_PHASES (strong within-mission demand phases, assumed strength)'),
    'S03': ('paper,core', 'both', {}, {'phases': [3, 3]}, ['--params', PF0ON] + HL,
            'shift (a): designed/tuned on V2, tested on V2_PHASES (oracle designer: P3 fixed)'),
    'SMAN': ('paper,core', 'both', {'manip': NOMAN}, {}, HLT,
             'shift: manipulation tasks unseen in design/tuning (arms, grippers in inventory), present at test'),
    'oIdeal': ('paper,core', 'modular', {}, None, ['--methods', OVM, '--connector', 'monolithic', '--params', PF0ON] + HL,
               'forge with an ideal connector (no face mass, no latch limit): connector overhead'),
    'oFree': ('paper,core', 'modular', {}, None, ['--methods', OVM, '--connector', 'monolithic', '--t-dock', '0',
                                                  '--p-dock', '1', '--params', PF0ON] + HL,
              'forge with ideal connector and free, certain docking: all modular overhead removed'),
    'oQC40': ('paper,core', 'modular', {}, None, ['--methods', OVM, '--connector', 'qc40', '--params', PF0ON] + HL,
              'stronger latch (ATI QC-40, 0.86 kg/face): does it close the litter gap?'),
    'oHOT': ('paper,core', 'modular', {}, None, ['--methods', OVM, '--connector', 'hotdock', '--params', PF0ON] + HL,
             'strongest latch (HOTDOCK, 1.36 kg/face)'),
    'fConn': ('paper,core', 'fixed', {}, None, ['--connector', 'f100_assumed'] + HLT,
              'fixed fleet that pays connector faces and latch limits (isolates the monolithic advantage)'),
    'fBal': ('paper,core', 'fixed', {}, None, ['--connector', 'monolithic-mass'] + HLT,
             'equal mass: rigid robots carrying the F-100 faces\' mass as frame mass (traction ballast kept)'),
    'fMass': ('paper', 'fixed', {}, None, ['--bonus', json.dumps({'lifter': 2, 'camera': 2})] + HLT,
              'mass reinvested: the fixed fleet spends faces it saves on 2 lifters + 2 cameras (4.26 kg of the '
              '6.24 kg saved: NOT equal mass; fBal is the equal-mass row)'),
    'fCost1': ('paper', 'fixed', {}, None, ['--bonus', json.dumps({'Bm312': 1})] + HLT,
               'equal cost sweep: fixed fleet with +1 base (connector + docking hardware worth 1/8 of the bases)'),
    'fCost2': ('paper', 'fixed', {}, None, ['--bonus', json.dumps({'Bm312': 1, 'Bm117': 1})] + HLT, '+2 bases'),
    'fCost3': ('paper', 'fixed', {}, None, ['--bonus', json.dumps({'Bm312': 2, 'Bm117': 1})] + HLT, '+3 bases'),
    'oQC20': ('paper,overhead', 'modular', {}, None, ['--methods', OVM, '--connector', 'qc20', '--params', PF0ON] + HL,
              'connector sweep (ATI QC-20)'),
    'oQC11': ('paper,overhead', 'modular', {}, None, ['--methods', OVM, '--connector', 'qc11', '--params', PF0ON] + HL,
              'connector sweep (ATI QC-11, lighter than F-100)'),
    'oT0': ('overhead', 'modular', {}, None, ['--methods', OVM, '--t-dock', '0', '--p-dock', '1', '--params', PF0ON] + HL,
            'dock time 0'),
    'oT60': ('overhead', 'modular', {}, None, ['--methods', OVM, '--t-dock', '60', '--params', PF0ON] + HL, 'dock 60 s'),
    'oT120': ('paper,overhead', 'modular', {}, None, ['--methods', OVM, '--t-dock', '120', '--params', PF0ON] + HL,
              'dock 120 s'),
    'oT240': ('overhead', 'modular', {}, None, ['--methods', OVM, '--t-dock', '240', '--params', PF0ON] + HL, 'dock 240 s'),
    'S06': ('map', 'both', {}, {'phases': [6, 3]}, ['--params', PF0ON] + HL, 'shift to phases 6'),
    'SMH': ('map', 'both', {}, {'mix': tilt(('move_heavy', 'tow'))}, ['--params', PF0ON] + HL, 'shift: heavy-tilted mix'),
    'SMP': ('map', 'both', {}, {'mix': tilt(('move_small', 'inspect'))}, ['--params', PF0ON] + HL,
            'shift: parallel-tilted mix'),
    'SMR': ('map', 'both', {}, {'mix': tilt(('reach',))}, ['--params', PF0ON] + HL, 'shift: reach-tilted mix'),
    'SDR': ('map', 'both', {}, {'drift': 5.0}, ['--params', PF0ON] + HL, 'shift: drift 5'),
    'P1': ('map', 'both', {'phases': [1, 3]}, None, [], 'phases 1 (top of the data-supported range)'),
    'P6': ('map', 'both', {'phases': [6, 3]}, None, [], 'phases 6'),
    'L1': ('paper,map', 'both', {'n_lifters': 1}, None, HLT, 'scarcity: 1 lifter'),
    'L4': ('map', 'both', {'n_lifters': 4}, None, [], 'plenty: 4 lifters'),
    'A1': ('paper,map', 'both', {'manip': {'arms': 1}}, None, HLT, 'scarcity: 1 arm'),
    'fBud4': ('map', 'fixed', {}, None, ['--design-budget', '2112'], 'fixed design with 4x the tuning budget'),
    'SFX': ('paper,shift', 'both', {}, None, ['--methods', OVM, '--faults', 'on', '--params', PF0],
            'shift (d): designed/tuned with the physical layer off (F0), evaluated under it (oracle designer: F0on)'),
    'OFF': ('paper,shift', 'both', {}, OFFMENU, ['--methods', OVM, '--params', PF0ON] + HL,
            'shift (b): off-menu mix, manip share 0.4, tow 20-80 kg (oracle designer: POFF)'),
    'SHV': ('paper,shift', 'both', {}, HEAVY, ['--methods', OVM, '--params', PF0ON] + HL,
            'shift (c): heavier crates 50-110 kg, heavy-site shares 0.5/0.5 (oracle designer: PSHV)'),
    'POFF': ('paper,shift', 'fixed', OFFMENU, None, HLT, 'oracle designer for OFF: fixed fleet designed on the shift'),
    'PSHV': ('paper,shift', 'fixed', HEAVY, None, HLT, 'oracle designer for SHV: fixed fleet designed on the shift'),
}
for tag, mix in (('f1H', {'move_heavy': 1.0}), ('f1T', {'move_small': 1.0}), ('f1R', {'reach': 1.0}),
                 ('f1W', {'tow': 1.0}), ('f1I', {'inspect': 1.0}), ('f2HT', {'move_small': 0.4, 'move_heavy': 0.2}),
                 ('f2RW', {'reach': 0.15, 'tow': 0.1}), ('f3HTR', {'move_small': 0.4, 'move_heavy': 0.2, 'reach': 0.15}),
                 ('f5', None)):
    C[tag] = ('map,family', 'both', {'manip': NOMAN, **({'mix': mix} if mix else {})}, None, [],
              'family variety (no manipulation tasks): ' + ('+'.join(mix) if mix else 'all five families'))


def seeds_of(spec):
    out = []
    for part in spec.split(','):
        lo, _, hi = part.partition('-')
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def tuneset(n):
    """Which tuning a condition evaluates: 'F0on' (the headline tuning: shift and overhead rows), 'F0' (faults-off
    design-condition tuning: SFX) or its own (its A world, connector, bonus inventory or design budget, tuned under the
    headline layer on 48 missions). Stored as results/fixed/designs/<tuneset>.json."""
    ex = C[n][4]
    return 'F0on' if PF0ON in ex else ('F0' if PF0 in ex else n)


def design_file(n):
    return f'results/fixed/designs/{tuneset(n)}.json'


def drop(ex, *flags):
    """Remove flags (and their values) from an argument list."""
    out, skip = [], False
    for x in ex:
        if skip:
            skip = False
            continue
        if x in flags:
            skip = True
            continue
        out.append(x)
    return out


def sides_of(n):
    return ('fixed', 'modular') if C[n][1] == 'both' else (C[n][1],)


def fixed_rows(n):
    """(regime, design file, --methods or None) of a condition's fixed side. Under the headline tuneset (F0on) the
    primary fixed design is the designer's ALNS re-score (PRIMARY, with big-alns and the menu oracle), next to the two
    fixed-ssi winners (converged 8448 and equal-budget 2112) under fixed-alns; F0 keeps its 528 controlled row."""
    ts, df = tuneset(n), design_file(n)
    if ts in PRIMARY:
        return [(n + 'A', f'results/fixed/designs/{PRIMARY[ts]}.json', 'fixed-alns,big-alns,oracle'),
                (n, df, 'fixed-alns'), (n + 'b', f'results/fixed/designs/{CONTROLLED[ts]}.json', 'fixed-alns')]
    if ts in CONTROLLED:
        return [(n, df, None), (n + 'b', f'results/fixed/designs/{CONTROLLED[ts]}.json', None)]
    return [(n, df, None)]


def commands(names, seeds, out_dir, workers, bases, block='dev'):
    """Evaluation only: every condition reads its tuned params (--params @designs/<tuneset>.json)."""
    cmds = []
    for n in names:
        _, sides, A, B, extra, _ = C[n]
        for side in sides_of(n):
            rows = fixed_rows(n) if side == 'fixed' else [(n, design_file(n), False)]
            for reg, df, meth in rows:
                ex = drop(extra, '--params') + ['--params', '@' + df]
                if side == 'fixed':                  # modular-only flags dropped on the fixed side
                    ex = drop(ex, '--methods') + (['--methods', meth] if meth else [])
                args = ['--side', side, '--regime', reg, '--bases', str(bases), '--workers', str(workers),
                        '--exact-keys', '--block', block, '--seed-list', ','.join(map(str, seeds)),
                        '--world-a', json.dumps(A)]
                if B is not None:
                    args += ['--world-b', json.dumps(B)]
                args += ex
                if '--faults' not in ex or ex[ex.index('--faults') + 1] == 'off':
                    args += ['--ablation']           # idealised-execution rows are declared ablations on fresh blocks
                d = f'{out_dir}/{reg}'               # one directory per regime (analysis groups by directory)
                out = f'{d}/{"mod" if side == "modular" else "fix"}'
                cmds.append((side, f'mkdir -p {d} && python scripts/bench_fixed.py '
                             + ' '.join(shlex.quote(x) for x in args) + f' --out {out}.csv > {out}.log 2>&1'))
    return cmds


def tune_commands(names, workers, bases, log_dir):
    """Tune-only runs (training seeds 2000-2023; modular budget 528, fixed designs FIXED_DB unless the condition sets
    its own; --faults as evaluated) writing designs/<tuneset>.json: one shell line per tuneset (its sides in sequence,
    since both merge into one file), F0 first; F0b / F0onb (fixed, budget 528) after their parents."""
    need = {}
    for n in names:
        need.setdefault(tuneset(n), set()).update(sides_of(n))
    out = []
    for ts in sorted(need, key=lambda t: (t != 'F0', t)):
        _, _, A, _, extra, _ = C[ts]
        ex = drop(extra, '--params', '--methods', '--t-dock', '--p-dock')     # --faults kept: tuned as evaluated
        if any(s == 'modular' for s in need[ts]):
            ex_m = drop(ex, '--bonus', '--design-budget')
        ex_f = ex if '--design-budget' in ex else ex + ['--design-budget', str(FIXED_DB)]
        f = f'results/fixed/designs/{ts}.json'
        steps = [f'rm -f {f}']
        for sd in sorted(need[ts]):                  # fixed first (cheap), then modular
            e = ex_f if sd == 'fixed' else ex_m
            args = ['--side', sd, '--regime', ts, '--bases', str(bases), '--workers', str(workers), '--exact-keys',
                    '--world-a', json.dumps(A), '--tune-only', '--params-out', f, '--out', '/dev/null'] + e
            steps.append('python scripts/bench_fixed.py ' + ' '.join(shlex.quote(x) for x in args)
                         + f' > {log_dir}/{ts}_tune_{sd}.log 2>&1')
        out.append((ts, need[ts], ' && '.join(steps)))
        if ts in CONTROLLED and 'fixed' in need[ts]:
            cb, fb = CONTROLLED[ts], f'results/fixed/designs/{CONTROLLED[ts]}.json'
            args = ['--side', 'fixed', '--regime', cb, '--bases', str(bases), '--workers', str(workers),
                    '--exact-keys', '--world-a', json.dumps(A), '--tune-only', '--params-out', fb, '--out',
                    '/dev/null'] + ex
            out.append((cb, {'fixed'}, f'rm -f {fb} && python scripts/bench_fixed.py '
                        + ' '.join(shlex.quote(x) for x in args) + f' > {log_dir}/{cb}_tune_fixed.log 2>&1'))
        if ts in PRIMARY and 'fixed' in need[ts]:    # after both fixed-ssi searches: re-score their top-K
            pr, fp = PRIMARY[ts], f'results/fixed/designs/{PRIMARY[ts]}.json'
            args = ['--side', 'fixed', '--regime', pr, '--bases', str(bases), '--workers', str(workers),
                    '--exact-keys', '--world-a', json.dumps(A), '--tune-only', '--params-out', fp, '--out',
                    '/dev/null', '--rescore', f'results/fixed/designs/{ts}.json,results/fixed/designs/{CONTROLLED[ts]}.json',
                    '--rescore-k', str(RESCORE_K)] + drop(ex, '--connector')
            out.append((pr, {'fixed'}, f'rm -f {fp} && python scripts/bench_fixed.py '
                        + ' '.join(shlex.quote(x) for x in args) + f' > {log_dir}/{pr}_tune_fixed.log 2>&1'))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='0-23')
    ap.add_argument('--set', default='paper', help='paper | core | overhead | map | family | all | comma list of names')
    ap.add_argument('--dir', default='results/fixed/final8')
    ap.add_argument('--workers', type=int, default=15)
    ap.add_argument('--bases', type=int, default=8)
    ap.add_argument('--lanes', type=int, default=0)
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--tune', action='store_true', help='print / write (DIR/tune<k>.sh) the tune-only commands instead')
    from forge import blocks
    blocks.add_arg(ap)
    a = ap.parse_args()
    if a.list:
        for n, c in C.items():
            print(f'{n:7s} [{c[0]}] {c[1]:7s} tunes {tuneset(n):6s} {c[5]}')
        raise SystemExit
    sets = a.set.split(',')
    names = [n for n in C if a.set == 'all' or n in sets or any(s in C[n][0].split(',') for s in sets)]
    import os
    if a.tune:
        tl = tune_commands(names, a.workers, a.bases, a.dir)
        if not a.lanes:
            print('\n'.join(c for _, _, c in tl))
            raise SystemExit
        lanes, load = [[] for _ in range(a.lanes)], [0.0] * a.lanes
        for ts, sides, c in tl:
            k = load.index(min(load))
            lanes[k].append(c)
            load[k] += 1 if 'modular' in sides else 0.1
        os.makedirs(a.dir, exist_ok=True)
        for k, ls in enumerate(lanes):
            with open(f'{a.dir}/tune{k}.sh', 'w') as f:
                f.write(f'mkdir -p {a.dir} results/fixed/designs\n' + '\n'.join(ls) + '\n')
        print(len(tl), 'tunesets in', a.lanes, 'lanes', load)
        raise SystemExit
    # the generator checks the block membership; bench_fixed (the runner) also checks the method tag for fresh blocks
    SEEDS = blocks.check(seeds_of(a.seeds), a.block, tag_check=False)
    cmds = commands(names, SEEDS, a.dir, a.workers, a.bases, a.block)
    missing = sorted({design_file(n) for n in names if not os.path.exists(design_file(n))})
    if missing:
        print('# missing tuned params (run with --tune first):', ' '.join(missing))
    if not a.lanes:
        print('\n'.join(c for _, c in cmds))
        raise SystemExit
    lanes, load = [[] for _ in range(a.lanes)], [0.0] * a.lanes
    for side, c in cmds:
        k = load.index(min(load))
        lanes[k].append(c)
        load[k] += 1 if side == 'fixed' else 4
    os.makedirs(a.dir, exist_ok=True)
    for k, ls in enumerate(lanes):
        with open(f'{a.dir}/lane{k}.sh', 'w') as f:
            f.write(f'mkdir -p {a.dir}\n' + '\n'.join(ls) + '\n')
    print(len(cmds), 'commands in', a.lanes, 'lanes', load)
