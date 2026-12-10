"""C1 pilot: scripted vs primary vs specialist labels on three families with an in-sim embodiment flip.

  nice -n 15 env OMP_NUM_THREADS=2 FORGE_CATALOG=v1 PYTHONPATH=. .venv-scout/bin/python -m forge.control.pilot run
  ... -m forge.control.pilot report        # tables from data/labels.jsonl -> data/summary.json, data/tables.md

One process, resumable (a cell already in labels.jsonl is skipped), stops cleanly at the CPU budget."""
from __future__ import annotations
import argparse
import json
import os
import time
from forge.tasks import bodies as tb
from forge.tasks.core import ctx
from forge.tasks.run import mem_wait
from forge.validate.run import provenance, enc
from . import label as L

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = os.path.join(ROOT, 'docs', 'experiments', 'C1', 'data')
MAST1, MAST2 = 'B4+top:B400-JLb-JLb-cam', 'B4+top:B400-B400-JLb-JLb-cam'
# family -> (swept parameter, values, fixed parameters, bodies; the first two bodies are TK1's flip pair, the third
# is a body TK1 has no reference episode for).  Values are ordered boundary case first: the CPU budget cuts the tail.
CELLS = dict(
    F3=('M', (4.5, 3.0, 7.0), dict(mu_o=0.4, D=0.5, size=0.3), ('B2c+blade', 'B4+blade', 'BT+blade')),
    F8=('Hw', (0.55, 0.40, 0.70), dict(ht=0.0, x2=0.6), (MAST1, MAST2, 'B2c+top:B400-B400-JLb-JLb-cam')),
    F11=('mu_o', (0.4, 0.7, 0.2), dict(M=2.0, w=0.2, H=0.6, landing=500.0), ('B4+loblade', 'B4+hiblade', 'B2c+hiblade')),
)
CPU_BUDGET = 17.5 * 60.0     # pilot limit: about 20 CPU-min in all with the smoke and dry runs


def key(r):
    return (r['family'], json.dumps(r['params'], sort_keys=True), r['body'], r['controller'])


def load(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def run(out, families, cpu_budget=CPU_BUDGET):
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, 'labels.jsonl')
    done = {key(r): r for r in load(path)}
    prov = provenance(ROOT)
    c0 = time.process_time()
    cells = [(fid, x) for i in range(3) for fid in families for x in CELLS[fid][1][i:i + 1]]
    stopped = False
    with open(path, 'a') as f:
        for fid, x in cells:
            pname, _, fixed, bods = CELLS[fid]
            params = dict(fixed, **{pname: x})
            for body in bods:
                warm = None
                for mode in L.MODES:
                    k = (fid, json.dumps(params, sort_keys=True), body, mode)
                    if k in done:
                        warm = done[k] if mode == 'primary' else warm
                        continue
                    if time.process_time() - c0 > cpu_budget:
                        stopped = True
                        break
                    mem_wait()
                    t0 = time.process_time()
                    r = L.label(fid, params, body, mode, warm=warm if mode == 'specialist' else None)
                    r['cpu_s'] = round(time.process_time() - t0, 2)
                    r['sim_sha1'] = provenance(ROOT)['sim_sha1']
                    f.write(json.dumps(r, default=enc) + '\n'); f.flush()
                    done[k] = r
                    warm = r if mode == 'primary' else warm
                    print(f"{fid} {pname}={x:<5} {body:<32s} {mode:<10s} {L.word(r)} value {L.vfmt(r['value'])} "
                          f"t {r['t_read']:5.1f} {r['reason']:<32s} rollouts {r['n_rollouts']:>2} cpu {r['cpu_s']:.1f}s", flush=True)
    end = provenance(ROOT)
    meta = dict(start=prov, end=end, sim_changed_during_run=prov['sim_sha1'] != end['sim_sha1'], cpu_s=round(time.process_time() - c0, 1),
                stopped_at_budget=stopped, budget=L.BUDGET, confirm=L.CONFIRM, search_tier=L.SEARCH_TIER)
    with open(os.path.join(out, f'provenance_{time.strftime("%H%M%S")}.json'), 'w') as g:
        json.dump(meta, g, indent=1, default=enc)
    print(json.dumps({k: v for k, v in meta.items() if k not in ('start', 'end')}), 'sim', prov['sim_sha1'], '->', end['sim_sha1'])


def report(out):
    rows = load(os.path.join(out, 'labels.jsonl'))
    C = ctx()
    by = {}
    for r in rows:
        by.setdefault((r['family'], json.dumps(r['params'], sort_keys=True)), {}).setdefault(r['controller'], {})[r['body']] = r
    md, cells, insts = [], [], []
    md.append('| family | instance | body | scripted | primary | specialist | gap spec-prim (success / value) | primary theta | specialist theta |')
    md.append('|---|---|---|---|---|---|---|---|---|')
    fmt = lambda r: f"{L.word(r)} {L.vfmt(r['value'])} ({r['t_read']:.1f} s{', imp' if r['impulsive'] else ''})" if r else '-'
    dv = lambda a, b: None if a is None or b is None else round(a - b, 4)
    first = lambda order: order[0] if order else None           # every body INVALID: no best body
    for (fid, pj), modes in sorted(by.items()):
        pname = CELLS[fid][0]
        params = json.loads(pj)
        bods = [b for b in CELLS[fid][3] if all(b in modes.get(m, {}) for m in L.MODES)]
        if not bods:
            continue
        cost = {b: (tb.n_modules(b, C.cat), round(tb.mass(b, C.cat), 2)) for b in bods}
        for b in bods:
            s, p, x = (modes[m][b] for m in L.MODES)
            g = L.gap(p, x)
            cells.append(dict(family=fid, param=pname, x=params[pname], body=b, scripted=s['success'], primary=p['success'],
                              specialist=x['success'], v_scripted=s['value'], v_primary=p['value'], v_specialist=x['value'], **g,
                              status=dict(scripted=L.word(s), primary=L.word(p), specialist=L.word(x)),
                              d_value_prim_scripted=dv(p['value'], s['value'])))
            gtxt = 'n/a (INVALID episode)' if g.get('invalid') else f"{g['d_success']:+d} / {g['d_value']:+.3f}"
            md.append(f"| {fid} | {pname}={params[pname]} | `{b}` | {fmt(s)} | {fmt(p)} | {fmt(x)} | {gtxt} | "
                      f"{p['theta']} | {x['theta'] if not x.get('from_warm') else '(primary kept)'} |")
        rk = {m: L.ranking({b: modes[m][b] for b in bods}, cost) for m in L.MODES}
        val = {m: {b: modes[m][b]['value'] for b in bods} for m in L.MODES}
        insts.append(dict(family=fid, param=pname, x=params[pname], n_bodies=len(bods), ranking=rk,
                          same_feasible_prim_spec=rk['primary']['feasible'] == rk['specialist']['feasible'],
                          same_preferred_prim_spec=rk['primary']['preferred'] == rk['specialist']['preferred'],
                          same_best_prim_spec=first(rk['primary']['order']) == first(rk['specialist']['order']),
                          same_feasible_scripted_spec=rk['scripted']['feasible'] == rk['specialist']['feasible'],
                          same_preferred_scripted_spec=rk['scripted']['preferred'] == rk['specialist']['preferred'],
                          same_best_scripted_spec=first(rk['scripted']['order']) == first(rk['specialist']['order']),
                          tau_prim_spec=L.kendall(val['primary'], val['specialist']),
                          tau_scripted_spec=L.kendall(val['scripted'], val['specialist'])))
    md += ['', '| family | instance | feasible: scripted | feasible: primary | feasible: specialist | preferred s / p / x | best-value body s / p / x | tau p-x | tau s-x |',
           '|---|---|---|---|---|---|---|---|---|']
    short = lambda bs: ', '.join(f'`{b}`' for b in bs) or 'none'
    for i in insts:
        rk = i['ranking']
        md.append(f"| {i['family']} | {i['param']}={i['x']} | {short(rk['scripted']['feasible'])} | {short(rk['primary']['feasible'])} | "
                  f"{short(rk['specialist']['feasible'])} | " + ' / '.join(f"`{rk[m]['preferred']}`" for m in L.MODES) + ' | '
                  + ' / '.join(f"`{first(rk[m]['order'])}`" for m in L.MODES) + f" | {i['tau_prim_spec']} | {i['tau_scripted_spec']} |")
    n = len(cells)
    mean = lambda xs: round(sum(xs) / max(len(xs), 1), 4)
    cost_rows = {}
    for m in L.MODES:
        rs = [r for r in rows if r['controller'] == m]
        cost_rows[m] = dict(labels=len(rs), rollouts=sum(r['n_rollouts'] for r in rs), cpu_s=round(sum(r.get('cpu_s', r['wall_s']) for r in rs), 1),
                            cpu_s_per_label=mean([r.get('cpu_s', r['wall_s']) for r in rs]), steps=sum(r['steps'] for r in rs))
    # INVALID episodes (D0092; success None) are in no numerator and no denominator below; they are counted per mode
    both = [c for c in cells if c['primary'] is True and c['specialist'] is True]
    npass = lambda cs, m: sum(c[m] is True for c in cs)
    known = [c for c in cells if c['d_value'] is not None]      # cells with a valid primary and a valid specialist episode
    summ = dict(cells=n, instances=len(insts),
                success=dict(scripted=npass(cells, 'scripted'), primary=npass(cells, 'primary'), specialist=npass(cells, 'specialist')),
                valid={m: sum(c[m] is not None for c in cells) for m in L.MODES},
                invalid={m: sum(c[m] is None for c in cells) for m in L.MODES},
                success_flips_spec_over_primary=sum(c['d_success'] > 0 for c in known),
                success_flips_primary_over_scripted=sum(c['primary'] is True and c['scripted'] is False for c in cells),
                scripted_pass_primary_fail=sum(c['scripted'] is True and c['primary'] is False for c in cells),
                value_gap_spec_primary=dict(mean_all=mean([c['d_value'] for c in known]), max=max((c['d_value'] for c in known), default=0),
                                            mean_both_succeed=mean([c['d_value'] for c in both]), max_both_succeed=max((c['d_value'] for c in both), default=0),
                                            cells=len(known)),
                value_gain_primary_scripted_mean=mean([c['d_value_prim_scripted'] for c in cells if c['d_value_prim_scripted'] is not None]),
                rank=dict(same_feasible_prim_spec=sum(i['same_feasible_prim_spec'] for i in insts),
                          same_preferred_prim_spec=sum(i['same_preferred_prim_spec'] for i in insts),
                          same_best_prim_spec=sum(i['same_best_prim_spec'] for i in insts),
                          same_feasible_scripted_spec=sum(i['same_feasible_scripted_spec'] for i in insts),
                          same_preferred_scripted_spec=sum(i['same_preferred_scripted_spec'] for i in insts),
                          same_best_scripted_spec=sum(i['same_best_scripted_spec'] for i in insts), of=len(insts)),
                search=L.search_invalid(rows),                       # the search's bias away from INVALID candidates, always reported
                cost=cost_rows, sim_sha1=sorted({r.get('sim_sha1', '?') for r in rows}), per_family={})
    for fid in sorted({c['family'] for c in cells}):
        cs = [c for c in cells if c['family'] == fid]
        kn = [c['d_value'] for c in cs if c['d_value'] is not None]
        summ['per_family'][fid] = dict(cells=len(cs), scripted=npass(cs, 'scripted'), primary=npass(cs, 'primary'), specialist=npass(cs, 'specialist'),
                                       valid={m: sum(c[m] is not None for c in cs) for m in L.MODES},
                                       invalid={m: sum(c[m] is None for c in cs) for m in L.MODES},
                                       mean_gap=mean(kn), max_gap=max(kn, default=None),
                                       search=L.search_invalid([r for r in rows if r['family'] == fid]))
    md += ['', '| family | search candidates | INVALID candidates | share |', '|---|---|---|---|']
    for fid, pf in summ['per_family'].items():
        md.append(f"| {fid} | {pf['search']['candidates']} | {pf['search']['n_invalid']} | {L.vfmt(pf['search']['share_invalid'], '.1%')} |")
    with open(os.path.join(out, 'summary.json'), 'w') as f:
        json.dump(dict(summary=summ, cells=cells, instances=insts), f, indent=1, default=enc)
    with open(os.path.join(out, 'tables.md'), 'w') as f:
        f.write('\n'.join(md) + '\n')
    print('\n'.join(md))
    print(json.dumps(summ, indent=1, default=enc))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'report'])
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--families', default='F3,F8,F11')
    ap.add_argument('--cpu', type=float, default=CPU_BUDGET)
    a = ap.parse_args(argv)
    if a.cmd == 'run':
        run(a.out, a.families.split(','), a.cpu)
    else:
        report(a.out)


if __name__ == '__main__':
    main()
