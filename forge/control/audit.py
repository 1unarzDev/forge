"""C2: the per-family kill line of the label controller -- primary against the per-body specialist.

Kill line (D0034, C2 brief): on >= 3 instances x >= 3 bodies of a family, the primary and the specialist agree on the
feasible set and on the cheapest passing body of every instance.  A family that fails gets its primary fixed or is flagged.

  E="nice -n 15 env OMP_NUM_THREADS=2 FORGE_CATALOG=v1 MUJOCO_GL=egl PYTHONPATH=."
  $E .venv-scout/bin/python -m forge.control.audit check                 # every cell compiles; primary default = reference
  $E .venv-scout/bin/python -m forge.control.audit run --family F1       # one family: <= 19 CPU-min, resumable
  $E .venv-scout/bin/python -m forge.control.audit sanity                # sealed families: one logged instance each
  $E .venv-scout/bin/python -m forge.control.audit report                # kill-line table -> data/killline.md, summary.json

One process.  Every record carries the hash of the simulator sources taken right after ALL forge.sim modules were
imported (so it is the code that ran), and the run file records the on-disk hash at the end as well."""
from __future__ import annotations
import argparse
import importlib
import json
import os
import pkgutil
import time
from forge.tasks import bodies as tb, instance
from forge.tasks.core import ctx
from forge.tasks.run import mem_wait
from forge.validate.run import provenance, enc
from . import label as L, programs

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = os.path.join(ROOT, 'docs', 'experiments', 'C2', 'data')
CPU_BUDGET = 19 * 60.0
PURPOSE = 'D0030 ruling 1: readiness sanity of a sealed family label program (C2; default point, one episode, no search)'

ARM = 'JH16-B300-JLb-grip'
MAST1, MAST2 = 'B4+top:B400-JLb-JLb-cam', 'B4+top:B400-B400-JLb-JLb-cam'
F1P = dict(h=0.45, d=0.08, width=0.05, shelf_limit=200.0, mu=0.5)
F2P = dict(w=0.15, h_ap=0.30, mu=0.3, handle=True)
F4P = dict(m=0.3, mu_scale=1.0, width=0.05, goal_dx=0.2, goal_dz=0.15)
DRW = dict(travel=0.30, mass=2.0, height=0.20)
VLV = dict(turns=0.5, radius=0.10, height=0.25)
F13P = dict(D=5.0, payload_z=0.05, sill=0.012, mu=0.9)
# key -> family, subtype, instances [(tag, params)], bodies, budgets (primary, specialist).  All instances lie in open
# regions (outside H2a / H2b); instances straddle the TK1 flip where one is known.  Budgets are what fits 9 cells into
# 19 CPU-min at the measured episode cost (arm episodes: 8-11 CPU-s each on the loaded machine).
CELLS = {
    'F1': dict(fid='F1', sub=None, inst=[(f'm={m}', dict(F1P, m=m)) for m in (0.4, 0.9, 1.4)],
               bodies=(f'B4+hubtop:{ARM}', f'B4+bal+hubtop:{ARM}', f'B2c+pktop:{ARM}'), budget=(5, 7)),
    'F2': dict(fid='F2', sub=None, inst=[('d=0.25 m=1', dict(F2P, d=0.25, m=1.0)), ('d=0.40 m=1', dict(F2P, d=0.40, m=1.0)), ('d=0.25 m=2.5', dict(F2P, d=0.25, m=2.5))],
               bodies=('B4+hubtop:JH16-B300-B400-hook@2', 'B2c+pktop:JH16-B300-B400-hook@2', 'B4+hubtop:JH16-B300-B300-hook@2'), budget=(5, 7)),
    'F3': dict(fid='F3', sub=None, inst=[(f'M={M}', dict(M=M, mu_o=0.4, D=0.5, size=0.3)) for M in (3.0, 4.5, 7.0)],
               bodies=('B2c+blade', 'B4+blade', 'BT+blade'), budget=(12, 12)),
    'F4': dict(fid='F4', sub=None, inst=[(f'Fc={f}', dict(F4P, Fc=f)) for f in (10.0, 16.0, 40.0)],
               bodies=('B4+hubtop:JH16-B300-JLb-gripS', 'B4+hubtop:JH16-B300-JLb-grip', 'B2c+pktop:JH16-B300-JLb-gripS'), budget=(5, 7)),
    'F5.step_up': dict(fid='F5', sub='step_up', inst=[(f'h={h}', dict(h=h, mu=0.5)) for h in (0.008, 0.015, 0.024)],
                       bodies=('B4', 'BT', 'B2c'), budget=(8, 8)),
    'F6.drawer': dict(fid='F6', sub='drawer', inst=[(f'force={f}', dict(DRW, force=f)) for f in (10.0, 20.0, 27.0)],
                      bodies=('B4+hubtop:JH16-B300-hook@2', 'B2c+pktop:JH16-B300-hook@2', 'BT+pktop:JH16-B300-hook@2'), budget=(5, 7)),
    'F6.valve': dict(fid='F6', sub='valve', inst=[(f'tau={t}', dict(VLV, tau=t)) for t in (1.5, 3.0, 4.2)],
                     bodies=('B4+hubtop:JH16-B300-JLt-grip', 'B2c+pktop:JH16-B300-JLt-grip', 'B4+bal+hubtop:JH16-B300-JLt-grip'), budget=(5, 7)),
    'F8': dict(fid='F8', sub=None, inst=[(f'Hw={h}', dict(Hw=h, ht=0.0, x2=0.6)) for h in (0.40, 0.55, 0.70)],
               bodies=(MAST1, MAST2, 'B2c+top:B400-B400-JLb-JLb-cam'), budget=(8, 12)),
    'F11': dict(fid='F11', sub=None, inst=[(f'mu_o={u}', dict(M=2.0, w=0.2, H=0.6, mu_o=u, landing=500.0)) for u in (0.4, 0.7, 0.2)],
                bodies=('B4+loblade', 'B4+hiblade', 'B2c+hiblade'), budget=(8, 12)),
    'F13': dict(fid='F13', sub=None, inst=[(f'payload={m}', dict(F13P, payload=m)) for m in (3.0, 6.0, 8.5)],
                bodies=('B2c', 'B4', 'BT'), budget=(8, 7)),
}
# sealed families: ONE instance each, the feasible case of forge.tasks.readiness (parameters copied, not chosen here)
SANITY = [
    ('F5', 'gap', dict(g=0.08, mu=0.9), 'BT'),
    ('F6', 'door', dict(side='push', closer=0, hinge=2.0, width=0.85, mass=25.0, need='through'), 'B4+blade'),
    ('F7', None, dict(W=15.0, c0=0.10, rise=0.05, hold=2.0, mu=0.6), 'B4+bal+rear:hubB+front:JH16-fork'),
    ('F12', None, dict(H=-0.5, m=2.0, overhang=0.3, bar=True, hookable=True), 'B4+bal+rear:hubB+jib'),
]


def loaded_sim():
    """Import every forge.sim module, then hash the sources: the hash of the code this process runs."""
    import forge.sim
    for m in pkgutil.walk_packages(forge.sim.__path__, 'forge.sim.'):
        try:
            importlib.import_module(m.name)
        except Exception:                                 # noqa: BLE001  (optional back ends)
            pass
    return provenance(ROOT)


def key(r):
    return (r['family'], r.get('subtype'), json.dumps(r['params'], sort_keys=True), r['body'], r['controller'])


def load(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def check(out):
    """Every instance is open, every body compiles, and on the first cell of each family the primary's default point
    gives the scripted reference's outcome (the programs re-implement the references with their constants as parameters)."""
    from forge.tasks import registry
    prov = loaded_sim()
    rows = []
    for k, c in CELLS.items():
        fam = registry.get(c['fid'])
        for tag, p in c['inst']:
            inst = instance(c['fid'], p, c['sub'])
            for b in c['bodies']:
                fam.build(inst, b)
        tag, p = c['inst'][0]
        b = c['bodies'][0]
        t0 = time.process_time()
        s = L.label(c['fid'], p, b, 'scripted', subtype=c['sub'])
        d = L.label(c['fid'], p, b, 'primary', subtype=c['sub'], budget=1, confirm=1)
        same = L.word(s) == L.word(d) != 'INVALID' and abs(s['t_read'] - d['t_read']) < 0.6      # an invalid episode confirms nothing
        rows.append(dict(cell=k, instance=tag, body=b, scripted=(s['success'], s['t_read'], s['reason']), primary_default=(d['success'], d['t_read'], d['reason']),
                         same=same, cpu_s=round(time.process_time() - t0, 1)))
        print(f"{k:<11s} {tag:<14s} {b:<34s} scripted {L.word(s)} {s['t_read']:5.1f} s | default point {L.word(d)} "
              f"{d['t_read']:5.1f} s {d['reason']:<24s} {'same' if same else 'DIFFERENT'} cpu {rows[-1]['cpu_s']}", flush=True)
    with open(os.path.join(out, 'check.json'), 'w') as f:
        json.dump(dict(provenance=prov, rows=rows), f, indent=1, default=enc)


def run(out, fam_key, cpu_budget=CPU_BUDGET):
    os.makedirs(out, exist_ok=True)
    prov = loaded_sim()
    c = CELLS[fam_key]
    path = os.path.join(out, 'labels.jsonl')
    done = {key(r): r for r in load(path)}
    c0 = time.process_time()
    stopped = False
    with open(path, 'a') as f:
        for tag, params in c['inst']:
            for body in c['bodies']:
                warm = None
                for mode in L.MODES:
                    k = (c['fid'], c['sub'], json.dumps(params, sort_keys=True), body, mode)
                    if k in done:
                        warm = done[k] if mode == 'primary' else warm
                        continue
                    if time.process_time() - c0 > cpu_budget:
                        stopped = True
                        break
                    mem_wait()
                    t0 = time.process_time()
                    bud = None if mode == 'scripted' else c['budget'][0 if mode == 'primary' else 1]
                    r = L.label(c['fid'], params, body, mode, subtype=c['sub'], budget=bud, warm=warm if mode == 'specialist' else None)
                    r.update(cpu_s=round(time.process_time() - t0, 2), sim_sha1=prov['sim_sha1'], head=prov['head'], cell=fam_key, tag=tag)
                    f.write(json.dumps(r, default=enc) + '\n'); f.flush()
                    done[k] = r
                    warm = r if mode == 'primary' else warm
                    print(f"{fam_key} {tag:<13s} {body:<34s} {mode:<10s} {L.word(r)} value {L.vfmt(r['value'])} t {r['t_read']:5.1f} "
                          f"{r['reason']:<30s} n {r['n_rollouts']:>2} cpu {r['cpu_s']:.1f}s", flush=True)
    end = provenance(ROOT)
    meta = dict(family=fam_key, loaded=prov, on_disk_at_end=end, sim_changed_on_disk_during_run=prov['sim_sha1'] != end['sim_sha1'],
                cpu_s=round(time.process_time() - c0, 1), stopped_at_budget=stopped, budget=c['budget'], search_tier=L.SEARCH_TIER)
    with open(os.path.join(out, f'run_{fam_key}_{time.strftime("%H%M%S")}.json'), 'w') as g:
        json.dump(meta, g, indent=1, default=enc)
    print(f"{fam_key}: cpu {meta['cpu_s']} s, stopped_at_budget {stopped}, sim loaded {prov['sim_sha1']} on disk at end {end['sim_sha1']}", flush=True)


def sanity(out):
    os.makedirs(out, exist_ok=True)
    prov = loaded_sim()
    rows = []
    for fid, sub, params, body in SANITY:
        mem_wait()
        t0 = time.process_time()
        try:
            r = L.sanity(fid, params, body, sub, purpose=PURPOSE)
        except Exception as e:                            # noqa: BLE001  a program or builder defect is the finding
            import traceback
            r = dict(family=fid, subtype=sub, body=body, params=params, success=False, reason=f'ERROR {type(e).__name__}: {e}', trace=traceback.format_exc()[-1200:],
                     t_read=0.0, T_h=0.0, guards_tripped=[], notes=[])
        r.update(cpu_s=round(time.process_time() - t0, 2), sim_sha1=prov['sim_sha1'])
        rows.append(r)
        print(f"sanity {fid}{'.' + sub if sub else '':<6s} {body:<34s} {L.word(r)} {r['reason']:<34s} t {r['t_read']:.1f}/{r['T_h']:.0f} "
              f"tripped {r['guards_tripped']} cpu {r['cpu_s']}s {r.get('notes')}", flush=True)
    with open(os.path.join(out, 'sanity_sealed.json'), 'w') as f:
        json.dump(dict(provenance=prov, purpose=PURPOSE, rows=rows), f, indent=1, default=enc)


def report(out):
    rows = load(os.path.join(out, 'labels.jsonl'))
    C = ctx()
    md = ['| family | instances × bodies | success scripted / primary / specialist | specialist overturns primary | feasible set agrees | cheapest body agrees | '
          'max value gap (both solve) | kill line | CPU-s per label primary / +specialist | sim | search candidates INVALID (share) |', '|---|---|---|---|---|---|---|---|---|---|---|']
    det = ['| family | instance | feasible: scripted | feasible: primary | feasible: specialist | cheapest s / p / x |', '|---|---|---|---|---|---|']
    summ = {}
    for fk, c in CELLS.items():
        rs = [r for r in rows if r.get('cell') == fk]
        by = {}
        for r in rs:
            by.setdefault(r['tag'], {}).setdefault(r['controller'], {})[r['body']] = r
        cost = {b: (tb.n_modules(b, C.cat), round(tb.mass(b, C.cat), 2)) for b in c['bodies']}
        n_inst = feas = pref = flips = ncell = 0
        succ = dict(scripted=0, primary=0, specialist=0)           # passes
        valid = dict(scripted=0, primary=0, specialist=0)          # the denominator: INVALID episodes are not in it (D0092)
        inval = dict(scripted=0, primary=0, specialist=0)
        gaps, bad = [], []
        for tag, _ in c['inst']:
            modes = by.get(tag, {})
            if not all(len(modes.get(m, {})) == len(c['bodies']) for m in L.MODES):
                continue
            n_inst += 1
            rk = {m: L.ranking(modes[m], cost) for m in L.MODES}
            fa, pa = rk['primary']['feasible'] == rk['specialist']['feasible'], rk['primary']['preferred'] == rk['specialist']['preferred']
            feas += fa; pref += pa
            if not (fa and pa):
                bad.append(tag)
            for b in c['bodies']:
                ncell += 1
                for m in L.MODES:
                    k = L.counts([modes[m][b]])
                    succ[m] += k['passed']; valid[m] += k['valid']; inval[m] += k['invalid']
                g = L.gap(modes['primary'][b], modes['specialist'][b])
                if g.get('invalid'):                               # no flip and no gap where either side was not a valid episode
                    continue
                flips += g['d_success'] > 0
                if modes['primary'][b]['success'] and modes['specialist'][b]['success']:
                    gaps.append(g['d_value'])
            sh = lambda bs: ', '.join(f'`{b}`' for b in bs) or 'none'
            det.append(f"| {fk} | {tag} | {sh(rk['scripted']['feasible'])} | {sh(rk['primary']['feasible'])} | {sh(rk['specialist']['feasible'])} | "
                       + ' / '.join(f"`{rk[m]['preferred']}`" for m in L.MODES) + ' |')
        complete = n_inst >= 3
        verdict = 'not run' if not rs else ('incomplete' if not complete else ('PASS' if feas == n_inst and pref == n_inst else 'FAIL'))
        vac = complete and valid['specialist'] > 0 and succ['specialist'] in (0, valid['specialist'])
        if complete and any(inval.values()) and verdict == 'PASS':
            verdict = 'PASS (valid cells only)'
        cpu = {m: [r['cpu_s'] for r in rs if r['controller'] == m] for m in L.MODES}
        mean = lambda xs: round(sum(xs) / len(xs), 1) if xs else None
        summ[fk] = dict(instances=n_inst, bodies=len(c['bodies']), cells=ncell, success=succ, valid=valid, invalid=inval, search=L.search_invalid(rs), flips=flips, feasible_agree=feas, preferred_agree=pref,
                        max_gap_both=max(gaps, default=None), mean_gap_both=round(sum(gaps) / len(gaps), 4) if gaps else None, verdict=verdict,
                        disagree=bad, no_separation=bool(vac), cpu_per_label={m: mean(cpu[m]) for m in L.MODES}, cpu_total=round(sum(sum(v) for v in cpu.values()), 1),
                        rollouts=sum(r['n_rollouts'] for r in rs), sim_sha1=sorted({r['sim_sha1'] for r in rs}))
        of = (f"of {ncell}" if not any(inval.values()) else
              f"of {valid['scripted']} / {valid['primary']} / {valid['specialist']} valid ({inval['scripted']} / {inval['primary']} / {inval['specialist']} INVALID, not counted)")
        md.append(f"| {fk} | {n_inst} × {len(c['bodies'])} | {succ['scripted']} / {succ['primary']} / {succ['specialist']} {of} | {flips} | {feas}/{n_inst} | {pref}/{n_inst} | "
                  f"{summ[fk]['max_gap_both']} | **{verdict}**{' (no separation: every cell ' + ('passes' if succ['specialist'] else 'fails') + ')' if vac else ''} | "
                  f"{summ[fk]['cpu_per_label']['primary']} / {summ[fk]['cpu_per_label']['specialist']} | {', '.join(summ[fk]['sim_sha1'])} | "
                  f"{summ[fk]['search']['n_invalid']} of {summ[fk]['search']['candidates']} ({L.vfmt(summ[fk]['search']['share_invalid'], '.1%')}) |")
    with open(os.path.join(out, 'summary.json'), 'w') as f:
        json.dump(summ, f, indent=1, default=enc)
    with open(os.path.join(out, 'killline.md'), 'w') as f:
        f.write('\n'.join(md) + '\n\n' + '\n'.join(det) + '\n')
    print('\n'.join(md)); print(); print('\n'.join(det))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['check', 'run', 'sanity', 'report'])
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--family', default=None)
    ap.add_argument('--cpu', type=float, default=CPU_BUDGET)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    if a.cmd == 'check':
        check(a.out)
    elif a.cmd == 'run':
        run(a.out, a.family, a.cpu)
    elif a.cmd == 'sanity':
        sanity(a.out)
    else:
        report(a.out)


if __name__ == '__main__':
    main()
