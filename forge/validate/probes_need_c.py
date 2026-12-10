"""G1 gate probes of NEED rows 4 and 8 (NEED-C, D0097 item 4; docs/experiments/S3E/NEED_ROWS.md).

Lines: docs/experiments/S3E/NEED_PROBES_TASKS.md, committed before the first run of any probe here (D0055).

(1) Known feasible / infeasible, one pair per task family: `task_pair_<F>` for every registered family.
    - Open families (F1-F6, F8, F10, F11, F13): every reference of forge.tasks.registry (the TK1 / TK1b / TK1c pairs),
      built exactly as `python -m forge.tasks.run refs` builds them: instance(), the family's own builder at the Ref's
      tier (None = the family default, so a T2 floor on the pin applies), the Ref's controller.  Sealed SUBTYPES (F5 gap,
      F6 door) are not touched: each of those families has an open pair.
    - Sealed families F7 and F12 (forge.tasks.splits.SEALED_FAMILIES): only through forge.tasks.readiness.run (the
      logged readiness interface of D0030 ruling 1, purpose string of that file), for feasibility pairs only.  Nothing
      read here chooses any setting.  F12 runs only when the pin carries T10b ON by default
      (SimOptions().winch_end_contact is True); otherwise it is reported NOT RUN and makes no sealed access.
(2) T0 vs T1 cross-fidelity (S1 table ported to the current API): `xfid_arm`, `xfid_mech`, `xfid_terrain_<kind>`;
    code and judging line in forge.validate.xfid.

Registered like probes_g1 (python -m forge.validate.run_g1 ... --only task_pair_F3 ...).  The jobs that run them
(one probe per job, each under 30 min) are NEED_C_JOBS below."""
from __future__ import annotations
import os
import tempfile
import time
from .probes import probe, Result, ORDER, LAST

FAMILIES = ('F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7', 'F8', 'F10', 'F11', 'F12', 'F13')
SEALED = ('F7', 'F12')
# Known open at the time the lines were written (reported, never used to change a status): D0084 KNOWN_OPEN.
KNOWN_OPEN = {('F6', 'B2c + hook arm on a 27 N drawer'): 'D0084 KNOWN_OPEN: this must-fail succeeded in every contact arm (S3E task sensitivity)'}

# Harness entries: job key -> (probe name, est_seconds).  Same shape as make_wave.py ADD; run through run.sh `g1`.
# Estimates: TK1 wall-s on a loaded host x 4, T2 families x 4 again (D0020 (d) floor), sealed cases from TK1c.
NEED_C_JOBS = {
    **{f'pair-{f.lower()}': (f'task_pair_{f}', est) for f, est in (
        ('F1', 300), ('F2', 900), ('F3', 900), ('F4', 300), ('F5', 600), ('F6', 1500), ('F7', 600), ('F8', 300),
        ('F10', 900), ('F11', 900), ('F12', 900), ('F13', 600))},
    'xfid-arm': ('xfid_arm', 1500), 'xfid-mech': ('xfid_mech', 1200),
    **{f'xfid-terrain-{k.lower()}': (f'xfid_terrain_{k}', 1500) for k in ('W4', 'W4h', 'W2', 'T2', 'T2h', 'W4mu06')},
}


def _ctl(fam, r):
    return fam.controllers[r.controller if r.controller != 'default' or 'default' in fam.controllers else r.subtype]


def _judge(fid, rows):
    """The line of NEED_PROBES_TASKS.md section 2: PASS iff no row errored, every feasible row succeeded, every
    must-fail row failed (any non-success outcome other than an exception counts as failed, except an F12 failure
    caused by a winch / audit flag), every sanity row ended with all guards quiet.  'probe' rows are recorded only."""
    bad = []
    for r in rows:
        k = r['kind']
        if r.get('error'):
            bad.append(dict(label=r['label'], kind=k, why='error: ' + r['error'][:200]))
            continue
        if k == 'feasible' and not r['success']:
            bad.append(dict(label=r['label'], kind=k, why=f"did not succeed ({r.get('reason')})"))
        elif k == 'must_fail':
            if r['success']:
                bad.append(dict(label=r['label'], kind=k, why='succeeded', known_open=KNOWN_OPEN.get((fid, r['label']))))
            elif fid == 'F12' and any(w in str(r.get('reason', '')) for w in ('winch', 'audit', 'G5')):
                bad.append(dict(label=r['label'], kind=k, why=f"failed only by an audit / winch flag ({r.get('reason')})"))
        elif k == 'sanity' and not r.get('as_expected'):
            bad.append(dict(label=r['label'], kind=k, why='a guard reported on an idle scene'))
    judged = [r for r in rows if r['kind'] in ('feasible', 'must_fail', 'sanity')]
    kinds = {k: sum(r['kind'] == k for r in rows) for k in ('feasible', 'must_fail', 'sanity', 'probe')}
    if not kinds['feasible'] or not kinds['must_fail']:
        bad.append(dict(label='-', kind='-', why='no feasible / must-fail pair was run'))
    return bad, judged, kinds


def _row(o):
    keep = ('family', 'subtype', 'body', 'success', 'reason', 'stopped_by', 'settled', 't_read', 'T_h', 'tier', 'sim_s',
            'wall_s', 'steps', 'detail', 'violation', 'cuts', 'notes', 'label', 'kind', 'why', 'as_expected', 'error',
            'compiled', 'params')
    r = {k: o[k] for k in keep if k in o}
    r['guards_not_ok'] = [g for g in o.get('guards', []) if not g.get('ok', True)]
    r['events'] = o.get('events', [])[:10]
    return r


def open_pair_rows(fid):
    from forge.tasks import registry, instance, evaluate
    fam = registry.get(fid)
    rows = []
    for r in fam.refs:
        t = time.time()
        try:
            inst = instance(fam.id, r.params, r.subtype)
            task = fam.build(inst, r.body, tier=r.tier, **r.kw)
            o = evaluate(task, _ctl(fam, r))
            o.update(label=r.label, kind=r.kind, why=r.why,
                     as_expected=None if r.kind == 'probe' else bool(o['success'] == (r.kind == 'feasible')))
        except Exception as e:                                    # noqa: BLE001  a builder defect is the finding
            import traceback
            o = dict(family=fid, subtype=r.subtype, body=r.body, label=r.label, kind=r.kind, why=r.why, success=False,
                     error=f'{type(e).__name__}: {e}', trace=traceback.format_exc()[-1500:], as_expected=False,
                     wall_s=time.time() - t)
        rows.append(_row(o))
    return rows


def t10b_on():
    from forge.sim.compile import SimOptions
    return bool(getattr(SimOptions(), 'winch_end_contact', False))


def sealed_pair_rows(fid):
    """forge.tasks.readiness.run(only=[fid]): every instance through splits.heldout_instance with readiness.PURPOSE,
    logged to FORGE_SEALED_LOG (run.sh copies it into the job's artifacts)."""
    from forge.tasks import readiness
    out = os.environ.get('NEED_C_SCRATCH') or tempfile.mkdtemp(prefix='needc_readiness_', dir=os.environ.get('TMPDIR'))
    rows = readiness.run(out, only=[fid])
    return [_row(r) for r in rows]


def task_pair(fid):
    def fn(ctx):
        from forge.tasks import splits
        notes = dict(sealed_log=splits.log_path() if fid in SEALED else None)
        if fid == 'F12' and not t10b_on():
            return Result('', '', 'INFO', 'NOT RUN: the F12 pair waits on T10b (SimOptions.winch_end_contact is not on by '
                          'default at this commit; L-WINCH, D0092 / D0093). No sealed access made.',
                          dict(deferred=True, reason='T10b not on by default', rows=[], **notes))
        rows = sealed_pair_rows(fid) if fid in SEALED else open_pair_rows(fid)
        bad, judged, kinds = _judge(fid, rows)
        tiers = sorted({str(r.get('tier')) for r in rows})
        txt = (f"{fid}: {len(judged) - len([b for b in bad if b['label'] != '-'])}/{len(judged)} judged rows as labelled "
               f"({kinds['feasible']} feasible, {kinds['must_fail']} must-fail, {kinds['sanity']} sanity; {kinds['probe']} probe rows "
               f"recorded), tiers {','.join(tiers)}")
        if bad:
            txt += '; NOT AS LABELLED: ' + '; '.join(f"[{b['kind']}] {b['label']}: {b['why']}" + (f" ({b['known_open']})" if b.get('known_open') else '') for b in bad)
        if fid in SEALED:
            txt += f'; sealed family: readiness interface only, access logged to {notes["sealed_log"]}'
        return Result('', '', 'FAIL' if bad else 'PASS', txt, dict(rows=rows, not_as_labelled=bad, kinds=kinds, tiers=tiers, **notes))
    return fn


for _f in FAMILIES:
    probe(f'task_pair_{_f}', 'Known feasible / infeasible')(task_pair(_f))


# ------------------------------------------------------------------ cross-fidelity (forge.validate.xfid)
def _xfid(group):
    def fn(ctx):
        from . import xfid
        return xfid.probe_result(group, Result)
    return fn


for _g in ('arm', 'mech', 'terrain_W4', 'terrain_W4h', 'terrain_W2', 'terrain_T2', 'terrain_T2h', 'terrain_W4mu06'):
    probe(f'xfid_{_g}', 'Cross-fidelity')(_xfid(_g))


for _n in [f'task_pair_{f}' for f in FAMILIES] + [f'xfid_{g}' for g in ('arm', 'mech', 'terrain_W4', 'terrain_W4h', 'terrain_W2',
                                                                      'terrain_T2', 'terrain_T2h', 'terrain_W4mu06')]:
    if _n in ORDER:                                  # before the bookkeeping probes, like every add-on probe
        ORDER.remove(_n)
    ORDER.insert(len(ORDER) - len(LAST), _n)
