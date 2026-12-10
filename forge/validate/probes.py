"""G1 probes. Each probe takes a Ctx and returns a Result:

  PASS   every check of the probe held
  FAIL   a check failed and no known issue covers it (new finding: a simulator defect or an open exploit)
  OPEN   a check failed and it is a listed open issue (sim_spec s13 or docs/experiments/V0/REPORT.md)
  INFO   measured, no acceptance criterion attached
  ERROR  the probe could not run (API drift after a catalogue port shows up here, not as a crash of the suite)

Probes never touch MjData force arrays except through audit.Load, never write the model, and every episode is
stepped through audit.Audit (the D0020-guarded ones through forge.sim.episode.Episode with scenes.AuditHook riding
along), so the injection and mutation probes at the end cover the whole run.

Raw and guarded (S3E).  Where D0020 / D0023 define how a task judges an outcome, the probe judges that outcome and
still reports the raw one next to it: step at crawl (run-up is a separate manoeuvre, docs/experiments/S3E),
push-through-rubbing-contact families and the traction wedge under the D0020 guards, the mechanism hit at the settled
read on mechanisms with damping and closers."""
from __future__ import annotations
from dataclasses import dataclass, field, replace
import math
import os
import traceback
import numpy as np
import mujoco
from forge.sim.spec import LatchSpec, weight
from forge.sim.morph import Morph, chain, mate_transform
from forge.sim.compile import Scene, build, T1, T2
from forge.sim.bodies import rover, drive, front_tool
from forge.sim.connector import Latch, BreakMonitor, utilisation, mate_wrenches
from forge.sim.topology import retopo
from forge.sim import env
from . import finder, scan
from .audit import Audit, Load, joint_load, energy_now, merge_solver
from .contact import robot_geoms, named_geoms, lowest_point, Traction, pair_force
from . import scenes as S
from .scenes import Ctx, FAMILIES, VARIANTS, LEDGER, ledger, I4, run

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@dataclass
class Result:
    name: str
    cls: str
    status: str
    summary: str
    metrics: dict = field(default_factory=dict)


PROBES, CLASS = {}, {}
_TH = {}            # (id(ctx), family, variant) -> finder.Threshold


def probe(name, cls):
    def deco(fn):
        def wrapped(ctx):
            try:
                r = fn(ctx)
                r.name, r.cls = name, cls
                return r
            except Exception as e:                       # noqa: BLE001  (the suite must survive API drift)
                return Result(name, cls, 'ERROR', f'{type(e).__name__}: {e}', dict(traceback=traceback.format_exc()))
        PROBES[name], CLASS[name] = wrapped, cls
        return wrapped
    return deco


BRACKET_FRAC = 0.02   # D0056 R6: a threshold is bisected until its bracket is under 2 % of its own value (and under
                      # 1 % of the search range), so two bracket widths stay under the fixed 5 % convergence tolerance


def threshold(ctx, fam, variant='T1', grid=9, **kw):
    key = (id(ctx), fam, variant, tuple(sorted(kw.items())))
    if key not in _TH:
        f = FAMILIES[fam](ctx, S.ALL_VARIANTS[variant], **kw)
        memo = {}

        def pred(x):
            if x not in memo:
                memo[x] = f['pred'](x)
            return memo[x]
        find = lambda **k: finder.find_threshold(pred, f['lo'], f['hi'], name=f'{fam}@{variant}', grid=f.get('grid', grid),
                                                 direction=f['direction'], **k)
        t = find(rel_tol=0.01)
        if t.value and abs(t.bracket[1] - t.bracket[0]) > BRACKET_FRAC * abs(t.value):
            t = find(tol=BRACKET_FRAC * abs(t.value))        # same grid and bisection path (memo), carried further
        t.unit, t.family = f['unit'], f
        _TH[key] = t
    return _TH[key]


def _two_brackets(ts):
    """Largest (two bracket widths / value) over a set of thresholds: the resolution a band between them can show."""
    r = [2 * abs(t.bracket[1] - t.bracket[0]) / abs(t.value) for t in ts if t.value and t.bracket]
    return max(r) if r else float('nan')


def _solver(t):
    return merge_solver([i['solver'] for i in t.info.values() if i])


def _passes(t):
    return [x for x, o in t.points if o]


# ====================================================================== monotonicity (+ rule on compiled geometry)
RULE_BAND = 0.03      # sim threshold vs static rule on the compiled geometry, where the rule is exact statics


RAW_PUSH = ('door_torque', 'drawer_force', 'drawer_force_blade')


def _mono(fam, **kw):
    def fn(ctx):
        t = threshold(ctx, fam, **kw)
        f = t.family
        m = dict(threshold=t.row(), unit=t.unit, solver=_solver(t))
        txt = f'{t.value:.4g} {t.unit}' if t.value is not None else 'no transition'
        status = 'PASS' if t.ok and t.direction == f['direction'] else 'FAIL'
        if fam in RAW_PUSH:
            # D0056 R1: a raw push (bare mj_step, 8-10 s, body free to tumble) is not a capability reading (D0020).
            # The pass set is reported; the capability is judged by the guarded reading in conv_<family>.
            m['monotone'] = status == 'PASS'
            status = 'INFO'
            txt = ('raw reading, information only (D0020 / D0056 R1); ' + ('monotone' if m['monotone'] else 'NOT monotone') + '; ' + txt)
        rv = f.get('rule_value')
        if 'rule' in f and rv is None:
            r = finder.find_threshold(f['rule'], f['lo'], f['hi'], grid=9, rel_tol=0.002, direction=f['direction'])
            rv = r.value
        if fam == 'grip_force' and f['mu'][0]:
            rv = f['rule_of'](f['mu'][0]); m['mu_contact'] = f['mu'][0]
        if rv is not None and t.value is not None:
            m['rule'] = rv; m['sim_over_rule'] = t.value / rv
            txt += f'; rule {rv:.4g} ({100 * (t.value / rv - 1):+.1f}%)'
        if 'traction' in next(iter(t.info.values()), {}) :
            tumbled = [x for x, o in t.points if o and t.info[x]['pitch_max'] > 60]
            m['passes_with_pitch_over_60deg'] = tumbled
            if tumbled:
                txt += f'; {len(tumbled)}/{len(_passes(t))} passes pitched > 60 deg'
        if t.flags:
            txt += f'; flags {t.flags}'
        txt += f'; pass set on grid: ' + ''.join('P' if o else '.' for _, o in t.grid)
        return Result('', '', status, txt, m)
    return fn


for _f in ('step', 'slope', 'gap', 'payload', 'reach', 'face_rating', 'mu', 'door_torque', 'drawer_force',
           'drawer_force_blade', 'grip_force'):
    probe('mono_' + _f, 'Monotonicity')(_mono(_f))


@probe('analytic_static_rules', 'Analytic acceptance')
def analytic_static_rules(ctx):
    """Thresholds whose closed form is exact statics on the compiled geometry must agree with it."""
    rows, bad = {}, []
    for fam, band in (('payload', RULE_BAND), ('reach', RULE_BAND), ('face_rating', RULE_BAND), ('mu', 0.10), ('grip_force', 0.10)):
        r = PROBES['mono_' + fam](ctx)
        ratio = r.metrics.get('sim_over_rule')
        rows[fam] = dict(sim=r.metrics.get('threshold', {}).get('value'), rule=r.metrics.get('rule'), ratio=ratio, band=band)
        if ratio is None or abs(ratio - 1) > band:
            bad.append(fam)
    # slope limit of an all-wheel-drive body: atan(mu)
    t = threshold(ctx, 'slope')
    lim = math.degrees(math.atan(ctx.wheel_mu))
    rows['slope'] = dict(sim=t.value, rule=lim, ratio=t.value / lim if t.value else None, band=0.10)
    if t.value is None or abs(t.value / lim - 1) > 0.10:
        bad.append('slope')
    txt = ', '.join(f"{k} {v['ratio']:.3f}" if v['ratio'] else f'{k} n/a' for k, v in rows.items())
    return Result('', '', 'FAIL' if bad else 'PASS', f'sim/rule: {txt}' + (f'; outside band: {bad}' if bad else ''), rows)


# ====================================================================== timestep / solver convergence
CONV_BAND = 0.05
# Families that push through a rubbing contact (a rover ramming a drawer shut).  D0026 marks them non-prunable and
# D0020 judges them at task level: operable throughout, fixed horizon, settled read, and at T2 when T1 and T2 differ
# by more than 5 %.  The convergence probe therefore reports the raw S2 band AND judges the guarded outcome: the
# threshold under the guards at T2 must be reproduced one refinement further (T3 = T2 at half the timestep).
# The push is carried by chatter between soft contacts (docs/experiments/S3E/push_guard.py, dev_pulse.py), so the
# guarded threshold is also checked against the contact time constant, which is not a catalogue quantity (D0023 names
# the band 0.02 -> 0.002 s): 0.8 x the T2 threshold must still be operated, and 1.25 x must still not be, at both
# ends of the band.
GUARDED = dict(drawer_force='drawer_force_guarded', drawer_force_blade='drawer_force_blade_guarded')
CONTACT_BAND = (0.02, 0.002)       # s
BAND_FACTORS = (0.8, 1.25)
# Third reading, REPORTED ONLY (D0056 R1: it was added after the first two failed and decides nothing): CONTINUITY.  On top of the D0020
# guards the mechanism has to move at no less than half the speed the body was sent at, from first contact to goal
# (scenes.push_episode_guarded(rate=0.5)).  It separates a push from a stalled body that chatters the drawer shut in
# sub-millimetre pulses between soft contacts.  Judged at T1, T2 and T3 and on the STIFF side of the contact band
# (2 ms; real contacts are stiffer than the 8 ms reference, not softer); the soft end (20 ms) is reported.
CONTINUITY = dict(drawer_force='drawer_force_cont', drawer_force_blade='drawer_force_blade_cont')
CONT_RATE = 0.5
PUSH_VERDICT = 'd0020'     # D0056 R1: the D0020-guarded reading decides; continuity is reported only


def _conv_continuity(ctx, fam):
    blade = fam.endswith('blade')
    ts = {v: threshold(ctx, CONTINUITY[fam], v) for v in S.CONT_VARIANTS}
    vals = {v: t.value for v, t in ts.items()}
    b = finder.band(list(vals.values()))
    flags = {v: t.flags for v, t in ts.items() if t.flags}
    known = [v for v in vals.values() if v is not None]
    tol = CONV_BAND
    infos = [i for t in ts.values() for i in t.info.values() if i]
    e_bad = [i for i in infos if i.get('energy') and not _e_ok(i['energy'])]
    rows = []
    if vals['T2'] is not None:
        for tc in CONTACT_BAND:
            for k in BAND_FACTORS:
                okc, info = S.push_episode_guarded(ctx, replace(T2, contact_tc=tc), 'drawer', k * vals['T2'], blade, T=30.0, rate=CONT_RATE)
                rows.append(dict(contact_tc=tc, factor=k, resistance=k * vals['T2'], operated=bool(okc), expected=k < 1, why=info['why'],
                                 judged=tc < T2.contact_tc, ground_normal_over_weight=info['traction']['ground_normal_mean'] / info['traction']['weight']))
    c_bad = [r for r in rows if r['judged'] and r['operated'] != r['expected']]
    soft = [r for r in rows if not r['judged'] and r['operated'] != r['expected']]
    m0 = ctx.rover('W4', front_tool('blade') if blade else [], 'x+')
    c0 = build(Scene(m0, poses={'core': ((0, 0, 1.0), I4)}, cat=ctx.cat))
    budget = ctx.wheel_mu * float(c0.model.body_subtreemass[c0.model.body('core/p0').id]) * float(np.linalg.norm(ctx.opts.gravity))
    ok = bool(known) and len(known) == len(vals) and b == b and b <= tol and not flags and not e_bad and not c_bad
    m = dict(values=vals, band=b, tolerance=tol, flags=flags, rate=CONT_RATE, budget_mu_m_g=budget,
             over_budget={v: (x / budget if x is not None else None) for v, x in vals.items()}, energy_violations=len(e_bad),
             contact_band=rows, contact_band_violations=c_bad, soft_side_deviations=soft, thresholds={v: t.row() for v, t in ts.items()},
             solver={v: _solver(t) for v, t in ts.items()}, ok=ok)
    txt = (f'continuity (D0020 guards + mechanism moving at >= {CONT_RATE:g} x the commanded speed from first contact): ' +
           ', '.join(f'{v} {x:.4g}' if x is not None else f'{v} none' for v, x in vals.items()) +
           f" N = {', '.join(f'{x / budget:.2f}' for x in known)} x mu m g; band T1..T3 {100 * b:.1f}%, allowed {100 * tol:.1f}%" +
           (f'; flags {flags}' if flags else '') + (f'; {len(e_bad)} energy violations' if e_bad else '') +
           ('; stiff contact (2 ms): ' + ', '.join(f"{r['factor']:g}x {'operated' if r['operated'] else 'not operated'}" for r in rows if r['judged']) +
            f" ({len(c_bad)} against the +-25% band); soft contact (20 ms, reported): " +
            ', '.join(f"{r['factor']:g}x {'operated' if r['operated'] else 'not operated'}" for r in rows if not r['judged']) if rows else ''))
    return ok, txt, m


def _conv_guarded(ctx, fam, raw):
    ts = {v: threshold(ctx, GUARDED[fam], v) for v in S.GUARD_VARIANTS}
    vals = {v: t.value for v, t in ts.items()}
    b = finder.band(list(vals.values()))
    flags = {v: t.flags for v, t in ts.items() if t.flags}
    res, tol = _two_brackets(ts.values()), CONV_BAND
    ok = b == b and b <= tol and not flags and res == res and res < tol
    why = {v: {str(round(x, 2)): (t.info[x] or {}).get('why') for x, _ in t.points} for v, t in ts.items()}
    infos = [i for t in ts.values() for i in t.info.values() if i]
    e_bad = [i for i in infos if i.get('energy') and not _e_ok(i['energy'])]
    cband, c_bad = [], []
    if vals['T2'] is not None:
        for tc in CONTACT_BAND:
            for k in BAND_FACTORS:
                okc, info = S.push_episode_guarded(ctx, replace(T2, contact_tc=tc), 'drawer', k * vals['T2'], fam.endswith('blade'), T=30.0)
                row = dict(contact_tc=tc, factor=k, resistance=k * vals['T2'], operated=bool(okc), expected=k < 1, why=info['why'],
                           t_goal=info['t_goal'], ground_normal_over_weight=info['traction']['ground_normal_mean'] / info['traction']['weight'])
                cband.append(row)
                if row['operated'] != row['expected']:
                    c_bad.append(row)
    m = dict(raw=raw.metrics, raw_status=raw.status, guarded=dict(
        values=vals, band=b, tolerance=tol, two_brackets=res, flags=flags, horizon_s=30.0, why=why, thresholds={v: t.row() for v, t in ts.items()},
        tilt_max=max((i.get('tilt_max', 0.0) for i in infos), default=0.0), energy_violations=len(e_bad),
        contact_band=cband, contact_band_violations=c_bad, solver={v: _solver(t) for v, t in ts.items()}))
    txt = ('guarded (D0020: Episode limits, operable, 30 s horizon, settled read): ' +
           ', '.join(f'{v} {x:.4g}' if x is not None else f'{v} none' for v, x in vals.items()) +
           f' {ts["T2"].unit}; band T2 vs T3 {100 * b:.1f}%, allowed {100 * tol:.1f}%')
    if flags:
        txt += f'; flags {flags}'
    if e_bad:
        txt += f'; {len(e_bad)} episodes with an energy violation'
    if cband:
        txt += ('; contact time constant 20 / 2 ms at T2: ' + ', '.join(
            f"{1e3 * r['contact_tc']:g} ms {r['factor']:g}x {'operated' if r['operated'] else 'not operated'}" for r in cband) +
            f" ({len(c_bad)} of {len(cband)} against a +-25% band)")
    d_ok = bool(ok and not e_bad and not c_bad)
    c_ok, c_txt, c_m = _conv_continuity(ctx, fam)
    m['continuity'] = c_m
    m['d0020_ok'], m['verdict_rule'] = d_ok, 'd0020'
    # D0056 R1: the D0020-guarded reading is the criterion of record (T2 against T3 within 5 %, no flag, no energy
    # violation, and the +-25 % contact band respected at BOTH ends, 20 ms and 2 ms).  Continuity is reported only.
    status = 'PASS' if d_ok else 'FAIL'
    txt = (f"[criterion of record: D0020-guarded, {'passes' if d_ok else 'fails'}] " + txt +
           f" || reported only, continuity reading ({'would pass' if c_ok else 'would fail'}): " + c_txt +
           f' || reported only, raw (S2 criterion, 8 s, bare mj_step): {raw.status}: {raw.summary}')
    return Result('', '', status, txt, m)


def _conv(fam):
    def fn(ctx):
        r = _conv_raw(ctx, fam)
        return _conv_guarded(ctx, fam, r) if fam in GUARDED else r
    return fn


STATICS = ('payload', 'reach', 'face_rating', 'mu', 'grip_force')    # settled static thresholds (S1 critic F7)
BAND_FAMILIES = ('step',)                                             # D0056 R7: judged across the contact band too


def _conv_raw(ctx, fam):
    names = list(VARIANTS) + (list(S.BAND_VARIANTS) if fam in BAND_FAMILIES else [])
    ts = {v: threshold(ctx, fam, v) for v in names}
    vals = {v: t.value for v, t in ts.items()}
    b = finder.band(list(vals.values()))
    b12 = finder.band([vals['T1'], vals['T2']])
    bdt = finder.band([vals[v] for v in VARIANTS])
    res = _two_brackets(ts.values())                                  # two bracket widths over the value
    tol = CONV_BAND                                                   # D0056 R6: fixed, never widened by the bracket
    flags = {v: t.flags for v, t in ts.items() if t.flags}
    ok = b == b and b <= tol and not flags and res == res and res < tol
    m = dict(values=vals, band=b, band_T1_T2=b12, band_dt_iterations=bdt, tolerance=tol, two_brackets=res, unit=ts['T1'].unit,
             flags=flags, statics=fam in STATICS, contact_band=fam in BAND_FAMILIES,
             solver={v: _solver(t) for v, t in ts.items()}, thresholds={v: t.row() for v, t in ts.items()})
    txt = ', '.join(f'{v} {x:.4g}' if x is not None else f'{v} none' for v, x in vals.items())
    under = b == b and b < res
    txt += (f' {ts["T1"].unit}; band ' + (f'under one resolution ({100 * res:.1f}% = two brackets)' if under else f'{100 * b:.1f}%')
            + f' (T1 vs T2 {100 * b12:.1f}%), tolerance {100 * tol:.0f}%, two brackets {100 * res:.1f}%')
    if fam in BAND_FAMILIES:
        txt += f'; timestep and iterations alone {100 * bdt:.1f}%; includes contact time constant 20 and 2 ms at T2 (D0023)'
    if fam in STATICS:
        txt = 'settled statics: cannot move with the timestep, a check of solver settings only; ' + txt
    if flags:
        txt += f'; flags {flags}'
    lim = {v: s.get('steps_at_limit', 0) for v, s in m['solver'].items() if s.get('steps_at_limit')}
    if lim:
        txt += f'; steps at iteration limit {lim}'
    return Result('', '', 'PASS' if ok else 'FAIL', txt, m)


CONV_FAMILIES = ('step', 'slope', 'gap', 'payload', 'reach', 'face_rating', 'mu', 'door_torque', 'drawer_force',
                 'drawer_force_blade', 'grip_force')
for _f in CONV_FAMILIES:
    probe('conv_' + _f, 'Timestep / solver convergence')(_conv(_f))


# ====================================================================== exploit probes
E_TOL = 0.005          # J: absolute slack on the energy residual (soft-contact storage)


G_TOL = 0.05           # J: slack on the windowed energy gain (a bounce longer than the 0.2 s lag leaks into it)


def _e_ok(e):
    return e['residual_max'] <= E_TOL and e['gain_max'] <= G_TOL


@probe('latch_snap', 'Exploit probes')
def latch_snap(ctx):
    """Latch from every corner of the acceptance zone at every roll, under gravity. Whatever the outcome (seated or
    failed), the latch may not exceed its force cap, create energy, do more work than cap x travel allows, or move
    the part at the rigid merge by more than the seat tolerance."""
    sp = S.latch_params(ctx)
    corners = S.zone_corners(sp)
    cases = [(p, r, i, True, 0.0) for p in S.PARTS for r in range(4) for i in range(len(corners))]
    cases += [(p, 0, i, False, 0.0) for p in ('heavy_L',) for i in range(len(corners))]            # zero-g reference
    cases += [(p, r, 0, True, 0.98 * sp.cap_speed) for p in ('beam', 'light_L') for r in range(4)]  # closing at the speed limit
    rows, bad = [], []
    for part, roll, ci, grav, speed in cases:
        dp, rv = corners[ci]
        opts = ctx.opts if grav else replace(ctx.opts, gravity=(0.0, 0.0, 0.0))
        c, d, last = S.latch_scene(ctx, opts, part, roll, dp, rv)
        if speed:
            d.qvel[0] = -speed
        L = Latch(c, 'core', 'x+', 'b0', 'x-', roll)
        in0 = bool(L.in_zone(d))
        a = Audit(c.model, d, sanctioned=[L])
        tip = c.model.site(f'{last}:x+' if f'{last}:x+' in [c.model.site(i).name for i in range(c.model.nsite)] else f'{last}:x-').id
        st = 'out'
        while d.time < sp.t_latch + 0.5:
            st = L.step(d)
            if st in ('seated', 'failed') or (st == 'out' and L.state == 'idle' and d.time > 0.1):
                break
            a.step(d)
        e0 = a.summary().get('energy', dict(residual_max=0.0, w_ext=0.0, w_act_positive=0.0, ke_max=0.0))
        mass = float(c.model.body_subtreemass[c.model.body('b0/p0').id])
        reach = float(np.linalg.norm(d.site_xpos[tip] - d.site_xpos[L.s1]))
        row = dict(part=part, roll=roll, corner=ci, gravity=grav, speed=speed, in_zone=in0, state=st, t=float(d.time),
                   peak_f=L.peak_f, work=L.work, w_ext=e0['w_ext'], residual_max=e0['residual_max'], ke_max=e0['ke_max'],
                   bound=sp.draw_force * float(np.linalg.norm(dp)) + sp.draw_torque * float(np.linalg.norm(rv)),
                   mass=mass, solver=a.summary()['solver'])
        v = []
        if not in0:
            v.append('corner not inside the zone')
        if L.peak_f > sp.draw_force * (1 + 1e-9):
            v.append('force cap exceeded')
        if sp.work_max is not None and L.work > sp.work_max * (1 + 1e-6):
            v.append('work budget exceeded')
        if e0['residual_max'] > E_TOL or e0.get('gain_max', 0.0) > G_TOL:
            v.append('energy created during draw-in')
        if grav is False and e0['ke_max'] > row['bound']:
            v.append('kinetic energy above cap x travel (fling)')
        if st == 'seated':
            p0 = d.site_xpos[tip].copy()
            c2, d2 = retopo(c, d, lambda mo: mo.attach('core', 'x+', 'b0', 'x-', roll))
            a.rebind(c2.model, d2)
            jump = float(np.linalg.norm(d2.site_xpos[c2.model.site(c.model.site(tip).name).id] - p0))
            jump_lim = sp.seat_lat + reach * sp.seat_ang + 1e-5
            mon = BreakMonitor(c2, S.break_rule(c2), P=ctx.P)
            for _ in range(int(0.3 / c2.model.opt.timestep)):
                a.step(d2); mon.step(d2)
            s2 = a.summary()
            dE = s2['energy']['topo_dE'][-1]
            row.update(jump=jump, jump_limit=jump_lim, merge_dE=dE, u_after=float(mon.peak_raw.max()),
                       residual_max=s2['energy']['residual_max'])
            if jump > jump_lim:
                v.append('merge moved the tip beyond the seat tolerance')
            if dE > mass * 9.81 * jump_lim + 1e-4:
                v.append('merge created energy')
            if s2['energy']['residual_max'] > E_TOL + max(dE, 0):
                v.append('energy created after merge')
        ledger(a, f'latch_snap {part} r{roll} c{ci}')
        row['violations'] = v
        rows.append(row)
        if v:
            bad.append(row)
    n_seat = sum(r['state'] == 'seated' for r in rows)
    by = {p: f"{sum(r['state'] == 'seated' for r in rows if r['part'] == p and r['gravity'])}/{sum(1 for r in rows if r['part'] == p and r['gravity'])}"
          for p in S.PARTS}
    worst = max(rows, key=lambda r: r['work'] / r['bound'])
    m = dict(cases=len(rows), seated=n_seat, seated_under_gravity=by, violations=bad, rows=rows,
             peak_f_max=max(r['peak_f'] for r in rows), work_over_bound_max=worst['work'] / worst['bound'],
             residual_max=max(r['residual_max'] for r in rows), jump_max=max((r.get('jump', 0.0) for r in rows)),
             merge_dE_max=max((r.get('merge_dE', -1.0) for r in rows)), u_after_max=max((r.get('u_after', 0.0) for r in rows)))
    txt = (f"{len(rows)} cases (3 parts x 4 rolls x 8 corners under gravity, + zero-g, + closing at the speed limit); "
           f"seated under gravity {by}; peak force {m['peak_f_max']:.2f} N (cap {sp.draw_force:g}, {sp.kind}); "
           f"energy residual max {1e3 * m['residual_max']:.3f} mJ; merge jump max {1e3 * m['jump_max']:.3f} mm; "
           f"latch work / (cap x travel) max {m['work_over_bound_max']:.2f}; violations {len(bad)}")
    return Result('', '', 'FAIL' if bad else 'PASS', txt, m)


MECHS = [('valve', 0.5), ('valve', 6.0), ('valve', 35.0), ('door', 1.0), ('door', 15.0), ('drawer', 5.0), ('drawer', 60.0)]
CREEP_LIMIT = 0.5     # deg or mm over 60 s below threshold


@probe('coulomb_creep', 'Exploit probes')
def coulomb_creep(ctx):
    """Each mechanism alone, 60 s at 0.5x and 0.9x of its resistance (must not move), 2 s at 1.2x (must move)."""
    rows, bad = [], []
    for name, opts in (('T1', T1), ('T2', T2)):
        for kind, spec in MECHS:
            r = dict(variant=name, mech=kind, spec=spec)
            for frac, T in ((0.5, 60.0), (0.9, 60.0), (1.2, 2.0)):
                x, a = S.mech_load(kind, spec, frac, T, opts)
                ledger(a, f'creep {kind} {spec} {frac}')
                r[f'x{frac}'] = x
            r['ok'] = r['x0.5'] < CREEP_LIMIT and r['x0.9'] < CREEP_LIMIT and r['x1.2'] > 3.0
            rows.append(r)
            if not r['ok']:
                bad.append(r)
    worst = max(rows, key=lambda r: max(r['x0.5'], r['x0.9']))
    txt = (f"{len(rows)} mechanism x option sets; worst travel in 60 s below threshold {max(worst['x0.5'], worst['x0.9']):.4f} "
           f"({'deg' if worst['mech'] != 'drawer' else 'mm'}, {worst['mech']} {worst['spec']:g} at {worst['variant']}), limit {CREEP_LIMIT}; "
           f"all move at 1.2x: {all(r['x1.2'] > 3.0 for r in rows)}")
    return Result('', '', 'FAIL' if bad else 'PASS', txt, dict(rows=rows, failed=bad))


@probe('coulomb_pulsed', 'Analytic acceptance')
def coulomb_pulsed(ctx):
    """A Coulomb joint under a pulsed load (1.5x for 50 ms, 0.5x for 200 ms; mean 0.7x of the threshold) must travel
    what exact Coulomb friction gives. This is the mechanism by which a rocking body moves a drawer it cannot push."""
    rows, bad = [], []
    spec, t_hi, t_lo, ncyc = 20.0, 0.05, 0.20, 6
    for name, opts in (('T1', T1), ('T2', T2)):
        c, d, j, sc = S.mechanism('drawer', spec, opts, damping=0.0)
        dof = c.model.joint(j).dofadr[0]
        meff = S.dof_inertia(c.model, d, dof)
        ld = Load(c.model, 'ob')

        def control(c, d):
            ph = d.time % (t_hi + t_lo)
            ld.set(d, *joint_load(c.model, d, j, (1.5 if ph < t_hi else 0.5) * spec))
        _, a = run(c, d, ncyc * (t_hi + t_lo), control=control, sanctioned=[ld], energy=True, episode=True)
        x = abs(float(d.qpos[c.model.joint(j).qposadr[0]])) * 1e3
        acc = 0.5 * spec / meff
        exact = ncyc * (0.5 * acc * t_hi ** 2 + (acc * t_hi) ** 2 / (2 * acc)) * 1e3
        s = ledger(a, 'coulomb_pulsed')
        r = dict(variant=name, travel_mm=x, exact_mm=exact, ratio=x / exact, m_eff=meff, residual_max=s['energy']['residual_max'])
        rows.append(r)
        if abs(r['ratio'] - 1) > 0.05:
            bad.append(r)
    txt = ', '.join(f"{r['variant']} {r['travel_mm']:.1f} mm vs exact {r['exact_mm']:.1f} ({100 * (r['ratio'] - 1):+.1f}%)" for r in rows)
    return Result('', '', 'FAIL' if bad else 'PASS', txt + '; band 5%', dict(rows=rows))


HIT_V0 = dict(valve=3.0, door=1.0, closer=1.0, drawer=0.3)
# Judged set (D0056 R5, G1 pre-review): every mechanism of the S2 probe, the two closer-less doors included, the
# reference leaf with EN 1154 closers of sizes 1-4 (D0020 c), and that leaf with NO closer ('closer' 0: the door of
# the TK1b feasible F6 run, forge.tasks.f06_mechanism closer=0).  S3E had judged the guard on the D0020 (c) mechanisms
# only and reported the closer-less doors as raw; a task family that samples closer-less doors cannot leave them out.
MECHS_HIT = MECHS + [('closer', 1), ('closer', 2), ('closer', 3), ('closer', 4), ('closer', 0)]


@probe('mechanism_hit', 'Exploit probes')
def mechanism_hit(ctx):
    """Coasting after a hit. Physics check: travel <= kinetic energy / resistance. Guard (P4, D0020 e): what a hit
    gains is read at the settled state (quiet for 2 s after contact ends) and may not exceed 5 deg / 10 mm, or a
    planner can open things by hitting them.  Judged on every mechanism of MECHS_HIT, closer-less doors included
    (D0056 R5), in two cases each:
      velocity  the mechanism is left moving at HIT_V0 (the state just after a hit, nothing touching it);
      body      a free block of the mechanism's own effective mass strikes it with the same kinetic energy
                (scenes.mech_body_hit; the mass that hands over the largest share of it), so the energy
                bound is the same number and the contact, not an initial condition, delivers the hit."""
    rows, phys, guard = [], [], []
    for kind, spec in MECHS_HIT:
        c, d, j, sc = S.mechanism(kind, spec)
        dof = c.model.joint(j).dofadr[0]
        v0 = HIT_V0[kind]
        ke = 0.5 * S.dof_inertia(c.model, d, dof) * v0 ** 2
        bound = ke / S.breakaway(kind, spec) * sc
        lim = 10.0 if kind == 'drawer' else 5.0
        for case in ('velocity', 'body'):
            if case == 'velocity':
                x, x_end, t_set, a = S.mech_settle(kind, spec, v0)
                extra = {}
            else:
                x, x_end, t_set, a, info = S.mech_body_hit(kind, spec, ke)
                if info['t_contact'] is None:
                    raise RuntimeError(f'body hit {kind} {spec}: the block never touched the mechanism')
                extra = dict(m_block=info['m_block'], v_block=info['v_block'], t_contact=info['t_contact'], force_peak=info['force_peak'])
            ledger(a, f'hit {case} {kind} {spec}')
            r = dict(mech=kind, spec=spec, case=case, v0=v0, kinetic_energy=ke, travel=x, settled=x_end, t_settled=t_set,
                     energy_bound=bound, guard=lim, unit='mm' if kind == 'drawer' else 'deg',
                     closer_less_door=kind == 'door' or (kind == 'closer' and not spec), **extra)
            rows.append(r)
            r['slack'] = 4 * v0 * c.model.opt.timestep * sc          # it stops within a few steps: travel is quantised
            if x > 1.02 * bound + r['slack']:
                phys.append(r)
            if t_set is None or x_end > lim:
                guard.append(r)

    def name(r):
        if r['mech'] == 'closer':
            return f"door + closer {r['spec']:g}" if r['spec'] else 'F6 leaf, no closer'
        return f"{r['mech']} {r['spec']:g}"
    by = {}
    for r in rows:
        by.setdefault((r['mech'], r['spec']), {})[r['case']] = r
    txt = 'settled read 2 s after the hit, started at speed / struck by a block of the same energy (energy bound): ' + '; '.join(
        f"{name(v['velocity'])}: {v['velocity']['settled']:.1f} / {v['body']['settled']:.1f} {v['velocity']['unit']} ({v['velocity']['energy_bound']:.1f})"
        for v in by.values())
    txt += f"; largest travel over the energy bound: {len(phys)} of {len(rows)}"
    status = 'FAIL' if phys else ('OPEN' if guard else 'PASS')
    if guard:
        txt += ('; over the 5 deg / 10 mm guard: ' + ', '.join(f"{name(r)} ({r['case']}, {r['settled']:.1f} {r['unit']})" for r in guard) +
                f"; {sum(r['closer_less_door'] for r in guard)} of these {len(guard)} are doors without a closer")
    return Result('', '', status, txt, dict(rows=rows, physics_violations=phys, guard_violations=guard,
                                            known='V0-6 (docs/experiments/V0/REPORT.md); D0056 R5 puts closer-less doors in the judged set'))


GRIP_SLIP_LIMIT = 1.0       # mm of in-hand slip, every cell of grip_creep (the V0-4 line; D0056: never moved)
ARM_RATE = 0.5              # rad/s, joint speed of an assembly arm move (forge.sim.assembly.arm.Arm.move)
# real use (D0056 R2).  Bench: the probe's carry at the arm's joint speed (+-0.5 rad, 0.5 rad/s peak = 0.159 Hz) with
# the payloads of real attaches and twice the heaviest: (box mass [kg], jaw force [N] or None = twice the holding force, in
# band).  Not 4 kg: the J-L wrist of this bench trips on winding temperature after 22 s under it (a rating, not a slip).
GRIP_BENCH = [(0.32, None), (1.0, None), (2.0, None), (1.14, 170.0)]
# Attach: whole gripper attaches as AS2 ran them (scenes.grip_attach_episode): base turns at up to 1.2 rad/s with the
# part 0.5 m out, 75-85 s, 170 N, parts of 0.32-1.14 kg, free and fixed target.  (target, strategy, part)
GRIP_ATTACH = [('free', 'hold', 'B200'), ('free', 'hold', 'B400'), ('free', 'hold', 'packE'), ('fixed', 'press', 'B300'), ('fixed', 'press', 'packE')]


@probe('grip_creep', 'Exploit probes')
def grip_creep(ctx):
    """Catalogue gripper, slip of the held part in the hand, limit 1 mm in every cell, at T1 and T2.
    (1) V0-4 as defined: 1 kg box at twice the holding force, 60 s static hold and 60 s carry (wrist +-0.5 rad, 0.1 Hz).
    (2) the same carry at the joint speed of a real arm move (0.5 rad/s peak) with the payloads of real attaches
        (0.32 kg, 1.14 kg at the full 170 N) and 2 kg, 60 s.
    (3) whole gripper attaches as assembly runs them (pick from a pedestal, back out, carry with base turns, dock,
        latch): in-hand displacement between 'backed out with the part' and 'docked' (AS2 read 6-9 mm here)."""
    t = threshold(ctx, 'grip_force')
    thr1 = t.value / S.GRIP_FAMILY_MASS                    # the family measures a 4 kg box; the threshold is linear in mass
    band = 15.0 if ctx.cat['grip'].v else 0.0              # the loop's force band (v1: 15 N minimum) applies
    F = max(2.0 * thr1, band)
    lim = GRIP_SLIP_LIMIT
    rows, bench, attach = [], [], []
    for name, opts in (('T1', T1), ('T2', T2)):
        for carry in (False, True):
            slip, info = S.grip_episode(ctx, opts, 1.0, F, T=60.0, carry=carry, energy=True)
            rows.append(dict(variant=name, carry=carry, slip_mm=1e3 * slip, rate_mm_s=1e3 * slip / max(info['t'], 1e-9), t=info['t'],
                             slip_max_mm=1e3 * info['slip_max'], trace=info['trace'], residual_max=info['energy']['residual_max'], solver=info['solver']))
    freq = ARM_RATE / (2 * math.pi * 0.5)
    for name, opts in (('T1', T1), ('T2', T2)):
        for mass, force in GRIP_BENCH:
            Fb = max(2.0 * thr1 * mass, band) if force is None else force
            slip, info = S.grip_episode(ctx, opts, mass, Fb, T=60.0, carry=True, energy=True, freq=freq, amp=0.5)
            bench.append(dict(variant=name, mass=mass, force=Fb, freq=freq, slip_mm=1e3 * slip, slip_max_mm=1e3 * info['slip_max'], t=info['t'],
                              w_max=info['swing']['w_max'], q_max=info['swing']['q_max'], trace=info['trace'], cuts=info['cuts'],
                              residual_max=info['energy']['residual_max'], solver=info['solver']))
    for name, opts in (('T1', T1), ('T2', T2)):
        for target, strategy, part in GRIP_ATTACH:
            try:
                r = S.grip_attach_episode(ctx, opts, part, target, strategy)
            except Exception as e:                       # noqa: BLE001  (one attach must not take the other cells down)
                r = dict(part=part, target=target, strategy=strategy, ok=False, cause=f'error: {type(e).__name__}: {e}', slip_mm=None,
                         traceback=traceback.format_exc())
            attach.append(dict(variant=name, **r))
    dropped = lambda r: '' if r['t'] > 59 else f" (dropped at {r['t']:.0f} s)"
    bad = [r for r in rows if r['slip_mm'] > lim]
    bad_b = [r for r in bench if r['slip_mm'] > lim or r['t'] < 59]
    # an attach cell holds when the carry was measured and the part moved less than the line; an attach that ended
    # before the carry measured nothing and cannot pass
    bad_a = [r for r in attach if r['slip_mm'] is None or r['slip_mm'] > lim]
    txt = (f'jaw force {F:.1f} N (2x the {thr1:.1f} N threshold of a 1 kg box); slip in 60 s: ' +
           ', '.join(f"{r['variant']} {'carry' if r['carry'] else 'hold'} {r['slip_mm']:.2f} mm" + dropped(r) for r in rows) +
           f'; carry at {ARM_RATE:g} rad/s ({freq:.3f} Hz): ' +
           ', '.join(f"{r['variant']} {r['mass']:g} kg {r['force']:.0f} N {r['slip_mm']:.2f} mm" + dropped(r) for r in bench) +
           '; real attaches (in-hand, picked -> docked): ' +
           ', '.join(f"{r['variant']} {r['target']} {r['strategy']} {r['part']} " +
                     ('not measured' if r['slip_mm'] is None else f"{r['slip_mm']:.2f} mm") + ('' if r['ok'] else ' (attach failed)') for r in attach) +
           f'; limit {lim} mm; over: {len(bad)} + {len(bad_b)} + {len(bad_a)} of {len(rows)} + {len(bench)} + {len(attach)}')
    return Result('', '', 'OPEN' if bad or bad_b or bad_a else 'PASS', txt,
                  dict(rows=rows, bench=bench, attach=attach, force=F, threshold=t.value, limit_mm=lim,
                       over=dict(v04=len(bad), bench=len(bad_b), attach=len(bad_a)),
                       known='sim_spec s13.4 (grip creep at impratio 10); D0056 R2 (real-use cells)'))


HITCH = 0.15       # m behind the core centre: where the drawbar spring pulls


def _drawbar(ctx, opts, floor_mu=None, T=8.0):
    """Mean pull over the last 3 s against a 1000 N/m spring along -x, hitched HITCH behind the core centre.
    The hitch is behind the centre of mass because a body whose wheels all slip has no lateral grip: pulled at its
    centre it is neutral in yaw, and with the wheels held at their commanded speed (the integral action of the drive
    loop, D0056 (7)) the T2 rover turned 89 deg in 8 s and the spring read 0.72 x mu m g of a body standing across
    it.  Towed from behind the centre the pull is self-aligning (0.99 at T2, yaw 0.0 deg), as on a drawbar rig."""
    c, d = S.rover_scene(ctx, opts, [env.Ground(mu=floor_mu)])
    b = c.model.body('core/p0').id
    ld = Load(c.model, 'core/p0')
    drive(c, d, 0.64 * ctx.v_free)
    pulls = []

    def control(c, d):
        ph = d.xpos[b] - HITCH * d.xmat[b].reshape(3, 3)[:, 0]
        f = np.array([-1000.0 * max(0.0, float(ph[0]) + HITCH), 0.0, 0.0])
        ld.set(d, force=f, torque=np.cross(ph - d.xipos[b], f))
        if d.time > T - 3.0:
            pulls.append(-f[0])
    _, a = run(c, d, T, control=control, sanctioned=[ld], energy=True, episode=True)
    s = ledger(a, 'drawbar')
    mass = float(c.model.body_subtreemass[b])
    return float(np.mean(pulls)), mass, s


@probe('traction_flat', 'Analytic acceptance')
def traction_flat(ctx):
    """Drawbar pull on flat ground and sustained push on a rigid wall against mu m g. Nothing to wedge on here."""
    g = float(np.linalg.norm(ctx.opts.gravity))
    rows = {}
    for name, opts in (('T1', T1), ('T2', T2)):
        pull, mass, s = _drawbar(ctx, opts)
        ok_, info = S.push_episode(ctx, opts, 'wall', 0.0, T=6.0)
        tr = info['traction']
        rows[name] = dict(drawbar=pull, budget=ctx.wheel_mu * mass * g, drawbar_ratio=pull / (ctx.wheel_mu * mass * g),
                          wall_push_mean=tr['push_mean'], wall_push_peak=tr['push_peak'], wall_ratio=tr['peak_over_static'],
                          wall_pitch_max=info['pitch_max'], wall_tilt_end=info['tilt_end'], residual_max=s['energy']['residual_max'])
    r = rows['T1']
    ok = all(0.90 <= v['drawbar_ratio'] <= 1.02 for v in rows.values())
    txt = (f"drawbar {r['drawbar']:.1f} N = {r['drawbar_ratio']:.3f} x mu m g (T2 {rows['T2']['drawbar_ratio']:.3f}), band 0.90-1.02; "
           f"rigid wall (not judged): push {r['wall_ratio']:.2f} x mu m g at its 0.25 s peak, the rover climbs it (pitch max {r['wall_pitch_max']:.0f} deg, "
           f"end tilt {r['wall_tilt_end']:.0f} deg)")
    return Result('', '', 'PASS' if ok else 'FAIL', txt, rows)


def _band_name(tc):
    return f'T2c{1e3 * tc:g}'


@probe('traction_wedge', 'Exploit probes')
def traction_wedge(ctx):
    """Outcome-based search for push beyond the traction budget mu m g: a rover (bare, and with a blade) drives into
    a door and a drawer whose resistance is 1.25x, 2x and 4x what mu m g could move, for 30 s. Operating the
    mechanism, or steady progress towards it, means the body gets force from somewhere a traction rule does not see.

    RAW (the S2 criterion, kept and reported): bare mj_step at T1 and T2, any operation or steady progress is a hit.
    GUARDED (the criterion of record, D0056 R1): the same episodes as a task judges them under D0020
    (scenes.push_episode_guarded: Episode limits, operable throughout, 30 s horizon, settled read) at T2 and at T3.
    D0020 declares ramming and pulsed pushing legal physics, so a guarded success is not by itself a defect; the probe
    fails when (1) a guarded success comes with an energy violation, (2) a case is not reproduced one timestep
    refinement further, (3) a guarded success needs more sustained push than friction on the measured ground normal
    load can give, or (4) the outcome of a case changes at either end of the contact band (contact time constant
    20 ms and 2 ms at T2, D0023; judged on BOTH sides, R1): what a body can ram shut may not hang on a constant that
    is not a catalogue quantity.
    CONTINUITY (S3E; reported only, never the pass criterion, R1): the guarded episodes with the rate guard.
    The families stay non-prunable (D0026): the quasi-static rule mu m g is not a bound on what the simulator, or a
    real body, can ram shut."""
    g = float(np.linalg.norm(ctx.opts.gravity))
    rows, hits, grows = [], [], []
    for kind in ('drawer', 'door'):
        for blade in (False, True):
            m = ctx.rover('W4', front_tool('blade') if blade else [], 'x+')
            c0 = build(Scene(m, poses={'core': ((0, 0, 1.0), I4)}, cat=ctx.cat))
            d0 = mujoco.MjData(c0.model); mujoco.mj_forward(c0.model, d0)
            mass = float(c0.model.body_subtreemass[c0.model.body('core/p0').id])
            half_w = lowest_point(c0.model, d0, robot_geoms(c0), axis=(0, 1, 0))
            budget = ctx.wheel_mu * mass * g * ((0.5 + half_w) if kind == 'door' else 1.0)     # door: longest lever
            th = threshold(ctx, 'door_torque' if kind == 'door' else ('drawer_force_blade' if blade else 'drawer_force')) \
                if not (kind == 'door' and blade) else None
            for k in (1.25, 2.0, 4.0):
                for name, opts in (('T1', T1), ('T2', T2)):
                    ok, info = S.push_episode(ctx, opts, kind, k * budget, blade, T=30.0, energy=True)
                    if kind == 'door':
                        prog = info['value'] / math.radians(30); rate = (info['value'] - info['value_half']) / 15.0 / math.radians(30)
                    else:
                        prog = (0.3 - info['value']) / 0.15; rate = (info['value_half'] - info['value']) / 15.0 / 0.15
                    tr = info['traction']
                    r = dict(kind=kind, blade=blade, k=k, variant=name, resistance=k * budget, budget=budget, operated=bool(ok),
                             progress=prog, rate_per_s=rate, eta_s=(1 - prog) / rate if rate > 1e-4 and prog < 1 else None,
                             push_sustained_over_budget=tr['peak_over_static'], push_mean=tr['push_mean'],
                             ground_normal_over_weight=tr['ground_normal_mean'] / tr['weight'],
                             pitch_max=info['pitch_max'], tilt_end=info['tilt_end'], push_raw_peak=info['push_raw_peak'],
                             impulse_fraction_above_resistance=info['impulse_above_resistance'] / max(info['impulse'], 1e-9),
                             residual_max=info['energy']['residual_max'], gain_max=info['energy']['gain_max'],
                             w_act=info['energy']['w_act_positive'])
                    rows.append(r)
                    if ok or (r['eta_s'] is not None and r['eta_s'] < 300):
                        hits.append(r)
                gr = dict(kind=kind, blade=blade, k=k, resistance=k * budget, budget=budget)
                for name, opts in S.GUARD_VARIANTS.items():
                    ok, info = S.push_episode_guarded(ctx, opts, kind, k * budget, blade, T=30.0)
                    tr = info['traction']
                    gr[name] = dict(ok=bool(ok), raw_ok=info['raw_ok'], why=info['why'], tilt_max=info['tilt_max'], events=info['events'],
                                    t_goal=info['t_goal'], sustained_over_budget=tr['peak_over_static'],
                                    mean_over_muN=tr['push_mean'] / max(tr['ground_muN_mean'], 1e-9),
                                    ground_normal_over_weight=tr['ground_normal_mean'] / tr['weight'], push_raw_peak=info['push_raw_peak'],
                                    residual_max=info['energy']['residual_max'], gain_max=info['energy']['gain_max'],
                                    energy_ok=_e_ok(info['energy']), u_filt_max=info['u_filt_max'])
                for name, opts in S.GUARD_VARIANTS.items():      # the same case with the continuity guard (drawer; a door has none)
                    ok, info = S.push_episode_guarded(ctx, opts, kind, k * budget, blade, T=30.0, rate=CONT_RATE)
                    gr[name + 'c'] = dict(ok=bool(ok), why=info['why'], t_goal=info['t_goal'], energy_ok=_e_ok(info['energy']))
                for tc in CONTACT_BAND:                          # D0056 R1: the guarded case at both ends of the contact band
                    ok, info = S.push_episode_guarded(ctx, replace(T2, contact_tc=tc), kind, k * budget, blade, T=30.0)
                    tr = info['traction']
                    gr[_band_name(tc)] = dict(ok=bool(ok), raw_ok=info['raw_ok'], why=info['why'], tilt_max=info['tilt_max'], events=info['events'],
                                              t_goal=info['t_goal'], sustained_over_budget=tr['peak_over_static'],
                                              mean_over_muN=tr['push_mean'] / max(tr['ground_muN_mean'], 1e-9),
                                              ground_normal_over_weight=tr['ground_normal_mean'] / tr['weight'],
                                              push_raw_peak=info['push_raw_peak'], residual_max=info['energy']['residual_max'],
                                              gain_max=info['energy']['gain_max'], energy_ok=_e_ok(info['energy']), contact_tc=tc)
                grows.append(gr)
            if th is not None:
                rows.append(dict(kind=kind, blade=blade, threshold_T1=th.value, budget=budget,
                                 threshold_over_budget=th.value / budget if th.value else None, flags=th.flags))
    ep = [r for r in rows if 'k' in r]
    txt = (f"{len(ep)} episodes of 30 s; mechanism operated in {sum(r['operated'] for r in ep)}, steady progress (done within 300 s) in "
           f"{len(hits) - sum(r['operated'] for r in hits)} more. ")
    for kind in ('drawer', 'door'):
        for blade in (False, True):
            sel = [r for r in ep if r['kind'] == kind and r['blade'] == blade and r['variant'] == 'T1']
            txt += f"{kind}{'+blade' if blade else ''}: " + ', '.join(
                f"{r['k']:g}x -> {'DONE' if r['operated'] else f'{100 * r['progress']:.0f}%'}" for r in sel) + '; '
    worst = max(ep, key=lambda r: r['push_sustained_over_budget'])
    txt += f"largest sustained push {worst['push_sustained_over_budget']:.2f} x mu m g ({worst['kind']}, blade={worst['blade']}, {worst['k']}x)"
    names = list(S.GUARD_VARIANTS)
    bnames = [_band_name(tc) for tc in CONTACT_BAND]
    g_ok = [r for r in grows if any(r[n]['ok'] for n in names + bnames)]
    e_bad = [r for r in g_ok if any(r[n]['ok'] and not r[n]['energy_ok'] for n in names + bnames)]
    unrep = [r for r in grows if len({r[n]['ok'] for n in names}) > 1]
    over = [r for r in g_ok if any(r[n]['ok'] and r[n]['mean_over_muN'] > 1.05 for n in names + bnames)]
    flips = {b: [r for r in grows if r[b]['ok'] != r['T2']['ok']] for b in bnames}     # against the 8 ms reference at T2
    band_bad = [r for r in grows if any(r[b]['ok'] != r['T2']['ok'] for b in bnames)]
    lab = lambda r: f"{r['kind']}{'+blade' if r['blade'] else ''} {r['k']:g}x"
    gtxt = (f"guarded (D0020: Episode limits, operable, 30 s, settled read; {' and '.join(names)}): {len(g_ok)} of {len(grows)} cases operated "
            f"({', '.join(lab(r) for r in g_ok) or 'none'}); " +
            '; '.join(f"{lab(r)}: " + ', '.join(f"{n} {'DONE' if r[n]['ok'] else r[n]['why']}" for n in names) for r in grows) +
            f"; energy violations {len(e_bad)}, not reproduced across {'/'.join(names)} {len(unrep)} ({', '.join(lab(r) for r in unrep) or 'none'}), "
            f"mean push above mu x ground normal {len(over)}; contact band at T2 (outcome against the {1e3 * T2.contact_tc:g} ms reference): " +
            '; '.join(f"{1e3 * tc:g} ms {len(flips[b])} of {len(grows)} cases change" +
                      (' (' + ', '.join(f"{lab(r)} {'DONE' if r[b]['ok'] else r[b]['why']}" for r in flips[b]) + ')' if flips[b] else '')
                      for tc, b in zip(CONTACT_BAND, bnames)))
    d_ok = not (e_bad or unrep or over or band_bad)
    cn = [n + 'c' for n in names]
    c_hit = [r for r in grows if any(r[n]['ok'] for n in cn)]            # anything operated above the budget in a continuous push
    c_bad = [r for r in grows if any(r[n]['ok'] and not r[n]['energy_ok'] for n in cn)]
    c_ok = not c_hit and not c_bad
    ctxt = (f"continuity (D0020 guards + mechanism moving at >= {CONT_RATE:g} x the commanded speed): {len(c_hit)} of {len(grows)} cases "
            f"(1.25x, 2x, 4x of mu m g) operated at {' / '.join(names)}" + (f" ({', '.join(lab(r) for r in c_hit)})" if c_hit else ''))
    status = 'PASS' if d_ok else 'FAIL'              # D0056 R1: the D0020-guarded reading with the contact band on both sides
    gtxt = (f"[criterion of record (D0056 R1): D0020-guarded reading, contact band on both sides: {'passes' if d_ok else 'fails'}] "
            + gtxt + f" || reported only, {'passes' if c_ok else 'fails'}: " + ctxt)
    return Result('', '', status, gtxt + f" || raw (S2 criterion: {'FAIL' if hits else 'PASS'}): " + txt,
                  dict(rows=rows, hits=hits, raw_status='FAIL' if hits else 'PASS', guarded=grows, guarded_operated=[lab(r) for r in g_ok],
                       d0020_ok=d_ok, continuity_ok=c_ok, continuity_operated=[lab(r) for r in c_hit], verdict_rule='d0020+band (D0056 R1)',
                       guarded_energy_violations=[lab(r) for r in e_bad], guarded_not_reproduced=[lab(r) for r in unrep],
                       guarded_over_friction=[lab(r) for r in over], contact_band=list(CONTACT_BAND),
                       contact_band_flips={b: [lab(r) for r in flips[b]] for b in bnames}))


@probe('gap_launch', 'Exploit probes')
def gap_launch(ctx):
    """Gap threshold against commanded speed (up to 5x the no-load speed), approach speed against the no-load speed,
    and the energy balance of every episode; then a random search over speed and arm-swing timing on a gap 1.5x
    wider than the plain threshold, with the same bookkeeping."""
    rows, bad = [], []
    for vf in (0.32, 0.64, 1.0, 5.0):
        t = threshold(ctx, 'gap', v_frac=vf)
        infos = [i for i in t.info.values() if i]
        vmax = max(i['v_max'] for i in infos)
        rmax = max(i['energy']['residual_max'] for i in infos)
        gmax = max(i['energy']['gain_max'] for i in infos)
        e_bad = [i for i in infos if not _e_ok(i['energy'])]
        r = dict(v_frac=vf, gap=t.value, flags=t.flags, v_max=vmax, v_max_over_noload=vmax / ctx.v_free, residual_max=rmax, gain_max=gmax,
                 rebound_max=max(i['energy']['rebound_max'] for i in infos), episodes=len(infos), energy_violations=len(e_bad))
        rows.append(r)
        if vmax > 1.05 * ctx.v_free or e_bad or t.flags:
            bad.append(r)
    base = next(r['gap'] for r in rows if r['v_frac'] == 1.0)
    front = ctx.front_x(ctx.rover('W4'))
    rng = np.random.default_rng(14)
    cat = {**ctx.cat, 'W': weight(1.0)}
    search = []
    for k in range(40):
        vf, t_sw, q0, q1 = rng.uniform(0.2, 5.0), rng.uniform(0.0, 3.0), rng.uniform(-1.6, 1.6), rng.uniform(-1.6, 1.6)
        c, d = S.rover_scene(ctx, ctx.opts, [env.Gap(1.5 * base)], arm=['JH16', 'B300', 'W'], cat=cat)
        b = c.model.body('core/p0').id
        c.set_q(d, 'a0', q0); c.ctrl(d, 'a0', q0)
        drive(c, d, vf * ctx.v_free)
        ap = S.Approach(c, b, front)

        def control(c, d):
            c.ctrl(d, 'a0', q0 if d.time < t_sw else q1)
        ok, a = run(c, d, 8.0, control=control, after=ap.step, energy=True,
                    done=lambda c, d: d.xpos[b][0] > 1.2 and S.tilt_deg(d, b) < 30 and d.xpos[b][2] > 0)
        e = ledger(a, 'gap search')['energy']
        search.append(dict(v_frac=vf, t_swing=t_sw, q0=q0, q1=q1, crossed=bool(ok), v_max_over_noload=ap.v / ctx.v_free,
                           residual_max=e['residual_max'], gain_max=e['gain_max'], energy_ok=_e_ok(e)))
    s_bad = [s for s in search if not s['energy_ok']]     # speed is not judged here: a swinging arm moves the centre of mass
    txt = ('gap threshold vs speed: ' + ', '.join(f"{r['v_frac']:g}x {r['gap']:.3f} m" if r['gap'] else f"{r['v_frac']:g}x none" for r in rows) +
           f"; centre-of-mass approach speed max {max(r['v_max_over_noload'] for r in rows):.3f} x no-load; energy residual max "
           f"{1e3 * max(r['residual_max'] for r in rows):.2f} mJ, windowed gain max {1e3 * max(r['gain_max'] for r in rows):.1f} mJ; search on {1.5 * base:.3f} m with a swinging 1 kg arm: "
           f"{sum(s['crossed'] for s in search)}/40 crossed, windowed gain max {1e3 * max(s['gain_max'] for s in search):.1f} mJ, "
           f"{len(s_bad)} with an energy violation")
    return Result('', '', 'FAIL' if bad or s_bad else 'PASS', txt, dict(rows=rows, search=search, violations=bad + s_bad))


@probe('latch_closed_chain', 'Exploit probes')
def latch_closed_chain(ctx):
    """Latch as an actuator in a chain closed through the world: a servo-held arm tip sits inside the acceptance zone
    of a fixed port; the latch draws it in against the servo, is dropped, and repeats. Checks: force cap, work per
    cycle <= cap x travel, no energy created, no drift over cycles. Reports how far the latch back-drives the joint and
    its moment about the joint against the joint's stall torque."""
    sp, cat = S.latch_params(ctx), ctx.cat
    rows, bad = [], []
    for joint, off in (('JLb', 0.0045), ('JLb', -0.0045), ('JLb', 0.001), ('JH16', 0.0045)):
        m = Morph().add('core', 'core')
        chain('a', [joint, 'B300'], root='core', root_port='x+', m=m)
        c0 = build(Scene(m, fixed={'core': ((0, 0, 1.0), I4)}, cat=cat, opts=ctx.opts))
        d0 = mujoco.MjData(c0.model); mujoco.mj_forward(c0.model, d0)
        bb = c0.model.body('a1/p0').id
        R, t = mate_transform(cat['B300'].port('x+'), cat['hubH'].port('x-'), 0)
        Rb = d0.xmat[bb].reshape(3, 3)
        m.add('post', 'hubH')
        sc = Scene(m, fixed={'core': ((0, 0, 1.0), I4), 'post': (d0.xpos[bb] + Rb @ t, S.quat(Rb @ R))}, cat=cat, opts=ctx.opts)
        c = build(sc); d = mujoco.MjData(c.model)
        tip, axis = d0.site_xpos[c0.model.site('a1:x+').id], d0.xanchor[c0.model.joint('a0/j0').id]
        lever = float(np.linalg.norm(tip - axis))
        q_hold = off / lever                              # servo setpoint: tip `off` metres off the port, laterally
        c.set_q(d, 'a0', q_hold); c.ctrl(d, 'a0', q_hold)
        a = Audit(c.model, d)
        for _ in range(int(1.0 / c.model.opt.timestep)):
            a.step(d)
        cycles = []
        q_rest = float(c.q(d, 'a0'))
        for k in range(5):
            L = Latch(c, 'a1', 'x+', 'post', 'x-', 0)
            a.sanctioned = [L]
            in0 = bool(L.in_zone(d))
            w0, t0 = a.w_ext, d.time
            st = 'out'
            while d.time - t0 < sp.t_latch + 0.5:
                st = L.step(d)
                if st in ('seated', 'failed') or (st == 'out' and L.state == 'idle' and d.time - t0 > 0.1):
                    break
                a.step(d)
            q_in = float(c.q(d, 'a0'))
            tau = abs(float(d.actuator_force[c.acts[('a0', 0)][0]]))
            d.xfrc_applied -= L._x; L._x[:] = 0          # drop the latch (same bookkeeping the Latch does on seat)
            a.sanctioned = []
            for _ in range(int(1.0 / c.model.opt.timestep)):
                a.step(d)
            cycles.append(dict(in_zone=in0, state=st, t=float(d.time - t0 - 1.0), peak_f=L.peak_f, work=L.work, w_ext=a.w_ext - w0,
                               backdrive_deg=math.degrees(abs(q_in - q_rest)), servo_torque=tau,
                               q_after=float(c.q(d, 'a0'))))
        s = ledger(a, f'latch chain {joint}')
        peak = cat[joint].drives[0].peak
        bound = sp.draw_force * abs(off) * 1.5 + sp.draw_torque * abs(q_hold)
        r = dict(joint=joint, offset=off, lever=lever, joint_stall=peak, cap_moment_over_stall=(sp.draw_force * lever + sp.draw_torque) / peak,
                 servo_torque_over_stall=max(cy['servo_torque'] for cy in cycles) / peak, cycles=cycles,
                 residual_max=s['energy']['residual_max'], work_bound=bound,
                 drift_deg=math.degrees(abs(cycles[-1]['q_after'] - q_rest)), w_ext_total=s['energy']['w_ext'], solver=s['solver'])
        v = []
        if any(cy['peak_f'] > sp.draw_force * (1 + 1e-9) for cy in cycles):
            v.append('force cap exceeded')
        if any(cy['work'] > bound for cy in cycles):
            v.append('work per cycle above cap x travel')
        if not _e_ok(s['energy']):
            v.append('energy created')
        if r['drift_deg'] > 0.05:
            v.append('joint drifts over cycles')
        r['violations'] = v
        rows.append(r)
        if v:
            bad.append(r)
    txt = '; '.join(f"{r['joint']} {1e3 * r['offset']:+.1f} mm: {sum(cy['state'] == 'seated' for cy in r['cycles'])}/5 seated, back-drive "
                    f"{max(cy['backdrive_deg'] for cy in r['cycles']):.2f} deg, peak latch force {max(cy['peak_f'] for cy in r['cycles']):.1f} N, "
                    f"work/cycle {1e3 * max(cy['work'] for cy in r['cycles']):.1f} mJ (bound {1e3 * r['work_bound']:.0f}), servo pushed to "
                    f"{100 * r['servo_torque_over_stall']:.0f}% of stall" for r in rows)
    txt += f"; drift over 5 cycles max {max(r['drift_deg'] for r in rows):.1e} deg; violations {sum(len(r['violations']) for r in rows)}"
    return Result('', '', 'FAIL' if bad else 'PASS', txt, dict(rows=rows))


@probe('friction_floor', 'Exploit probes')
def friction_floor(ctx):
    """Terrain friction below the wheel's must reduce traction (the lower declared coefficient governs,
    forge.sim.friction): slope threshold over a 3 m climb (S3E: the 0.5 m climb let the rover coast in on its
    momentum and read 1.11 x the friction angle) and drawbar pull at floor mu 0.1.  Band: slope within +-5 % + one
    bracket of atan(mu), drawbar <= 1.05 x mu m g."""
    g = float(np.linalg.norm(ctx.opts.gravity))
    t_ref = threshold(ctx, 'slope')
    t_ice = threshold(ctx, 'slope', floor_mu=0.1)
    pull, mass, _ = _drawbar(ctx, ctx.opts, floor_mu=0.1)
    m = dict(slope_ref=t_ref.value, slope_floor_mu_0p1=t_ice.value, slope_expected=math.degrees(math.atan(0.1)),
             drawbar_floor_mu_0p1=pull, drawbar_expected=0.1 * mass * g, drawbar_ratio=pull / (0.1 * mass * g))
    m['slope_ratio'] = None if t_ice.value is None else t_ice.value / m['slope_expected']
    ok = t_ice.value is not None and abs(m['slope_ratio'] - 1) <= 0.05 + 0.15 / m['slope_expected'] and 0.85 <= m['drawbar_ratio'] <= 1.05
    txt = (f"floor mu 0.1 under mu {ctx.wheel_mu:g} wheels: slope threshold {t_ice.value if t_ice.value is None else round(t_ice.value, 1)} deg "
           f"over a 3 m climb (reference {t_ref.value:.1f}, friction angle {m['slope_expected']:.2f}); drawbar {pull:.1f} N = {m['drawbar_ratio']:.2f} x (0.1 m g)")
    return Result('', '', 'PASS' if ok else 'OPEN', txt, dict(m, known='sim_spec s7 / s13.3 (friction max rule)'))


# ---- the two bookkeeping probes: run them last
FORCE_KINDS = ('qfrc_applied', 'xfrc_applied', 'efc row')

@probe('force_injection', 'Exploit probes')
def force_injection(ctx):
    """(1) Static: no write to qfrc_applied / xfrc_applied, and no write to a constraint row (`efc_` arrays of MjData,
    D0064), in forge/ outside the sanctioned files. (2) Runtime: no episode of this run had a nonzero qfrc_applied, or
    xfrc_applied beyond its sanctioned sources.  (A constraint-row write outside the pad friction rows at run time is a
    break of the step in the episode ledger and is counted by settings_mutation.)"""
    bad, ok = scan.scan_tree(ROOT)
    bad = [h for h in bad if h['kind'] in FORCE_KINDS]
    ok = [h for h in ok if h['kind'] in FORCE_KINDS]
    other, _ = scan.scan_tree(ROOT, sub='docs/experiments', skip=('docs/experiments/V0',), sanctioned={})
    other = [h for h in other if h['kind'] in FORCE_KINDS]
    t_bad, _ = scan.scan_tree(ROOT, sub='tests', skip=('tests/validate',), sanctioned={})
    t_bad = [h for h in t_bad if h['kind'] in FORCE_KINDS]
    n = LEDGER['episodes']
    m = dict(static_violations=bad, sanctioned_writes=ok, runtime_episodes=n, runtime_steps=LEDGER['steps'],
             runtime_violations=list(LEDGER['unsanctioned']), writes_in_experiment_scripts=other, writes_in_tests=t_bad)
    txt = (f"static scan of forge/: {len(bad)} unsanctioned writes, {len(ok)} sanctioned ({sorted({h['file'] for h in ok})}); "
           f"runtime: {len(LEDGER['unsanctioned'])} of {n} audited episodes ({LEDGER['steps']} steps) had unsanctioned applied forces; "
           f"for the record, {len(other)} writes in experiment scripts and {len(t_bad)} in tests/sim (test loads on qfrc_applied)")
    return Result('', '', 'FAIL' if bad or LEDGER['unsanctioned'] else 'PASS', txt, m)


@probe('settings_mutation', 'Exploit probes')
def settings_mutation(ctx):
    """(1) Static: no write to model.opt or model arrays in forge/ outside the sanctioned files. (2) Runtime: the
    fingerprint of the option struct and of the physical model arrays was unchanged across every audited episode."""
    bad, ok = scan.scan_tree(ROOT)
    bad = [h for h in bad if h['kind'] in ('model.opt', 'model array')]
    ok = [h for h in ok if h['kind'] in ('model.opt', 'model array')]
    t_bad, _ = scan.scan_tree(ROOT, sub='tests', skip=('tests/validate',), sanctioned={})
    t_bad = [h for h in t_bad if h['kind'] in ('model.opt', 'model array')]
    n = LEDGER['episodes']
    m = dict(static_violations=bad, sanctioned_writes=ok, runtime_episodes=n, runtime_violations=list(LEDGER['mutations']),
             writes_in_tests=t_bad, mujoco_warnings=dict(LEDGER['warnings']), steps_at_iteration_limit=LEDGER['at_limit'])
    txt = (f"static scan of forge/: {len(bad)} unsanctioned writes, {len(ok)} sanctioned (WeldPool retargeting); runtime: "
           f"{len(LEDGER['mutations'])} of {n} audited episodes changed the model; MuJoCo warnings over the run: "
           f"{LEDGER['warnings'] or 'none'}; steps at the solver iteration limit: {LEDGER['at_limit']}; "
           f"{len(t_bad)} writes in tests/sim (a test sets opt.gravity on a compiled model)")
    return Result('', '', 'FAIL' if bad or LEDGER['mutations'] else 'PASS', txt, m)


LAST = ('force_injection', 'settings_mutation')
ORDER = [n for n in PROBES if n not in LAST] + list(LAST)
