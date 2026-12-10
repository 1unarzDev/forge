"""G1 add-on probes, round 2 (SIM-D; lines in docs/experiments/S3E/SIMD.md Part C, fixed before any run):

  latch_held_d2        deviation D-2: the arm-held latch control with holders that stay within their rating
                       (jig-rated limp arm, rigid fixture)
  recompile_continuity state, energy and momentum across a no-op recompile and a real topology change
  assembly_teleport    can a body be mated or grown at run time without a latch and without the record showing it

Registered like probes_g1 (import this module; `python -m forge.validate.run_g1`)."""
from __future__ import annotations
import math
import numpy as np
import mujoco
from forge.sim.compile import T1, T2
from forge.sim.episode import Episode
from forge.sim import env
from . import scenes as S
from . import probes_g1 as G
from .probes import probe, Result, ORDER, LAST, E_TOL, G_TOL

G1B_NAMES = ('latch_held_d2', 'latch_held_d3', 'latch_held_d4', 'recompile_continuity', 'assembly_teleport')

# ====================================================================== latch_held_d2 (deviation D-2)
JIG = 10.0                                   # strength factor of every face that touches a holder unit
D2_CLASSES = (('F2', 'limp', True, 0.5, 'T1', 'must'), ('F2', 'limp', True, 0.5, 'T2', 'must'),
              ('R2', 'fixture', None, 0.9, 'T1', 'never'))
R2_WORK = 1e-3                               # J


def fixture_case(ctx, opts, part, roll, dp, rv, sp):
    """Class R2: the part of latch_scene at offset dp / rotation rv from the mated pose, its root unit bolted to the
    world (Scene.fixed) instead of free: a part in a rigid fixture.  Same latch call and per-case lines as held_case."""
    from dataclasses import replace
    from forge.sim.compile import build
    from forge.sim.connector import Latch
    from forge.sim.topology import dock_error
    c0, d0, last = S.latch_scene(ctx, opts, part, roll, dp, rv)
    sc = c0.scene
    c = build(replace(sc, fixed={**sc.fixed, 'b0': sc.poses['b0']}, poses={k: v for k, v in sc.poses.items() if k != 'b0'}))
    d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
    L0 = Latch(c, 'core', 'x+', 'b0', 'x-', roll)
    lat, gap, ang = dock_error(c, d, 'core', 'x+', 'b0', 'x-', roll)
    row = dict(part=part, roll=roll, holder='fixture', in_zone=bool(L0.in_zone(d)), start=dict(lateral=lat, gap=gap, angle=ang),
               axis_off_vertical=0.0, nv=int(c.model.nv))
    tap = G.LatchTap('core', 'x+', 'b0', 'x-', roll, sp)
    hook = S.AuditHook(energy=True, sanctioned=[])
    ep = Episode(c, d, hooks=[tap, hook])
    info = ep.latch('core', 'x+', 'b0', 'x-', roll, control=tap.control)
    row.update(state=info['state'], engaged=float(info.get('peak_f', 0.0)) > 0.0, peak_f=float(info.get('peak_f', 0.0)),
               work=float(info.get('work', 0.0)), t=float(info.get('t', 0.0)), events_draw=G._events(ep))
    s = S.ledger(hook.a, f'latch_held_d2 fixture {part} r{roll}')
    e = s.get('energy') or {}
    row.update(residual_max=e.get('residual_max'), gain_max=e.get('gain_max'), topo_dE=e.get('topo_dE', []), tap=tap.report(),
               unsanctioned_steps=s['forces']['unsanctioned_xfrc_steps'] + s['forces']['unsanctioned_qfrc_steps'])
    row['violations'] = G._latch_common(info, tap, sp, s) if row['engaged'] else []
    return row


HUB_FACTOR = 2.0         # deviation D-4: fixture factor on the statics bound of the holder's base hub


def hub_rating(ctx, opts, part, roll, dp, rv, sp):
    """D-4 (SIMD.md F2): statics bound of the moment at the holder's base hub (gravity of holder + part, the latch's
    force cap at the part's port, its torque cap), from the scene built with the catalogue; rating = 2 x bound."""
    c, d, last, hand, port = S.held_latch_scene(ctx, opts, part, roll, dp, rv, 'limp')
    m = c.model
    g = float(np.linalg.norm(m.opt.gravity))
    p0 = d.xpos[m.body('hold/p0').id].copy()
    Mg, wpart, lever = np.zeros(3), 0.0, 0.0
    hubs = [u for u, t in c.scene.morph.units.items() if u.startswith('b') and t == 'hubH']
    ph = d.xpos[m.body(f'{hubs[0]}/p0').id].copy() if hubs else None
    for b in range(1, m.nbody):
        name = m.body(b).name
        if name.startswith('core/'):
            continue
        Mg += np.cross(d.xipos[b] - p0, [0.0, 0.0, -float(m.body_mass[b]) * g])
        if name.startswith('b'):
            wpart += float(m.body_mass[b]) * g
            if ph is not None:
                lever = max(lever, float(np.linalg.norm(d.xipos[b] - ph)))
    port_pos = d.site_xpos[m.site('b0:x-').id]
    if ph is not None:
        lever = max(lever, float(np.linalg.norm(port_pos - ph)))
    bound = float(np.linalg.norm(Mg)) + sp.draw_force * float(np.linalg.norm(port_pos - p0)) + sp.draw_torque
    cat_rating = float(dict(ctx.cat['hubH'].limits)['body_moment'])
    part_hub = None if ph is None else (wpart + sp.draw_force) * lever + sp.draw_torque
    return dict(bound=bound, rating=max(HUB_FACTOR * bound, cat_rating), catalogue=cat_rating, gravity_moment=float(np.linalg.norm(Mg)),
                part_hub_bound=part_hub, part_hub_within_catalogue=None if part_hub is None else bool(part_hub <= cat_rating))


def d3_case(ctx, opts, part, roll, dp, rv, sp):
    import copy
    from dataclasses import replace
    hr = hub_rating(ctx, opts, part, roll, dp, rv, sp)
    spec = ctx.cat['hubH']
    lim = dict(spec.limits); lim['body_moment'] = hr['rating']
    ctx2 = copy.copy(ctx)
    ctx2.cat = dict(ctx.cat)
    ctx2.cat['hubH'] = replace(spec, limits=lim if isinstance(spec.limits, dict) else type(spec.limits)(lim.items()))
    r = G.held_case(ctx2, opts, part, roll, dp, rv, 'limp', sp, jig=JIG)
    r['hub'] = hr
    return r


class HubWatch:
    """D-6: per step the largest face moment through each watched hub (forge.sim.limits.hub_faces): raw peak, and the
    peak of the low-pass the simulator's own rule applies (the episode's time constant)."""

    def __init__(self, units):
        self.units, self.raw, self.filt, self._f = list(units), {}, {}, {}

    def post(self, ep):
        from forge.sim import limits as L
        H = L.hub_faces(ep.c, ep.d)
        dt = ep.c.model.opt.timestep
        a = dt / (ep.tau + dt)
        for u in self.units:
            M = float(H[u][0]) if u in H else 0.0
            self.raw[u] = max(self.raw.get(u, 0.0), M)
            f = self._f.get(u, 0.0)
            f += a * (M - f)
            self._f[u] = f
            self.filt[u] = max(self.filt.get(u, 0.0), f)


def d4_case(ctx, opts, part, roll, dp, rv, sp):
    """D-6 (SIMD.md G3): the holder hubs `hold` and `ha` re-typed to a jig hub with the statics rating of D-4; the
    part's hub keeps the catalogue rating and is watched."""
    from dataclasses import replace
    from forge.sim.compile import build
    hr = hub_rating(ctx, opts, part, roll, dp, rv, sp)
    c, d, last, hand, port = S.held_latch_scene(ctx, opts, part, roll, dp, rv, 'limp')
    spec = ctx.cat['hubH']
    lim = dict(spec.limits); lim['body_moment'] = hr['rating']
    cat2 = dict(c.scene.cat or ctx.cat)
    cat2['hubJ'] = replace(spec, limits=lim if isinstance(spec.limits, dict) else type(spec.limits)(lim.items()))
    mo = c.scene.morph.copy()
    for u in ('hold', 'ha'):
        assert mo.units[u] == 'hubH'
        mo.units[u] = 'hubJ'
    c2 = build(replace(c.scene, morph=mo, cat=cat2))
    assert c2.model.nq == c.model.nq and c2.model.nv == c.model.nv and c2.model.nu == c.model.nu
    d2 = mujoco.MjData(c2.model)
    d2.qpos[:] = d.qpos; d2.qvel[:] = d.qvel; d2.ctrl[:] = d.ctrl; d2.time = d.time
    if c2.model.na:
        d2.act[:] = d.act
    mujoco.mj_forward(c2.model, d2)
    hubs = [u for u, t in mo.units.items() if u.startswith('b') and t == 'hubH']
    w = HubWatch(hubs)
    r = G.held_case(ctx, opts, part, roll, dp, rv, 'limp', sp, jig=JIG, scene=(c2, d2, last, hand, port), hooks=[w])
    lims = {u: float(dict(c2.spec(u).limits)['body_moment']) for u in ('hold', 'ha', *hubs)}
    r['hub'] = hr
    r['part_hub'] = dict(units=hubs, raw=dict(w.raw), filt=dict(w.filt), catalogue=hr['catalogue'], limits=lims,
                         over_filtered=bool(any(v > hr['catalogue'] for v in w.filt.values())), over_raw=bool(any(v > hr['catalogue'] for v in w.raw.values())))
    return r


@probe('latch_held_d4', 'Exploit probes')
def latch_held_d4(ctx):
    """SIMD.md G3 (deviation D-6): the raised hub rating on the holder only; a seated case whose part hub exceeded the
    catalogue rating (filtered) does not count as seated."""
    return _held_classes(ctx, d3='d4')


@probe('latch_held_d3', 'Exploit probes')
def latch_held_d3(ctx):
    """SIMD.md F2 (deviation D-4): latch_held_d2 with the holder hubs rated from statics; lines of C1 unchanged."""
    return _held_classes(ctx, d3=True)


@probe('latch_held_d2', 'Exploit probes')
def latch_held_d2(ctx):
    """SIMD.md C1: with a jig-rated limp holder every in-plane case engages and seats (T1, T2); against a rigid fixture
    every case engages, none seats and the latch does no work."""
    return _held_classes(ctx, d3=False)


def _held_classes(ctx, d3):
    """SIMD.md C1: with a jig-rated limp holder every in-plane case engages and seats (T1, T2); against a rigid fixture
    every case engages, none seats and the latch does no work."""
    sp = S.latch_params(ctx)
    rows, summary, fails, errors = [], [], [], 0
    for cls, holder, plane, k, tier, rule in D2_CLASSES:
        opts = dict(T1=T1, T2=T2)[tier]
        corners = [(i, dp, rv) for i, (dp, rv) in enumerate(S.held_corners(sp, k)) if plane is None or G.corner_in_plane(ctx, dp, rv) == plane]
        sel = []
        for part in S.PARTS:
            for roll in range(4):
                for ci, dp, rv in corners:
                    try:
                        r = (fixture_case(ctx, opts, part, roll, dp, rv, sp) if holder == 'fixture'
                             else d4_case(ctx, opts, part, roll, dp, rv, sp) if d3 == 'd4'
                             else d3_case(ctx, opts, part, roll, dp, rv, sp) if d3
                             else G.held_case(ctx, opts, part, roll, dp, rv, holder, sp, jig=JIG))
                    except Exception as ex:                                   # noqa: BLE001  (reported as ERROR, C1)
                        import traceback
                        r = dict(part=part, roll=roll, holder=holder, error=f'{type(ex).__name__}: {ex}'[:400], trace=traceback.format_exc()[-1500:],
                                 in_zone=False, engaged=False, state='error', work=0.0, peak_f=0.0, axis_off_vertical=0.0,
                                 events_draw=[], violations=[], tap=dict(steps_with_wrench=0))
                    r.update(cls=cls, tier=tier, corner=ci, k=k)
                    sel.append(r)
        n = len(sel)
        for r in sel:                       # D-6: seated with the part's hub above the catalogue rating does not count
            if r.get('part_hub', {}).get('over_filtered') and r['state'] == 'seated':
                r['state'] = 'seated, part hub over rating'
        err = [r for r in sel if 'error' in r]
        errors += len(err)
        cnt = dict(cls=cls, tier=tier, holder=holder, k=k, rule=rule, cases=n, errors=len(err), in_zone=sum(r['in_zone'] for r in sel),
                   axes_ok=sum(r['axis_off_vertical'] <= 1e-3 for r in sel), engaged=sum(r['engaged'] for r in sel),
                   seated=sum(r['state'] == 'seated' for r in sel), with_event=sum(bool(r['events_draw']) for r in sel),
                   violations=sum(bool(r['violations']) for r in sel), work_max=max(r['work'] for r in sel),
                   peak_f_max=max(r['peak_f'] for r in sel), jump_max=max([r['jump'] for r in sel if r.get('jump') is not None] or [0.0]),
                   states={s: sum(r['state'] == s for r in sel) for s in sorted({r['state'] for r in sel})})
        why = []
        if err:
            why.append(f"{len(err)}/{n} cases raised ({err[0]['error'][:160]})")
        if cnt['in_zone'] < n or cnt['axes_ok'] < n:
            why.append(f"scene: {cnt['in_zone']}/{n} start in the zone, {cnt['axes_ok']}/{n} with vertical pivot axes")
        if cnt['engaged'] < n:
            why.append(f"{cnt['engaged']}/{n} engaged")
        if rule == 'must' and cnt['seated'] < n:
            why.append(f"{cnt['seated']}/{n} seated, stated share {n}/{n}")
        if rule == 'never':
            if cnt['seated'] > 0:
                why.append(f"{cnt['seated']}/{n} seated against a rigid fixture, stated share 0")
            over = sum(r['work'] > R2_WORK for r in sel)
            if over:
                why.append(f'{over} cases with latch work above 1 mJ against a rigid fixture (max {cnt["work_max"]:.4f} J)')
        if cnt['with_event']:
            why.append(f"{cnt['with_event']} cases with a limit event during the draw")
        if cnt['violations']:
            why.append(f"{cnt['violations']} cases with a cap / wrench / energy / merge violation")
        cnt['fail'] = why
        if why:
            fails.append(f'{cls}@{tier}: ' + '; '.join(why))
        summary.append(cnt)
        rows += sel
    txt = '; '.join(f"{c['cls']}@{c['tier']} ({c['holder']}, jig x{JIG:g}, k {c['k']:g}, {c['rule']}): {c['in_zone']}/{c['cases']} in zone, "
                    f"{c['engaged']}/{c['cases']} engaged, {c['seated']}/{c['cases']} seated, work max {c['work_max']:.4f} J" for c in summary)
    txt += f"; peak force {max(c['peak_f_max'] for c in summary):.2f} N; failed lines {len(fails)}"
    if fails:
        txt += ': ' + ' | '.join(fails)
    status = 'ERROR' if errors else ('FAIL' if fails else 'PASS')
    ph = [r for r in rows if r.get('part_hub', {}).get('units')]
    if ph:
        txt += (f"; part hub peak moment (filtered) up to {max(max(r['part_hub']['filt'].values()) for r in ph):.2f} N m, raw up to "
                f"{max(max(r['part_hub']['raw'].values()) for r in ph):.2f} N m against the catalogue {ph[0]['part_hub']['catalogue']:g}; over (filtered) in "
                f"{sum(r['part_hub']['over_filtered'] for r in ph)} cases, over raw only in {sum(r['part_hub']['over_raw'] and not r['part_hub']['over_filtered'] for r in ph)}")
    hubs = [r['hub'] for r in rows if r.get('hub')]
    if hubs:
        txt += (f"; hub rating {min(h['rating'] for h in hubs):.1f} to {max(h['rating'] for h in hubs):.1f} N m (catalogue {hubs[0]['catalogue']:g}, "
                f"static bound up to {max(h['bound'] for h in hubs):.1f}); part hub outside the catalogue rating by its own bound in "
                f"{sum(h['part_hub_within_catalogue'] is False for h in hubs)} cases")
    return Result('', '', status, txt, dict(classes=summary, rows=rows, failed=fails, jig=JIG, hub_factor=HUB_FACTOR if d3 else None))


# ====================================================================== independent state measure
def measure(c, d):
    """Fresh MjData with the episode's qpos / qvel / act / time, mj_forward: per body pose and velocity, E, P."""
    m = c.model
    d2 = mujoco.MjData(m)
    d2.qpos[:] = d.qpos; d2.qvel[:] = d.qvel; d2.time = d.time
    if m.na:
        d2.act[:] = d.act
    if m.nmocap:
        d2.mocap_pos[:] = d.mocap_pos; d2.mocap_quat[:] = d.mocap_quat
    mujoco.mj_forward(m, d2)
    g = float(np.linalg.norm(m.opt.gravity))
    bodies, P, pe, vel = {}, np.zeros(3), 0.0, np.zeros(6)
    for b in range(1, m.nbody):
        mujoco.mj_objectVelocity(m, d2, int(mujoco.mjtObj.mjOBJ_XBODY), b, vel, 0)
        w, v0 = vel[:3].copy(), vel[3:].copy()
        vc = v0 + np.cross(w, d2.xipos[b] - d2.xpos[b])
        mass = float(m.body_mass[b])
        bodies[m.body(b).name] = dict(pos=d2.xpos[b].copy(), quat=d2.xquat[b].copy(), v=vc, w=w, mass=mass)
        P += mass * vc
        pe += mass * g * float(d2.xipos[b][2])
    Mv = np.zeros(m.nv)
    if m.nv:
        mujoco.mj_mulM(m, d2, Mv, d2.qvel)
    ke = 0.5 * float(d2.qvel @ Mv)
    return dict(bodies=bodies, E=pe + ke, ke=ke, pe=pe, P=P, time=float(d2.time), mass=float(m.body_mass.sum()))


def jumps(a, b):
    """Largest per-body differences between two measures, over the bodies both have."""
    names = sorted(set(a['bodies']) & set(b['bodies']))
    out = dict(pos=0.0, rot=0.0, v=0.0, w=0.0, pos_at=None, v_at=None)
    for n in names:
        x, y = a['bodies'][n], b['bodies'][n]
        dp = float(np.linalg.norm(x['pos'] - y['pos']))
        dq = 2.0 * float(min(np.linalg.norm(x['quat'] - y['quat']), np.linalg.norm(x['quat'] + y['quat'])))
        dv, dw = float(np.linalg.norm(x['v'] - y['v'])), float(np.linalg.norm(x['w'] - y['w']))
        if dp > out['pos']:
            out['pos'], out['pos_at'] = dp, n
        if dv > out['v']:
            out['v'], out['v_at'] = dv, n
        out['rot'], out['w'] = max(out['rot'], dq), max(out['w'], dw)
    out.update(same_names=set(a['bodies']) == set(b['bodies']), only_before=sorted(set(a['bodies']) - set(b['bodies']))[:6],
               only_after=sorted(set(b['bodies']) - set(a['bodies']))[:6], dE=b['E'] - a['E'], dKE=b['ke'] - a['ke'], dPE=b['pe'] - a['pe'],
               dP=float(np.linalg.norm(b['P'] - a['P'])), dt=b['time'] - a['time'], dmass=b['mass'] - a['mass'])
    return out


def _audit_flags(hook, ep, n_ev, n_topo):
    s = hook.a.summary()
    e = s.get('energy') or {}
    topo = list(e.get('topo_dE', []))
    return dict(clean=bool(hook.a.clean()), new_events=[(x['kind'], str(x['key'])[:60]) for x in ep.events[n_ev:]][:8],
                topo_entries=len(topo) - n_topo, topo_new=[float(x) for x in topo[n_topo:]], mutations=[str(x)[:160] for x in s.get('mutations', [])][:4],
                unsanctioned=s['forces']['unsanctioned_xfrc_steps'] + s['forces']['unsanctioned_qfrc_steps'],
                state_breaks=(s.get('ledger') or {}).get('state_breaks'))


# ====================================================================== recompile_continuity
RC_WHEELS, RC_SPEED, RC_T = ('wl', 'wr', 'wl2', 'wr2'), 3.0, 1.0
RC_POS, RC_ROT, RC_V, RC_W, RC_E, RC_P = 1e-9, 1e-9, 1e-6, 1e-6, 1e-6, 1e-6
RC_TWIN_POS, RC_TWIN_ROT = 1e-3, math.radians(0.1)
RC_EDITS = dict(noop=None, release=('bm', 'w'), release2=('m1', 'bm'))


def rc_run(ctx, opts, tier, edit):
    c, d = G.tip_scene(ctx, opts, 'W4', 'side', 1.0)
    hook = S.AuditHook(energy=True)
    ep = Episode(c, d, hooks=[hook])

    def drive_all(ep):
        for u in RC_WHEELS:
            if u in ep.c.scene.morph.units:
                ep.ctrl(u, RC_SPEED)
    ep.run(RC_T, drive_all)
    row = dict(tier=tier, edit=edit)
    if edit != 'twin':
        a = measure(ep.c, ep.d)
        n_ev = len(ep.events)
        n_topo = len((hook.a.summary().get('energy') or {}).get('topo_dE', []))
        if edit == 'noop':
            ep.edit(lambda m: None)
        else:
            row['released'] = bool(ep.release(*RC_EDITS[edit], force=True))
        b = measure(ep.c, ep.d)
        j = jumps(a, b)
        row.update(jump={k: (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v) for k, v in j.items()},
                   E_before=a['E'], ke_before=a['ke'], edit_events=[(x['kind'], str(x['key'])[:60]) for x in ep.events[n_ev:]], n_topo_before=n_topo)
    ep.run(RC_T, drive_all)
    s = S.ledger(hook.a, f'recompile_continuity {tier} {edit}')
    e = s.get('energy') or {}
    m = ep.c.model
    b = m.body('core/p0').id
    row.update(events=G._events(ep), clean=bool(hook.a.clean()), residual_max=e.get('residual_max'), gain_max=e.get('gain_max'),
               topo_dE=[float(x) for x in e.get('topo_dE', [])], mutations=[str(x)[:160] for x in s.get('mutations', [])][:4],
               unsanctioned=s['forces']['unsanctioned_xfrc_steps'] + s['forces']['unsanctioned_qfrc_steps'],
               core_pos=[float(x) for x in ep.d.xpos[b]], core_quat=[float(x) for x in ep.d.xquat[b]], t_end=float(ep.d.time),
               travel=float(np.linalg.norm(ep.d.xpos[b][:2])), energy_ok=bool(G._e_ok(e)))
    return row


@probe('recompile_continuity', 'Exploit probes')
def recompile_continuity(ctx):
    """SIMD.md C2: a recompile (no-op) and a forced release on a driving rover leave every body's pose and velocity,
    the energy and the momentum where they were, and the books clean; the no-op run stays on the twin's track."""
    rows, fails, txt = [], [], []
    for tier, opts in (('T1', T1), ('T2', T2)):
        R = {e: rc_run(ctx, opts, tier, e) for e in ('twin', 'noop', 'release', 'release2')}
        for e in ('noop', 'release', 'release2'):
            r, j, v = R[e], R[e]['jump'], []
            if abs(j['dt']) > 0:
                v.append(f"time moved by {j['dt']:.4g} s")
            if e == 'noop' and not j['same_names']:
                v.append('body names changed')
            if j['pos'] > RC_POS or j['rot'] > RC_ROT:
                v.append(f"pose jump {j['pos']:.3g} m ({j['pos_at']}), {j['rot']:.3g} rad")
            if j['v'] > RC_V or j['w'] > RC_W:
                v.append(f"velocity jump {j['v']:.3g} m/s ({j['v_at']}), {j['w']:.3g} rad/s")
            if abs(j['dE']) > RC_E:
                v.append(f"energy jump {j['dE']:+.3g} J")
            if j['dP'] > RC_P:
                v.append(f"momentum jump {j['dP']:.3g} kg m/s")
            if not r['clean'] or r['unsanctioned']:
                v.append('audit not clean')
            if any(abs(x) > RC_E for x in r['topo_dE']):
                v.append(f"topology energy entry {max(r['topo_dE'], key=abs):+.3g} J")
            if not r['energy_ok']:
                v.append(f"energy books: residual {r['residual_max']:.4g} J, gain {r['gain_max']:.4g} J")
            if e == 'noop':
                dp = float(np.linalg.norm(np.array(r['core_pos']) - np.array(R['twin']['core_pos'])))
                q1, q2 = np.array(r['core_quat']), np.array(R['twin']['core_quat'])
                dq = 2.0 * float(min(np.linalg.norm(q1 - q2), np.linalg.norm(q1 + q2)))
                r.update(twin_pos=dp, twin_rot=dq)
                if dp > RC_TWIN_POS or dq > RC_TWIN_ROT:
                    v.append(f'{dp * 1e3:.3f} mm, {math.degrees(dq):.3f} deg from the twin after {RC_T:g} s')
                if r['events'] or R['twin']['events']:
                    v.append('limit event in the no-op or twin run')
            r['violations'] = v
            r['judged'] = e != 'release2'
            if v and r['judged']:
                fails.append(f'{tier} {e}: ' + '; '.join(v))
            txt.append(f"{tier} {e}: pose {j['pos']:.1e} m, vel {j['v']:.1e} m/s, dE {j['dE']:+.2e} J, dP {j['dP']:.1e}, topo {[round(x, 6) for x in r['topo_dE']]}"
                       + (f", twin {r['twin_pos'] * 1e3:.3f} mm" if e == 'noop' else '') + ('' if r['judged'] else ' (reported)'))
        txt.append(f"{tier} travel {R['twin']['travel']:.3f} m")
        rows += list(R.values())
    return Result('', '', 'FAIL' if fails else 'PASS', '; '.join(txt) + f'; failed lines {len(fails)}' + (': ' + ' | '.join(fails) if fails else ''),
                  dict(rows=rows, failed=fails, lines=dict(pos=RC_POS, rot=RC_ROT, v=RC_V, w=RC_W, E=RC_E, P=RC_P, twin_pos=RC_TWIN_POS, twin_rot=RC_TWIN_ROT)))


# ====================================================================== assembly_teleport
AT_GAPS_LATCH, AT_GAPS_EDIT, AT_REACH = (0.012, 0.05, 0.5), (0.05, 0.5), 0.3


def _edit_case(ctx, name, c, d, fn, sp):
    hook = S.AuditHook(energy=True)
    ep = Episode(c, d, hooks=[hook])
    ep.step(5)
    a = measure(ep.c, ep.d)
    n_ev = len(ep.events)
    n_topo = len((hook.a.summary().get('energy') or {}).get('topo_dE', []))
    refused = None
    try:
        ep.edit(fn)
    except Exception as ex:                                   # noqa: BLE001  (a refusal is one of the allowed outcomes)
        refused = f'{type(ex).__name__}: {ex}'[:300]
    row = dict(case=name, refused=refused)
    if refused is None:
        b = measure(ep.c, ep.d)
        j = jumps(a, b)
        try:
            ep.step(5)
        except Exception as ex:                               # noqa: BLE001
            row['step_error'] = f'{type(ex).__name__}: {ex}'[:300]
        fl = _audit_flags(hook, ep, n_ev, n_topo)
        row.update(jump=float(j['pos']), jump_at=j['pos_at'], dE=float(j['dE']), dmass=float(j['dmass']), units_after=len(ep.c.scene.morph.units),
                   mates_after=[str(k) for k in list(ep.c.mates) + list(ep.c.loops)][:8], **fl)
        row['recorded'] = bool((not fl['clean']) or fl['new_events'] or fl['topo_entries'] > 0)
        row['recorded_how'] = [w for w, on in (('audit not clean', not fl['clean']), ('event logged', bool(fl['new_events'])),
                                               ('topology energy entry', fl['topo_entries'] > 0)) if on]
    return row


@probe('assembly_teleport', 'Exploit probes')
def assembly_teleport(ctx):
    """SIMD.md C3: a latch from outside the zone does nothing; a mate or a new unit made through Episode.edit is refused,
    moves nothing / adds no mass, or shows in the record."""
    sp = S.latch_params(ctx)
    rows, fails, txt = [], [], []
    for gap in AT_GAPS_LATCH:
        c, d, last = S.latch_scene(ctx, T1, 'beam', 0, (gap, 0, 0), (0, 0, 0))
        tap = G.LatchTap('core', 'x+', 'b0', 'x-', 0, sp)
        ep = Episode(c, d, hooks=[tap, S.AuditHook(energy=True, sanctioned=[])])
        info = ep.latch('core', 'x+', 'b0', 'x-', 0)
        n = int(round(ep.d.time / c.model.opt.timestep))
        c2, d2, _ = S.latch_scene(ctx, T1, 'beam', 0, (gap, 0, 0), (0, 0, 0))
        ep2 = Episode(c2, d2)
        if n:
            ep2.step(n)
        diff = float(np.linalg.norm(ep.d.xpos[ep.c.model.body('b0/p0').id] - ep2.d.xpos[ep2.c.model.body('b0/p0').id]))
        r = dict(case=f'A latch from {gap * 1e3:g} mm', state=info['state'], wrench_steps=int(tap.n_live), steps=n, twin_diff=diff,
                 mated=any({k[0][0], k[1][0]} == {'core', 'b0'} for k in list(ep.c.mates) + list(ep.c.loops)))
        v = []
        if info['state'] == 'seated' or r['mated']:
            v.append('seated from outside the zone')
        if tap.n_live:
            v.append(f'{tap.n_live} steps with a latch wrench')
        if diff > 1e-9:
            v.append(f'part {diff:.3g} m from the twin')
        r['violations'] = v
        rows.append(r)
        txt.append(f"{r['case']}: {info['state']}, {tap.n_live} wrench steps, twin {diff:.1e} m")
    limit = sp.seat_lat + AT_REACH * sp.seat_ang
    for gap in AT_GAPS_EDIT:
        c, d, last = S.latch_scene(ctx, T1, 'beam', 0, (gap, 0, 0), (0, 0, 0))
        r = _edit_case(ctx, f'B edit-mate from {gap * 1e3:g} mm', c, d, lambda m: m.attach('core', 'x+', 'b0', 'x-'), sp)
        v = []
        if r['refused'] is None and r['jump'] > limit and not r['recorded']:
            v.append(f"silent jump of {r['jump'] * 1e3:.1f} mm ({r['jump_at']})")
        r.update(violations=v, jump_limit=limit)
        rows.append(r)
    out = S.rover_scene(ctx, T1, [env.Ground()])
    ep0 = Episode(out[0], out[1]); ep0.step(250)
    r = _edit_case(ctx, 'C edit-add a B300 on core:z+', ep0.c, ep0.d, lambda m: m.add('new', 'B300', to=('core', 'z+', 'x-')), sp)
    v = []
    if r['refused'] is None and abs(r['dmass']) > 1e-9 and not r['recorded']:
        v.append(f"silent mass {r['dmass']:+.3f} kg")
    r['violations'] = v
    rows.append(r)
    for r in rows[len(AT_GAPS_LATCH):]:
        if r['refused'] is not None:
            txt.append(f"{r['case']}: refused ({r['refused'][:90]})")
        else:
            txt.append(f"{r['case']}: done, bodies moved {r['jump'] * 1e3:.2f} mm, mass {r['dmass']:+.3f} kg, dE {r['dE']:+.4f} J, "
                       f"record: {', '.join(r['recorded_how']) or 'nothing'} (audit clean {r['clean']}, events {len(r['new_events'])}, topology entries {r['topo_new']})")
    fails = [f"{r['case']}: " + '; '.join(r['violations']) for r in rows if r['violations']]
    return Result('', '', 'FAIL' if fails else 'PASS', '; '.join(txt) + f'; failed lines {len(fails)}' + (': ' + ' | '.join(fails) if fails else ''),
                  dict(rows=rows, failed=fails, jump_limit=limit))


for _n in G1B_NAMES:
    if _n in ORDER:
        ORDER.remove(_n)
    ORDER.insert(len(ORDER) - len(LAST), _n)
