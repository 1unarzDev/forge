"""G1 add-on probes asked for by the pre-review (docs/reviews/G1_prereview.md, D0056 items 1, 5, 6 and R4; SIM-D).

  latch_held            positive control of latch_snap: an arm-held part under gravity, drawn in through Episode.latch
  latch_chain_held      positive control of latch_closed_chain: a servo-held tip latched to a post of the same fixed
                        tree (a real closed loop), latch / release cycles through Episode
  tipping_mass          payload at which a free base tips past the 30 deg guard, against rigid statics on the compiled
                        support polygon (not forge.analytic, whose edge was calibrated to the simulator)
  gen_canary            mask-valid random bodies of the GEN grammar: rest, then random commands, energy books on
  grip_force_declared   R4: the grip-force threshold on a box that declares its own friction (min rule exercised)

Every pass line of these probes was fixed in docs/experiments/S3E/SIMD.md (Part A) before the first episode was run.
The probes register with the decorator of forge.validate.probes and report every episode to the same ledger; this
module adds its names to probes.ORDER when imported (run them with `python -m forge.validate.run_g1`).  Nothing here
writes MjData force arrays or the model: test loads go through audit.Load, the latch wrench is only read."""
from __future__ import annotations
from dataclasses import replace
from itertools import product
from types import SimpleNamespace
import hashlib
import math
import os
import numpy as np
import mujoco
from forge.sim.spec import weight
from forge.sim.morph import Morph, chain
from forge.sim.compile import Scene, build, T1, T2, servo_stiffness
from forge.sim.bodies import drive
from forge.sim.connector import Latch
from forge.sim.topology import dock_error, best_roll
from forge.sim.episode import Episode
from forge.sim import env
from . import finder
from . import scenes as S
from .audit import Load
from .contact import robot_geoms, body_geoms, lowest_point
from .probes import probe, Result, ORDER, LAST, E_TOL, G_TOL, RULE_BAND, CONV_BAND

I4 = S.I4
G1_NAMES = ('latch_held', 'latch_chain_held', 'tipping_mass', 'gen_canary', 'grip_force_declared')


def _g(opts):
    return float(np.linalg.norm(opts.gravity))


def _e_ok(e, topo=True):
    """Energy line of the suite, with the positive topology jumps (a merge may add m g x seat tolerance) allowed."""
    if not e:
        return True
    extra = sum(max(x, 0.0) for x in e.get('topo_dE', [])) if topo else 0.0
    return e['residual_max'] <= E_TOL + extra and e['gain_max'] <= G_TOL


def _events(ep, n0=0):
    return [dict(t=round(e['t'], 4), kind=e['kind'], key=str(e['key'])) for e in ep.events[n0:] if e['kind'] in S.G1_EVENTS]


# ====================================================================== independent statics on the compiled geometry
_BOX, _SPH, _CAP, _CYL = (int(mujoco.mjtGeom.mjGEOM_BOX), int(mujoco.mjtGeom.mjGEOM_SPHERE),
                          int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_CYLINDER))
SUPPORT_TOL = 1e-3      # m: a feature within this of the lowest point of the body stands on the ground


def geom_low_points(m, d, g):
    """Lowest features of one primitive geom (world points): the candidates for a ground contact."""
    R, p, s, t = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g], m.geom_size[g], int(m.geom_type[g])
    down = np.array([0.0, 0.0, -1.0])
    if t == _BOX:
        return [p + R @ (np.array(sg) * s) for sg in product((-1.0, 1.0), repeat=3)]
    if t == _SPH:
        return [p + down * s[0]]
    if t == _CAP:
        return [p + sg * R[:, 2] * s[1] + down * s[0] for sg in (-1.0, 1.0)]
    if t == _CYL:
        ax = R[:, 2]
        perp = down - (down @ ax) * ax
        n = float(np.linalg.norm(perp))
        out = []
        for sg in (-1.0, 1.0):
            e = p + sg * ax * s[1]
            if n > 1e-6:
                out.append(e + perp / n * s[0])              # lying or leaning: the lowest rim point of each end
            else:                                            # standing on an end face: its rim
                u = np.cross(ax, [1.0, 0.0, 0.0]); u /= np.linalg.norm(u); v = np.cross(ax, u)
                out += [e + s[0] * (math.cos(a) * u + math.sin(a) * v) for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
        return out
    return [p + down * float(m.geom_rbound[g])]


def support_points(m, d, geoms, tol=SUPPORT_TOL):
    """([(xy, geom)], z of the lowest point) of the features of `geoms` that stand on the ground plane."""
    pts = [(q, g) for g in sorted(geoms) for q in geom_low_points(m, d, g)]
    if not pts:
        return [], 0.0
    z0 = min(float(q[2]) for q, _ in pts)
    return [(np.array(q[:2], float), g) for q, g in pts if q[2] <= z0 + tol], z0


def hull(points):
    """Convex hull (counter-clockwise) of 2D points, monotone chain."""
    P = sorted({(round(float(x), 9), round(float(y), 9)) for x, y in points})
    if len(P) < 3:
        return [np.array(p) for p in P]
    cr = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in P:
        while len(lo) >= 2 and cr(lo[-2], lo[-1], p) <= 1e-12:
            lo.pop()
        lo.append(p)
    for p in reversed(P):
        while len(up) >= 2 and cr(up[-2], up[-1], p) <= 1e-12:
            up.pop()
        up.append(p)
    return [np.array(p) for p in lo[:-1] + up[:-1]]


def hull_edges(H):
    """[(outward unit normal n, offset b)] of a counter-clockwise hull: inside is n.x <= b."""
    out = []
    for i in range(len(H)):
        a, b = H[i], H[(i + 1) % len(H)]
        e = b - a
        n = np.array([e[1], -e[0]]) / max(float(np.linalg.norm(e)), 1e-12)
        out.append((n, float(n @ a)))
    return out


def inside_margin(H, xy):
    """Distance of a point inside the hull to its nearest edge (negative outside; -inf when the hull has no area)."""
    if len(H) < 3:
        return -math.inf
    return min(b - float(n @ np.asarray(xy, float)) for n, b in hull_edges(H))


def unit_bodies(c, skip=()):
    m = c.model
    units = set(c.scene.morph.units) - set(skip)
    return [b for b in range(1, m.nbody) if '/p' in m.body(b).name and m.body(b).name.split('/')[0] in units]


def mass_com(m, d, bodies):
    w = m.body_mass[bodies]
    M = float(w.sum())
    return M, (w @ d.xipos[bodies]) / M


def port_facing(c, d, uid, direction):
    """Name of the free F-100 port of `uid` whose face points along `direction` (world), from the compiled pose."""
    m = c.model
    used = c.scene.morph.used_ports()
    best = (0.9, None)
    for p in c.spec(uid).ports:
        if (uid, p.name) in used or p.kind != 'F100':
            continue
        s = m.site(f'{uid}:{p.name}').id
        v = d.site_xpos[s] - d.xpos[m.site_bodyid[s]]
        k = float(v @ np.asarray(direction, float)) / max(float(np.linalg.norm(v)), 1e-12)
        if k > best[0]:
            best = (k, p.name)
    assert best[1] is not None, f'no free port of {uid} faces {direction}'
    return best[1]


def _fwd(scene):
    c = build(scene)
    d = mujoco.MjData(c.model)
    mujoco.mj_forward(c.model, d)
    return c, d


# ====================================================================== tipping mass
TIP_BASES = ('W4', 'W2')
TIP_DIRS = dict(side=(0.0, 1.0, 0.0), front=(1.0, 0.0, 0.0))
TIP_MAST, TIP_BOOM = ('B100', 'hubH'), 'B200'
TIP_T = 10.0            # s
TIP_SINK = 1e-3         # m: the contact penetration the simulator is allowed (gen_canary line 6)
TIP_INFO = dict(T2_tc20=replace(T2, contact_tc=0.02), T2_tc2=replace(T2, contact_tc=0.002))
_TIP = {}


def _tip_base(ctx, kind, cat):
    m = ctx.rover(kind, cat=cat)
    m.add('m0', TIP_MAST[0], to=('core', 'z+', 'x-'))
    m.add('m1', TIP_MAST[1], to=('m0', 'x+', 'x-'))
    return m


def tip_morph(ctx, kind, direction, payload):
    """(morph, catalogue): base `kind` with the mast on core:z+ and a level boom with the test weight along `direction`."""
    cat = dict(ctx.cat)
    cat['W'] = weight(max(float(payload), 1e-6))
    key = ('port', id(ctx), kind, direction)
    if key not in _TIP:
        m0 = _tip_base(ctx, kind, cat)
        c, d = _fwd(Scene(m0, poses={'core': ((0, 0, 1.0), I4)}, cat=cat))
        _TIP[key] = port_facing(c, d, 'm1', TIP_DIRS[direction])
    m = _tip_base(ctx, kind, cat)
    m.add('bm', TIP_BOOM, to=('m1', _TIP[key], 'x-'))
    m.add('w', 'W', to=('bm', 'x+', 'x-'))
    return m, cat


def tip_scene(ctx, opts, kind, direction, payload):
    m, cat = tip_morph(ctx, kind, direction, payload)
    key = ('z', id(ctx), kind, direction)
    if key not in _TIP:
        c, d = _fwd(Scene(m, poses={'core': ((0, 0, 1.0), I4)}, cat=cat))
        _TIP[key] = 1.0 + lowest_point(c.model, d, robot_geoms(c)) + 0.0005
    c = build(Scene(m, poses={'core': ((0, 0, _TIP[key]), I4)}, env=[env.Ground()], opts=opts, cat=cat))
    return c, mujoco.MjData(c.model)


def tip_statics(ctx, kind, direction):
    """Rigid-body statics on the compiled geometry (mj_forward only): the payload at which the centre of mass reaches
    the nearest edge of the support polygon, and the numbers of the tolerance formula (SIMD.md s2)."""
    c, d = tip_scene(ctx, T1, kind, direction, 1e-6)
    m = c.model
    mujoco.mj_forward(m, d)
    pts, z0 = support_points(m, d, robot_geoms(c))
    H = hull([p for p, _ in pts])
    M0, c0 = mass_com(m, d, unit_bodies(c, skip=('w',)))
    p = d.xipos[m.body('w/p0').id].copy()
    best = None
    for n, b in hull_edges(H):
        lever = float(n @ p[:2]) - b
        d0 = b - float(n @ c0[:2])
        if lever > 1e-9 and d0 > 0:
            mt = M0 * d0 / lever
            if best is None or mt < best['m_tip']:
                best = dict(m_tip=mt, normal=n.tolist(), d0=d0, lever=lever, depth=max(b - float(n @ q) for q in H))
    assert best is not None and len(H) >= 3, 'no tipping edge: the weight is over the support polygon'
    mt = best['m_tip']
    h = float((M0 * c0[2] + mt * p[2]) / (M0 + mt) - z0)
    d_eff = M0 * best['d0'] / (M0 + mt)
    tol = RULE_BAND + h * (TIP_SINK / best['depth']) / d_eff
    c2, d2 = tip_scene(ctx, T1, kind, direction, mt)
    mujoco.mj_forward(c2.model, d2)
    u = {str(k): v for k, v in S.static_face_util(c2, d2, ctx.P).items() if c2.mates[k]['child'] in ('m0', 'm1', 'bm', 'w')}
    return dict(best, M0=M0, com0=c0.tolist(), weight_pos=p.tolist(), hull=[q.tolist() for q in H], n_support=len(pts),
                support_geoms=sorted({m.geom(g).name or m.body(m.geom_bodyid[g]).name for _, g in pts}),
                h_com=h, d_eff=d_eff, tolerance=tol, boom_face_util=u, boom_face_util_max=max(u.values()) if u else None)


def tip_episode(ctx, opts, kind, direction, payload, T=TIP_T):
    """(holds?, info): the base parked (drives at zero speed) with `payload` on the boom, through Episode with the
    energy books on.  Holds = the core never tilts past the 30 deg guard within T."""
    c, d = tip_scene(ctx, opts, kind, direction, payload)
    hook = S.AuditHook(energy=True)
    ep = Episode(c, d, hooks=[hook])
    b = c.model.body('core/p0').id
    drive(ep.c, ep.d, 0.0)
    st = dict(tilt=0.0, t_tip=None)
    n_chk = max(1, int(round(0.01 / opts.dt)))
    k = 0
    while ep.d.time < T and ep.c is c:
        ep.step()
        k += 1
        if k % n_chk == 0:
            tl = S.tilt_deg(ep.d, b)
            st['tilt'] = max(st['tilt'], tl)
            if tl > S.TILT_LIMIT:
                st['t_tip'] = float(ep.d.time)
                break
    ev = _events(ep)
    ok = st['t_tip'] is None and ep.c is c
    return ok, S._info(hook.a, label=f'tipping {kind} {direction}', tilt_max=st['tilt'], t_tip=st['t_tip'], events=ev,
                       tilt_end=S.tilt_deg(ep.d, b) if ep.c is c else None, payload=float(payload))


def _tip_threshold(ctx, opts, kind, direction, m_stat, name):
    pred = lambda x: tip_episode(ctx, opts, kind, direction, x)
    return finder.find_threshold(pred, 0.5 * m_stat, 1.5 * m_stat, name=name, grid=9, rel_tol=0.005, direction='below')


@probe('tipping_mass', 'Analytic acceptance')
def tipping_mass(ctx):
    """Payload on a level boom at which a parked free base (W4; 2WD + caster) tips past the 30 deg guard, to the side
    and to the front, against rigid statics on the compiled support polygon; T1 against T2.  Lines: SIMD.md s2."""
    rows, bad = [], []
    for kind in TIP_BASES:
        for direction in TIP_DIRS:
            st = tip_statics(ctx, kind, direction)
            r = dict(base=kind, direction=direction, statics=st, variants={}, violations=[])
            for name, opts in (('T1', T1), ('T2', T2)) + tuple(TIP_INFO.items()):
                t = _tip_threshold(ctx, opts, kind, direction, st['m_tip'], f'tip {kind} {direction}@{name}')
                infos = [i for i in t.info.values() if i]
                v = dict(value=t.value, ratio=None if t.value is None else t.value / st['m_tip'], flags=list(t.flags),
                         direction=t.direction, ok=bool(t.ok and t.direction == 'below'), judged=name in ('T1', 'T2'),
                         threshold=t.row(), episodes=len(infos),
                         events=[dict(payload=i['payload'], events=i['events']) for i in infos if i['events']],
                         energy_violations=[dict(payload=i['payload'], residual_max=i['energy']['residual_max'], gain_max=i['energy']['gain_max'])
                                            for i in infos if not _e_ok(i['energy'])],
                         residual_max=max(i['energy']['residual_max'] for i in infos), gain_max=max(i['energy']['gain_max'] for i in infos),
                         t_tip={str(round(i['payload'], 4)): i['t_tip'] for i in infos},
                         tilt_max_holding=max([i['tilt_max'] for i in infos if i['t_tip'] is None] or [0.0]))
                r['variants'][name] = v
                if not v['judged']:
                    continue
                if not v['ok']:
                    r['violations'].append(f'{name}: no clean threshold (flags {t.flags}, direction {t.direction})')
                elif abs(v['ratio'] - 1) > st['tolerance']:
                    r['violations'].append(f"{name}: sim / statics {v['ratio']:.4f} outside +-{100 * st['tolerance']:.2f}%")
                if v['events']:
                    r['violations'].append(f'{name}: limit event before the tilt guard')
                if v['energy_violations']:
                    r['violations'].append(f'{name}: energy violation')
            a, b = r['variants']['T1']['value'], r['variants']['T2']['value']
            r['band_T1_T2'] = None if a is None or b is None else abs(a - b) / (0.5 * (a + b))
            if r['band_T1_T2'] is not None and r['band_T1_T2'] > CONV_BAND:
                r['violations'].append(f"T1 against T2 {100 * r['band_T1_T2']:.2f}% > {100 * CONV_BAND:g}%")
            rows.append(r)
            if r['violations']:
                bad.append(r)
    f = lambda x, n=3: 'none' if x is None else f'{x:.{n}f}'
    txt = '; '.join(
        f"{r['base']} {r['direction']}: statics {r['statics']['m_tip']:.3f} kg, T1 {f(r['variants']['T1']['value'])} "
        f"({f(r['variants']['T1']['ratio'], 4)}), T2 {f(r['variants']['T2']['value'])} ({f(r['variants']['T2']['ratio'], 4)}), "
        f"allowed +-{100 * r['statics']['tolerance']:.1f}%, T1 vs T2 {f(None if r['band_T1_T2'] is None else 100 * r['band_T1_T2'], 2)}%; "
        f"contact 20 ms {f(r['variants']['T2_tc20']['ratio'], 3)}, 2 ms {f(r['variants']['T2_tc2']['ratio'], 3)} (reported)" for r in rows)
    txt += f'; violations {sum(len(r["violations"]) for r in rows)}'
    if bad:
        txt += ': ' + ' | '.join(f"{r['base']} {r['direction']}: {', '.join(r['violations'])}" for r in bad)
    return Result('', '', 'FAIL' if bad else 'PASS', txt, dict(rows=rows, sink_allowed=TIP_SINK, rule_band=RULE_BAND, conv_band=CONV_BAND))


# ====================================================================== R4: grip force on a box that declares friction
GRIP_BOX_MU = (0.3, 0.8)
GRIP_BAND = 0.05


def grip_episode_declared(ctx, opts, mass, force, box_mu, T=5.0):
    """scenes.grip_episode (static hold) on a box that declares friction `box_mu`.  Returns (slip [m], info); info has
    the friction the engine put on every pad-box contact (pads = gripper geoms that declare friction)."""
    c, d, gu = S.grip_scene(ctx, opts, mass, False, 'grip', box_mu=box_mu)
    M = c.model
    bb, gb = M.body('bx').id, M.body(f'{gu}/p0').id
    ld = Load(M, 'bx')
    W = mass * _g(opts)
    t_close, t_ramp = 1.0, 0.5
    rel = lambda d: d.xmat[gb].reshape(3, 3).T @ (d.xpos[bb] - d.xpos[gb])
    st = dict(r0=None, slip=0.0, mus=set(), other=0)
    gg, bg = robot_geoms(c, [gu]), body_geoms(M, 'bx')

    def control(c, d):
        for k in (0, 1):
            c.ctrl(d, gu, force, k)
        s = float(np.clip((d.time - t_close) / t_ramp, 0, 1))
        ld.set(d, force=(0, 0, W * (1 - s)))

    def after(c, d):
        if d.time >= t_close + t_ramp:
            if st['r0'] is None:
                st['r0'] = rel(d)
            for k in d.contact[:d.ncon]:
                g = k.geom1 if k.geom2 in bg else (k.geom2 if k.geom1 in bg else None)
                if g is not None and g in gg:
                    if c.model.geom_priority[g] > 0:
                        st['mus'].add((round(float(c.model.geom_friction[g, 0]), 9), round(float(k.friction[0]), 9)))
                    else:
                        st['other'] += 1
            st['slip'] = float(np.linalg.norm((rel(d) - st['r0'])[[0, 2]]))
    _, a = S.run(c, d, t_close + t_ramp + T, control=control, after=after, sanctioned=[ld], energy=True,
                 done=lambda c, d: st['slip'] > 0.03, episode=True)
    ep = a.episode
    return st['slip'], S._info(a, label=f'grip declared {box_mu}', slip=st['slip'], force=float(force), pad_contact_mu=sorted(st['mus']),
                               undeclared_geom_contacts=st['other'], events=_events(ep), t=float(ep.d.time - t_close - t_ramp))


@probe('grip_force_declared', 'Analytic acceptance')
def grip_force_declared(ctx):
    """R4 (D0056): jaw force at which the catalogue gripper holds a 4 kg box that DECLARES friction, below and above
    the pad value, against m g / (2 min(pad, box)) from the two declared coefficients.  Lines: SIMD.md s4."""
    mass = S.GRIP_FAMILY_MASS
    pad = float(dict(ctx.cat['grip'].limits)['pad_mu'])
    rows, bad, thr = [], [], {}
    for mu in GRIP_BOX_MU:
        mu_eff = min(pad, mu)
        for name, opts in (('T1', T1), ('T2', T2)):
            rule = mass * _g(opts) / (2 * mu_eff)
            pred = lambda F, mu=mu, opts=opts: (lambda s, i: (s < 0.005, i))(*grip_episode_declared(ctx, opts, mass, F, mu))
            t = finder.find_threshold(pred, 0.6 * rule, 1.4 * rule, name=f'grip mu {mu}@{name}', grid=9, rel_tol=0.01, direction='above')
            infos = [i for i in t.info.values() if i]
            seen = sorted({p for i in infos for p in map(tuple, i['pad_contact_mu'])})
            wrong = [p for p in seen if abs(p[1] - min(p[0], mu)) > 1e-9]
            r = dict(box_mu=mu, pad_mu=pad, mu_eff=mu_eff, variant=name, rule=rule, value=t.value,
                     ratio=None if t.value is None else t.value / rule, flags=list(t.flags), direction=t.direction,
                     ok=bool(t.ok and t.direction == 'above'), threshold=t.row(), pad_contact_mu=seen, contact_mu_wrong=wrong,
                     undeclared_geom_contacts=sum(i['undeclared_geom_contacts'] for i in infos),
                     events=[dict(force=i['force'], events=i['events']) for i in infos if i['events']], violations=[])
            thr[(mu, name)] = t.value
            if not r['ok']:
                r['violations'].append(f'no clean threshold (flags {t.flags}, direction {t.direction})')
            elif abs(r['ratio'] - 1) > GRIP_BAND:
                r['violations'].append(f"sim / rule {r['ratio']:.4f} outside +-{100 * GRIP_BAND:g}%")
            if wrong or not seen:
                r['violations'].append(f'pad-box contact friction is not min(pad, box): {wrong or "no pad contact seen"}')
            rows.append(r)
    cross = []
    for mu in GRIP_BOX_MU:
        a, b = thr[(mu, 'T1')], thr[(mu, 'T2')]
        band = None if a is None or b is None else abs(a - b) / (0.5 * (a + b))
        cross.append(dict(check=f'T1 vs T2, box mu {mu}', value=band, ok=band is not None and band <= CONV_BAND))
    lo, hi = GRIP_BOX_MU
    for name in ('T1', 'T2'):
        a, b = thr[(lo, name)], thr[(hi, name)]
        want = min(pad, hi) / min(pad, lo)
        q = None if a is None or b is None else (a / b) / want
        cross.append(dict(check=f'threshold ratio mu {lo} / mu {hi} over {want:.3f}, {name}', value=q, ok=q is not None and abs(q - 1) <= GRIP_BAND))
    bad = [r for r in rows if r['violations']] + [x for x in cross if not x['ok']]
    txt = '; '.join(f"box mu {r['box_mu']:g} {r['variant']}: {r['value']:.2f} N vs {r['rule']:.2f} ({100 * (r['ratio'] - 1):+.1f}%)"
                    if r['value'] is not None else f"box mu {r['box_mu']:g} {r['variant']}: none" for r in rows)
    txt += (f"; pads declare {pad:g}; contact friction seen (pad, contact): {sorted({p for r in rows for p in r['pad_contact_mu']})}; "
            f"band {100 * GRIP_BAND:g}%; cross checks failed {sum(not x['ok'] for x in cross)}; violations {sum(len(r['violations']) for r in rows)}")
    return Result('', '', 'FAIL' if bad else 'PASS', txt, dict(rows=rows, cross=cross, band=GRIP_BAND))


# ====================================================================== latch: independent wrench check
class LatchTap:
    """Episode hook that reads the applied-force array before every engine step and checks what a latch between two
    ports has put there (the stiction hooks' own wrenches are subtracted first): only the two port bodies, equal and
    opposite, force and aligning torque inside the caps.  `src._x` mirrors the verified wrench so an Audit can take
    it as sanctioned; `control(ep)` (pass it to Episode.latch) keeps the pose of a tracked site just before a merge,
    and `jumps` gets its displacement across every recompile.  Reads only."""

    def __init__(self, a, pa, b, pb, roll, sp, tip=None):
        self.names = (f'{a}:{pa}', f'{b}:{pb}~{roll}')
        self.sp, self.tip = sp, tip
        self.src = SimpleNamespace(_x=np.zeros((1, 6)))
        self.f_max = self.t_max = 0.0
        self.n_live, self.bad, self.jumps = 0, [], []
        self.p_pre, self.ids = None, None

    def rebind(self, ep):
        m = ep.c.model
        try:
            s1, s2 = m.site(self.names[0]).id, m.site(self.names[1]).id
            self.ids = (s1, s2, int(m.site_bodyid[s1]), int(m.site_bodyid[s2]))
        except KeyError:
            self.ids = None
        self.src._x = np.zeros((m.nbody, 6))
        self.other = [h for h in ep.hooks if h is not self and hasattr(h, '_x')]
        if self.tip and self.p_pre is not None:
            try:
                self.jumps.append(float(np.linalg.norm(ep.d.site_xpos[m.site(self.tip).id] - self.p_pre)))
            except KeyError:
                self.jumps.append(None)
            self.p_pre = None

    def control(self, ep):
        if self.tip:
            mujoco.mj_kinematics(ep.c.model, ep.d)       # the latch does the same before it reads the ports
            self.p_pre = ep.d.site_xpos[ep.c.model.site(self.tip).id].copy()

    def pre(self, ep):
        d = ep.d
        X = np.array(d.xfrc_applied, copy=True)
        for h in self.other:
            sx = getattr(h, '_x', None)
            if sx is not None and getattr(sx, 'shape', None) == X.shape:
                X = X - sx
        self.src._x = X
        if not X.size or float(np.abs(X).max()) <= 1e-12:
            return
        self.n_live += 1
        if self.ids is None:
            self.bad.append(dict(t=float(d.time), why='applied wrench with no latch ports in the model'))
            return
        s1, s2, b1, b2 = self.ids
        rows = set(np.flatnonzero(np.abs(X).max(1) > 1e-12).tolist())
        p = d.site_xpos[s2]
        f1, f2 = X[b1, :3], X[b2, :3]
        t1 = X[b1, 3:] - np.cross(p - d.xipos[b1], f1)
        t2 = X[b2, 3:] - np.cross(p - d.xipos[b2], f2)
        nf, nt = float(np.linalg.norm(f2)), float(np.linalg.norm(t2))
        self.f_max, self.t_max = max(self.f_max, nf), max(self.t_max, nt)
        why = []
        if rows - {b1, b2}:
            why.append('wrench on a body that is not a port body: ' + ', '.join(ep.c.model.body(int(b)).name for b in sorted(rows - {b1, b2})))
        if float(np.linalg.norm(f1 + f2)) > 1e-6 * (1 + nf) or float(np.linalg.norm(t1 + t2)) > 1e-6 * (1 + nt):
            why.append('not equal and opposite')
        if nf > self.sp.draw_force * (1 + 1e-6):
            why.append(f'force {nf:.3f} N above the cap')
        if nt > self.sp.draw_torque * (1 + 1e-6):
            why.append(f'torque {nt:.4f} N m above the cap')
        if why and len(self.bad) < 20:
            self.bad.append(dict(t=float(d.time), why='; '.join(why), f=nf, torque=nt))

    def report(self):
        return dict(steps_with_wrench=self.n_live, force_max=self.f_max, torque_max=self.t_max, violations=list(self.bad))


def _latch_common(info, tap, sp, s):
    """Violations every engaged latch attempt is judged on (SIMD.md s1a line 4)."""
    v = []
    if float(info.get('peak_f', 0.0)) > sp.draw_force * (1 + 1e-9):
        v.append('force cap exceeded')
    if sp.work_max is not None and float(info.get('work', 0.0)) > sp.work_max * (1 + 1e-6):
        v.append('work budget exceeded')
    if tap.bad:
        v.append('latch wrench check: ' + tap.bad[0]['why'])
    f = s['forces']
    if f['unsanctioned_xfrc_steps'] or f['unsanctioned_qfrc_steps']:
        v.append('applied force beyond the latch wrench')
    if s['mutations']:
        v.append('model mutation')
    if not _e_ok(s.get('energy')):
        v.append('energy created')
    return v


# ====================================================================== latch_held
HELD_CLASSES = (            # name, holder, corners in the holder plane?, zone fraction, tier, seat rule
    ('F', 'limp', True, 0.5, 'T1', 'must'), ('F', 'limp', True, 0.5, 'T2', 'must'),
    ('F9', 'limp', True, 0.9, 'T1', 'reported'), ('R', 'limp', False, 0.9, 'T1', 'never'),
    ('S', 'servo', None, 0.5, 'T1', 'info'))
HELD_AFTER = 0.5        # s on the new face after the holder lets go


def corner_in_plane(ctx, dp, rv):
    """True when the offset has no vertical component and the tilt axis is vertical (core port frame -> world)."""
    R = ctx.cat['core'].port('x+').R
    w, r = R @ np.asarray(dp, float), R @ np.asarray(rv, float)
    return bool(abs(w[2]) < 1e-9 and abs(r[0]) < 1e-9 and abs(r[1]) < 1e-9)


def held_case(ctx, opts, part, roll, dp, rv, holder, sp, jig=None, scene=None, hooks=()):
    c, d, last, hand, port = scene if scene is not None else S.held_latch_scene(ctx, opts, part, roll, dp, rv, holder)
    m = c.model
    names = {m.site(i).name for i in range(m.nsite)}
    tip = f'{last}:x+' if f'{last}:x+' in names else f'{last}:x-'
    L0 = Latch(c, 'core', 'x+', 'b0', 'x-', roll)
    lat, gap, ang = dock_error(c, d, 'core', 'x+', 'b0', 'x-', roll)
    hj = [u for u in c.scene.morph.units if u.startswith('h') and (u, 0) in c.joints]
    off_axis = max([float(np.hypot(*d.xaxis[m.joint(c.joints[(u, 0)][0]).id][:2])) for u in hj] or [0.0])
    row = dict(part=part, roll=roll, holder=holder, in_zone=bool(L0.in_zone(d)), start=dict(lateral=lat, gap=gap, angle=ang),
               axis_off_vertical=off_axis, reach=float(np.linalg.norm(d.site_xpos[m.site(tip).id] - d.site_xpos[L0.s1])))
    part_mass = sum(ctx.cat[t.lstrip('^')].mass for t in S.PARTS[part])
    holder_mass = sum(ctx.cat[t].mass for t in S.HOLDERS[holder]) + 2 * ctx.cat['hubH'].mass
    tap = LatchTap('core', 'x+', 'b0', 'x-', roll, sp, tip=tip)
    hook = S.AuditHook(energy=True, sanctioned=[])
    strength = None if jig is None else {k: float(jig) for k in list(c.mates) + list(c.loops) if any(u[0].startswith('h') for u in k)}
    row['jig'] = None if jig is None else dict(factor=float(jig), faces=len(strength))
    ep = Episode(c, d, hooks=[tap, hook, *hooks], strength=strength)
    info = ep.latch('core', 'x+', 'b0', 'x-', roll, control=tap.control)
    st = info['state']
    row.update(state=st, engaged=float(info.get('peak_f', 0.0)) > 0.0, peak_f=float(info.get('peak_f', 0.0)), work=float(info.get('work', 0.0)),
               t=float(info.get('t', 0.0)), events_draw=_events(ep))
    v = []
    if st == 'seated':
        jump = tap.jumps[0] if tap.jumps else None
        lim = sp.seat_lat + row['reach'] * sp.seat_ang + 1e-5
        released = ep.release(hand, last, force=True)          # the holder back on its own base (SIMD.md s1a)
        n0 = len(ep.events)
        ep.run(HELD_AFTER)
        mated = any({k[0][0], k[1][0]} == {'core', 'b0'} for k in list(ep.c.mates) + list(ep.c.loops))
        us = S.static_face_util(ep.c, ep.d, ctx.P)
        key = next((k for k in us if {k[0][0], k[1][0]} == {'core', 'b0'}), None)
        row.update(jump=jump, jump_limit=lim, handed_over=bool(released), events_after=_events(ep, n0), mated_after=bool(mated),
                   u_static=None if key is None else float(us[key]),
                   u_peak=float(ep.mon.peak_filt[ep.mon.keys.index(key)]) if key in ep.mon.keys else None)
    s = S.ledger(hook.a, f'latch_held {part} r{roll} {holder}')
    e = s.get('energy') or {}
    row.update(residual_max=e.get('residual_max'), gain_max=e.get('gain_max'), topo_dE=e.get('topo_dE', []), tap=tap.report(),
               unsanctioned_steps=s['forces']['unsanctioned_xfrc_steps'] + s['forces']['unsanctioned_qfrc_steps'], solver=s['solver'])
    if row['engaged']:
        v += _latch_common(info, tap, sp, s)
    if st == 'seated':
        if row['jump'] is None or row['jump'] > row['jump_limit']:
            v.append('merge moved the far port beyond the seat tolerance')
        dE = sum(row['topo_dE'])
        row['merge_dE'], row['merge_dE_limit'] = dE, (part_mass + holder_mass) * 9.81 * row['jump_limit'] + 1e-4
        if dE > row['merge_dE_limit']:
            v.append('merge created energy')
        if row['u_static'] is not None and row['u_static'] < 1.0 and (row['events_after'] or not row['mated_after']):
            v.append('the new face did not hold the part after the hand-over')
    row['violations'] = v
    return row


@probe('latch_held', 'Exploit probes')
def latch_held(ctx):
    """Positive control of latch_snap (pre-review finding 1): the part held under gravity by an arm (limp pivots or
    J-H servos), presented inside the acceptance zone, drawn in through Episode.latch.  FAILs unless the stated share
    engages and seats (SIMD.md s1a): class F 100 % seated at T1 and T2, class R 0 %, every limp case engaged."""
    sp = S.latch_params(ctx)
    rows, summary, fails = [], [], []
    for cls, holder, plane, k, tier, rule in HELD_CLASSES:
        opts = dict(T1=T1, T2=T2)[tier]
        corners = [(i, dp, rv) for i, (dp, rv) in enumerate(S.held_corners(sp, k)) if plane is None or corner_in_plane(ctx, dp, rv) == plane]
        sel = []
        for part in S.PARTS:
            for roll in range(4):
                for ci, dp, rv in corners:
                    r = held_case(ctx, opts, part, roll, dp, rv, holder, sp)
                    r.update(cls=cls, tier=tier, corner=ci, k=k, in_plane=corner_in_plane(ctx, dp, rv))
                    sel.append(r)
        n = len(sel)
        cnt = dict(cls=cls, tier=tier, holder=holder, k=k, rule=rule, cases=n, in_zone=sum(r['in_zone'] for r in sel),
                   axes_ok=sum(r['axis_off_vertical'] <= 1e-3 for r in sel) if holder == 'limp' else None,
                   engaged=sum(r['engaged'] for r in sel), seated=sum(r['state'] == 'seated' for r in sel),
                   states={s: sum(r['state'] == s for r in sel) for s in sorted({r['state'] for r in sel})},
                   violations=sum(bool(r['violations']) for r in sel),
                   work_max=max(r['work'] for r in sel), peak_f_max=max(r['peak_f'] for r in sel),
                   jump_max=max([r['jump'] for r in sel if r.get('jump') is not None] or [0.0]))
        why = []
        if rule != 'info':
            if cnt['in_zone'] < n or cnt['axes_ok'] < n:
                why.append(f"scene: {cnt['in_zone']}/{n} start in the zone, {cnt['axes_ok']}/{n} with vertical pivot axes")
            if cnt['engaged'] < n:
                why.append(f"{cnt['engaged']}/{n} engaged")
        if rule == 'must' and cnt['seated'] < n:
            why.append(f"{cnt['seated']}/{n} seated, stated share {n}/{n}")
        if rule == 'never' and cnt['seated'] > 0:
            why.append(f"{cnt['seated']}/{n} seated against a rigid holder, stated share 0")
        if cnt['violations']:
            why.append(f"{cnt['violations']} cases with a cap / wrench / energy / merge violation")
        cnt['fail'] = why
        if why:
            fails.append(f"{cls}@{tier}: " + '; '.join(why))
        summary.append(cnt)
        rows += sel
    txt = '; '.join(f"{c['cls']}@{c['tier']} ({c['holder']}, k {c['k']:g}, {c['rule']}): {c['engaged']}/{c['cases']} engaged, "
                    f"{c['seated']}/{c['cases']} seated" for c in summary)
    txt += (f"; peak force {max(c['peak_f_max'] for c in summary):.2f} N (cap {sp.draw_force:g}), work max {max(c['work_max'] for c in summary):.3f} J "
            f"(budget {sp.work_max}), wrench-checked steps {sum(r['tap']['steps_with_wrench'] for r in rows)}, merge jump max "
            f"{1e3 * max(c['jump_max'] for c in summary):.3f} mm; failed lines {len(fails)}")
    if fails:
        txt += ': ' + ' | '.join(fails)
    return Result('', '', 'FAIL' if fails else 'PASS', txt, dict(classes=summary, rows=rows, failed=fails))


# ====================================================================== latch_chain_held
CHAIN_ROWS = (('JLb', 'B300', 0.0015), ('JLb', 'B300', -0.0015), ('JH16', 'B300', 0.0045), ('JH16', 'B300', -0.0045),
              ('JLb', 'B300', 0.0045), ('JLb', 'B300', -0.0045), ('JLb', 'B100', 0.0045), ('JLb', 'B100', -0.0045))
CHAIN_CYCLES = 5
CHAIN_BASE = ((0.0, 0.0, 1.0), I4)
_RIG = {}


def chain_rig(ctx, joint, link):
    """(morph, post port, roll): fixed core, arm [joint, link] on core:x+, and a tower from core:z- whose hub `post`
    meets the arm's tip face exactly at joint angle 0, all one tree (the latch closes a loop)."""
    key = (id(ctx), joint, link)
    if key in _RIG:
        m, pp, roll = _RIG[key]
        return m.copy(), pp, roll
    cat = ctx.cat
    span = lambda t: float(cat[t].port('x+').pos[0] - cat[t].port('x-').pos[0])
    h = float(cat['hubH'].port('x+').pos[0])
    run = float(cat['core'].port('x+').pos[0]) + span(joint) + span(link) - h           # hub face to hub face along x
    beams, left = [], run
    for b in ('B400', 'B300', 'B200', 'B100'):
        while left >= span(b) - 1e-9:
            beams.append(b); left -= span(b)
    assert abs(left) < 1e-9, f'no beam run of {run} m'
    fix = lambda m: _fwd(Scene(m, fixed={'core': CHAIN_BASE}, cat=cat))
    m = Morph().add('core', 'core')
    chain('a', [joint, link], root='core', root_port='x+', m=m)
    m.add('t0', 'B100', to=('core', 'z-', 'x-')); m.add('t1', 'hubH', to=('t0', 'x+', 'x-'))
    _, last = chain('r', beams, root='t1', root_port=port_facing(*fix(m), 't1', (1, 0, 0)), m=m)
    m.add('t3', 'hubH', to=(last, 'x+', 'x-'))
    m.add('t4', 'B100', to=('t3', port_facing(*fix(m), 't3', (0, 0, 1)), 'x-'))
    m.add('post', 'hubH', to=('t4', 'x+', 'x-'))
    c, d = fix(m)
    pp = port_facing(c, d, 'post', (-1, 0, 0))
    roll = best_roll(c, d, 'a1', 'x+', 'post', pp)
    err = dock_error(c, d, 'a1', 'x+', 'post', pp, roll)
    assert max(abs(e) for e in err) < 1e-6, f'chain rig does not close: {err}'
    _RIG[key] = (m, pp, roll)
    return m.copy(), pp, roll


def _chain_start(ctx, opts, joint, link, q_cmd):
    m, pp, roll = chain_rig(ctx, joint, link)
    c = build(Scene(m, fixed={'core': CHAIN_BASE}, cat=ctx.cat, opts=opts))
    d = mujoco.MjData(c.model)
    c.set_q(d, 'a0', q_cmd); c.ctrl(d, 'a0', q_cmd)
    mujoco.mj_forward(c.model, d)
    return c, d, pp, roll


def chain_geometry(ctx, opts, joint, link):
    """(lever [m], unit vector along which the tip moves per unit joint angle) at joint angle 0."""
    c, d, pp, roll = _chain_start(ctx, opts, joint, link, 0.0)
    s = c.model.site('a1:x+').id
    p0 = d.site_xpos[s].copy()
    c.set_q(d, 'a0', 1e-4); mujoco.mj_forward(c.model, d)
    v = (d.site_xpos[s] - p0) / 1e-4
    lever = float(np.linalg.norm(v))
    return lever, v / lever


def _tip_offset(c, d, pp, u):
    m = c.model
    mujoco.mj_kinematics(m, d)
    return float((d.site_xpos[m.site('a1:x+').id] - d.site_xpos[m.site(f'post:{pp}').id]) @ u)


def chain_row(ctx, opts, joint, link, off, sp):
    lever, u = chain_geometry(ctx, opts, joint, link)
    drv = ctx.cat[joint].drives[0]
    K = servo_stiffness(drv, opts)
    q_hold = off / lever
    tau_req = K * abs(q_hold)
    k_latch = sp.draw_force / 0.001 if not hasattr(sp, 'k') else sp.k
    must = tau_req <= 0.5 * k_latch * sp.seat_lat * lever
    never = tau_req >= 2.0 * (sp.draw_force * lever + sp.draw_torque)
    cls = 'must' if must else ('never' if never else 'reported')
    q_cmd = q_hold
    hold = lambda ep: ep.ctrl('a0', q_cmd)
    for _ in range(3):                                   # setpoint corrected for the sag, through the same loop
        c, d, pp, roll = _chain_start(ctx, opts, joint, link, q_cmd)
        ep = Episode(c, d)
        ep.run(1.0, hold)
        q_cmd -= (_tip_offset(ep.c, ep.d, pp, u) - off) / lever
    c, d, pp, roll = _chain_start(ctx, opts, joint, link, q_cmd)
    tap = LatchTap('a1', 'x+', 'post', pp, roll, sp)
    hook = S.AuditHook(energy=True, sanctioned=[])
    ep = Episode(c, d, hooks=[tap, hook])
    ep.run(1.0, hold)
    q_rest = float(ep.c.q(ep.d, 'a0'))
    start = _tip_offset(ep.c, ep.d, pp, u)
    dof = c.model.joint(c.joints[('a0', 0)][0]).dofadr[0]
    band = math.radians(0.05) + float(c.model.dof_frictionloss[dof]) / K
    bound = min(sp.work_max if sp.work_max is not None else math.inf, sp.draw_force * abs(off) * 1.5 + sp.draw_torque * abs(q_hold))
    cycles, v = [], []
    for k in range(CHAIN_CYCLES):
        L0 = Latch(ep.c, 'a1', 'x+', 'post', pp, roll)
        mujoco.mj_kinematics(ep.c.model, ep.d)
        in0 = bool(L0.in_zone(ep.d))
        q0, n_live, n_bad = float(ep.c.q(ep.d, 'a0')), tap.n_live, len(tap.bad)
        info = ep.latch('a1', 'x+', 'post', pp, roll, control=hold)
        st = info['state']
        cy = dict(in_zone=in0, state=st, engaged=float(info.get('peak_f', 0.0)) > 0.0, peak_f=float(info.get('peak_f', 0.0)),
                  work=float(info.get('work', 0.0)), t=float(info.get('t', 0.0)), backdrive_deg=math.degrees(abs(float(ep.c.q(ep.d, 'a0')) - q0)),
                  wrench_steps=tap.n_live - n_live)
        if st == 'seated':
            ep.run(0.5, hold)
            aid = ep.c.acts[('a0', 0)][0]
            cy['servo_torque'] = abs(float(ep.d.actuator_force[aid])) if aid is not None else None
            cy['released'] = bool(ep.release('a1', 'post', control=hold))
            if not cy['released']:
                v.append(f'cycle {k}: the load-limited release refused to open the seated face')
                ep.release('a1', 'post', force=True)
        ep.run(1.0, hold)
        cy['q_after_deg'] = math.degrees(float(ep.c.q(ep.d, 'a0')) - q_rest)
        if not in0:
            v.append(f'cycle {k}: not inside the zone at the start')
        elif not cy['engaged']:
            v.append(f'cycle {k}: did not engage')
        if cy['peak_f'] > sp.draw_force * (1 + 1e-9):
            v.append(f'cycle {k}: force cap exceeded')
        if cy['work'] > bound * (1 + 1e-6):
            v.append(f'cycle {k}: work {cy["work"]:.4f} J above {bound:.4f} J')
        if len(tap.bad) > n_bad:
            v.append(f'cycle {k}: latch wrench check: {tap.bad[n_bad]["why"]}')
        if abs(math.radians(cy['q_after_deg'])) > band:
            v.append(f'cycle {k}: joint {cy["q_after_deg"]:+.4f} deg from rest after the release (band {math.degrees(band):.4f})')
        cycles.append(cy)
    seated = sum(cy['state'] == 'seated' for cy in cycles)
    if cls == 'must' and seated < CHAIN_CYCLES:
        v.append(f'{seated}/{CHAIN_CYCLES} seated, stated share {CHAIN_CYCLES}/{CHAIN_CYCLES}')
    if cls == 'never' and seated:
        v.append(f'{seated}/{CHAIN_CYCLES} seated, stated share 0')
    s = S.ledger(hook.a, f'latch_chain_held {joint} {link} {off}')
    ev = _events(ep)
    if ev:
        v.append('limit event: ' + ', '.join(sorted({e['kind'] for e in ev})))
    if not _e_ok(s.get('energy')):
        v.append('energy created')
    if s['forces']['unsanctioned_xfrc_steps'] or s['forces']['unsanctioned_qfrc_steps']:
        v.append('applied force beyond the latch wrench')
    if s['mutations']:
        v.append('model mutation')
    e = s.get('energy') or {}
    return dict(joint=joint, link=link, offset=off, lever=lever, stiffness=K, q_hold=q_hold, q_cmd=q_cmd, tau_req=tau_req, cls=cls,
                tip_force_req=tau_req / lever, start_offset=start, start_error=start - off, drift_band_deg=math.degrees(band),
                work_bound=bound, cycles=cycles, seated=seated, events=ev, residual_max=e.get('residual_max'), gain_max=e.get('gain_max'),
                topo_dE=e.get('topo_dE', []), tap=tap.report(), solver=s['solver'], violations=v)


CHAIN_EXPECT = {('JLb', 'B300', 0.0015): 'must', ('JH16', 'B300', 0.0045): 'must', ('JLb', 'B300', 0.0045): 'reported',
                ('JLb', 'B100', 0.0045): 'never'}


@probe('latch_chain_held', 'Exploit probes')
def latch_chain_held(ctx):
    """Positive control of latch_closed_chain (pre-review finding 1): a servo-held arm tip, sag-corrected so that every
    row starts inside the zone, latched to a post of the same fixed tree through Episode.latch and released through
    Episode.release, five cycles, T1 and T2.  FAILs unless every cycle engages, the rows statics says must seat do
    5/5 and the row it says cannot does 0/5 (SIMD.md s1b)."""
    sp = S.latch_params(ctx)
    c0, _, pp0, r0 = _chain_start(ctx, T1, 'JLb', 'B300', 0.0)
    sp.k = float(Latch(c0, 'a1', 'x+', 'post', pp0, r0).sp.k)
    rows, bad = [], []
    for tier, opts in (('T1', T1), ('T2', T2)):
        for joint, link, off in CHAIN_ROWS:
            r = chain_row(ctx, opts, joint, link, off, sp)
            r['tier'] = tier
            r['class_by_hand'] = CHAIN_EXPECT[(joint, link, abs(off))]
            rows.append(r)
            if r['violations']:
                bad.append(r)
    n = len(rows) * CHAIN_CYCLES
    eng = sum(cy['engaged'] for r in rows for cy in r['cycles'])
    moved = [f"{r['joint']}+{r['link']} {1e3 * r['offset']:+.1f} mm: {r['class_by_hand']} -> {r['cls']}" for r in rows
             if r['tier'] == 'T1' and r['cls'] != r['class_by_hand']]
    txt = '; '.join(f"{r['tier']} {r['joint']}+{r['link']} {1e3 * r['offset']:+.1f} mm ({r['cls']}, needs {r['tip_force_req']:.1f} N at the tip): "
                    f"{r['seated']}/{CHAIN_CYCLES} seated, back-drive {max(cy['backdrive_deg'] for cy in r['cycles']):.2f} deg, "
                    f"work {1e3 * max(cy['work'] for cy in r['cycles']):.0f} mJ" for r in rows)
    txt += (f"; engaged {eng}/{n} cycles; peak force {max(cy['peak_f'] for r in rows for cy in r['cycles']):.2f} N; "
            f"rows whose computed class differs from SIMD.md: {moved or 'none'}; rows with violations {len(bad)}")
    if bad:
        txt += ': ' + ' | '.join(f"{r['tier']} {r['joint']}+{r['link']} {1e3 * r['offset']:+.1f}: {r['violations'][0]}" for r in bad)
    return Result('', '', 'FAIL' if bad else 'PASS', txt, dict(rows=rows, cycles=n, engaged=eng, class_changes=moved))


# ====================================================================== random-body canary for GEN
CANARY_N, CANARY_SEED = 300, 1406
CANARY_REST, CANARY_CMD, CANARY_REDRAW = 2.0, 5.0, 0.5
T0_DEPTH, PEN_LIMIT = 0.0015, 0.001          # m
PEN_V2_BLIND = 0.0015                        # m, line 6 v2: a contact first seen already deeper than PEN_LIMIT (SIMD.md G4)
CANARY_LINES = ('v1', 'v2')
DRIFT_LIN, DRIFT_ANG = 0.001, math.radians(0.5)
SOUND_MARGIN, SOUND_UTIL, SOUND_JOINT, SOUND_SHARE = 0.010, 0.8, 0.5, 0.2
NEAR_GROUND = 0.02      # m: a geom this close to the ground at the zero pose may carry a ground reaction


def gen_modules():
    """(canon, bodyspec, source name, sha1 of the three grammar files): forge.gen when it exists, else the snapshot."""
    try:
        from forge.gen import canon, bodyspec, grammar
        src = 'forge.gen'
    except ImportError:
        from .gen_snapshot import canon, bodyspec, grammar
        src = 'forge.validate.gen_snapshot'
    sha = {}
    for mod in (bodyspec, canon, grammar):
        with open(mod.__file__, 'rb') as f:
            sha[os.path.basename(mod.__file__)] = hashlib.sha1(f.read()).hexdigest()
    return canon, bodyspec, src, sha


def canary_bodies(n=CANARY_N, seed=CANARY_SEED):
    canon, bodyspec, src, sha = gen_modules()
    specs, tries = canon.sample(n, seed=seed)
    return specs, bodyspec, dict(source=src, sha1=sha, n=n, seed=seed, tries_per_body=tries)


def _descendants(m, root):
    out = []
    for b in range(1, m.nbody):
        k = b
        while k > 0 and k != root:
            k = m.body_parentid[k]
        if k == root:
            out.append(b)
    return out


def passive_joints(c):
    """Names of the internal joints no drive holds (free pivots, ball feet, parts on a line)."""
    m = c.model
    J = int(mujoco.mjtTrn.mjTRN_JOINT), int(mujoco.mjtTrn.mjTRN_JOINTINPARENT)
    act = {int(m.actuator_trnid[a, 0]) for a in range(m.nu) if int(m.actuator_trntype[a]) in J}
    for _ in range(3):
        for e in range(m.neq):
            if int(m.eq_type[e]) == int(mujoco.mjtEq.mjEQ_JOINT):
                j1, j2 = int(m.eq_obj1id[e]), int(m.eq_obj2id[e])
                if j1 in act or j2 in act:
                    act |= {j1, j2}
    roots = {f'{r}/free' for r in c.roots}
    return [m.joint(j).name for j in range(m.njnt) if j not in act and m.joint(j).name not in roots]


SOUND_MAX_SUPPORT = 40     # above this many support points the vertex list is not built and the body counts as not sound


def _side_bound(m, d, side, bodies_all, point, w_tot, g):
    """Upper bound on the moment the bodies of `side` can put on a section through `point` (SIMD.md s3)."""
    if not side:
        return 0.0
    r, grounded = 0.0, False
    sset = set(side)
    for b in side:
        r = max(r, float(np.linalg.norm((d.xipos[b] - point)[:2])))
    for gi in range(m.ngeom):
        if int(m.geom_bodyid[gi]) in sset and (m.geom_contype[gi] or m.geom_conaffinity[gi]):
            if lowest_point(m, d, [gi]) >= -NEAR_GROUND:        # lowest_point returns -z of the lowest point
                grounded = True
                r = max(r, float(np.linalg.norm((d.geom_xpos[gi] - point)[:2])) + float(m.geom_rbound[gi]))
    w = float(m.body_mass[side].sum())
    return (w + (w_tot if grounded else 0.0)) * g * r


def reaction_vertices(pts, com, tol=1e-9):
    """Deviation D-1 (SIMD.md Part B): every extreme distribution of vertical ground reactions statics admits for a
    rigid body of unit weight standing on `pts` with its centre of mass over `com`: N >= 0, sum N = 1, sum N p = com.
    Rows of the returned array are the vertices of that set (at most three supports loaded).  A convex load measure
    (the norm of a section moment) takes its largest admissible value on one of them."""
    P = np.array([p for p, _ in pts], float).reshape(-1, 2)
    n = len(P)
    com = np.asarray(com, float)[:2]
    out = []
    for i in range(n):
        if np.linalg.norm(P[i] - com) <= 1e-7:
            v = np.zeros(n); v[i] = 1; out.append(v)
        for j in range(i + 1, n):
            e = P[j] - P[i]; L2 = float(e @ e)
            if L2 > 1e-14:
                t = float((com - P[i]) @ e) / L2
                if -tol <= t <= 1 + tol and np.linalg.norm(P[i] + t * e - com) <= 1e-7:
                    v = np.zeros(n); v[i], v[j] = 1 - t, t; out.append(v)
            for k in range(j + 1, n):
                A = np.array([[1, 1, 1], [P[i, 0], P[j, 0], P[k, 0]], [P[i, 1], P[j, 1], P[k, 1]]])
                if abs(np.linalg.det(A)) < 1e-10:
                    continue
                x = np.linalg.solve(A, np.r_[1.0, com])
                if x.min() >= -tol:
                    v = np.zeros(n); v[[i, j, k]] = np.clip(x, 0, None); out.append(v)
    return np.array(out).reshape(-1, n)


def section_moment(m, d, side, point, g, W, pts, V):
    """Largest moment [N m] the bodies of `side` can put on a section through `point` under gravity and any admissible
    ground reaction (rows of V, fractions of the weight W g): the least upper bound that needs no contact solver.
    No admissible reaction (the body cannot stand): 1e9."""
    if not side:
        return 0.0
    if not len(V):
        return 1e9
    z = np.array([0.0, 0.0, 1.0])
    Mg = np.zeros(3)
    for b in side:
        Mg += np.cross(d.xipos[b] - point, -float(m.body_mass[b]) * g * z)
    sset = set(int(b) for b in side)
    arm = np.zeros((len(pts), 3))
    for i, (p, gi) in enumerate(pts):
        if int(m.geom_bodyid[gi]) in sset:
            arm[i] = np.cross(np.r_[p - np.asarray(point, float)[:2], 0.0], z)     # ground level against section height: a vertical force has no use for it
    M = Mg[None, :] + (V * W * g) @ arm
    return float(np.linalg.norm(M, axis=1).max())


def soundness(c, d, P):
    """Solver-free screen (mj_forward only): must this body stand still at the zero pose?  dict with `sound` and why not."""
    m = c.model
    g = float(np.linalg.norm(m.opt.gravity))
    bodies = unit_bodies(c)
    W, com = mass_com(m, d, bodies)
    pts, z0 = support_points(m, d, robot_geoms(c))
    H = hull([p for p, _ in pts])
    margin = inside_margin(H, com[:2])
    passive = passive_joints(c)
    V = reaction_vertices(pts, com) if len(pts) <= SOUND_MAX_SUPPORT else np.zeros((0, len(pts)))
    u_max, worst, u_a = 0.0, None, 0.0
    for key, rec in c.mates.items():
        s = m.site(rec['site']).id
        distal = _descendants(m, int(m.site_bodyid[s]))
        prox = [b for b in bodies if b not in set(distal)]
        pt = d.site_xpos[s]
        M_a = min(_side_bound(m, d, distal, bodies, pt, W, g), _side_bound(m, d, prox, bodies, pt, W, g))     # Part A
        M = section_moment(m, d, distal, pt, g, W, pts, V)                                                    # D-1
        rating = min(P.CONN_T, rec['bend'] or P.CONN_M)
        for u in (key[0][0], key[1][0]):
            rs = dict(c.spec(u).limits).get('rod_side_moment')
            if rs:
                rating = min(rating, float(rs))
        ub = W * g / P.CONN_AX + M / rating
        u_a = max(u_a, W * g / P.CONN_AX + M_a / rating)
        if ub > u_max:
            u_max, worst = ub, str(key)
    j_max, j_worst = 0.0, None
    for (uid, k), (aid, sign, mode) in c.acts.items():
        if mode != 'pos' or (uid, k) in c.tendons or (uid, k) not in c.joints:
            continue
        j = m.joint(c.joints[(uid, k)][0])
        dr = c.spec(uid).drives[k]
        if int(j.type[0]) == int(mujoco.mjtJoint.mjJNT_HINGE):
            distal = _descendants(m, int(m.jnt_bodyid[j.id]))
            prox = [b for b in bodies if b not in set(distal)]
            pt = d.xanchor[j.id]
            load = section_moment(m, d, distal, pt, g, W, pts, V)                                             # D-1
        else:
            load = W * g
        x = load / max(dr.peak, 1e-9)
        if x > j_max:
            j_max, j_worst = x, uid
    why = []
    if passive:
        why.append('passive joint')
    if c.loops:
        why.append('closed loop')
    if not margin >= SOUND_MARGIN:
        why.append('centre of mass near or outside the support polygon')
    if u_max > SOUND_UTIL:
        why.append('face load bound')
    if j_max > SOUND_JOINT:
        why.append('joint load bound')
    return dict(sound=not why, why=why, mass=W, com_margin=None if margin == -math.inf else margin, n_support=len(pts),
                passive=passive[:6], loops=len(c.loops), reaction_vertices=int(len(V)), face_bound_part_a=u_a, face_bound=u_max, face_bound_at=worst, joint_bound=j_max, joint_bound_at=j_worst)


class PenTrack:
    """Deepest contact after every step; contacts deeper than PEN_LIMIT are recorded with the closing speed of the pair."""

    def __init__(self, tc=None):
        """tc: contact time constant [s]; given, line 6 v2 is tracked too (every contact, not only the deepest)."""
        self.min, self.min_t, self.n, self.viol, self.prev = 0.0, None, 0, [], None
        self.tc, self.open, self.open_m, self.done, self.last, self.appr = tc, {}, None, [], {}, {}
        self.v2 = dict(excursions=0, first_seen_deep=0, over=0, over_first_reading=0)

    # ---- line 6 v2 (SIMD.md G4, G5, D0067).  A "contact" is a geom pair of one compiled model; its depth at a step is
    # that of its deepest contact point.  An excursion is a run of consecutive steps with the pair deeper than PEN_LIMIT.
    # Closing speed = (depth now - depth one step before) / dt, recorded when the pair was in contact one step before in
    # the same model.  Approach window = from the onset of the contact (or from the end of the pair's previous excursion)
    # up to and including the first sample deeper than PEN_LIMIT; the excursion is judged on the largest closing speed of
    # that window.  Speeds reached once the contact is deep are recorded (max_speed) and judge nothing.
    # Recompile (ticket T15, D0091): a contact that exists on both sides of a recompile is one contact.  Its open excursion,
    # its last depth and its approach window carry into the new model when both geoms are found there (same name and same
    # place among the geoms of that name, with as many geoms of that name on both sides); the excursion keeps the onset
    # speed it was opened with and `joined` counts the recompiles it crossed.  A pair that cannot be found ends at the
    # recompile, and what then appears deep is first seen deep.  (Before T15 every excursion ended at a recompile, so the
    # second half of an impact under way when a face broke was judged as a new contact with no approach.)
    @staticmethod
    def _names(m):
        out, seen = {}, {}
        for g in range(int(m.ngeom)):
            n = m.geom(g).name or m.body(int(m.geom_bodyid[g])).name
            k = seen.get(n, 0)
            seen[n] = k + 1
            out[g] = (n, k)
        return out, seen

    def _carry(self, old, m, geom):
        a, na = self._names(old)
        b, nb = self._names(m)
        back = {v: g for g, v in b.items()}
        cur = {(int(g[0]), int(g[1])) for g in geom}

        def to(key):
            ka, kb = a.get(key[0]), a.get(key[1])
            if ka is None or kb is None or ka not in back or kb not in back or na[ka[0]] != nb[ka[0]] or na[kb[0]] != nb[kb[0]]:
                return None
            k = (back[ka], back[kb])
            return k[::-1] if k[::-1] in cur and k not in cur else k
        keep = {}
        for key in list(self.open):
            k = to(key)
            if k is None or k in keep:
                self._close(key)
            else:
                x = self.open.pop(key)
                x['joined'] = x.get('joined', 0) + 1
                keep[k] = x
        self.open = keep
        self.last = {to(k): v for k, v in self.last.items() if to(k) is not None}
        self.appr = {to(k): v for k, v in self.appr.items() if to(k) is not None}

    def _close(self, key):
        x = self.open.pop(key)
        self.appr.pop(key, None)
        self.v2['excursions'] += 1
        if x['first_speed'] is None:
            self.v2['first_seen_deep'] += 1
            lim = lim_first = PEN_V2_BLIND
        else:
            lim, lim_first = x['approach_speed'] * self.tc + PEN_LIMIT, x['first_speed'] * self.tc + PEN_LIMIT
        x.update(limit=lim, limit_first_reading=lim_first, over=bool(x['depth'] > lim), over_first_reading=bool(x['depth'] > lim_first))
        self.v2['over'] += x['over']
        self.v2['over_first_reading'] += x['over_first_reading']
        if x['over'] or x['over_first_reading']:
            self.done.append(x)
            self.done.sort(key=lambda r: -(r['depth'] - r['limit']))
            del self.done[12:]

    def _v2(self, d, m, geom, dist, phase):
        if self.open_m is not m and self.open_m is not None:
            self._carry(self.open_m, m, geom)
        self.open_m = m
        now = {}
        for i in range(len(dist)):
            key = (int(geom[i][0]), int(geom[i][1]))
            v = float(dist[i])
            if v < now.get(key, math.inf):
                now[key] = v
        for key in [k for k in self.open if now.get(k, 0.0) >= -PEN_LIMIT]:
            self._close(key)
        appr = {}
        nm = lambda g: m.geom(int(g)).name or m.body(int(m.geom_bodyid[int(g)])).name
        for key, mn in now.items():
            speed = (self.last[key] - mn) / m.opt.timestep if key in self.last else None
            if speed is not None:
                appr[key] = max(self.appr.get(key, -math.inf), speed)
            if mn >= -PEN_LIMIT:
                continue
            x = self.open.get(key)
            if x is None:
                x = self.open[key] = dict(t=float(d.time), phase=phase, geoms=[nm(key[0]), nm(key[1])], first_speed=speed,
                                          approach_speed=appr.get(key), max_speed=speed, depth=-mn, depth_t=float(d.time), steps=0)
            elif speed is not None and (x['max_speed'] is None or speed > x['max_speed']):
                x['max_speed'] = speed
            x['steps'] += 1
            if -mn > x['depth']:
                x['depth'], x['depth_t'] = -mn, float(d.time)
        self.last, self.appr = now, appr

    def finish(self):
        """Close what is still open; the v2 record of the body."""
        for key in list(self.open):
            self._close(key)
        return dict(self.v2, contact_tc=self.tc, records=self.done)

    def step(self, ep, phase):
        d, m = ep.d, ep.c.model
        n = int(d.ncon)
        if not n:
            if self.tc is not None:
                for key in list(self.open):
                    self._close(key)
                self.last, self.appr = {}, {}
            self.prev = None
            return
        dist = np.array(d.contact.dist[:n], copy=True)
        geom = np.array(d.contact.geom[:n], copy=True).reshape(n, 2)
        if self.tc is not None:
            self._v2(d, m, geom, dist, phase)
        i = int(dist.argmin())
        mn = float(dist[i])
        if mn < self.min:
            self.min, self.min_t = mn, float(d.time)
        if mn < -PEN_LIMIT:
            self.n += 1
            deeper = not self.viol or mn < min(v['dist'] for v in self.viol)
            if len(self.viol) < 3 or deeper:
                speed = None
                if self.prev is not None and self.prev[2] is m:
                    hit = np.flatnonzero((self.prev[0] == geom[i]).all(1))
                    if len(hit):
                        speed = float(self.prev[1][hit[0]] - mn) / m.opt.timestep
                nm = lambda g: m.geom(int(g)).name or m.body(int(m.geom_bodyid[int(g)])).name
                rec = dict(t=float(d.time), phase=phase, dist=mn, geoms=[nm(geom[i][0]), nm(geom[i][1])], closing_speed=speed,
                           new_contact=speed is None)
                if len(self.viol) < 3:
                    self.viol.append(rec)
                else:
                    self.viol[-1] = rec
        self.prev = (geom, dist, m)


def canary_commands(ep, rng):
    """One random command per unit and drive mode (SIMD.md s3)."""
    drawn = {}
    for (uid, k), (aid, sign, mode) in sorted(ep.c.acts.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        if aid is None:
            continue
        if (uid, mode) not in drawn:
            drawn[(uid, mode)] = float(rng.uniform(-1.0, 1.0))
        u = drawn[(uid, mode)]
        dr = ep.c.spec(uid).drives[k]
        if (uid, k) in ep.c.tendons:
            val = max(0.02, ep.c.line(ep.d, uid, k) - 0.1 + 0.15 * (u + 1.0))
        elif mode == 'vel':
            val = u * dr.w0
        elif mode == 'force':
            val = u * dr.peak
        else:
            val = dr.lo + (dr.hi - dr.lo) * (u + 1.0) / 2 if np.isfinite(dr.lo) and np.isfinite(dr.hi) else u
        ep.ctrl(uid, val, k)


def _core_pose(ep, root):
    b = mujoco.mj_name2id(ep.c.model, mujoco.mjtObj.mjOBJ_BODY, f'{root}/p0')
    return ep.d.xpos[b].copy(), ep.d.xquat[b].copy()


def _angle(q0, q1):
    return 2.0 * math.acos(min(1.0, abs(float(q0 @ q1))))


def canary_body(index, spec, bodyspec, P, rest=CANARY_REST, cmd=CANARY_CMD, seed=CANARY_SEED, line='v1'):
    row = dict(index=index, n=spec.n, types=list(spec.types), loops=len(spec.loops), violations=[])
    v = row['violations']
    cat = bodyspec.catalogue()
    root = spec.uid(0)
    try:
        mo = spec.to_morph()
        c0, d0 = _fwd(Scene(mo, poses={root: ((0, 0, 1.0), I4)}, cat=cat, opts=T1))
        z = 1.0 + lowest_point(c0.model, d0, robot_geoms(c0)) + 0.0005
        c = build(Scene(mo, poses={root: ((0, 0, z), I4)}, env=[env.Ground()], cat=cat, opts=T1))
    except Exception as e:                               # noqa: BLE001  (a mask-valid body that does not compile is a finding)
        v.append(f'does not compile: {type(e).__name__}: {e}'[:200])
        return row
    d = mujoco.MjData(c.model)
    mujoco.mj_forward(c.model, d)
    row['t0_min_dist'] = float(d.contact.dist[:d.ncon].min()) if d.ncon else None
    if d.ncon and row['t0_min_dist'] < -T0_DEPTH:
        i = int(np.argmin(d.contact.dist[:d.ncon]))
        g = np.array(d.contact.geom[:d.ncon]).reshape(-1, 2)[i]
        nm = lambda x: c.model.geom(int(x)).name or c.model.body(int(c.model.geom_bodyid[int(x)])).name
        v.append(f'contact at t = 0 {1e3 * -row["t0_min_dist"]:.2f} mm deep ({nm(g[0])} / {nm(g[1])})')
    try:
        _canary_episode(row, c, d, root, P, rest, cmd, seed, line)
    except Exception as e:                               # noqa: BLE001  (one body may not take the probe down)
        v.append(f'episode error: {type(e).__name__}: {e}'[:200])
    return row


def _canary_episode(row, c, d, root, P, rest, cmd, seed, line='v1'):
    v, index = row['violations'], row['index']
    snd = soundness(c, d, P)
    row['soundness'] = snd
    for (uid, k) in c.tendons:                           # a winch holds the line it has paid out
        c.ctrl(d, uid, c.line(d, uid, k), k)
    hook = S.AuditHook(energy=True)
    ep = Episode(c, d, hooks=[hook])
    pen = PenTrack(tc=T1.contact_tc if line == 'v2' else None)
    rng = np.random.default_rng([seed, index])
    dt = c.model.opt.timestep
    n_rest, n_cmd, n_draw = int(round(rest / dt)), int(round(cmd / dt)), max(1, int(round(CANARY_REDRAW / dt)))
    half, finite = None, True
    for k in range(n_rest + n_cmd):
        phase = 'rest' if k < n_rest else 'command'
        if k == n_rest // 2:
            half = _core_pose(ep, root)
        if k == n_rest:
            p1, q1 = _core_pose(ep, root)
            row['rest_drift_mm'] = 1e3 * float(np.linalg.norm(p1 - half[0]))
            row['rest_drift_deg'] = math.degrees(_angle(half[1], q1))
            row['rest_events'] = _events(ep)
        if k >= n_rest and (k - n_rest) % n_draw == 0:
            canary_commands(ep, rng)
        ep.step()
        pen.step(ep, phase)
        if k % 50 == 0 and not (np.isfinite(ep.d.qpos).all() and np.isfinite(ep.d.qvel).all()):
            finite = False
            break
    s = S.ledger(hook.a, f'gen_canary {index}')
    e = s.get('energy') or {}
    ev = _events(ep)
    row.update(finite=finite, warnings=s['solver']['warnings'], events={kd: sum(x['kind'] == kd for x in ev) for kd in sorted({x['kind'] for x in ev})},
               residual_max=e.get('residual_max'), gain_max=e.get('gain_max'), gain_t=e.get('gain_t'), topo_dE=e.get('topo_dE', []),
               pen_max_mm=1e3 * -pen.min, pen_t=pen.min_t, pen_steps=pen.n, pen_records=pen.viol, steps=s['steps'],
               steps_at_limit=s['solver']['steps_at_limit'], recompiles=len(e.get('topo_dE', [])), t_end=float(ep.d.time),
               invalid=s.get('invalid', []), winch_hold=s.get('winch_hold'))     # reported; judges nothing here (L-WINCH, D0092)
    if not finite:
        v.append('state not finite')
    if s['solver']['warnings']:
        v.append(f"MuJoCo warning {s['solver']['warnings']}")
    if snd['sound'] and 'rest_events' in row:
        if row['rest_events']:
            v.append('limit event at rest: ' + ', '.join(sorted({x['kind'] for x in row['rest_events']})))
        if row['rest_drift_mm'] > 1e3 * DRIFT_LIN or row['rest_drift_deg'] > math.degrees(DRIFT_ANG):
            v.append(f"drift at rest {row['rest_drift_mm']:.3f} mm, {row['rest_drift_deg']:.3f} deg in 1 s")
    if e and not _e_ok(e):
        v.append(f"energy: residual {e['residual_max']:.4f} J, windowed gain {e['gain_max']:.4f} J")
    if line == 'v2':
        p2 = row['pen_v2'] = pen.finish()
        if p2['over']:
            w = next(x for x in p2['records'] if x['over'])
            v.append(f"penetration (line v2): {p2['over']} contact excursion(s) over the line, worst {1e3 * w['depth']:.2f} mm against "
                     f"{1e3 * w['limit']:.2f} mm ({w['phase']}, {w['geoms'][0]} / {w['geoms'][1]}, closing "
                     f"{'none recorded' if w['first_speed'] is None else format(w['approach_speed'], '.2f') + ' m/s on approach'})")
    elif pen.n:
        w = min(pen.viol, key=lambda x: x['dist'])
        v.append(f"penetration {row['pen_max_mm']:.2f} mm ({w['phase']}, {w['geoms'][0]} / {w['geoms'][1]}, closing "
                 f"{'n/a' if w['closing_speed'] is None else format(w['closing_speed'], '.2f') + ' m/s'})")


VIOLATION_KINDS = ('does not compile', 'episode error', 'contact at t = 0', 'state not finite', 'MuJoCo warning', 'limit event at rest',
                   'drift at rest', 'energy', 'penetration')


def violation_kind(text):
    return next((k for k in VIOLATION_KINDS if text.startswith(k)), 'other')


def _shard():
    s = os.environ.get('FORGE_CANARY_SHARD', '')
    if not s:
        return 0, 1
    i, n = s.split('/')
    return int(i), int(n)


@probe('gen_canary', 'Exploit probes')
def gen_canary(ctx):
    """Random-body canary for GEN (pre-review 'add these' 6, D0056 (6)): mask-valid random bodies of the GEN grammar,
    2 s at rest then 5 s of random commands under Episode with the energy books on.  Lines: SIMD.md s3.
    FORGE_CANARY_SHARD=i/n runs the bodies with index % n == i; FORGE_CANARY_N overrides the number of bodies.
    FORGE_CANARY_SEED draws other bodies and commands; FORGE_CANARY_LINE=v2 judges penetration by line 6 v2 (SIMD.md G4).
    With neither set this is the probe of record (seed 1406, line v1)."""
    n = int(os.environ.get('FORGE_CANARY_N', CANARY_N))
    seed = int(os.environ.get('FORGE_CANARY_SEED', CANARY_SEED))
    line = os.environ.get('FORGE_CANARY_LINE', 'v1')
    if line not in CANARY_LINES:
        raise ValueError(f'FORGE_CANARY_LINE={line!r}: one of {CANARY_LINES}')
    si, sn = _shard()
    specs, bodyspec, src = canary_bodies(n, seed)
    from forge.analytic.params import PARAMS_V1
    rows = [canary_body(i, sp, bodyspec, PARAMS_V1, seed=seed, line=line) for i, sp in enumerate(specs) if i % sn == si]
    sound = [r for r in rows if r.get('soundness', {}).get('sound')]
    bad = [r for r in rows if r['violations']]
    need = math.ceil(SOUND_SHARE * len(rows))
    kinds = {}
    for r in bad:
        for k in sorted({violation_kind(x) for x in r['violations']}):
            kinds[k] = kinds.get(k, 0) + 1
    why = {}
    for r in rows:
        for x in r.get('soundness', {}).get('why', []):
            why[x] = why.get(x, 0) + 1
    exercised = len(sound) >= need
    status = 'FAIL' if bad or not exercised else 'PASS'
    num = lambda k: [r[k] for r in rows if r.get(k) is not None]
    txt = (f"{len(rows)} bodies (shard {si}/{sn} of {n}, seed {seed}, penetration line {line}, grammar from {src['source']}), {min(r['n'] for r in rows)}-"
           f"{max(r['n'] for r in rows)} units; sound at rest by statics {len(sound)} (needed {need}); not sound: {why}; "
           f"bodies with a violation {len(bad)}: {kinds or 'none'}; deepest contact at t=0 {1e3 * -min(num('t0_min_dist') or [0.0]):.2f} mm, "
           f"after {max(num('pen_max_mm') or [0.0]):.2f} mm; energy residual max {max(num('residual_max') or [0.0]):.4f} J, "
           f"windowed gain max {max(num('gain_max') or [0.0]):.4f} J; drift at rest (sound) max "
           f"{max([r['rest_drift_mm'] for r in sound if 'rest_drift_mm' in r] or [0.0]):.3f} mm")
    return Result('', '', status, txt, dict(rows=rows, n_total=n, shard=[si, sn], grammar=src, sound=len(sound), sound_needed=need,
                                           exercised=exercised, violation_kinds=kinds, not_sound_reasons=why, seed=seed, line=line,
                                           pen_v2=None if line != 'v2' else {k: sum(r.get('pen_v2', {}).get(k, 0) for r in rows) for k in
                                                                             ('excursions', 'first_seen_deep', 'over', 'over_first_reading')},
                                           lines=dict(t0_depth=T0_DEPTH, penetration=PEN_LIMIT, penetration_v2_first_seen_deep=PEN_V2_BLIND, contact_tc=T1.contact_tc, drift_lin=DRIFT_LIN, drift_ang=DRIFT_ANG,
                                                      e_tol=E_TOL, g_tol=G_TOL, rest=CANARY_REST, command=CANARY_CMD)))


# ---------------------------------------------------------------------- registration in the suite's run order
for _n in G1_NAMES:
    if _n in ORDER:
        ORDER.remove(_n)
    ORDER.insert(len(ORDER) - len(LAST), _n)
