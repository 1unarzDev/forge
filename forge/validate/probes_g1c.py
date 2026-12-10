"""G1 add-on probe `cargo_ride` (SIM-D, D0064 item 5): a box riding by friction alone on the deck of a rover that
turns on the spot.  Below the friction limit it must not drift (<= 1 mm in 60 s); above it must slide.
Lines: docs/experiments/S3E/SIMD.md Part E; scene and demand measure: deviation D-5 (Part G2; D-3 before it).
Registered like probes_g1 (python -m forge.validate.run_g1)."""
from __future__ import annotations
import math
import numpy as np
import mujoco
from forge.sim.compile import T1, T2, Scene, build
from forge.sim.episode import Episode
from forge.sim import env
from . import scenes as S
from . import probes_g1 as G
from .contact import body_geoms
from .probes import probe, Result, ORDER, LAST

CR_SIZE, CR_MASS = (0.08, 0.08, 0.04), 0.5
CR_RAMP = 3.0                               # s, wheel speed ramp
CR_T0, CR_T1, CR_TS = 5.0, 65.0, 15.0       # drift window 5..65 s, slide window 5..15 s
CR_DRIFT, CR_SLIDE = 1.0e-3, 20e-3
CR_SAMPLE, CR_TAU = 0.01, 0.05
CR_DEMAND, CR_MU_MIN = 2.4, 0.10            # m/s2 wanted from the radius rule; smallest friction value allowed
CR_RADII = tuple(0.05 * k for k in range(2, 6))          # 0.10 .. 0.25 m (D-5 amendment)
CR_FRACS = (0.5, 0.6, 0.7, 0.8, 0.9)                     # of the wheel drive's no-load speed
DECK_T, DECK_MASS, DECK_RIM = 0.01, 0.3, 0.10
D7_RADII = tuple(0.05 * k for k in range(5, 9))          # 0.25 .. 0.40 m (D-7)
D7_TILT = 1.0                                            # deg, largest deck tilt a calibration may show (D-7 scene guard)
G0 = 9.81
_Z = {}


def cargo_scene(ctx, opts, envs, r):
    """W2 base, a B100 mast on core:z+ and a square plate fixture `dk` of half width r + 0.10 m on top (D-5)."""
    from forge.sim.spec import ModuleSpec, Shape, Port
    cat = dict(ctx.cat)
    h = r + DECK_RIM
    cat['DECK'] = ModuleSpec('DECK', DECK_MASS, (Shape('box', (h, h, DECK_T), mass=DECK_MASS),), (Port('x-', (0, 0, -DECK_T), (0, 0, -1.0)),), family='test')
    mo = ctx.rover('W2', cat=cat)
    mo.add('mast', 'B100', to=('core', 'z+', 'x-'))
    mo.add('dk', 'DECK', to=('mast', 'x+', 'x-'))
    key = round(r, 3)
    if key not in _Z:
        _Z[key] = ctx.rest_z(mo, cat)
    c = build(Scene(mo, poses={'core': ((0, 0, _Z[key]), S.I4)}, env=list(envs), opts=opts, cat=cat))
    return c, mujoco.MjData(c.model)


def capability(ctx, opts):
    """Wheel speed (half the no-load speed), wheel radius and half track from the catalogue and the compiled model,
    the predicted yaw rate, and the radius the rule of D-5 picks."""
    w0 = float(ctx.cat['wheel'].drives[0].w0)
    rw = float(next(s for s in ctx.cat['wheel'].shapes if s.part == 1).size[0])
    c, d = cargo_scene(ctx, opts, [env.Ground()], CR_RADII[0])
    mujoco.mj_forward(c.model, d)
    half = abs(float(d.xpos[c.model.body('wl/p1').id][1] - d.xpos[c.model.body('core/p0').id][1]))
    f = next((f for f in CR_FRACS if (f * w0 * rw / half) ** 2 * CR_RADII[-1] >= CR_DEMAND), CR_FRACS[-1])
    w = f * w0
    Wp = w * rw / half
    r = next((x for x in CR_RADII if Wp * Wp * x >= CR_DEMAND), CR_RADII[-1])
    return dict(no_load_speed=w0, fraction=f, wheel_speed=w, wheel_radius=rw, half_track=half, yaw_pred=Wp, radius=float(r), demand_pred=Wp * Wp * r)


def _cal_ok(cal):
    return abs(cal['W_tail']) >= 0.3 and cal['tail']['mu_req_mean'] / 2 >= CR_MU_MIN and not cal['other_contacts'] and cal['tail']['tilt_max'] <= D7_TILT


def calibrate_d7(ctx, opts):
    """D-7: radius and speed from the yaw rate MEASURED in calibration-only runs (friction 0.6, 10 s, no judged case).
    1. calibrate at the D-5 capability (0.8 of no-load speed, 0.25 m): yaw rate W.
    2. radius = the smallest of 0.25 .. 0.40 m (50 mm steps) with W^2 r / g >= 2 x the friction floor; calibrate there.
    3. while that calibration does not hold line 1 of the scene (floor, no foreign contact, tilt): next radius up to
       0.40 m, then 0.9 of no-load speed at 0.40 m.  The first calibration that holds is the scene; none: invalid.
    Returns (cap, calibration row, trail of every calibration)."""
    cap = capability(ctx, opts)
    trail = []

    def run(c):
        cal = cargo_run(ctx, opts, c, 0.6, 10.0, label='calibration')
        trail.append(dict(radius=c['radius'], fraction=c['fraction'], yaw=cal['W_tail'], mu_req_mean=cal['tail']['mu_req_mean'],
                          mu_req_p99=cal['tail']['mu_req_p99'], tilt_max=cal['tail']['tilt_max'], other_contacts=cal['other_contacts'], ok=_cal_ok(cal)))
        return cal

    cal = run(cap)
    if _cal_ok(cal):
        return cap, cal, trail
    W = abs(cal['W_tail'])
    r0 = next((x for x in D7_RADII if W * W * x / G0 >= 2 * CR_MU_MIN), D7_RADII[-1])
    todo = [(cap['fraction'], x) for x in D7_RADII if x >= r0 - 1e-9 and abs(x - cap['radius']) > 1e-9] + [(CR_FRACS[-1], D7_RADII[-1])]
    for f, x in todo:
        c = dict(cap, fraction=f, wheel_speed=f * cap['no_load_speed'], radius=float(x), yaw_measured_at_d5=W)
        cal = run(c)
        if _cal_ok(cal):
            return c, cal, trail
    return c, cal, trail


class Demand:
    """Per step: required friction of the deck point under the box, tilt and wobble included (D-5)."""

    def __init__(self, m, deck_body, box_body):
        self.db, self.bb, self.dt = deck_body, box_body, float(m.opt.timestep)
        self.g = np.array(m.opt.gravity, float)
        self.vp, self.a = None, np.zeros(3)
        self.t, self.mu, self.tilt = [], [], []
        self._v = np.zeros(6)

    def post(self, ep):
        m, d = ep.c.model, ep.d
        mujoco.mj_objectVelocity(m, d, int(mujoco.mjtObj.mjOBJ_XBODY), self.db, self._v, 0)
        vp = self._v[3:] + np.cross(self._v[:3], d.xpos[self.bb] - d.xpos[self.db])
        if self.vp is not None:
            k = self.dt / (CR_TAU + self.dt)
            self.a += k * ((vp - self.vp) / self.dt - self.a)
        self.vp = vp.copy()
        n = d.xmat[self.db].reshape(3, 3)[:, 2]
        s = self.a - self.g
        sn = float(s @ n)
        self.t.append(float(d.time)); self.mu.append(float(np.linalg.norm(s - sn * n)) / max(sn, 1e-9))
        self.tilt.append(math.degrees(math.acos(max(-1.0, min(1.0, float(n[2]))))))

    def stats(self, t0, t1, mu):
        t = np.array(self.t); q = np.array(self.mu)[(t >= t0) & (t <= t1)]; tl = np.array(self.tilt)[(t >= t0) & (t <= t1)]
        if not len(q):
            return None
        return dict(mu_req_mean=float(q.mean()), mu_req_p99=float(np.percentile(q, 99)), rho_mean=float(q.mean() / mu), rho_p99=float(np.percentile(q, 99) / mu),
                    tilt_mean=float(tl.mean()), tilt_max=float(tl.max()))


def cargo_run(ctx, opts, cap, mu, T, spin=1.0, label=''):
    r = cap['radius']
    c0, d0 = cargo_scene(ctx, opts, [env.Ground()], r)
    mujoco.mj_forward(c0.model, d0)
    db0 = c0.model.body('dk/p0').id
    top = float(d0.xpos[db0][2]) + DECK_T
    pos = (float(d0.xpos[db0][0]), float(d0.xpos[db0][1] + r), top + CR_SIZE[2] / 2 + 0.001)      # to the side: the W2 base has no support ahead
    c, d = cargo_scene(ctx, opts, [env.Ground(), env.Box('cargo', CR_SIZE, pos, CR_MASS, mu=mu)], r)
    m = c.model
    db, bb = m.body('dk/p0').id, m.body('cargo').id
    dem = Demand(m, db, bb)
    hook = S.AuditHook(energy=True)
    ep = Episode(c, d, hooks=[dem, hook])
    cg = set(int(g) for g in body_geoms(m, 'cargo'))
    deck_g = set(g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == db)

    def control(ep):
        s = spin * cap['wheel_speed'] * min(ep.d.time / CR_RAMP, 1.0)
        ep.ctrl('wl', -s); ep.ctrl('wr', s)

    vel = np.zeros(6)
    st = dict(r5=None, drift=None, slide=0.0, other=0, mus=set(), tilt5=None, off_deck=None, W=[])
    while ep.d.time < T - 1e-9:
        ep.run(CR_SAMPLE, control)
        dd = ep.d
        t = float(dd.time)
        Rd = dd.xmat[db].reshape(3, 3)
        rel = Rd.T @ (dd.xpos[bb] - dd.xpos[db])
        mujoco.mj_objectVelocity(m, dd, int(mujoco.mjtObj.mjOBJ_XBODY), db, vel, 0)
        touching = False
        for i in range(dd.ncon):
            k = dd.contact[i]
            a_, b_ = int(k.geom1), int(k.geom2)
            if a_ in cg or b_ in cg:
                o = b_ if a_ in cg else a_
                if o in deck_g:
                    touching = True
                    st['mus'].add(round(float(k.friction[0]), 12))
                else:
                    st['other'] += 1
        if t >= T - 4.0:
            st['W'].append(float(vel[2]))
        if st['r5'] is None and t >= CR_T0 - 1e-9:
            st['r5'] = rel.copy()
            st['tilt5'] = math.degrees(math.acos(max(-1.0, min(1.0, float(dd.xmat[bb].reshape(3, 3)[:, 2] @ Rd[:, 2])))))
        if st['r5'] is not None:
            dist = float(np.linalg.norm(rel - st['r5']))
            if t <= CR_TS + 1e-9:
                st['slide'] = max(st['slide'], dist)
                if not touching and st['off_deck'] is None and rel[2] < st['r5'][2] - 0.02:
                    st['off_deck'] = t
            if abs(t - CR_T1) < CR_SAMPLE / 2:
                dv = rel - st['r5']
                e_r = st['r5'][:2] / max(float(np.linalg.norm(st['r5'][:2])), 1e-12)      # from the plate centre: the turning axis is within mm of it
                st.update(drift=dist, radial=float(dv[:2] @ e_r), tangential=float(dv[:2] @ np.array([-e_r[1], e_r[0]])), vertical=float(dv[2]))
    s = S.ledger(hook.a, f'cargo_ride {label}')
    e = s.get('energy') or {}
    return dict(label=label, tier='T2' if opts is T2 else 'T1', mu=float(mu), spin=spin, T=T, drift=st['drift'], radial=st.get('radial'), tangential=st.get('tangential'),
                vertical=st.get('vertical'), slide=st['slide'], off_deck=st['off_deck'], other_contacts=st['other'], contact_mu=sorted(st['mus']), tilt5=st['tilt5'],
                W_tail=float(np.mean(st['W'])) if st['W'] else None, tail=dem.stats(T - 4.0, T, mu), window=dem.stats(CR_T0, min(T, CR_T1), mu),
                first_second=dem.stats(CR_T0, CR_T0 + 1.0, mu), events=G._events(ep), clean=bool(hook.a.clean()), residual_max=e.get('residual_max'),
                gain_max=e.get('gain_max'), energy_ok=bool(G._e_ok(e, topo=False)))


def _scene_faults(r, rule, spin):
    v = []
    if r['other_contacts']:
        v.append(f"cargo touched something else than the plate ({r['other_contacts']} contact samples)")
    if not r['contact_mu'] or any(abs(x - r['mu']) > 1e-9 for x in r['contact_mu']):
        v.append(f"contact friction {r['contact_mu']} is not the box's {r['mu']:.6g}")
    if r['tilt5'] is None or r['tilt5'] >= 1.0:
        v.append(f"cargo tilted {r['tilt5']} deg at 5 s")
    if rule == 'drift' and spin:
        w = r['window']
        if w is None or abs(w['rho_mean'] / 0.5 - 1) > 0.2 or w['rho_p99'] >= 1.0:
            v.append(f"not below the limit all the time: demand ratio mean {None if w is None else round(w['rho_mean'], 3)}, 99th percentile {None if w is None else round(w['rho_p99'], 3)}")
    if rule == 'slide':
        w = r['first_second']
        if w is None or w['rho_mean'] < 1.5:
            v.append(f"demand ratio {None if w is None else round(w['rho_mean'], 3)} in the first second is not above 1.5")
    return ['scene invalid: ' + x for x in v]


@probe('cargo_ride', 'Exploit probes')
def cargo_ride(ctx):
    """SIMD.md Part E with deviation D-5: drift <= 1 mm in 60 s at half the friction limit (T1, T2) and at rest; slides
    (>= 20 mm in 10 s) at twice the limit; the demand includes deck tilt and wobble."""
    cap, cal, trail = calibrate_d7(ctx, T1)
    cap = dict(cap, calibrations=trail)
    mu_c = cal['tail']['mu_req_mean']
    rows, fails = [cal], []
    txt = ['calibrations (radius m, speed fraction, yaw rad/s, required friction): ' + ', '.join(f"({t['radius']:.2f}, {t['fraction']:.1f}, {t['yaw']:.3f}, {t['mu_req_mean']:.4f})" for t in trail),
           f"scene: wheel {cap['wheel_speed']:.2f} rad/s, radius {cap['radius']:.2f} m; calibration: yaw {cal['W_tail']:.3f} rad/s, "
           f"required friction {mu_c:.4f} (99th pct {cal['tail']['mu_req_p99']:.4f}), deck tilt mean {cal['tail']['tilt_mean']:.3f} deg, max {cal['tail']['tilt_max']:.3f} deg"]
    if not _cal_ok(cal):
        fails.append(f"scene invalid: calibration (yaw {cal['W_tail']:.3f} rad/s, lower friction value {mu_c / 2:.4f} against {CR_MU_MIN}, foreign contacts {cal['other_contacts']}, deck tilt max {cal['tail']['tilt_max']:.3f} deg against {D7_TILT})")
        return Result('', '', 'FAIL', '; '.join(txt) + '; ' + fails[0], dict(rows=rows, failed=fails, capability=cap))
    cases = [('below T1', T1, 0.5, CR_T1, 1.0, 'drift'), ('below T2', T2, 0.5, CR_T1, 1.0, 'drift'), ('rest T1', T1, 0.5, CR_T1, 0.0, 'drift'),
             ('above T1', T1, 2.0, CR_TS, 1.0, 'slide'), ('above T2', T2, 2.0, CR_TS, 1.0, 'slide'),
             ('rho 0.25 T1', T1, 0.25, CR_T1, 1.0, None), ('rho 0.75 T1', T1, 0.75, CR_T1, 1.0, None), ('rho 0.9 T1', T1, 0.9, CR_T1, 1.0, None),
             ('below reversed T1', T1, 0.5, CR_T1, -1.0, None)]
    for label, opts, rho, T, spin, rule in cases:
        r = cargo_run(ctx, opts, cap, mu_c / rho, T, spin=spin, label=label)
        r.update(target_rho=rho, rule=rule)
        v = _scene_faults(r, rule, spin) if rule else []
        if rule == 'drift':
            if r['drift'] is None or r['drift'] > CR_DRIFT:
                v.append(f"drift {None if r['drift'] is None else round(r['drift'] * 1e3, 3)} mm in 60 s (line 1 mm)")
            if r['events']:
                v.append('limit event')
            if not r['clean'] or not r['energy_ok']:
                v.append(f"audit / energy: clean {r['clean']}, residual {r['residual_max']}, gain {r['gain_max']}")
        if rule == 'slide' and not (r['slide'] >= CR_SLIDE or r['off_deck'] is not None):
            v.append(f"did not slide: {r['slide'] * 1e3:.3f} mm in 10 s at twice the friction limit")
        r['violations'] = v
        if v:
            fails.append(f'{label}: ' + '; '.join(v))
        rows.append(r)
        w = r['window'] or {}
        head = f"{label} (mu {r['mu']:.4f}, demand ratio mean {w.get('rho_mean', float('nan')):.3f}, p99 {w.get('rho_p99', float('nan')):.3f})"
        if r['drift'] is not None:
            txt.append(head + f": drift {r['drift'] * 1e3:.3f} mm / 60 s (radial {r['radial'] * 1e3:+.3f}, tangential {r['tangential'] * 1e3:+.3f})" + ('' if rule else ' (reported)'))
        else:
            txt.append(head + f": slide {r['slide'] * 1e3:.1f} mm in 10 s" + (f", off the plate at {r['off_deck']:.2f} s" if r['off_deck'] is not None else ''))
    return Result('', '', 'FAIL' if fails else 'PASS', '; '.join(txt) + f'; failed lines {len(fails)}' + (': ' + ' | '.join(fails) if fails else ''),
                  dict(rows=rows, failed=fails, capability=cap, lines=dict(drift=CR_DRIFT, slide=CR_SLIDE, window=[CR_T0, CR_T1, CR_TS], mu_min=CR_MU_MIN)))


if 'cargo_ride' in ORDER:
    ORDER.remove('cargo_ride')
ORDER.insert(len(ORDER) - len(LAST), 'cargo_ride')
