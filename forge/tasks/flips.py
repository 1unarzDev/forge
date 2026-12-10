"""Embodiment flips in simulation: one parameter swept across a flip for two bodies with forge.validate.finder
(coarse grid over the whole range, bisection, edge verification, contiguity check), against the analytic rule
evaluated on catalogue v1 (forge.analytic.mech / params under FORGE_CATALOG=v1) on the simulated body's own mass
and centre of mass.

'Preferred body' at a parameter value = the cheapest body that succeeds there (fewest modules, then least mass);
the time to the settled read is recorded for every passing point.  Every sweep stays outside the sealed H2a / H2b
regions: splits.instance raises if a bisection point were to enter one."""
from __future__ import annotations
import math
import numpy as np
from forge.analytic import mech, params
from forge.validate.finder import find_threshold
from . import registry, bodies
from .core import ctx, evaluate
from .splits import instance

G = 9.81


def _pred(fid, body, make_params, subtype=None, controller='default', tier=None, **kw):
    fam = registry.get(fid)

    def pred(x):
        from .run import mem_wait
        mem_wait()
        inst = instance(fid, make_params(x), subtype)
        task = fam.build(inst, body, tier=tier, **kw)
        o = evaluate(task, fam.controllers[controller])
        g1 = next(g for g in o['guards'] if g['name'] == 'G1_operability')
        # a threshold search needs a yes or a no at every point, so an INVALID episode (D0092) cannot be left out of it: it
        # reads "not operated" for the search, is marked in the point's info, and _sweep lists it (`invalid`) so that a
        # threshold bracketed by an invalid point is not quoted
        return bool(o['success']), dict(reason=o['reason'], t=round(o['t_read'], 2), wall=round(o['wall_s'], 1), detail=o['detail'],
                                        pitch=round(g1['stats'].get('pitch_deg', 0.0), 1), notes=o['notes'],
                                        status=o.get('status', 'pass' if o['success'] else 'fail'), invalid=list(o.get('invalid') or []))
    return pred


def invalid_points(info):
    """{x: reasons} of the sweep points whose episode was INVALID (D0092)."""
    return {x: i['invalid'] for x, i in info.items() if i.get('status') == 'invalid'}


def _com(body):
    """(mass, x of the centre of mass relative to the core, z above the floor) of a body at rest pose."""
    import mujoco
    from .common import _scratch, robot
    rb = robot(body)
    c, d = _scratch(rb['morph'])
    b = c.model.body('core/p0').id
    root = int(c.model.body_rootid[b])
    com = d.subtree_com[root]
    return float(c.model.body_subtreemass[root]), float(com[0] - d.xpos[b][0]), float(com[2] - 1.0 + rb['z'])


def _sweep(name, fid, param, unit, lo, hi, direction, specs, rule, grid=6, tol=None, log=False, note='', **kw):
    """specs: [(body, make_params, analytic threshold or None, extra kwargs)]."""
    C = ctx()
    rows = []
    for body, mk, ana, extra in specs:
        th = find_threshold(_pred(fid, body, mk, **{**kw, **extra}), lo, hi, name=f'{name}:{body}', grid=grid, tol=tol,
                            direction=direction, verify=1, log=log)
        r = th.row()
        times = {x: th.info[x]['t'] for x, ok in th.points if ok}
        rows.append(dict(body=body, modules=bodies.n_modules(body, C.cat), mass=round(bodies.mass(body, C.cat), 2), sim=r,
                         analytic=ana, time_s=times, wall_s=round(sum(i['wall'] for i in th.info.values()), 1),
                         reasons={x: th.info[x]['reason'] for x, ok in th.points if not ok}, invalid=invalid_points(th.info)))
        if rows[-1]['invalid']:
            print(f'  {name} {body}: {len(rows[-1]["invalid"])} INVALID point(s) at {sorted(rows[-1]["invalid"])}: the threshold is not quotable', flush=True)
        print(f'  {name} {body}: sim threshold {r["value"]} {unit} bracket {r["bracket"]} dir {r["direction"]} flags {r["flags"]} '
              f'analytic {ana} ({r["n_eval"]} episodes, {rows[-1]["wall_s"]} s wall)', flush=True)
    return dict(name=name, family=fid, parameter=param, unit=unit, range=(lo, hi), passing_side=direction, rule=rule, bodies=rows,
                note=note, catalog=params.CATALOG_VERSION, quotable=quotable(dict(bodies=rows)))


def quotable(res):
    """False when any point of any body of the sweep was an INVALID episode (D0092): its thresholds and its flip are then
    not quoted and feed no count.  Sweeps stored before `invalid` existed have no such point on record and read True."""
    return not any(b.get('invalid') for b in res['bodies'])


def summary(results):
    """Counts over sweeps: thresholds found and embodiment flips (the cheapest passing body changes along the sweep), over
    the QUOTABLE sweeps only; the sweeps left out are counted and named, never dropped silently."""
    out = dict(sweeps=len(results), quotable=0, left_out=[], thresholds=0, flips=0)
    for res in results:
        if not quotable(res):
            out['left_out'].append(dict(name=res['name'], bodies={b['body']: sorted(b['invalid']) for b in res['bodies'] if b.get('invalid')}))
            continue
        out['quotable'] += 1
        out['thresholds'] += sum(b['sim']['value'] is not None for b in res['bodies'])
        out['flips'] += len({b for _, b in preferred(res) if b is not None}) > 1
    out['n_left_out'] = len(out['left_out'])
    return out


# ----------------------------------------------------------------------------------------------- the sweeps
def flip_f3():
    """F3: object mass at mu_o 0.4 over 1 m. B2c + blade (cheaper) against B4 + blade: traction line."""
    mu_o, P = 0.4, params.P3
    ana = {}
    for b in ('B2c+blade', 'B4+blade'):
        m, x, _ = _com(b)
        share = 1.0
        if b.startswith('B2c'):                       # weight on the drive axle: caster at the pack's rear face
            share = 1.0 - (-x) / 0.24
        ana[b] = round(mech.push_mass(mech.traction(m * share, P.MU_TRACTION, P), mu_o, P), 2)
    mk = lambda M: dict(M=float(M), mu_o=mu_o, D=1.0, size=0.3)
    return _sweep('F3_mass', 'F3', 'object mass M at mu_o 0.4, D 1 m', 'kg', 2.0, 11.0, 'below',
                  [(b, mk, ana[b], {}) for b in ('B2c+blade', 'B4+blade')],
                  'push_mass(traction(m on the driven wheels, mu 0.9), mu_o): M <= mu_w m_drive / mu_o', tol=0.25,
                  note='range stops at 11 kg: mu_o M g = 45-60 N is the sealed H2a band (B4 line at 52 N)')


def flip_f11():
    """F11: object friction for a 2 kg, w 0.2, H 0.6 box. Blade on a short mast (cheaper, lighter) against a tall mast."""
    w, H = 0.2, 0.6
    mk = lambda mu: dict(M=2.0, w=w, H=H, mu_o=float(mu), landing=500.0)
    out = []
    for b, hc in (('B4+loblade', 0.30), ('B4+hiblade', 0.50)):
        h = hc - 0.075                                 # bottom edge of the blade: where a flat pusher really pushes
        t0 = w / (2 * hc)                              # T0 flip 1 at the blade centre
        # with friction mu at the pusher too: tip iff w (1 - mu^2) <= 2 mu h
        mu_f = (-2 * h + math.sqrt(4 * h * h + 4 * w * w)) / (2 * w)
        out.append((b, mk, dict(T0_rule_blade_centre=round(t0, 3), T0_rule_bottom_edge=round(w / (2 * h), 3),
                                with_pusher_friction=round(mu_f, 3)), {}))
    return _sweep('F11_mu', 'F11', 'object friction mu_o (2 kg, w 0.2, H 0.6)', '-', 0.16, 0.88, 'above', out,
                  'T0: mu_o >= w / (2 h_push); with Coulomb friction at the pusher contact: w (1 - mu^2) <= 2 mu h', tol=0.02, tier='T2')


def flip_f8():
    """F8: wall height with the target 0.6 m behind the wall (at 1.0 m the 1-beam mast sees the floor patch beyond the 60 deg incidence limit of the sense model at any wall height). 1-beam mast (cheaper) against 2-beam mast."""
    from .f08_viewpoint import MAST1, MAST2, X1, THICK
    x2 = 0.6
    mk = lambda Hw: dict(Hw=float(Hw), ht=0.0, x2=x2)
    specs = []
    for b, n in ((MAST1, 1), (MAST2, 2)):
        z_lens = ctx().rest_z(bodies.morph(b, ctx().cat)) + 0.05 + 0.4 * n + 0.05      # first bend joint's axis: the camera lies level from here
        x_lens = 0.05 + 0.10 + 0.06                                                    # lens ahead of the mast when level
        x1 = X1 - x_lens + THICK                                                       # lens to the wall's FAR top edge
        specs.append((b, mk, round((z_lens) / (1 + max(x1, 0.0) / x2), 3), {}))
    return _sweep('F8_wall', 'F8', 'wall height Hw (target on the floor 0.6 m behind)', 'm', 0.30, 1.20, 'below', specs,
                  'sight line over the far top edge of the wall: Hw <= z_lens / (1 + x1 / x2) (T0 flip 1 without its 0.05 m margin)', tol=0.01)


def flip_f13():
    """F13 (D0021 kill test): payload at a fixed 12 mm sill. B2c (cheaper) against B4."""
    P = params.P3
    sill = 0.012
    mk = lambda m: dict(D=3.0, payload=float(m), payload_z=0.05, sill=sill, mu=0.9)
    m0, x0, _ = _com('B2c')
    xc = 0.24                                           # caster contact behind the drive axle [m]
    lim = None
    for mp in np.arange(0.0, 10.01, 0.05):
        f = (m0 * (-x0) + mp * 0.05) / ((m0 + mp) * xc)
        if float(mech.step_2wd(P.WHEEL_R, P.MU_TRACTION, f, P.CASTER_R)) < sill:
            lim = round(float(mp), 2)
            break
    return _sweep('F13_payload', 'F13', 'payload on the deck at a 12 mm sill (D 3 m)', 'kg', 0.01, 10.0, 'below',
                  [('B2c', mk, lim, {}), ('B4', mk, None, {})],
                  'mech.step_2wd(r, mu, caster share f, caster radius) >= sill; the 4WD rule keeps > 25 mm over the whole range', tol=0.3,
                  note='sill 12 mm: 15-22 mm is the sealed H2a band; payload above 10.5 kg is H2b')


def flip_f5():
    """F5: step height on a mu 0.5 floor at crawl. B4 (wheels) against BT (tracks)."""
    P = params.P3
    mu = 0.5
    mk = lambda h: dict(h=float(h), mu=mu)
    m4, x4, z4 = _com('B4')
    h4 = float(mech.step_4wd(P.WHEEL_R, min(P.MU_TRACTION, mu), P.W4_BASE, x4 + P.W4_BASE, z4))
    mt, xt, zt = _com('BT')
    ht = float(mech.step_track(xt + 0.15, zt, min(P.MU_TRACK, mu), P.TRACK_NOSE))
    band = lambda h, k: dict(rule=round(h, 4), crawl_band=[round(h * mech.STEP_CRAWL[k][0], 4), round(h * mech.STEP_CRAWL[k][2], 4)])
    return _sweep('F5_step_mu05', 'F5', 'step height at floor mu 0.5, crawl 0.02 m/s, contact_tc 0.008 s', 'm', 0.004, 0.027, 'below',
                  [('B4', mk, band(h4, 'wheel'), {}), ('BT', mk, band(ht, 'track'), {})],
                  'mech.step_4wd / mech.step_track on the simulated CoM, times the A2 crawl band (mech.STEP_CRAWL)', subtype='step_up',
                  tol=0.0015, note='range stops at 27 mm: 28-40 mm is the sealed H2a band; one contact time constant only (0.008 s), '
                                   'D0023 asks for the band 0.02-0.002 s')


def flip_f1():
    """F1: payload mass, shelf 0.45 m. Arm on the rear hub of a B4, without and with a ballast hub."""
    from .f01_shelf import ARM
    mk = lambda m: dict(h=0.45, d=0.08, m=float(m), width=0.05, shelf_limit=200.0, mu=0.5)
    return _sweep('F1_mass', 'F1', 'object mass (shelf 0.45 m, recess 0.08 m)', 'kg', 0.2, 1.45, 'below',
                  [('B4+' + ARM, mk, None, {}), ('B4+bal+' + ARM, mk, None, {})],
                  'no closed-form rule evaluated: the binding limit is found by the sweep (tip-over, wrist J-L, grip)', tol=0.08,
                  note='range stops at 1.45 kg: 1.5-2.2 kg is the sealed H2a band')


FLIPS = dict(F8=flip_f8, F3=flip_f3, F11=flip_f11, F13=flip_f13, F5=flip_f5, F1=flip_f1)


def preferred(res):
    """[(x, cheapest passing body or None)] over the union of the evaluated points of all bodies of one sweep.
    [] for a sweep that is not quotable (an INVALID point, D0092): there "not operated" is a placeholder, not a result."""
    if not quotable(res):
        return []
    xs = sorted({x for b in res['bodies'] for x, _ in b['sim']['points']})
    out = []
    for x in xs:
        ok = []
        for b in res['bodies']:
            th, d = b['sim']['value'], b['sim']['direction']
            passes = dict(b['sim']['points']).get(x)
            if passes is None:                         # not evaluated at x: use the bracket
                if d == 'all':
                    passes = True
                elif d == 'none' or th is None:
                    passes = False
                else:
                    passes = x <= b['sim']['bracket'][0] if d == 'below' else x >= b['sim']['bracket'][0]
            if passes:
                ok.append((b['modules'], b['mass'], b['body']))
        out.append((x, min(ok)[2] if ok else None))
    return out
