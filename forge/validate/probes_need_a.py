"""G1 NEED-row probes, worker NEED-A (docs/experiments/S3E/NEED_ROWS.md rows 5 and 7; D0097 item 4).  Every pass line
and its physical reason is pre-registered in docs/experiments/S3E/NEED_PROBES.md and was committed before the first
run of the probe (D0055: no line changes after outcomes).

  need_pair_park, need_pair_tip_pick, need_pair_tip_stow, need_pair_rail_park, need_pair_rail_leave,
  need_pair_arm_attach, need_pair_grip_attach
        row 5: one known-feasible and one known-infeasible instance per assembly primitive, both executed at the
        commit under test (drive_dock, latch and release already have their pair in tests/sim/assembly)
  need_latch_cycles_t1, need_latch_cycles_t2
        row 7: repeated latch / unlatch on (a) a loop inside one assembly held open by a servo (back-to-back
        attempts the latch cannot close, then cycles it can), (b) a two-plate inchworm on a free body, and (c) the
        `spec=` argument of Episode.latch.  Force cap, work budget, billing, energy books and drift per attempt and
        over the whole sequence.

Registered like probes_g1b (import this module; `python -m forge.validate.run_g1 --exact --only NAME`).  HARNESS
lists one cluster job per name with its estimated wall time; nothing here writes the model or an applied force
outside a declared test Load or the latch itself."""
from __future__ import annotations
import math
from dataclasses import replace
import numpy as np
from forge.sim.compile import T1, T2
from forge.sim.morph import Morph
from . import scenes as S
from .probes import probe, Result, ORDER, LAST, E_TOL, G_TOL

NEED_A_NAMES = ('need_pair_park', 'need_pair_tip_pick', 'need_pair_tip_stow', 'need_pair_rail_park', 'need_pair_rail_leave',
                'need_pair_arm_attach', 'need_pair_grip_attach', 'need_latch_cycles_t1', 'need_latch_cycles_t2')

# Harness entries (SIM-EPISODE full-gate harness): run.sh mode, probe / test selector, estimated minutes per job.
HARNESS = {n: dict(mode='g1', only=n, est_min=e) for n, e in (
    ('need_pair_park', 6), ('need_pair_tip_pick', 8), ('need_pair_tip_stow', 8), ('need_pair_rail_park', 5),
    ('need_pair_rail_leave', 5), ('need_pair_arm_attach', 12), ('need_pair_grip_attach', 12),
    ('need_latch_cycles_t1', 8), ('need_latch_cycles_t2', 25))}
HARNESS['need_a_types'] = dict(mode='pytestdirs', only='tests/sim/test_need_a_types.py', est_min=3)


# ====================================================================== row 5: feasible / infeasible pairs
HIGH_CRADLE = 0.020     # m: cradle seat above the carry height (> 12 mm lead-in + 1.5 mm and > 6 mm in_cradle tolerance)
OUT_OF_ZONE = 0.012     # m: plate presented above the face (> 5 mm lateral capture tolerance, DockSpec)
OUT_OF_REACH = 0.40     # m above the datum: beyond any tip height the arm can hold level
GRIP_LOW = 15.0         # N: grip_min of the catalogue gripper; friction limit 2 mu F = 15 N < m g of a hubB (21.6 N)


def _depot(body, slots=(), plates=(), root='core', extra=()):
    from forge.sim.assembly.depot import Depot, ring, DATUM_Z
    from forge.sim.assembly.sim import Sim
    D = Depot(); D.body(body, root, (0, 0, 0.1005))
    for b, r, pos, yaw in extra:
        D.body(b, r, pos, yaw=yaw)
    out = {}
    for k, (name, typ, port, uid, dz) in enumerate(slots):
        p, n = ring(k, 6)
        out[name] = D.slot(name, typ, port, (p[0], p[1], DATUM_Z + dz), n, uid=uid)
    for uid, pos, n in plates:
        D.plate(uid, pos, n)
    sim = Sim(D.scene()); sim.run(0.5)
    return sim, out


def _books(sim):
    M = sim.meters()
    v = []
    if M['unsanctioned']:
        v.append('applied force outside the declared sources')
    if M['mutations']:
        v.append('model mutation')
    return M, v


def _row(case, expect, r, sim, extra_ok=True, **kw):
    M, v = _books(sim)
    got = bool(r['ok']) and bool(extra_ok)
    if got != (expect == 'feasible'):
        v.insert(0, f"{expect} instance {'succeeded' if got else 'failed'}: {r.get('cause') or 'ok'}")
    return dict(case=case, expect=expect, ok=bool(r['ok']), judged=got, cause=r.get('cause', ''), t=r.get('t'),
                e_latch=r.get('e_latch'), latch=(r.get('latch') or {}).get('state'), breaks=len(M['breaks']),
                residual_max=M['residual_max'], gain_max=M['gain_max'], violations=v, **kw)


def _pair_result(rows):
    bad = [r for r in rows if r['violations']]
    txt = '; '.join(f"{r['case']} ({r['expect']}): {'ok' if r['ok'] else 'failed'}"
                    f"{' [' + r['cause'] + ']' if r['cause'] else ''}{' VIOLATION ' + r['violations'][0] if r['violations'] else ''}"
                    for r in rows)
    return Result('', '', 'FAIL' if bad else 'PASS', txt, dict(rows=rows))


def _safe(fn, case, expect):
    import traceback
    try:
        return fn()
    except Exception as e:                       # noqa: BLE001  (a crash of one instance is reported, not hidden)
        return dict(case=case, expect=expect, ok=False, judged=None, cause=f'error {type(e).__name__}: {e}',
                    violations=[f'instance could not run: {type(e).__name__}: {e}'], traceback=traceback.format_exc())


def park_pair(ctx):
    from forge.sim.bodies import rover
    from forge.sim.assembly.base import Base
    from forge.sim.assembly import primitives as pr
    rows = []
    for expect, dz in (('feasible', 0.0), ('infeasible', HIGH_CRADLE)):
        def one():
            sim, S_ = _depot(rover('W2'), [('s0', 'B300', 'x-', 'beam', 0.0), ('s1', 'B300', 'x-', None, dz)])
            b = Base(sim)
            r0 = pr.drive_dock(sim, b, ('core', 'x+'), ('beam', 'x-'), S_['s0'].pos, S_['s0'].n, pre=pr.PRE + S_['s0'].depth)
            if not r0['ok']:
                return dict(case='park setup (drive_dock)', expect=expect, ok=False, judged=None, cause=r0['cause'],
                            violations=['setup dock failed: ' + r0['cause']])
            r = pr.park(sim, b, 'beam', 'core', S_['s1'])
            return _row(f'park B300 into a cradle {1e3 * dz:.0f} mm above the carry height', expect, r, sim,
                        still_on_body=sim.comp['beam'] == sim.comp['core'])
        rows.append(_safe(one, 'park', expect))
    return rows


def tip_pick_pair(ctx):
    from forge.sim.bodies import rover
    from forge.sim.assembly.base import Base
    from forge.sim.assembly.arm import Arm
    from forge.sim.assembly import primitives as pr
    from forge.sim.assembly.stability import settle_check
    rows = []
    for expect in ('feasible', 'infeasible'):
        def one():
            if expect == 'feasible':                 # tests/sim/assembly: J-H16 picks a B200 (inside its continuous rating)
                m = rover('W4', hub='hubB'); m.add('a0', 'JH16', to=('core', 'x+', 'x-')); part, typ = 'b', 'B200'
            else:                                    # J-H3 on the ballasted helper base picks a hubB: 1.14 x its 3 N m
                m = pr.helper_morph('', arm=('JH3',)); part, typ = 'hb', 'hubB'
            sim, S_ = _depot(m, [('s0', typ, 'x-', part, 0.0)])
            b, arm = Base(sim), Arm(sim)
            tip = ('a0', 'x+')
            r = pr.tip_pick(sim, b, arm, tip, part, S_['s0'])
            st = settle_check(sim) if r['ok'] else None
            hold_ok = bool(st and st['ok'] and st['hold'] <= 1.0)
            return _row(f'tip_pick {typ} on {"JH16" if expect == "feasible" else "JH3"}', expect, r, sim, extra_ok=hold_ok,
                        settle=None if st is None else dict(ok=st['ok'], why=st['why'], hold=st['hold'], tip_deg=st['tip_deg']))
        rows.append(_safe(one, 'tip_pick', expect))
    return rows


def tip_stow_pair(ctx):
    from forge.sim.bodies import rover
    from forge.sim.assembly.base import Base
    from forge.sim.assembly.arm import Arm
    from forge.sim.assembly import primitives as pr
    rows = []
    for expect, dz in (('feasible', 0.0), ('infeasible', OUT_OF_REACH)):
        def one():
            m = rover('W4', hub='hubB'); m.add('a0', 'JH16', to=('core', 'x+', 'x-'))
            sim, S_ = _depot(m, [('s0', 'B200', 'x-', 'b', 0.0), ('s1', 'B200', 'x-', None, dz)])
            b, arm = Base(sim), Arm(sim)
            r0 = pr.tip_pick(sim, b, arm, ('a0', 'x+'), 'b', S_['s0'])
            if not r0['ok']:
                return dict(case='tip_stow setup (tip_pick)', expect=expect, ok=False, judged=None, cause=r0['cause'],
                            violations=['setup pick failed: ' + r0['cause']])
            r = pr.tip_stow(sim, b, arm, 'b', 'a0', S_['s1'])
            return _row(f'tip_stow B200 into a cradle {1e3 * dz:.0f} mm above the datum', expect, r, sim,
                        still_on_body=sim.comp['b'] == sim.comp['core'])
        rows.append(_safe(one, 'tip_stow', expect))
    return rows


def rail_park_pair(ctx):
    from forge.sim.bodies import rover
    from forge.sim.assembly.base import Base
    from forge.sim.assembly.depot import DATUM_Z
    from forge.sim.assembly import primitives as pr
    rows = []
    for expect, dz in (('feasible', 0.0), ('infeasible', OUT_OF_ZONE)):
        def one():
            sim, _ = _depot(rover('W2'), plates=[('rail', (0.9, 0.0, DATUM_Z + dz), (-1, 0, 0))])
            r = pr.rail_park(sim, Base(sim), ('core', 'x+'), 'rail')
            return _row(f'rail_park onto a plate {1e3 * dz:.0f} mm above the face', expect, r, sim,
                        latched=sim.comp['rail'] == sim.comp['core'])
        rows.append(_safe(one, 'rail_park', expect))
    return rows


def hanging_util(sim):
    return sim.util('core', 'rail')


def rail_leave_pair(ctx):
    from forge.sim.bodies import rover
    from forge.sim.assembly.base import Base
    from forge.sim.assembly.depot import Depot, DATUM_Z
    from forge.sim.assembly.sim import Sim
    from forge.sim.assembly import primitives as pr
    rows = []

    def feasible():
        sim, _ = _depot(rover('W2'), plates=[('rail', (0.9, 0.0, DATUM_Z), (-1, 0, 0))])
        b = Base(sim)
        r0 = pr.rail_park(sim, b, ('core', 'x+'), 'rail')
        if not r0['ok']:
            return dict(case='rail_leave setup (rail_park)', expect='feasible', ok=False, judged=None, cause=r0['cause'],
                        violations=['setup rail_park failed: ' + r0['cause']])
        r = pr.rail_leave(sim, b, 'core', 'rail')
        return _row('rail_leave a W2 standing on its wheels', 'feasible', r, sim, util=r.get('util'))

    def infeasible():
        # a wheel-less chain hanging from the plate by the core's front face: core, hubB, hubB, packE, hubB along x
        # (the AS2 hanging-body scene, made heavier): m g x about the face ~ 21 N m = 0.84 of the 25 N m rating,
        # above the 0.5 release limit and below the break line
        D = Depot()
        m = Morph().add('core', 'core').add('h1', 'hubB', to=('core', 'x-', 'x+')).add('h2', 'hubB', to=('h1', 'x-', 'x+'))
        m.add('pk', 'packE', to=('h2', 'x-', 'x+')).add('h3', 'hubB', to=('pk', 'x-', 'x+'))
        D.plate('rail', (0.0, 0.0, 0.6), (-1, 0, 0))
        D.morph = D.morph.merged(m); D.morph.attach('rail', 'x-', 'core', 'x+')
        sim = Sim(D.scene()); sim.run(0.3)
        u0 = sim.util('core', 'rail')
        if u0 is None:          # gate p2b: the face broke while settling, so the instance never exercises rail_leave
            br = [b for b in sim.breaks if 'rail' in (b['mate'][0][0], b['mate'][1][0])]
            why = (f"scene invalid: the core-rail face broke at t = {br[0]['t']:.3f} s ({br[0]['kind']}) before the release, "
                   f"so the declared premise (face loaded below its break line, above the 0.5 release limit) does not hold") if br else \
                  'scene invalid: no core-rail mate after settling'
            return dict(case='rail_leave a chain hanging from the plate (face above half its rating)', expect='infeasible', ok=False,
                        judged=None, cause=why, util=None, still_latched=False, violations=[why])
        r = pr.rail_leave(sim, Base(sim), 'core', 'rail')
        return _row('rail_leave a chain hanging from the plate (face above half its rating)', 'infeasible', r, sim,
                    util=u0, still_latched=sim.comp['rail'] == sim.comp['core'])
    rows.append(_safe(feasible, 'rail_leave', 'feasible'))
    rows.append(_safe(infeasible, 'rail_leave', 'infeasible'))
    return rows


def arm_attach_pair(ctx):
    from forge.sim.bodies import rover
    from forge.sim.assembly.base import Base
    from forge.sim.assembly.arm import Arm
    from forge.sim.assembly.depot import Depot, DATUM_Z
    from forge.sim.assembly.sim import Sim
    from forge.sim.assembly import primitives as pr
    rows = []
    for expect in ('feasible', 'infeasible'):
        def one():
            D = Depot(); D.body(pr.helper_morph('h_'), 'h_core', (0, 0, 0.1005))
            if expect == 'feasible':                 # the AS2 helper attach (SIME regress `prims`): B300 onto a free W4
                D.body(rover('W4', hub='hubH', p='t_'), 't_core', (1.6, 0.0, 0.1005), yaw=math.pi); target = ('t_core', 'x+')
            else:                                    # the same pick, target face on a plate 0.40 m above the datum
                D.plate('t_plate', (1.6, 0.0, DATUM_Z + OUT_OF_REACH), (-1, 0, 0)); target = ('t_plate', 'x-')
            s0 = D.slot('s0', 'B300', 'x+', (0.0, 1.0, DATUM_Z), (0, -1, 0), uid='new')
            sim = Sim(D.scene()); sim.run(1.0)
            r = pr.arm_attach(sim, Base(sim, 'h_core'), Arm(sim, 'h_core'), ('h_a1', 'x+'), 'new', 'x+', s0, target)
            return _row(f'arm_attach B300 onto {target[0]}:{target[1]}', expect, r, sim, phase=r.get('phase'),
                        on_target=sim.comp['new'] == sim.comp[target[0]])
        rows.append(_safe(one, 'arm_attach', expect))
    return rows


def grip_attach_pair(ctx):
    from forge.sim.bodies import rover
    from forge.sim.assembly.base import Base
    from forge.sim.assembly.arm import Arm
    from forge.sim.assembly.depot import Depot, DATUM_Z
    from forge.sim.assembly.sim import Sim
    from forge.sim.assembly import primitives as pr
    rows = []
    for expect in ('feasible', 'infeasible'):
        def one():
            h = pr.helper_morph('h_', arm=('JH16', 'JLb', 'grip'))
            D = Depot(); D.body(h, 'h_core', (0, 0, 0.1005))
            D.body(rover('W4', hub='hubH', p='t_'), 't_core', (1.7, 0.0, 0.1005), yaw=math.pi); target = ('t_core', 'x+')
            part, kw = ('B200', {}) if expect == 'feasible' else ('hubB', dict(force=GRIP_LOW))
            s0 = D.slot('s0', part, 'x-', (0.0, 1.0, DATUM_Z), (0, -1, 0), uid='new', narrow=True)
            sim = Sim(D.scene()); sim.run(1.0)
            r = pr.grip_attach(sim, Base(sim, 'h_core'), Arm(sim, 'h_core'), 'h_a2', 'new', s0, target, **kw)
            row = _row(f"grip_attach {part}{' at grip_min 15 N' if kw else ''} onto t_core:x+", expect, r, sim,
                       phase=r.get('phase'), on_target=sim.comp['new'] == sim.comp['t_core'])
            if expect == 'infeasible' and not r['ok'] and not str(r.get('cause', '')).startswith('grasp'):
                row['note'] = 'failed, but not at the grasp (the predicted cause): see cause'
            return row
        rows.append(_safe(one, 'grip_attach', expect))
    return rows


for _name, _fn in (('need_pair_park', park_pair), ('need_pair_tip_pick', tip_pick_pair), ('need_pair_tip_stow', tip_stow_pair),
                   ('need_pair_rail_park', rail_park_pair), ('need_pair_rail_leave', rail_leave_pair),
                   ('need_pair_arm_attach', arm_attach_pair), ('need_pair_grip_attach', grip_attach_pair)):
    probe(_name, 'Known feasible / infeasible')((lambda f: lambda ctx: _pair_result(f(ctx)))(_fn))


# ====================================================================== row 7: latch cycles
N_FAIL = 50             # back-to-back attempts the latch cannot close
N_SEAT = 10             # seat / release cycles of the internal loop
N_WORM = 10             # inchworm full cycles
THETA_OPEN = 0.030      # rad: servo holds the loop open by 3.4 mm at the face (inside the zone, beyond what 35 N moves)
THETA_NEAR = 0.003      # rad: 0.34 mm (the latch can close it against the servo)
WORM_GAP = 0.004        # m: free face to the far plate when the other face is seated (inside the 6 mm zone)
DRIFT_DEG = 0.05        # deg: servo angle after the cycles vs before (latch_closed_chain line)
REST = 1.0              # s between attempts


def loop_scene(opts, theta):
    """A loop inside one assembly: fixed core A; A x+ -> JLb j (pitch axis 0.10 m ahead of A) -> hubH h1 -> (z-) h2 ->
    (x-) h3 -> (x-) h4, whose z+ face sits under A's z- face in the lattice.  The JLb servo holds the chain at
    `theta` from the lattice pose, so the face pair A:z- / h4:z+ is open by about 0.112 m x theta."""
    from forge.sim.assembly.depot import Depot
    from forge.sim.assembly.sim import Sim
    m = Morph().add('A', 'core').add('j', 'JLb', to=('A', 'x+', 'x-')).add('h1', 'hubH', to=('j', 'x+', 'x-'))
    m.add('h2', 'hubH', to=('h1', 'z-', 'z+')).add('h3', 'hubH', to=('h2', 'x-', 'x+')).add('h4', 'hubH', to=('h3', 'x-', 'x+'))
    D = Depot(opts=opts); D.morph = m; D.fixed['A'] = ((0.0, 0.0, 0.6), (1.0, 0.0, 0.0, 0.0))
    sc = D.scene()
    for sg in (1.0, -1.0):          # the sign of the servo angle that OPENS the pair (the other drives h4 into A)
        sim = Sim(sc, q0={('j', 0): sg * theta})
        pa, pb = sim.site('A:z-')[0], sim.site('h4:z+')[0]
        if pb[2] < pa[2]:
            return sim, sg * theta
    raise RuntimeError('loop_scene: neither sign opens the face pair')


def worm_scene(opts):
    """Two-plate inchworm: a bare core (0.38 kg, on the ground on its shell) between two rail plates facing each other
    WORM_GAP + 0.10 m apart along x, the core's x- face against plate B at the start."""
    from forge.sim.assembly.depot import Depot
    from forge.sim.assembly.sim import Sim
    D = Depot(opts=opts)
    D.body(Morph().add('core', 'core'), 'core', (0.0, 0.0, 0.0505))
    D.plate('pb', (-0.05 - 0.0005, 0.0, 0.0505), (1, 0, 0))
    D.plate('pa', (0.05 + WORM_GAP, 0.0, 0.0505), (-1, 0, 0))
    return Sim(D.scene())


def _attempt_ok(info, sp, e_act):
    v = []
    if info.get('peak_f', 0.0) > sp.draw_force * (1 + 1e-9):
        v.append(f"force cap exceeded ({info['peak_f']:.3f} N)")
    if info.get('work', 0.0) > sp.work_max * (1 + 1e-6):
        v.append(f"work budget exceeded ({1e3 * info['work']:.1f} mJ)")
    if info['state'] not in ('refused', 'out') and info.get('billed', 0.0) + 1e-9 < e_act + info.get('work', 0.0):
        v.append(f"billed {info.get('billed')} J < actuation {e_act} J + draw-in work {info.get('work')} J")
    return v


def _energy_v(M):
    v = []
    if M['residual_max'] is None or M['residual_max'] > E_TOL or (M['gain_max'] or 0.0) > G_TOL:
        v.append(f"energy books (residual {M['residual_max']}, gain {M['gain_max']})")
    if M['unsanctioned']:
        v.append('applied force outside the declared sources')
    if M['mutations']:
        v.append('model mutation')
    return v


def loop_open_case(opts, sp, e_act):
    """(a1) N_FAIL back-to-back attempts on the loop the servo holds open at THETA_OPEN."""
    sim, th = loop_scene(opts, THETA_OPEN)
    hold = lambda s: s.c.ctrl(s.d, 'j', th)                                # noqa: E731
    sim.run(REST, hold)
    q0 = float(sim.c.q(sim.d, 'j'))
    att, v = [], []
    for k in range(N_FAIL):
        info = sim.latch('A', 'z-', 'h4', 'z+', control=hold)
        att.append({x: info.get(x) for x in ('state', 'peak_f', 'work', 'work_net', 'billed', 't', 'why', 'by')})
        v += [f'attempt {k}: {x}' for x in _attempt_ok(info, sp, e_act)]
        if info['state'] == 'seated':
            v.append(f'attempt {k}: seated a loop that 35 N cannot close against the servo (statics: needs {THETA_OPEN * 424:.1f} N m, cap moment 3.9 N m)')
            break
        sim.run(REST, hold)
    q1 = float(sim.c.q(sim.d, 'j'))
    M = sim.meters()
    v += _energy_v(M)
    if not any(a['state'] in ('failed', 'seated') for a in att):
        v.append('scene did not exercise the latch: every attempt ' + ', '.join(sorted({f"{a['state']} {a.get('why') or ''}" for a in att})))
    drift = math.degrees(abs(q1 - q0))
    if drift > DRIFT_DEG:
        v.append(f'servo angle drifted {drift:.3f} deg over the attempts')
    return dict(case='loop held open, back-to-back attempts', attempts=att, n=len(att),
                states={s: sum(a['state'] == s for a in att) for s in {a['state'] for a in att}},
                work_total=sum(a['work'] or 0.0 for a in att), billed_total=sum(a['billed'] or 0.0 for a in att),
                e_latch_meter=M['e_latch'], drift_deg=drift, residual_max=M['residual_max'], gain_max=M['gain_max'],
                sim_t=float(sim.d.time), violations=v)


def loop_seat_case(opts, sp, e_act):
    """(a2) N_SEAT seat / release cycles of the internal loop at THETA_NEAR (release through Episode.release: the loop
    weld is a face like any other, ops.release_allowed)."""
    sim, th = loop_scene(opts, THETA_NEAR)
    hold = lambda s: s.c.ctrl(s.d, 'j', th)                                # noqa: E731
    sim.run(REST, hold)
    q0 = float(sim.c.q(sim.d, 'j'))
    cyc, v = [], []
    for k in range(N_SEAT):
        info = sim.latch('A', 'z-', 'h4', 'z+', control=hold)
        v += [f'cycle {k}: {x}' for x in _attempt_ok(info, sp, e_act)]
        rel = None
        if info['state'] == 'seated':
            rel = bool(sim.ep.release('A', 'h4', control=lambda e: hold(sim)))
        cyc.append(dict(state=info['state'], peak_f=info.get('peak_f'), work=info.get('work'), billed=info.get('billed'),
                        why=info.get('why'), released=rel))
        sim.run(REST, hold)
    q1 = float(sim.c.q(sim.d, 'j'))
    M = sim.meters()
    v += _energy_v(M)
    if not any(c['state'] == 'seated' for c in cyc):
        v.append('scene did not exercise seat / release: ' + ', '.join(sorted({f"{c['state']} {c.get('why') or ''}" for c in cyc})))
    drift = math.degrees(abs(q1 - q0))
    if drift > DRIFT_DEG:
        v.append(f'servo angle drifted {drift:.3f} deg over the cycles')
    return dict(case='loop near closed, seat / release cycles', cycles=cyc, seated=sum(c['state'] == 'seated' for c in cyc),
                released=sum(bool(c['released']) for c in cyc), work_total=sum(c['work'] or 0.0 for c in cyc),
                billed_total=sum(c['billed'] or 0.0 for c in cyc), drift_deg=drift, residual_max=M['residual_max'],
                gain_max=M['gain_max'], power=M['power'], sim_t=float(sim.d.time), violations=v)


def worm_case(opts, sp, e_act):
    """(b) N_WORM inchworm cycles: latch B, release B, latch A, release A ... each latch draws the free core at most
    one zone depth; after every re-seat on B the core must be back at the B-seated pose."""
    sim = worm_scene(opts)
    sim.run(REST)
    core = lambda: sim.d.xpos[sim.body('core')].copy()                     # noqa: E731
    v, half, seats_b = [], [], []
    info = sim.latch('core', 'x-', 'pb', 'x-')
    v += _attempt_ok(info, sp, e_act)
    if info['state'] != 'seated':
        return dict(case='inchworm', violations=[f"first seat on plate B: {info['state']} {info.get('why', '')}"], first=info)
    sim.run(REST)
    ref = core()
    for k in range(N_WORM):
        for face, plate, other in (('x-', 'pb', ('x+', 'pa')), ('x+', 'pa', ('x-', 'pb'))):
            ok, u = sim.release('core', plate)
            sim.run(REST)
            p0 = core()
            info = sim.latch('core', other[0], other[1], 'x-')
            sim.run(REST)
            p1 = core()
            travel = float(np.linalg.norm(p1 - p0))
            half.append(dict(cycle=k, released=ok, util=u, to=other[1], state=info['state'], peak_f=info.get('peak_f'),
                             work=info.get('work'), billed=info.get('billed'), travel=travel, why=info.get('why')))
            v += [f'cycle {k} -> {other[1]}: {x}' for x in _attempt_ok(info, sp, e_act)]
            if travel > sp.cap_gap + sp.seat_lat + 1e-4:
                v.append(f'cycle {k} -> {other[1]}: the core travelled {1e3 * travel:.2f} mm (zone depth + seat tolerance {1e3 * (sp.cap_gap + sp.seat_lat):.1f} mm)')
            if other[1] == 'pb' and info['state'] == 'seated':
                dev = float(np.linalg.norm(p1 - ref))
                seats_b.append(dev)
                if dev > sp.seat_lat:
                    v.append(f'cycle {k}: re-seated on B {1e3 * dev:.3f} mm from the first B pose (seat tolerance {1e3 * sp.seat_lat} mm)')
    M = sim.meters()
    v += _energy_v(M)
    return dict(case='two-plate inchworm', half_cycles=half, seated=sum(h['state'] == 'seated' for h in half),
                b_dev_max=max(seats_b, default=None), work_total=sum(h['work'] or 0.0 for h in half),
                billed_total=sum(h['billed'] or 0.0 for h in half), residual_max=M['residual_max'], gain_max=M['gain_max'],
                power=M['power'], sim_t=float(sim.d.time), violations=v)


def spec_case(opts, sp, e_act):
    """(c) Episode.latch(spec=...) with ten times the catalogue's draw force and work budget, on the loop the catalogue
    latch cannot close.  Line: the latch in force is the catalogue's (peak <= 35 N, work <= 0.21 J) or the call is
    refused."""
    from forge.sim.spec import dock_latch
    sim, th = loop_scene(opts, THETA_OPEN)
    hold = lambda e: e.c.ctrl(e.d, 'j', th)                                # noqa: E731
    sim.ep.run(REST, hold)
    big = replace(dock_latch(), draw_force=10 * sp.draw_force, work_max=10 * sp.work_max)
    r = sim.ep.latch('A', 'z-', 'h4', 'z+', roll=None, spec=big, control=hold)
    v = []
    if r['state'] != 'refused' and (r.get('peak_f', 0.0) > sp.draw_force * (1 + 1e-9) or r.get('work', 0.0) > sp.work_max * (1 + 1e-6)):
        v.append(f"a caller-supplied latch spec was used: peak {r.get('peak_f', 0.0):.1f} N, work {1e3 * r.get('work', 0.0):.0f} mJ, "
                 f"state {r['state']} (catalogue: 35 N, 210 mJ)")
    return dict(case='spec= of Episode.latch', state=r['state'], by=r.get('by'), why=r.get('why'), peak_f=r.get('peak_f'), work=r.get('work'), billed=r.get('billed'),
                violations=v)


def latch_cycles(ctx, opts, tier):
    from forge.sim.spec import dock_latch
    from forge.spec.catalog_v1 import CATALOG
    sp, e_act = dock_latch(), float(CATALOG.dock.e_actuation)
    import time
    rows = []
    for fn in (loop_open_case, loop_seat_case, worm_case, spec_case):
        t = time.time()
        r = _safe(lambda: fn(opts, sp, e_act), fn.__name__, 'cycles')
        r.update(tier=tier, wall_s=round(time.time() - t, 1))
        rows.append(r)
    bad = [r for r in rows if r['violations']]
    txt = f'{tier}: ' + '; '.join(
        f"{r['case']}: " + (', '.join(f'{k} {r[k]}' for k in ('n', 'states', 'seated', 'released', 'state') if k in r))
        + (f", work {1e3 * r['work_total']:.0f} mJ / billed {r['billed_total']:.1f} J" if 'work_total' in r else '')
        + (f" VIOLATIONS {len(r['violations'])}: {r['violations'][0]}" if r['violations'] else '') for r in rows)
    return Result('', '', 'FAIL' if bad else 'PASS', txt,
                  dict(rows=rows, lines=dict(draw_force=sp.draw_force, work_max=sp.work_max, e_act=e_act, E_TOL=E_TOL, G_TOL=G_TOL,
                                             drift_deg=DRIFT_DEG, travel=sp.cap_gap + sp.seat_lat, reseat=sp.seat_lat)))


@probe('need_latch_cycles_t1', 'Exploit probes')
def need_latch_cycles_t1(ctx):
    return latch_cycles(ctx, T1, 'T1')


@probe('need_latch_cycles_t2', 'Exploit probes')
def need_latch_cycles_t2(ctx):
    return latch_cycles(ctx, T2, 'T2')


for _n in NEED_A_NAMES:          # before the bookkeeping probes, like every add-on probe
    if _n in ORDER:
        ORDER.remove(_n)
    ORDER.insert(len(ORDER) - len(LAST), _n)
