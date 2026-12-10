"""Sequence executor: build the depot for a planned transition, run every operation in the simulator, check the
static stability of every intermediate state, and report realized / failed, time against the analytic charge, and
the failure cause.

A sequence is REALIZED when every operation succeeded, every intermediate state passed the settle check, the final
morphology is the target and no exploit guard fired.  Every step runs through forge.sim.episode.Episode (Sim): a face
the break rule opens or a drive a limit rule cuts (winding temperature, gripper payload, L-lin hold) fails the sequence.  Operations the analytic tier assigns to a helper core are
attempted by the body itself when a self-operation exists for them (a tip pick the analytic rule calls inadmissible
is still tried: that is the comparison); the others are recorded as 'needs helper' and end the sequence."""
from __future__ import annotations
import math
import numpy as np
from .sim import Sim
from .depot import Depot, ring, DATUM_Z, port_height
from .base import Base
from .arm import Arm, folded
from . import primitives as pr
from .stability import settle_check
from .plan import Body, Op, add_stack

GHOST_M = 0.005          # a loose part may not travel further than this with nothing touching it
PEDESTAL_REAR = True      # AS2 (post hoc, rack): pedestal cradles for the rear stack of tracked bodies
FOLD_START = True         # AS2 (post hoc, executor): a start body that tips with its arm straight is started folded


def build_depot(b0: Body, ops, radius=None, opts=None, order=None):
    """Depot with the start body at the origin and one cradle per operation (full for a pick, empty for a park)."""
    D = Depot() if opts is None else Depot(opts=opts)
    n = sum(1 for o in ops if o.kind != 'helper')
    reach = 0.1 * max(len(b0.arm), sum(1 for o in ops if o.kind == 'tip_pick') + 1) + 0.3 * sum(
        1 for o in ops if o.kind in ('tip_pick', 'drive_dock') and o.type in ('B300', 'B400', 'lin', 'JH16', 'JH9'))
    R = radius or (1.0 + min(reach, 1.2))
    N = max(n + 1, 8)
    D.body(b0.morph(), 'core', (0, 0, 0.1005))
    zd = port_height(Body(b0.drive, list(b0.stack), [], None).morph())   # tracks and wheels ride at their own height
    slots, k = {}, 0
    for i, o in enumerate(ops):
        if o.kind == 'helper':
            continue
        p, nrm = ring(k, N, radius=R); k += 1
        full = o.kind in ('drive_dock', 'tip_pick')
        base_t = o.type.split('+')[0]
        # a tracked body docks between its track noses and tails: every cradle it enters with its core or with its
        # rear stack is a pedestal without rails or lead-in ramp (AS1 request 7 for the front port; AS2: the rear
        # stack needs the same, the track tail otherwise rides up the ramp 8 mm short of the capture zone)
        rear = (o.face is not None and o.face[1] == 'x-') or (o.kind == 'park' and (o.port == 'x+' or base_t in ('caster', 'foot')))
        s = D.slot(f's{i}', base_t, o.port, (p[0], p[1], zd), nrm, uid=o.uid if full else None,
                   narrow=(b0.drive == 'T2' and (o.holder == 'core' or (rear and PEDESTAL_REAR))))
        if full and o.type.endswith('+axle'):
            raise NotImplementedError('axle sub-assembly cradle')
        slots[i] = s
    return D, slots


def run_sequence(b0: Body, b1: Body, ops, opts=None, frames=None, stop_on_fail=True, settle=True, on_sim=None):
    """Execute `ops` from body b0.  Returns dict(realized, cause, steps=[...], t_sim, t_analytic, meters)."""
    out = dict(realized=False, cause='', steps=[], issues=list(b0.issues) + list(b1.issues))
    if out['issues']:
        out['cause'] = 'not scripted: ' + '; '.join(out['issues'])
        return out
    try:
        D, slots = build_depot(b0, ops, opts=opts)
    except NotImplementedError as e:
        out['cause'] = f'not scripted: {e}'
        return out
    n_ops = len(ops)
    scene = D.scene()
    sim = Sim(scene)
    if on_sim:
        on_sim(sim)
    base, arm = Base(sim), Arm(sim)
    sim.run(1.0)
    st0 = settle_check(sim) if settle else dict(ok=True, why=[])
    out['start_pose'] = 'straight'
    if not st0['ok'] and FOLD_START and settle:
        # The straight, level arm is the executor's convention, not the body's only pose.  A body that cannot stand
        # like that is started again with its arm folded over the base (initial condition; arm.folded); the steps
        # that need the arm still bring its tip level to the cradle height and are settle-checked there.
        q0 = folded(sim.c)
        if q0:
            sim2 = Sim(scene, q0=q0)
            sim2.run(1.0)
            st2 = settle_check(sim2)
            out['start_straight'] = st0
            if st2['ok']:
                sim, st0 = sim2, st2
                if on_sim:
                    on_sim(sim)
                base, arm = Base(sim), Arm(sim)
                out['start_pose'] = 'folded ' + ', '.join('%s %+.0f deg' % (u, math.degrees(v)) for (u, _), v in q0.items())
    out['start_stable'] = st0
    ok_all, t_an = bool(st0['ok']), 0.0
    cause = '' if st0['ok'] else 'start body not statically stable in its docking pose: ' + ','.join(st0['why'])
    if not st0['ok'] and stop_on_fail:
        ops = []
    for i, o in enumerate(ops):
        t_an += o.a_t
        rec = dict(i=i, kind=o.kind, uid=o.uid, type=o.type, a_ok=o.a_ok, a_t=o.a_t, note=o.note)
        if o.kind == 'helper':
            rec.update(ok=False, cause='needs a helper core: ' + o.note, t=0.0, stable=None)
            out['steps'].append(rec)
            ok_all = False; cause = cause or rec['cause']
            if stop_on_fail:
                break
            continue
        s = slots[i]
        if abs(sim.pose2('core')[3]) > math.radians(15) or abs(sim.pose2('core')[4]) > math.radians(15):
            r = dict(ok=False, cause='body is lying tipped', t=0.0)
        elif not base.mobile:
            r = dict(ok=False, cause='body cannot drive', t=0.0)
        elif (o.holder is not None and o.holder not in sim.members('core')) or \
                (o.kind in ('park', 'tip_stow') and o.uid not in sim.members('core')):
            r = dict(ok=False, cause='the unit this step works on is not on the body', t=0.0)
        elif o.kind == 'park':
            r = pr.park(sim, base, o.uid, o.holder, s)
        elif o.kind == 'tip_stow':
            r = pr.tip_stow(sim, base, arm, o.uid, o.holder, s)
        elif o.kind == 'drive_dock':
            r = pr.drive_dock(sim, base, o.face, (o.uid, o.port), s.pos, s.n, pre=pr.PRE + s.depth,
                              tick=None)
        elif o.kind == 'tip_pick':
            r = pr.tip_pick(sim, base, arm, o.face, o.uid, s)
        rec.update(ok=r['ok'], cause=r.get('cause', ''), t=r['t'], e_elec=r.get('e_elec', 0.0), t_dock=r.get('t_dock'),
                   latch={k: r['latch'][k] for k in ('state', 't', 'work', 'peak_f', 'moved', 'lifted') if k in r.get('latch', {})})
        if frames is not None:
            frames(sim, f'{i}_{o.kind}_{o.uid}')
        if settle:
            stc = settle_check(sim)
            rec['stable'] = stc['ok']; rec['settle'] = stc
            if not stc['ok'] and not cause:
                cause = f'intermediate after step {i} ({o.kind} {o.type}) not statically stable: ' + ','.join(stc['why'])
            ok_all &= stc['ok']
        if not r['ok']:
            ok_all = False
            cause = cause or f'step {i} ({o.kind} {o.type}): {r.get("cause", "")}'
        out['steps'].append(rec)
        if (not r['ok'] or (settle and not rec['stable'])) and stop_on_fail:
            break
    M = sim.meters()
    target = b1.morph()
    mem = set(sim.members('core'))
    got = sorted(sim.c.scene.morph.units[u] for u in mem)
    final_ok = got == sorted(target.units.values()) and set(target.units) == mem
    guards = []
    if M['unsanctioned']:
        guards.append('unsanctioned applied force')
    if any(v > GHOST_M for v in M['ghost'].values()):
        guards.append('part moved without contact')
    if M['breaks']:
        guards.append('connector broke')
    if M.get('trips'):
        guards.append('limit rule cut a drive: ' + ','.join(sorted({t['kind'] for t in M['trips']})))
    if any(l.get('work', 0) > 0.21 + 1e-6 or l.get('peak_f', 0) > 35.0 + 1e-6 for l in sim.latches):
        guards.append('latch beyond its work or force cap')
    if (M['gain_max'] or 0) > 0.25:
        guards.append('energy gain')
    out.update(realized=bool(ok_all and final_ok and not guards), final_is_target=bool(final_ok),
               cause=cause or ('; '.join(guards) if guards else ('' if final_ok else 'final body is not the target')),
               guards=guards, t_sim=M['t'] - 1.0, t_analytic=t_an, meters=M, latches=list(sim.latches), n_ops=n_ops)
    out['_sim'] = sim
    return out
