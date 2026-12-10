"""Realizable build plans between two bodies under the P3 s4 assembly rules (self-assembly + passive racks).

Rules encoded (each is a statement of P3 s4.1-4.5 made operational; the simplifications are listed in the report):
  R1 drive-dock: a free face at rack height (0.05 or 0.15 m), pointing horizontally forward, is driven onto a part
     in a cradle.  The core front port qualifies; so does the tip face of a front-mounted chain in a suitable pose.
  R2 an appendage grows and shrinks only at its tip.  Replacing an inner element means unstacking everything
     distal to it into the rack and restacking it (extra operations versus the bill-of-materials difference).
  R3 every intermediate must be statically admissible: the partial chain with the part on its tip holds itself at
     continuous joint ratings and within face limits in the docking pose, and the base does not tip forward.
  R4 droop: the docking face may not sag more than the 5 mm acceptance zone unless the partial chain has a pitch
     joint and the body carries tip sensing (a camera or a K-wrist) to correct it.
  R5 the top port faces up and wheel / track / side-outrigger / camera ports face sideways or up: these cannot be
     reached by driving, and an arm cannot re-seat its own root.  They need a helper robot (a second core with an
     arm), charged at the 31 s arm-dock time.  With one core they are unrealizable.
  R6 rear stack (axle hub, packs, ballast, rear outrigger) and the front outrigger are drive-docked; the stack is
     last-in-first-out.
Times: tip pick 13 s, tip stow 14 s, drive-dock 10 s, detach 5 s, helper arm-dock 31 s (P3 s4.2).
Abstract reference: bill-of-materials difference charged detach 5 s, attach 10 s (base class) or 31 s (arm class).

Catalogue v1 (forge/spec/catalog_v1.py) changes, all read from the parameter object:
  times  : every dock is servoed on a face fiducial and succeeds with probability DOCK_P per attempt, so the
           expected times are pick 23.3 s, stow 24.4 s, drive-dock 15.6 s, helper arm-dock 52.2 s; detach 5 s.
  R1     : rack cradles and the core front port are on the 100 mm datum (cradles at 0.10 and 0.20 m).
  R3'    : seating -- the chain holding the part must still push SEAT_F along the docking direction at continuous
           ratings (the latch then captures and draws in by itself).
  R4'    : alignment needs a camera that sees the fiducials: the fixed core camera for a front-mounted chain, or a
           V-sense on the body.  A K-wrist gives compliance, not alignment.
  R5'    : every one-port part carries a handling blank, so a helper arm can place it.  A powered depot service rail
           lets a body with a two-joint arm (before or after the change) park and swap its own drive, side
           outriggers or camera: reported as rail_real.  Top-port roots and inadmissible dock steps still need a
           helper core.  A boom closes a loop (self-fold of its strut) and is charged as helper operations.

A3 (AS1 requests 4, 5, 9; switches in Params, on in v1):
  edges  : P.AXLE_EDGE -- the base tips forward about its front ground contact (wheel axle x = 0, track road roller
           +0.04 m), as in the simulator; the reach test uses the front extent `fe`, not the tipping edge.
  R6'    : P.CASTER_LIFO -- the caster is the last item of a 2-wheel rear stack, so every change below it parks the
           caster first and leaves a body on two wheels, which does not stand.  Such a transition is not
           self-realizable: it needs the depot rail (same condition as the other rail operations) or a helper core.
           With a parking prop in the depot (P.PARK_PROP) the step is an ordinary drive-dock again.
  R3''   : P.LATCH_DRAWIN -- replaces R3'.  A dock is accepted when the face is brought into the latch's capture
           zone (R1 pose, R4 / R4' alignment); the latch then draws in with DRAW_F over DRAW_STROKE by itself.  The
           arm does not have to push.  What is left of the force test: the draw-in must drag the part in its cradle
           (CRADLE_MU m g <= DRAW_F) and exceed the capture force SEAT_F.  R3 (holding the part at continuous
           ratings, no tipping) is unchanged.
  R1'    : P.PEDESTAL -- a tracked body docks at a pedestal cradle without side rails (its track noses flank the
           front port), so a tip face only has to be 0.05 m ahead of the core front port, not ahead of the noses.

A4 (rules-v2 CANDIDATE, switches in Params, off in rules-v1; docs/experiments/A4/REPORT.md):
  R7     : P.BASE_STEP_STAB -- the body must stand with its appendage on: at the start of the transition, and
           through every rear-stack step (the appendage that is kept rides along while packs, ballast, axle or
           rear outrigger are parked and docked; the support moment changes with every one of them).  'best' = in
           the best pose the appendage can hold at continuous ratings, 'straight' = arm straight and level, the pose
           the AS1 / AS2 executor starts in.  A body that does not stand needs the rail or a helper core.
           P.FOOT_SUPPORT -- a pad foot at the arm tip that reaches the ground carries the front: no forward tipping.
  times  : every charge is read from the parameter object given to transition().  rules-v2c: detach = the measured
           detach + park (P.T_DETACH = P.T_PARK), arm attach and helper operations include the transit (P.T_TRANSIT).
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from .params import P3, TYPES, TI, BASE_PARTS
from .arm import ArmModel, PITCH_KINDS, norm

T_PICK, T_STOW, T_DRIVE, T_DET, T_HELP = P3.T_PICK, P3.T_STOW, P3.T_DRIVE_DOCK, P3.T_DETACH, P3.T_HELP
RACK_Z = P3.RACK_Z


def dock_reach(B, P):
    """x a tip face must pass by 0.05 m to reach a cradle: the front extent of the base, or (R1') the core front port
    of a tracked base at a pedestal cradle."""
    return 0.05 if (P.PEDESTAL and B['tracked']) else round(B['fe'], 3)


def chain(arm):
    """Element codes of an arm with its tool appended as the last element."""
    if arm is None:
        return (), None
    return tuple(arm.codes) + ((('TOOL', arm.tool),) if arm.tool != 'NONE' else ()), arm.mount


def _split(q):
    elems = tuple(e for e in q if not (isinstance(e, tuple) and e[0] == 'TOOL'))
    tool = next((e[1] for e in q if isinstance(e, tuple) and e[0] == 'TOOL'), 'NONE')
    return elems, tool


@lru_cache(maxsize=200000)
def step_ok(q, e, mount, bf, supply, sensing, P=P3, fe=None):
    """Can a body whose appendage is q (root->tip) dock / undock part e at its tip, at the rack?  supply is the
    base's stabilising moment about its front edge x = bf [N m]; fe is the front extent of the base (reach)."""
    fe = bf if fe is None else fe
    if mount == 'T' and not q:
        return False                       # R5: the top port
    full_e, full_t = _split(q + (e,))
    after = ArmModel(full_e, full_t, mount, P)
    if not q:                              # R1 at the core front port: only the part's own cantilever matters
        if after.nj and norm(e)[0] == 'BOOM':
            return False                   # the strut closes a loop on the base: not a tip operation
        s = after.fk()
        return bool(s.ok(rating='ct')[0]) and P.g * (float(s.Sx[0]) - s.mass * bf) <= supply
    qe, qt = _split(q)
    before = ArmModel(qe, qt, mount, P)
    g = before.grid
    at_rack = np.zeros(len(g['facez']), bool)
    for z in RACK_Z:
        at_rack |= np.abs(g['facez'] - z) <= 0.02
    sel = np.flatnonzero(at_rack & (np.abs(g['tipdir']) <= 0.12) & (g['facex'] >= fe + 0.05) & g['hold'])
    if sel.size == 0:
        return False
    if sel.size > 60:
        sel = sel[np.argsort(g['facex'][sel])[:60]]
    th = g['th'][sel].astype(float); ext = g['ext'][sel].astype(float)
    sb = before.fk(th, ext)
    ok = np.ones(len(sel), bool)
    has_pitch = before.nj > 0
    if not (has_pitch and sensing):        # R4
        ok &= sb.sag(sb.moments()) <= P.DOCK_TOL
    k = norm(e)[0] if not (isinstance(e, tuple) and e[0] == 'TOOL') else None
    if k in PITCH_KINDS:
        th = np.concatenate([th, np.zeros((len(sel), 1))], 1)
    if k == 'LIN':
        ext = np.concatenate([ext, np.zeros((len(sel), 1))], 1)
    sa = after.fk(th, ext)
    ok &= sa.ok(rating='ct')               # R3
    ok &= P.g * (sa.Sx - sa.mass * bf) <= supply
    if P.LATCH_DRAWIN:                     # R3'': the latch seats the face; it must drag the part in its cradle
        ok &= (P.DRAW_F >= P.SEAT_F) & (P.CRADLE_MU * P.g * (sa.mass - sb.mass) <= P.DRAW_F)
    elif P.SEAT_F:                         # R3': seating force in any in-plane direction, part in hand
        ok &= np.minimum.reduce([sa.cap(ux, uz, 'ct') for ux, uz in ((1.0, 0.0), (0.0, 1.0), (0.0, -1.0))]) >= P.SEAT_F
    return bool(ok.any())


def _base_state(drive, stack, of, cam, P):
    """(mass, first moment about x = 0, forward tipping edge) of a base whose rear stack is `stack` (a prefix of a
    base_stack list): the geometry of base.base_props for a stack that is not a complete base."""
    M = P.mass_table
    zero = [(M['core'], 0.0), (2 * M['track'], 0.0) if drive == 'T2' else (2 * M['wheel'], 0.0)]
    n = 0
    for x in stack:
        if x == 'caster':
            zero.append((M['caster'], -0.10 * n - 0.09))
        elif isinstance(x, tuple):                        # rear outrigger: beam + foot behind the stack
            zero.append((P.beam_m(x[1]) + M['foot'], -(0.05 + 0.10 * n + x[1] / 2 + 0.03)))
        else:
            n += 1
            m = (M['hubH' if drive == 'W4h' else 'hubB'] + 2 * M['wheel']) if x == 'axle' else M[x]
            zero.append((m, -0.10 * n))
    bf = (P.TRACK_XF if drive == 'T2' else 0.0) if P.AXLE_EDGE else (0.15 if drive == 'T2' else 0.10)
    if of:
        zero.append((P.beam_m(of) + M['foot'], 0.05 + of / 2 + 0.03)); bf = 0.15 + of
    if cam:
        zero.append((M['cam'], 0.0))
    return sum(m for m, _ in zero), sum(m * x for m, x in zero), bf


@lru_cache(maxsize=200000)
def _arm_overturn(q, mount, bf, pose, P):
    """Forward overturning moment [N m] about x = bf of the appendage q (root -> tip, tool included) standing in
    `pose` ('best' | 'straight'), and whether a pad foot at its tip reaches the ground in that pose."""
    elems, tool = _split(q)
    arm = ArmModel(elems, tool, mount, P)
    if pose == 'straight':
        s = arm.fk()
        foot = tool == 'FT' and float(s.tipz[0]) - P.FOOT_DROP <= 0.01
        return float(s.overturn(bf)[0]), bool(foot)
    g = arm.grid
    h = np.flatnonzero(g['hold'])
    if h.size == 0:
        return float('inf'), False
    o = P.g * (g['Sx'][h].astype(float) - float(g['mass']) * bf)
    foot = tool == 'FT' and bool((g['tipz'][h] - P.FOOT_DROP <= 0.01).any())
    return float(o.min()), foot


def stands(q, mount, state, P=P3, pose=None):
    """Does a body stand (not tip forward) with appendage q on a base in `state` = (mass, Sx, bf)?  pose defaults to
    P.BASE_STEP_STAB or 'best'.  Returns (ok, margin N m); a supported pad foot gives margin +inf."""
    m, Sx, bf = state
    supply = P.g * (m * bf - Sx)
    if not q:
        return supply >= 0, supply
    o, foot = _arm_overturn(tuple(q), mount, round(bf, 3), pose or P.BASE_STEP_STAB or 'best', P)
    if P.FOOT_SUPPORT and foot:
        return True, float('inf')
    return o <= supply, supply - o


def body_stands(L, body, P=None, pose='straight'):
    """The whole body (arm index, base index) at rest: (ok, margin N m).  The analytic side of the body survey."""
    P = P or L.P
    a, b = body
    B = L.bases[b]
    q, mnt = chain(L.arms[a])
    return stands(q, mnt, (B['m'], B['Sx'], B['bf']), P, pose)


def base_stack(spec):
    st = ['packE'] * spec.nE + ['packP'] * spec.nP
    if spec.ballast:
        st.append('hubB')
    if spec.drive in ('W4h', 'W4b'):
        st.insert(min(P3.AXLE_SLOT, len(st)), 'axle')
    if P3.CASTER and spec.drive == 'W2':
        st.append('caster')
    if spec.orr:
        st.append(('outR', spec.orr))
    return st


def transition(L, src, dst, n_cores=1, P=None):
    """Build plan from body src=(arm index, base index) to dst.  src=None is the seed (bare core on two wheels).
    P: the rule set (default: the library's own, L.P).  Returns dict(rules, real, helper, t_real, t_abs, why)."""
    P = L.P if P is None else P
    att = L.t_attach
    a1, b1 = dst
    B1 = L.bases[b1]; s1 = B1['spec']
    if src is None:
        bill0 = np.zeros(len(TYPES), int); bill0[TI['core']] = 1; bill0[TI['wheel']] = 2
        arm0, s0, B0 = None, None, None
        drive0, stack0, of0, os0, cam0 = 'W2', [], 0.0, (), 0
        if P.CASTER:                       # v1 seed: the bare core on two wheels rests on a caster
            bill0[TI['caster']] = 1; stack0 = ['caster']
    else:
        a0, b0 = src
        B0 = L.bases[b0]; s0 = B0['spec']
        bill0 = L.body_bill(a0, b0).astype(int); arm0 = L.arms[a0]
        drive0, stack0, of0, os0, cam0 = s0.drive, base_stack(s0), s0.of, s0.os, s0.cam
    bill1 = L.body_bill(a1, b1).astype(int); arm1 = L.arms[a1]
    d = bill1 - bill0
    if src is None:
        d[TI['wheel']] = max(d[TI['wheel']], 0)
        if P.CASTER:
            d[TI['caster']] = max(d[TI['caster']], 0)
    T_PICK, T_STOW, T_DRIVE, T_DET, T_HELP = P.T_PICK, P.T_STOW, P.T_DRIVE_DOCK, P.T_DETACH, P.T_HELP
    if P is not L.P and (P.T_ARM_ATTACH, P.T_DRIVE_DOCK) != (L.P.T_ARM_ATTACH, L.P.T_DRIVE_DOCK):
        from .alloc import attach_cost
        att = attach_cost(P)               # the abstract charge follows the rule set asked for, not the library's
    t_abs = float(np.clip(d, 0, None) @ att + T_DET * np.clip(-d, 0, None).sum())
    t = 0.0; helper = False; why = []
    q0, m0 = chain(arm0); q1, m1 = chain(arm1)
    k = 0
    if m0 == m1:
        while k < min(len(q0), len(q1)) and q0[k] == q1[k]:
            k += 1
    if P.FIDUCIALS:                        # R4': a camera that sees the face fiducials
        sens0 = bool(cam0) or m0 == 'F'
        sens1 = bool(s1.cam) or m1 == 'F'
    else:
        sens0 = bool(cam0) or any(e == 'KW' for e in q0)
        sens1 = bool(s1.cam) or any(e == 'KW' for e in q1)
    hard = False                           # an operation only a second core can do
    nj_arm = max(arm0.nj if arm0 is not None else 0, arm1.nj if arm1 is not None else 0)
    if P.BASE_STEP_STAB and src is not None and q0:      # R7: the start body stands with its appendage on
        if not stands(q0, m0, (B0['m'], B0['Sx'], B0['bf']), P)[0]:
            helper = True; why.append('start body does not stand')
    # --- strip the old appendage down to the common prefix (on the old base)
    if q0[k:]:
        bf0 = B0['bf']; sup0 = P.g * (B0['m'] * bf0 - B0['Sx'])
        for j in range(len(q0) - 1, k - 1, -1):
            if m0 == 'T' and j == 0:
                helper = hard = True; t += T_HELP; why.append('top-port root removed'); continue
            if q0[j] == 'BOOM':
                helper = hard = True; t += 3 * T_HELP; why.append('boom'); continue
            if step_ok(q0[:j], q0[j], m0, round(bf0, 3), round(sup0, 2), sens0, P, dock_reach(B0, P)):
                t += T_STOW
            else:
                helper = hard = True; t += T_HELP; why.append('stow step not admissible')
    # --- base changes
    drive1 = s1.drive
    if drive0 != drive1:
        helper = True; why.append('drive change')
        nops = abs(d[TI['wheel']]) + abs(d[TI['track']]) + (1 if ('W4' in drive0) != ('W4' in drive1) else 0)
        t += T_HELP * max(nops, 1)
    st1 = base_stack(s1)
    st0 = [x for x in stack0]
    if drive0 == drive1 or True:
        c = 0
        while c < min(len(st0), len(st1)) and st0[c] == st1[c]:
            c += 1
        t += T_DET * len(st0[c:]) + T_DRIVE * len(st1[c:])
        if P.CASTER_LIFO and not P.PARK_PROP and drive0 == 'W2' and drive1 == 'W2' and 'caster' in st0[c:]:
            helper = True; why.append('caster given up')      # R6': not hard, the rail can hold the body
        t += (T_DET + T_DRIVE) * sum(1 for x in st0[c:] if isinstance(x, tuple)) * 0       # outrigger foot rides on its beam
        if P.BASE_STEP_STAB and drive0 == drive1 and q0[:k] and (st0[c:] or st1[c:]):
            # R7: the kept appendage q0[:k] rides through every stack state (old stack stripped to the common part,
            # then the new stack built up); the front outrigger and the camera are still the old ones
            states = [st0[:n] for n in range(len(st0) - 1, c - 1, -1)] + [st1[:n] for n in range(c + 1, len(st1) + 1)]
            for stt in states:
                if drive0 == 'W2' and P.CASTER and 'caster' not in stt:
                    continue                   # two wheels, no caster: rule R6' already decides this state
                four = drive0 in ('W4h', 'W4b') and 'axle' not in stt          # a 4-wheel base without its second axle
                if four or not stands(q0[:k], m0, _base_state(drive0, stt, of0, cam0, P), P)[0]:
                    helper = True; why.append('base step: body does not stand'); break
    if of0 != s1.of:
        t += (T_DET if of0 else 0) + (T_DRIVE * 2 if s1.of else 0)
    if tuple(os0) != tuple(s1.os):
        helper = True; why.append('side outriggers'); t += T_HELP * max(len(s1.os), len(os0))
    if cam0 != s1.cam:
        helper = True; why.append('camera port'); t += T_HELP
    # --- grow the new appendage (on the new base)
    if q1[k:]:
        bf1 = B1['bf']; sup1 = P.g * (B1['m'] * bf1 - B1['Sx'])
        for j in range(k, len(q1)):
            if m1 == 'T' and j == 0:
                helper = hard = True; t += T_HELP; why.append('top-port root'); continue
            if q1[j] == 'BOOM':
                helper = hard = True; t += 3 * T_HELP; why.append('boom'); continue
            if step_ok(q1[:j], q1[j], m1, round(bf1, 3), round(sup1, 2), sens1, P, dock_reach(B1, P)):
                t += T_PICK if j else T_DRIVE
            else:
                helper = hard = True; t += T_HELP; why.append('dock step not admissible')
    real = (not helper) or n_cores >= 2
    # powered depot service rail (v1): the remaining helper operations are drive, side-outrigger and camera changes,
    # which a body with a two-joint arm does on itself while parked (park + leave charged once)
    m_body = max(B1['m'] + (arm1.grid['mass'] if arm1 is not None else 0.0),
                 (B0['m'] + (arm0.grid['mass'] if arm0 is not None else 0.0)) if B0 is not None else 0.0)
    rail_ok = helper and not hard and nj_arm >= 2 and P.g * m_body * 0.20 <= P.CONN_M
    rail_real = (not helper) or rail_ok
    return dict(rules=P.RULES, real=real, self_real=not helper, helper=helper, t_real=t, t_abs=t_abs, why=sorted(set(why)),
                rail_real=rail_real, t_rail=t + (2 * P.T_RAIL if rail_ok else 0.0),
                changed=bool(np.any(d != 0)) or (src is not None and src != dst))
