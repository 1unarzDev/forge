"""Mobile base: core + packs + drive + ballast + outriggers (+ an auxiliary camera). Sagittal layout:
core at x=0 (centre z=0.15); rear stack (axle hub, packs, ballast hub) at x=-0.1,-0.2,...; front/rear outriggers are
one beam + pad foot on the centre line, side outriggers are a pair.  Support edges: 0.10 m for wheels, 0.15 m
fore/aft for tracks (P3 E3, E11), 0.15+L with an outrigger (P3 E3).
Catalogue v1 (P.VERSION): the core centre is on the 100 mm ground datum, a 2-wheel base carries a caster behind
its rear stack, the 4-wheel axle hub sits behind the first pack (0.20 m wheelbase, so 150 mm wheels clear each
other).  The support edges are P3's convention unless P.AXLE_EDGE (A3, on in v1): then the fore-aft tipping edges are
the ground contacts of the simulated body -- front at the drive axle (x = 0), rear at the caster or the second axle,
tracks at their end road rollers (+0.04 / -0.12 m).  `fe`, the front extent used for reach, is not a tipping edge and
keeps its value."""
from __future__ import annotations
from typing import NamedTuple
import numpy as np
import math
from .params import P3, TI, TYPES
from . import dock

BEAM = {0.2: 'B200', 0.3: 'B300', 0.4: 'B400'}
TYRE_RIM = 0.09 + 0.0285      # m from the centre line to the outer tyre rim (gauge / 2 + half the tread, S1 geometry)


class BaseSpec(NamedTuple):
    drive: str = 'W2'        # W2 | W4h | W4b | T2
    nE: int = 1
    nP: int = 0
    ballast: int = 0         # ballasted hub on the rear stack
    of: float = 0.0          # front outrigger beam length
    orr: float = 0.0         # rear outrigger beam length
    os: tuple = ()           # side outrigger pair beam lengths
    cam: int = 0             # auxiliary camera on a free port


def base_props(b: BaseSpec, P=P3):
    MASS = P.mass_table
    zc = P.CORE_Z
    ms = [(MASS['core'], 0.0, zc)]
    bill = np.zeros(len(TYPES), dtype=np.int16)
    bill[TI['core']] = 1
    stack = 0
    if b.drive == 'T2':
        ms.append((2 * MASS['track'], 0.0, P.TRACK_Z)); bill[TI['track']] += 2
        bf = br = fe0 = 0.15; mu = P.MU_TRACK; thrust = 2 * P.TRACK_F; v0 = P.TRACK_V; nW, nT = 0, 2
    else:
        nW = 2 if b.drive == 'W2' else 4; nT = 0
        ms.append((2 * MASS['wheel'], 0.0, P.WHEEL_R)); bill[TI['wheel']] += nW
        bf = br = fe0 = 0.10; mu = P.MU_TRACTION; thrust = nW * P.WHEEL_PK / P.WHEEL_R; v0 = P.WHEEL_R * P.WHEEL_W0
    axle = None
    if nW == 4:
        hub = 'hubH' if b.drive == 'W4h' else 'hubB'
        axle = (MASS[hub] + 2 * MASS['wheel'], 0.10 if P.VERSION == 'v0' else (MASS[hub] * zc + 2 * MASS['wheel'] * P.WHEEL_R)
                / (MASS[hub] + 2 * MASS['wheel']))
        bill[TI[hub]] += 1
    rear = [(MASS[k], zc) for k, n in (('packE', b.nE), ('packP', b.nP)) for _ in range(n)]
    for k, n in (('packE', b.nE), ('packP', b.nP)):
        bill[TI[k]] += n
    if b.ballast:
        rear.append((MASS['hubB'], zc)); bill[TI['hubB']] += 1
    if axle:
        rear.insert(min(P.AXLE_SLOT, len(rear)), axle)
    for m_, z_ in rear:
        stack += 1; ms.append((m_, -0.10 * stack, z_))
    if P.CASTER and nW == 2:                               # third contact of a 2-wheel base, behind the rear stack
        ms.append((MASS['caster'], -0.10 * stack - 0.09, round(zc - 0.04, 6))); bill[TI['caster']] += 1
    fe = fe0
    if P.AXLE_EDGE:                                        # A3: tipping edges at the real ground contacts
        if nT:
            bf, br = P.TRACK_XF, P.TRACK_XR
        elif nW == 4:
            bf, br = 0.0, 0.10 * (min(P.AXLE_SLOT, len(rear) - 1) + 1)
        else:
            bf, br = 0.0, (0.10 * stack + 0.10 if P.CASTER else 0.0)
    nfoot = 0
    if b.of:
        ms.append((P.beam_m(b.of) + MASS['foot'], 0.05 + b.of / 2 + 0.03, round(zc - 0.05, 6)))
        bf = 0.15 + b.of; fe = bf + 0.05; bill[TI[BEAM[b.of]]] += 1; nfoot += 1
    if b.orr:
        x0 = 0.05 + 0.10 * stack
        ms.append((P.beam_m(b.orr) + MASS['foot'], -(x0 + b.orr / 2 + 0.03), round(zc - 0.05, 6)))
        br = x0 + 0.10 + b.orr; bill[TI[BEAM[b.orr]]] += 1; nfoot += 1
    bs = TYRE_RIM if (P.SIDE_RIM and nW == 4) else 0.10     # A4 candidate: the outer tyre rim (S1 E4, A3 open item)
    width = 0.26
    tri = P.TRI_SUPPORT and P.CASTER and nW == 2 and not b.os
    if b.os:
        for L in b.os:
            ms.append((P.beam_m(L) + MASS['foot'], -0.10, round(zc - 0.05, 6))); bill[TI[BEAM[L]]] += 1; nfoot += 1
        bs = 0.15 + min(b.os); width = 2 * bs + 0.10
    bill[TI['foot']] += nfoot
    if b.cam:
        ms.append((MASS['cam'], 0.0, round(zc + 0.08, 6))); bill[TI['cam']] += 1
    m = sum(x[0] for x in ms)
    # port rule: a side pair needs two free lateral ports (two packs, or a hub that is not an axle)
    valid = (not b.os) or (b.nE + b.nP >= 2) or bool(b.ballast)
    valid &= (b.nE + b.nP) >= 1
    if P.TYPED_DOCK:                 # typed-dock ablation: no passive-passive mate anywhere in the base
        valid &= dock.legal(dock.base_mates(b, P), P)
    drag = 0.5 if nfoot else 1.0     # ASSUMPTION: fixed outrigger feet are dragged, halving drive speed
    n_drive = nT if nT else nW
    thrust_ct = n_drive * (P.TRACK_CT if nT else P.WHEEL_CT / P.WHEEL_R)
    caster_x = 0.10 * stack + 0.10 if (P.CASTER and nW == 2) else 0.0
    if tri:
        # A2 (S1 E3): the side tipping edge runs from the tyre rim (x = 0, y = YW) to the caster (x = -caster_x, y = 0).
        # bs = distance of the base CoM from that edge, so that m g bs is the side-tip resistance as before.
        bs = TYRE_RIM * (caster_x + sum(x[0] * x[1] for x in ms) / m) / math.hypot(caster_x, TYRE_RIM)
    return dict(spec=b, m=m, Sx=sum(x[0] * x[1] for x in ms), Sz=sum(x[0] * x[2] for x in ms), bf=bf, br=br, bs=bs,
                fe=fe, mu=mu, thrust=thrust, v0=v0 * drag, bill=bill, width=width, nW=nW, nT=nT, valid=valid,
                tracked=b.drive == 'T2', power=b.nE * P.PACK_E_W + b.nP * P.PACK_P_W, masses=ms, nfoot=nfoot,
                thrust_ct=thrust_ct, caster_x=caster_x, wheelbase=P.W4_BASE if nW == 4 else 0.0)
