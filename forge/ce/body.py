"""BodySpec: core + supports (the base of forge.analytic.base) + limbs on ports.  Analytic tier v2.

Ports (body frame, x forward, z up; catalogue v1 CORE_Z = 0.10; all limbs are sagittal, y = 0):
  F   core front face, origin (0.05, CORE_Z), pointing +x           (arm.py mount 'F')
  T   core top face, origin (0, CORE_Z + 0.05), pointing +z          (arm.py mount 'T')
  Sk  top face of the k-th rear-stack module (k = 1..stack), origin (-0.10 k, CORE_Z + 0.05), pointing +z: an
      arm.py 'T' limb translated by -0.10 k in x.  ASSUMPTION: a pack / hub top face is a free F-100 port (the same
      cells forge.analytic.tasks.deck uses as deck).
Occupancy (validity): one limb per port; F is taken by a front outrigger; Sk needs k <= number of rear-stack
modules; the whole body (base + all limbs) within the part cap `cap` when one is given (no default per-robot cap:
the quarantined params.BODY_CAP is gone); R16 shared power bus over every
actuator of the body; every limb must hold its own weight in some ground-clear pose (else it is not a limb).
A Team is several BodySpecs (robots) placed by (x, yaw) on a common sagittal line."""
from __future__ import annotations
from dataclasses import dataclass, field
from functools import lru_cache
import numpy as np
from forge.analytic.params import P3, TI, TYPES, inv_vec
from forge.analytic.base import BaseSpec, base_props
from forge.analytic.arm import ArmModel, PITCH_KINDS, norm
from . import rules

PORTS = ('F', 'T', 'S1', 'S2', 'S3')
ACTING_PORTS = ('F', 'T')          # ports whose limb can act in a family evaluator (arm.py geometry)


@dataclass(frozen=True)
class Limb:
    elems: tuple
    tool: str = 'NONE'
    port: str = 'F'
    q: tuple = ()                  # pitch angles [deg], root to tip (statics queries only)
    ext: tuple = ()                # LIN extensions [m]

    def spec(self):
        """(elements, arm.py mount, tool): the key of the limb's arm model."""
        return (tuple(self.elems), 'F' if self.port == 'F' else 'T', self.tool)

    @property
    def dx(self):
        """x offset of the port from its arm.py mount."""
        return -0.10 * int(self.port[1:]) if self.port.startswith('S') else 0.0


@dataclass(frozen=True)
class BodySpec:
    base: BaseSpec
    limbs: tuple = ()

    @property
    def n_limbs(self):
        return len(self.limbs)


@dataclass(frozen=True)
class Team:
    bodies: tuple                  # BodySpec per robot
    place: tuple = ()              # (x [m], yaw_deg 0 | 180) per robot on the common line


@lru_cache(maxsize=None)
def _base(spec, P):
    return base_props(spec, P)


def base(spec, P=P3):
    return _base(spec, P)


@lru_cache(maxsize=None)
def _arm(spec, P):
    elems, mount, tool = spec
    return ArmModel(elems, tool, mount, P)


def arm(limb_or_spec, P=P3):
    s = limb_or_spec.spec() if isinstance(limb_or_spec, Limb) else limb_or_spec
    return _arm(s, P)


def stack_size(spec):
    return spec.nE + spec.nP + spec.ballast + (spec.drive in ('W4h', 'W4b'))


def stow(limb, P=P3):
    """(mass, Sx, Sz) of a limb in its stow pose: the lowest (min zmax) ground-clear pose that holds at the
    continuous rating (the pose Library.astow uses), translated to its port."""
    a = arm(limb, P); g = a.grid
    h = np.flatnonzero(g['hold'])
    if h.size == 0:
        return None
    j = h[np.argmin(g['zmax'][h])]
    return float(g['mass']), float(g['Sx'][j]) + g['mass'] * limb.dx, float(g['Sz'][j])


def bill(body, P=P3):
    v = base(body.base, P)['bill'].astype(np.int32).copy()
    for l in body.limbs:
        v += arm(l, P).bill
    return v


def validity(body, P=P3, cap=None):
    """(ok, reason).  Reasons: base, port, stack, cap, selfweight, power (R16).  cap: a part cap {type: count} for the
    whole body, or None for none (the stock constraint is the planner's)."""
    b = base(body.base, P)
    if not b['valid'] or (cap is not None and (b['bill'] > inv_vec(cap)).any()):
        return False, 'base'
    ports = [l.port for l in body.limbs]
    if len(set(ports)) != len(ports) or any(p not in PORTS for p in ports):
        return False, 'port'
    if 'F' in ports and body.base.of > 0:
        return False, 'port'
    if any(p.startswith('S') and int(p[1:]) > stack_size(body.base) for p in ports):
        return False, 'stack'
    tot = bill(body, P)
    if cap is not None and (tot > inv_vec(cap)).any():
        return False, 'cap'
    for l in body.limbs:
        if not arm(l, P).grid['hold'].any():
            return False, 'selfweight'
    if not rules.r16_power_ok(tot, b['power']):
        return False, 'power'
    return True, ''


def augmented_base(spec, stowed, P=P3):
    """Base dict of forge.analytic.base with the stowed limbs added as rigid masses (R7: they move the CoM) and as
    bill (R16 / part cap count them).  stowed = tuple of Limb.  The keys every family evaluator reads are kept."""
    b = dict(base(spec, P))
    if not stowed:
        return b
    b['bill'] = b['bill'].copy()
    b['masses'] = list(b['masses'])
    for l in stowed:
        m, sx, sz = stow(l, P)
        b['m'] = b['m'] + m; b['Sx'] = b['Sx'] + sx; b['Sz'] = b['Sz'] + sz
        b['bill'] = b['bill'] + arm(l, P).bill
        b['masses'].append((m, sx / m if m else 0.0, sz / m if m else 0.0))
    b['ce_stowed'] = tuple(stowed)
    return b
