"""Port classes and mate legality: the genderless F-100 of the catalogue and the typed-dock ablation (M0 review s6,
alternative B; module_catalog.md item 14).

Genderless (default): every F-100 face latches every F-100 face and every handling blank.  A blank is passive: it has
no latch and no bus, so blank-blank never mates and nothing mounted on a blank is powered.
Typed (P.TYPED_DOCK): the faces of the types in P.DOCK_ACTIVE are active masters (they carry the latch motor); every
other face is a passive plate that still passes the bus once latched.  Legal: master-master, master-plate,
master-blank.  Illegal: plate-plate and plate-blank.  The default master set is the five powered structural families
(core, pack, J-H, J-L, L-lin), which reproduces the review's count of 8 passive families out of 13 (64 of 169
ordered family pairs forbidden); the review's 27 active faces at medium scale are not reproduced (37 here), see
docs/experiments/A1/REPORT.md.

A body is described to this module as a list of mates (type_a, type_b), root side first; 'blank' stands for a
handling blank (the winch line end).  arm_mates / base_mates list the mates the body grammar implies, so that the
enumerator can drop bodies with an illegal one.  Nothing here changes a genderless result."""
from __future__ import annotations
from .params import P3

BLANK = 'blank'
# element code -> (type of its root-side face, type of its tip-side face, internal mates)
_ELEM = {
    'JH16': ('JH16', 'JH16', ()), 'JH9': ('JH9', 'JH9', ()), 'JH3': ('JH3', 'JH3', ()), 'JLb': ('JLb', 'JLb', ()),
    'JLt': ('JLt', 'JLt', ()), 'B200': ('B200', 'B200', ()), 'B300': ('B300', 'B300', ()), 'B400': ('B400', 'B400', ()),
    'LIN': ('lin', 'lin', ()), 'KW': ('wrist', 'wrist', ()), 'HUBh': ('hubH', 'hubH', ()), 'HUBb': ('hubB', 'hubB', ()),
    # twin shoulder: a root hub carrying both heavy joints; the next element sits on the two joint faces
    'TWh': ('hubH', 'JH16', (('hubH', 'JH16'), ('hubH', 'JH9'))),
    'TWb': ('hubB', 'JH16', (('hubB', 'JH16'), ('hubB', 'JH9'))),
    # ladder link: two beams closed by a hub cap
    'LAD': ('B300', 'hubH', (('B300', 'hubH'), ('B300', 'hubH'))),
    # boom on a pivot: free hinge on the base, hub, and the strut pivot - L-lin - pivot back to the base
    'BOOM': ('pivot', 'hubH', (('pivot', 'hubH'), ('hubH', 'pivot'), ('pivot', 'lin'), ('lin', 'pivot'), ('core', 'pivot'))),
}
# tool -> (type mounted on the tip face, mates beyond it)
_TOOL = {'NONE': (None, ()), 'CARRY': (None, ()), 'G': ('grip', ()), 'Gs': ('gripS', ()), 'HK': ('hook', ()),
         'FK': ('fork', ()), 'BL': ('blade', ()), 'FT': ('foot', ()), 'CAM': ('cam', ()),
         'WN': ('winch', ()), 'WNH': ('winch', ((BLANK, 'hook'),))}


def is_active(t, P=P3):
    """Does a face of module type t carry a latch?  Genderless: every F-100 face does; a blank never does."""
    if t == BLANK:
        return False
    return (t in P.DOCK_ACTIVE) if P.TYPED_DOCK else True


def mate_ok(a, b, P=P3):
    """Can a face of type a be latched to a face (or blank) of type b?  At least one side must carry a latch."""
    return is_active(a, P) or is_active(b, P)


def illegal(mates, P=P3):
    return [m for m in mates if not mate_ok(m[0], m[1], P)]


def legal(mates, P=P3):
    return not illegal(mates, P)


def arm_mates(codes, tool='NONE', root='core'):
    """Mates of an appendage: root port - elements - tool (- line end)."""
    out = []
    prev = root
    for c in codes:
        a, b, inner = _ELEM[c]
        out.append((prev, a)); out.extend(inner); prev = b
    t, extra = _TOOL[tool]
    if t is not None:
        out.append((prev, t))
    out.extend(extra)
    return out


def tip_face_type(codes, root='core'):
    """Type of the module that carries the last free-standing structural face before the tool (the root if none)."""
    return _ELEM[codes[-1]][1] if codes else root


def base_mates(b, P=P3):
    """Mates of a mobile base as base.base_props lays it out: drive on the core's lateral ports, rear stack behind
    the core (packs, ballast hub, with the 4-wheel axle hub at P.AXLE_SLOT), a caster behind the stack of a 2-wheel
    base (v1), outriggers = beam + pad foot, auxiliary camera on a core port."""
    out = []
    drive = 'track' if b.drive == 'T2' else 'wheel'
    out += [('core', drive)] * 2
    rear = ['packE'] * b.nE + ['packP'] * b.nP + (['hubB'] if b.ballast else [])
    if b.drive in ('W4h', 'W4b'):
        hub = 'hubH' if b.drive == 'W4h' else 'hubB'
        rear.insert(min(P.AXLE_SLOT, len(rear)), hub)
        out += [(hub, 'wheel')] * 2
    prev = 'core'
    for t in rear:
        out.append((prev, t)); prev = t
    if P.CASTER and b.drive == 'W2':
        out.append((prev, 'caster'))
    beam = {0.2: 'B200', 0.3: 'B300', 0.4: 'B400'}
    if b.of:
        out += [('core', beam[b.of]), (beam[b.of], 'foot')]
    if b.orr:
        out += [(prev, beam[b.orr]), (beam[b.orr], 'foot')]
    for Ls in b.os:
        side = 'hubB' if b.ballast else ('packE' if b.nE else 'packP')
        out += [(side, beam[Ls]), (beam[Ls], 'foot')]
    if b.cam:
        out.append(('core', 'cam'))
    return out


def face_census(inv, P=P3):
    """(active faces, passive faces, face mass [kg]) of an inventory dict under P's dock."""
    nf = dict(P.NFACES)
    ref = P.FACE_M
    na = sum(nf.get(k, 0) * n for k, n in inv.items() if is_active(k, P))
    npas = sum(nf.get(k, 0) * n for k, n in inv.items()) - na
    if not P.TYPED_DOCK:
        return na, npas, na * ref
    return na, npas, na * P.FACE_A + npas * P.FACE_P
