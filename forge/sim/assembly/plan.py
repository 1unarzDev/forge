"""From an analytic body (forge.analytic library arm + base spec) to a morphology, and from an analytic transition
to the ordered list of physical operations the analytic model charges for.

The operation list mirrors forge.analytic.assembly.transition line by line (strip the old appendage tip-first, change
the rear stack last-in-first-out, grow the new appendage root-first), so the simulator executes the plan the analytic
tier priced, not a better one.  It follows the rules of the Params it is given (A3: tipping edges at the axle, the
pedestal reach of tracked bodies through dock_reach, the caster rule R6').  Each operation carries the analytic verdict for that step (`a_ok`: step_ok, or True for
the stack operations the analytic tier never questions) and the analytic time charge.

Unit ids are inventory ids and survive the transition: core, wl, wr, k<i>_<type> for the i-th rear-stack element,
a<i>_<type> for the i-th appendage element; a part that the target adds gets the id it will have in the target."""
from __future__ import annotations
from dataclasses import dataclass, field
from ..morph import Morph
from forge.analytic import assembly as A
from forge.analytic.arm import TOOLS, norm

ELEM = {'JH16': 'JH16', 'JH9': 'JH9', 'JH3': 'JH3', 'JLb': 'JLb', 'JLt': 'JLt', 'B200': 'B200', 'B300': 'B300', 'B400': 'B400',
        'LIN': 'lin', 'KW': 'wrist', 'HUBh': 'hubH', 'HUBb': 'hubB'}
BEAM = {0.2: 'B200', 0.3: 'B300', 0.4: 'B400'}
UNSCRIPTED = ('TWh', 'TWb', 'LAD', 'BOOM')


@dataclass
class Body:
    """A body in simulator terms: ordered rear stack and appendage as (uid, type), plus what could not be mapped."""
    drive: str
    stack: list
    arm: list
    mount: str | None
    extra: list = field(default_factory=list)       # (uid, type, host uid, host port, own port): camera, outriggers
    issues: list = field(default_factory=list)

    def morph(self, p=''):
        m = Morph()
        m.add(p + 'core', 'core')
        if self.drive == 'T2':
            m.add(p + 'tl', 'track', to=(p + 'core', 'y+', 'y-')); m.add(p + 'tr', 'trackR', to=(p + 'core', 'y-', 'y+'))
        else:
            m.add(p + 'wl', 'wheel', to=(p + 'core', 'y+', 'y-')); m.add(p + 'wr', 'wheel', to=(p + 'core', 'y-', 'y-'))
        prev = p + 'core'
        for uid, t in self.stack:
            add_stack(m, prev, p + uid, t, p)
            prev = p + uid
        prev, port = p + 'core', ('x+' if self.mount == 'F' else 'z+')
        for uid, t in self.arm:
            m.add(p + uid, t, to=(prev, port, 'x-'))
            prev, port = p + uid, 'x+'
        for uid, t, host, hp, op in self.extra:
            m.add(p + uid, t, to=(p + host, hp, op))
        return m


def add_stack(m, prev, uid, t, p=''):
    """Latch one rear-stack element behind `prev` (the axle hub brings its two wheels, as one rack sub-assembly)."""
    if t in ('caster', 'foot'):
        m.add(uid, t, to=(prev, 'x-', 'x-'))
    else:
        m.add(uid, t.split('+')[0], to=(prev, 'x-', 'x+'))
    if t.endswith('+axle'):
        m.add(uid + 'l', 'wheel', to=(uid, 'y+', 'y-')); m.add(uid + 'r', 'wheel', to=(uid, 'y-', 'y-'))


def stack_types(spec):
    """Rear stack of a base spec in simulator module types (analytic base_stack, expanded)."""
    out = []
    for x in A.base_stack(spec):
        if x == 'axle':
            out.append(('hubH' if spec.drive == 'W4h' else 'hubB') + '+axle')
        elif isinstance(x, tuple):
            out += [BEAM[x[1]], 'foot']
        else:
            out.append(x)
    return out


def arm_types(arm):
    if arm is None:
        return [], None, []
    q, mount = A.chain(arm)
    out, issues = [], []
    for e in q:
        if isinstance(e, tuple) and e[0] == 'TOOL':
            out.append(TOOLS[e[1]][3])
        elif e in UNSCRIPTED:
            issues.append(f'element {e} not scripted'); out.append(None)
        else:
            out.append(ELEM[e])
    return out, mount, issues


def seed_body():
    return Body('W2', [('k0_caster', 'caster')], [], None)


def to_body(L, body):
    """Body (arm index, base index) of an analytic library -> Body.  Ids are positional."""
    if body is None:
        return seed_body()
    arm, spec = L.arms[body[0]], L.bases[body[1]]['spec']
    st = stack_types(spec)
    at, mount, issues = arm_types(arm)
    b = Body(spec.drive, [(f'k{i}_{t.split("+")[0]}', t) for i, t in enumerate(st)],
             [(f'a{i}_{t}', t) for i, t in enumerate(at)], mount, issues=issues)
    if any(t == 'caster' for t in st[:-1]):
        b.issues.append('rear outrigger behind the caster: the caster has one port')
    if spec.of:
        if mount == 'F':
            b.issues.append('front outrigger and front-mounted appendage both need the core front port')
        else:
            b.extra += [('of_b', BEAM[spec.of], 'core', 'x+', 'x-'), ('of_f', 'foot', 'of_b', 'x+', 'x-')]
    if spec.os:
        b.issues.append('side outriggers need the core side ports, which carry the drive')
    if spec.cam:
        host = next((u for u, t in b.stack if t.startswith('pack')), None)
        if host is None:
            b.issues.append('no free port for the camera')
        else:
            b.extra.append(('cam', 'cam', host, 'z+', 'x-'))
    return b


@dataclass
class Op:
    kind: str                 # park | drive_dock | tip_stow | tip_pick | helper
    uid: str
    type: str
    holder: str | None = None
    port: str = 'x-'          # the part's port that mates
    face: tuple | None = None
    a_ok: bool = True         # analytic verdict for this step
    a_t: float = 0.0          # analytic time charge [s]
    note: str = ''


def plan(L, src, dst, P=None):
    """(start Body, target Body, [Op]) for the analytic transition src -> dst (src None = the seed)."""
    P = P or L.P
    b0, b1 = to_body(L, src), to_body(L, dst)
    ops = []
    arm0 = L.arms[src[0]] if src is not None else None
    arm1 = L.arms[dst[0]]
    B1 = L.bases[dst[1]]; s1 = B1['spec']
    B0 = L.bases[src[1]] if src is not None else None
    q0, m0 = A.chain(arm0); q1, m1 = A.chain(arm1)
    k = 0
    if m0 == m1:
        while k < min(len(q0), len(q1)) and q0[k] == q1[k]:
            k += 1
    cam0 = B0['spec'].cam if B0 else 0
    sens0 = bool(cam0) or m0 == 'F'; sens1 = bool(s1.cam) or m1 == 'F'
    # carried-over appendage elements keep their ids; the rest of the target appendage is new stock
    b1.arm = [(b0.arm[i][0], t) if i < k else (f'n{i}_{t}', t) for i, (u, t) in enumerate(b1.arm)]
    # --- strip the old appendage
    if q0[k:]:
        bf0 = B0['bf']; sup0 = P.g * (B0['m'] * bf0 - B0['Sx'])
        for j in range(len(q0) - 1, k - 1, -1):
            uid, t = b0.arm[j]
            holder = b0.arm[j - 1][0] if j else 'core'
            if m0 == 'T' and j == 0:
                ops.append(Op('helper', uid, t, holder, a_ok=False, a_t=A.T_HELP, note='top-port root removed'))
            elif q0[j] == 'BOOM':
                ops.append(Op('helper', uid, t, holder, a_ok=False, a_t=3 * A.T_HELP, note='boom'))
            else:
                ok = A.step_ok(q0[:j], q0[j], m0, round(bf0, 3), round(sup0, 2), sens0, P, A.dock_reach(B0, P))
                ops.append(Op('tip_stow' if j else 'park', uid, t, holder, a_ok=bool(ok), a_t=A.T_STOW if ok else A.T_HELP,
                              note='' if ok else 'stow step not admissible'))
    # --- drive
    if b0.drive != b1.drive:
        ops.append(Op('helper', 'drive', b1.drive, a_ok=False, a_t=0.0, note=f'drive change {b0.drive} -> {b1.drive}'))
    # --- rear stack, last in first out
    st0, st1 = [t for _, t in b0.stack], [t for _, t in b1.stack]
    c = 0
    while c < min(len(st0), len(st1)) and st0[c] == st1[c]:
        c += 1
    b1.stack = [(b0.stack[i][0], t) if i < c else (f'm{i}_{t.split("+")[0]}', t) for i, (u, t) in enumerate(b1.stack)]
    # R6' (A3): a two-wheel body that gives up its caster stands on two wheels; without a parking prop the analytic
    # tier does not accept that step for the body alone (it is tried here all the same: that is the comparison)
    lifo = bool(getattr(P, 'CASTER_LIFO', False) and not getattr(P, 'PARK_PROP', False) and b0.drive == 'W2' and b1.drive == 'W2')
    for j in range(len(st0) - 1, c - 1, -1):
        uid, t = b0.stack[j]
        bad = lifo and t == 'caster'
        ops.append(Op('park', uid, t, b0.stack[j - 1][0] if j else 'core', port=('x-' if t in ('caster', 'foot') else 'x+'), a_t=A.T_DET,
                      a_ok=not bad, note='caster given up' if bad else ''))
    for j in range(c, len(st1)):
        uid, t = b1.stack[j]
        prev = b1.stack[j - 1][0] if j else 'core'
        ops.append(Op('drive_dock', uid, t, prev, port=('x-' if t in ('caster', 'foot') else 'x+'), face=(prev, 'x-'), a_t=A.T_DRIVE))
    # --- camera / outriggers (reported; only what the body grammar could place is planned)
    e0 = {u: (t, h, hp, op) for u, t, h, hp, op in b0.extra}; e1 = {u: (t, h, hp, op) for u, t, h, hp, op in b1.extra}
    for u in e0:
        if u not in e1:
            ops.append(Op('helper' if u == 'cam' else 'park', u, e0[u][0], e0[u][1], a_ok=u != 'cam', a_t=A.T_HELP if u == 'cam' else A.T_DET,
                          note='camera port' if u == 'cam' else ''))
    for u in e1:
        if u not in e0:
            t, h, hp, op = e1[u]
            ops.append(Op('helper' if u == 'cam' else 'drive_dock', u, t, h, face=(h, hp), a_ok=u != 'cam',
                          a_t=A.T_HELP if u == 'cam' else A.T_DRIVE, note='camera port' if u == 'cam' else ''))
    # --- grow the new appendage
    if q1[k:]:
        bf1 = B1['bf']; sup1 = P.g * (B1['m'] * bf1 - B1['Sx'])
        for j in range(k, len(q1)):
            uid, t = b1.arm[j]
            holder = b1.arm[j - 1][0] if j else 'core'
            if m1 == 'T' and j == 0:
                ops.append(Op('helper', uid, t, holder, face=('core', 'z+'), a_ok=False, a_t=A.T_HELP, note='top-port root'))
            elif q1[j] == 'BOOM':
                ops.append(Op('helper', uid, t, holder, a_ok=False, a_t=3 * A.T_HELP, note='boom'))
            else:
                ok = A.step_ok(q1[:j], q1[j], m1, round(bf1, 3), round(sup1, 2), sens1, P, A.dock_reach(B1, P))
                ops.append(Op('tip_pick' if j else 'drive_dock', uid, t, holder, face=(holder, 'x+'), a_ok=bool(ok),
                              a_t=(A.T_PICK if j else A.T_DRIVE) if ok else A.T_HELP, note='' if ok else 'dock step not admissible'))
    return b0, b1, ops
