"""Assembly operations as physical episodes: every connection is made by a Latch (capture, draw-in, seat) and every
separation is a load-limited release. No operation moves a body except through forces."""
from __future__ import annotations
import mujoco
from .connector import Latch, BreakMonitor, mate_wrenches, utilisation, loop_wrenches, loop_sites
from .topology import retopo
from .morph import Mate


def catalogue_latch_spec(c, a, b):
    """The latch spec of the catalogue for a mate between units a and b: the F-100 dock entry of catalogue v1 when
    either unit is a v1 module, else the v0 LatchSpec (the rule Latch applies when it is given none)."""
    from .spec import latch_spec
    return latch_spec(1 if (c.spec(a).v or c.spec(b).v) else 0)


def latch_spec_diff(cat, spec):
    """Fields in which a caller's latch spec differs from the catalogue's: {field: (catalogue, caller)}; {} if equal."""
    import dataclasses
    if spec is None or spec == cat:
        return {}
    if type(spec) is not type(cat):
        return dict(type=(type(cat).__name__, type(spec).__name__))
    return {f.name: (getattr(cat, f.name), getattr(spec, f.name)) for f in dataclasses.fields(cat)
            if getattr(cat, f.name) != getattr(spec, f.name)}


def latch(c, d, a, pa, b, pb, roll=0, spec=None, control=None, on_step=None, rigid=True, pool=None, diagnostic=False):
    """Run a latch attempt. Returns (compiled, data, info). On 'seated' the mate is added to the morphology and the
    model recompiled (rigid=True) or held by a pool weld (rigid=False). `control(c, d)` is called every step.

    T18: the latch spec is the catalogue's for the two mated units (catalogue_latch_spec).  A `spec` that differs is
    refused: nothing is simulated and info is state 'refused', by 'latch_spec', with the differing fields.  With
    diagnostic=True (validation and ablation code only) it is used and info carries spec_override = the differing
    fields; this path has no ledger, so a result made that way is marked only there and must not be reported as a
    catalogue latch (Episode.latch, which has the books, makes the audit unclean)."""
    diff = latch_spec_diff(catalogue_latch_spec(c, a, b), spec)
    if diff and not diagnostic:
        return c, d, dict(state='refused', work=0.0, by='latch_spec', spec_diff=diff,
                          why="a latch spec other than the catalogue's for these ports (fields: " + ', '.join(sorted(diff)) + ')')
    L = Latch(c, a, pa, b, pb, roll, spec if diff else None)
    if not L.in_zone(d):
        return c, d, dict(state='out', work=0.0)
    t0 = d.time
    while True:
        if control:
            control(c, d)
        st = L.step(d)
        if st in ('seated', 'failed', 'out'):       # 'out': slipped out of the zone during capture (v1)
            break
        mujoco.mj_step(c.model, d)
        if on_step:
            on_step(c, d)
    info = dict(state=st, work=L.work, t=d.time - t0, peak_f=L.peak_f)
    if diff:
        info['spec_override'] = diff
    if st == 'seated':
        if rigid:
            c, d = retopo(c, d, lambda m: m.attach(a, pa, b, pb, roll))
        else:
            pool.latch(d, a, pa, b, pb, roll)
    return c, d, info


def release_allowed(c, d, a, b, spec=None, diagnostic=False):
    """True when the face between units a and b is lightly enough loaded to open (tree mate or loop-closing weld).

    T18: the release-load threshold is the catalogue's for the two units (catalogue_latch_spec).  With a `spec` that
    differs from the catalogue's the answer is False (the release is refused) unless diagnostic=True (validation and
    ablation code only), in which case the caller's threshold is used."""
    cat = catalogue_latch_spec(c, a, b)
    if latch_spec_diff(cat, spec) and not diagnostic:
        return False
    sp = spec or cat
    for W in (c.mates, c.loops):               # a loop-closing weld is a face like any other (S2 F3)
        key = next((k for k in W if {k[0][0], k[1][0]} == {a, b}), None)
        if key is not None:
            if W is c.mates:
                w, bend = mate_wrenches(c, d)[key], c.mates[key]['bend']
            else:
                w, bend = loop_wrenches(c, d)[key], loop_sites(c)[key][2]
            if float(utilisation(w, bend=bend)) > sp.release_util:
                return False
    return True


def release(c, d, a, b, spec=None, force=False, consistent=False, diagnostic=False):
    """Load-limited release of the mate between units a and b. Returns (compiled, data, ok).
    v0: below utilisation 0.25; catalogue v1: only below half the combined rating (DockSpec.release_max_util).
    Instant and free: the catalogue's 2 s and 1 J are applied by forge.sim.episode.Episode.release."""
    if latch_spec_diff(catalogue_latch_spec(c, a, b), spec) and not diagnostic:
        return c, d, False                     # T18: a spec other than the catalogue's is refused, forced or not
    if not force and not release_allowed(c, d, a, b, spec, diagnostic):
        return c, d, False
    c2, d2 = retopo(c, d, lambda m: m.detach(a, b), consistent=consistent)
    return c2, d2, True


def hang_line(c, d, uid, length=None, k=0):
    """Place the bob of winch `uid` (with whatever is latched to it) at rest straight below the fairlead, `length`
    metres down (default: the current line length), and set the winch setpoint to that length. A scenario set-up
    helper: the compile-time pose has the line along the winch axis."""
    import numpy as np
    from .topology import place_tether
    m = c.model
    L = c.line(d, uid, k) if length is None else float(length)
    name = f'{uid}/tether{k}'
    part = int(m.body(m.jnt_bodyid[m.joint(name).id]).name.rsplit('/p', 1)[1])
    assert part != 0, 'hang_line: the winch body, not the bob, is the tethered part here'
    mujoco.mj_kinematics(m, d)
    ex = d.site_xpos[m.site(f'{uid}/exit{k}').id]
    # bob x (line direction, away from the winch) pointing down, at rest relative to the winch
    place_tether(m, d, name, ex + np.array([0.0, 0.0, -L]), [0.7071068, 0.0, 0.7071068, 0.0])
    c.ctrl(d, uid, L, k)
    mujoco.mj_forward(m, d)
    return L
