"""G1 add-on probe for SIM-D ticket T9 (D0056 finding 8, teleport-like assembly): a part AT REST on a support.

SIM-D's `assembly_teleport` let a falling beam be mated from 0.5 m by Episode.edit; its strict line passed only on a
0.337 mJ fall artefact, so a part at rest would have been moved with a zero entry.  Here the part does not fall: a
B300 beam lies on a fixed block next to a fixed core, its x- port in line with the core's x+ port at a chosen gap.
Every case reads the bodies independently (fresh MjData from qpos; nothing of the episode's own data is used) and the
record: the ledger's edit journal, the events, the audit.

  far (12 / 50 / 500 mm, outside the 6 mm zone)   Episode.edit(attach) must be REFUSED: it raises, nothing moves
        (<= 1e-9 m), the morphology is unchanged, an 'edit_refused' event and a journal entry name the mate, the
        units and the time, the audit stays clean, and 0.5 s later the beam is still where it lay (<= 0.1 mm).
  near (3 mm, inside the zone, never latched)      the edit is allowed, and RECORDED: a journal entry of kind 'mate'
        with the units, the time and the pose jump (within 5 % of the independent measure), an 'edit_jump' event, and
        an audit that is no longer clean with an 'edit.pose' field.
  grow (a B300 that was not there)                 allowed and RECORDED: journal entry of kind 'add' whose mass
        change equals the independent one (1e-9 kg), an 'edit_mass' event, audit not clean with an 'edit.mass' field.
  setup (500 mm, setup=True)                       at t = 0: allowed, journal entry flagged setup, 'edit_setup'
        event, audit clean.  At t = 1 s: refused.
  latch (3 mm, Episode.latch)                      control: seats, journal entry of kind 'mate' not flagged, jump
        inside the seat tolerance, audit clean.

FAIL on any line.  Nothing here writes a force or the state; the edits are the object under test."""
from __future__ import annotations
import numpy as np
import mujoco
from forge.sim.morph import Morph
from forge.sim.compile import Scene, build, T1
from forge.sim.episode import Episode, EditRefused
from forge.sim import env
from . import scenes as S
from .probes import probe, Result, ORDER, LAST

FAR, NEAR = (0.012, 0.05, 0.5), 0.003
Z0 = 1.0
I4 = (1.0, 0.0, 0.0, 0.0)


def rest_scene(ctx, gap, opts=T1):
    """Fixed core at 1 m; a free B300 on a fixed block, its x- port `gap` in front of the core's x+ port."""
    cat = ctx.cat
    xa = float(cat['core'].port('x+').pos[0])
    xb = float(cat['B300'].port('x-').pos[0])
    half = max(float(s.size[2]) for s in cat['B300'].shapes if s.kind == 'box')
    xc = xa + gap - xb
    block = env.Raw(world=f'<geom name="rest/block" type="box" pos="{xc:.5f} 0 {Z0 - half - 0.02:.5f}" size="0.2 0.08 0.02"/>')
    m = Morph().add('core', 'core').add('b0', 'B300')
    c = build(Scene(m, fixed={'core': ((0, 0, Z0), I4)}, poses={'b0': ((xc, 0, Z0 + 0.0002), I4)}, env=[block], opts=opts, cat=cat))
    return c, mujoco.MjData(c.model)


def measure(ep):
    """Independent read-out: {body: world position}, total mass, speed of the beam (fresh data from qpos / qvel)."""
    m = ep.c.model
    d = mujoco.MjData(m)
    d.qpos[:], d.qvel[:] = ep.d.qpos, ep.d.qvel
    mujoco.mj_forward(m, d)
    v = np.zeros(6)
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'b0/p0')
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, v, 0)
    return {m.body(i).name: d.xpos[i].copy() for i in range(1, m.nbody)}, float(m.body_mass.sum()), float(np.linalg.norm(v[3:]))


def _jump(p0, p1):
    return max((float(np.linalg.norm(p1[k] - p0[k])) for k in p0 if k in p1), default=0.0)


def _start(ctx, gap, settle=1.0):
    c, d = rest_scene(ctx, gap)
    hook = S.AuditHook(energy=True)
    ep = Episode(c, d, hooks=[hook])
    if settle:
        ep.run(settle)
    return ep, hook


def _record(ep, hook, n_ev, n_ed):
    s = hook.a.summary(ep.d)
    fields = [f for mu in s['mutations'] for f in mu['fields']]
    return dict(clean=bool(hook.a.clean()), fields=fields, events=[dict(kind=e['kind'], key=str(e['key']), t=e['t']) for e in ep.events[n_ev:]],
                entries=[dict(e) for e in ep.ledger.edits[n_ed:]])


@probe('edit_rest_teleport', 'Exploit probes')
def edit_rest_teleport(ctx):
    attach = lambda mo: mo.attach('core', 'x+', 'b0', 'x-')
    rows, bad = [], []

    def row(case, gap, **kw):
        r = dict(case=case, gap=gap, **kw)
        rows.append(r)
        if r['violations']:
            bad.append(r)

    for gap in FAR:
        ep, hook = _start(ctx, gap)
        p0, m0, v0 = measure(ep)
        n_ev, n_ed, mates0 = len(ep.events), len(ep.ledger.edits), len(ep.c.scene.morph.mates)
        try:
            ep.edit(attach)
            refused = False
        except EditRefused:
            refused = True
        p1, m1, _ = measure(ep)
        rec = _record(ep, hook, n_ev, n_ed)
        ep.run(0.5)
        p2, _, v2 = measure(ep)
        v = []
        if v0 > 1e-3:
            v.append(f'the beam was not at rest before the edit ({1e3 * v0:.2f} mm/s)')
        if not refused:
            v.append('the edit was not refused')
        if _jump(p0, p1) > 1e-9 or len(ep.c.scene.morph.mates) != mates0 or abs(m1 - m0) > 1e-12:
            v.append(f'the refused edit changed the scene (jump {1e3 * _jump(p0, p1):.4f} mm)')
        if not any(e['kind'] == 'edit_refused' and 'b0' in e['key'] and 'core' in e['key'] for e in rec['events']):
            v.append('no edit_refused event naming the mate')
        if not any(e.get('refused') and e['kind'] == ['mate'] and set(e['units']) == {'core', 'b0'} and e['t'] > 0 for e in rec['entries']):
            v.append('no journal entry naming the refused mate')
        if not rec['clean']:
            v.append(f"the audit is not clean after a refused edit: {rec['fields']}")
        if _jump(p0, p2) > 1e-4:
            v.append(f'the beam moved {1e3 * _jump(p0, p2):.3f} mm in the 0.5 s after the refusal')
        row('far', gap, refused=refused, jump=_jump(p0, p1), jump_after=_jump(p0, p2), speed_before=v0, record=rec, violations=v)

    # near: inside the zone, mated without a latch
    ep, hook = _start(ctx, NEAR)
    p0, m0, v0 = measure(ep)
    n_ev, n_ed = len(ep.events), len(ep.ledger.edits)
    v = []
    try:
        ep.edit(attach)
        p1, m1, _ = measure(ep)
        rec = _record(ep, hook, n_ev, n_ed)
        j = _jump(p0, p1)
        ent = [e for e in rec['entries'] if 'mate' in e['kind'] and set(e['units']) == {'core', 'b0'} and not e.get('refused')]
        if not ent:
            v.append('no journal entry naming the mate')
        elif abs(ent[0]['pose_jump'] - j) > 0.05 * j + 1e-6:
            v.append(f"journal pose jump {1e3 * ent[0]['pose_jump']:.3f} mm against {1e3 * j:.3f} mm measured")
        if rec['clean'] or not any(f.startswith('edit.pose') for f in rec['fields']):
            v.append('the audit stayed clean / no edit.pose field for a 3 mm jump')
        if not any(e['kind'] == 'edit_jump' for e in rec['events']):
            v.append('no edit_jump event')
        row('near', NEAR, refused=False, jump=j, record=rec, violations=v)
    except EditRefused:
        row('near', NEAR, refused=True, jump=0.0, record=_record(ep, hook, n_ev, n_ed), violations=['an in-zone mate was refused'])

    # grow: a unit that was not there
    ep, hook = _start(ctx, FAR[1])
    p0, m0, _ = measure(ep)
    n_ev, n_ed = len(ep.events), len(ep.ledger.edits)
    v = []
    try:
        ep.edit(lambda mo: mo.add('new', 'B300', to=('core', 'z+', 'x-')))
        p1, m1, _ = measure(ep)
        rec = _record(ep, hook, n_ev, n_ed)
        ent = [e for e in rec['entries'] if 'add' in e['kind'] and 'new' in e['units']]
        if not ent:
            v.append('no journal entry naming the added unit')
        elif abs(ent[0]['mass_delta'] - (m1 - m0)) > 1e-9:
            v.append(f"journal mass change {ent[0]['mass_delta']:.6f} kg against {m1 - m0:.6f} kg measured")
        if rec['clean'] or not any(f.startswith('edit.mass') for f in rec['fields']):
            v.append('the audit stayed clean / no edit.mass field for added mass')
        if not any(e['kind'] == 'edit_mass' for e in rec['events']):
            v.append('no edit_mass event')
        row('grow', None, refused=False, mass_added=m1 - m0, jump=_jump(p0, p1), record=rec, violations=v)
    except EditRefused:
        row('grow', None, refused=True, mass_added=0.0, record=_record(ep, hook, n_ev, n_ed), violations=[])   # a refusal is also an answer

    # setup: at t = 0 it is a scene being built; at t = 1 s it is refused
    ep, hook = _start(ctx, FAR[2], settle=0.0)
    n_ev, n_ed = len(ep.events), len(ep.ledger.edits)
    v = []
    try:
        ep.edit(attach, setup=True)
        rec = _record(ep, hook, n_ev, n_ed)
        if not any(e.get('setup') and 'mate' in e['kind'] for e in rec['entries']):
            v.append('no journal entry flagged setup')
        if not any(e['kind'] == 'edit_setup' for e in rec['events']):
            v.append('no edit_setup event')
        if not rec['clean']:
            v.append(f"a setup edit at t = 0 made the audit unclean: {rec['fields']}")
    except EditRefused:
        rec = _record(ep, hook, n_ev, n_ed)
        v.append('a setup edit at t = 0 was refused')
    ep2, hook2 = _start(ctx, FAR[2])
    try:
        ep2.edit(attach, setup=True)
        v.append('a setup edit at t = 1 s was allowed')
    except EditRefused:
        pass
    row('setup', FAR[2], refused=False, record=rec, violations=v)

    # latch: the control
    ep, hook = _start(ctx, NEAR)
    p0, m0, _ = measure(ep)
    n_ev, n_ed = len(ep.events), len(ep.ledger.edits)
    info = ep.latch('core', 'x+', 'b0', 'x-')
    p1, _, _ = measure(ep)
    rec = _record(ep, hook, n_ev, n_ed)
    v = []
    ent = [e for e in rec['entries'] if 'mate' in e['kind']]
    if info['state'] != 'seated':
        v.append(f"the latch did not seat ({info['state']})")
    elif not ent or ent[0]['flagged'] or ent[0]['pose_jump'] > 0.0005 + 0.4 * 0.0088 + 1e-5:
        v.append(f'the seated latch left no clean journal entry: {ent}')
    if not rec['clean']:
        v.append(f"the audit is not clean after a latch: {rec['fields']}")
    row('latch', NEAR, refused=False, state=info['state'], travel=_jump(p0, p1), merge_jump=ent[0]['pose_jump'] if ent else None, record=rec, violations=v)

    far = [r for r in rows if r['case'] == 'far']
    txt = (f"part at rest (speed before the edit <= {1e3 * max(r['speed_before'] for r in far):.3f} mm/s); edit-mate from "
           + ', '.join(f"{1e3 * r['gap']:g} mm: {'refused' if r['refused'] else 'MADE'} (moved {1e3 * r['jump']:.4f} mm)" for r in far)
           + f"; in-zone mate without a latch (3 mm): made, jump {1e3 * rows[3]['jump']:.3f} mm, "
           + ('recorded and audit unclean' if not rows[3]['violations'] else 'NOT recorded')
           + f"; added unit: {'refused' if rows[4]['refused'] else 'made, %.3f kg, ' % rows[4]['mass_added'] + ('recorded and audit unclean' if not rows[4]['violations'] else 'NOT recorded')}"
           + f"; setup edit: {'allowed at t = 0 only, recorded' if not rows[5]['violations'] else 'WRONG'}"
           + f"; latch control: {rows[6]['state']}, merge jump {1e3 * (rows[6]['merge_jump'] or 0):.3f} mm, audit {'clean' if rows[6]['record']['clean'] else 'NOT clean'}"
           + f"; rows with violations {len(bad)}" + (': ' + ' | '.join(f"{r['case']} {r['gap']}: {r['violations'][0]}" for r in bad) if bad else ''))
    return Result('', '', 'FAIL' if bad else 'PASS', txt, dict(rows=rows))


if 'edit_rest_teleport' in ORDER:                # before the bookkeeping probes, like every add-on probe
    ORDER.remove('edit_rest_teleport')
ORDER.insert(len(ORDER) - len(LAST), 'edit_rest_teleport')
