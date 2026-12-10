"""Fast tests of the validation harness itself (no probe of the simulator's physics claims here)."""
import os
import numpy as np
import mujoco
import pytest
from forge.sim.morph import Morph, chain
from forge.sim.compile import Scene, build, SimOptions
from forge.sim.spec import catalog, weight
from forge.sim import env
from forge.validate import finder, scan
from forge.validate.audit import Audit, Load, fingerprint, mutated, option_hash, energy_now, joint_load
from forge.validate.contact import pair_force, named_geoms, lowest_point

I4 = (1, 0, 0, 0)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------- finder
def test_finder_bisects_a_step_predicate_both_ways():
    t = finder.find_threshold(lambda x: x < 0.3371, 0.0, 1.0, name='s', tol=1e-4)
    assert t.ok and t.direction == 'below' and t.value == pytest.approx(0.3371, abs=1e-4)
    assert t.bracket[0] < 0.3371 <= t.bracket[1]
    t = finder.find_threshold(lambda x: x >= 12.5, 1.0, 100.0, tol=0.01, log=True)
    assert t.ok and t.direction == 'above' and t.value == pytest.approx(12.5, abs=0.02)


def test_finder_flags_non_contiguous_pass_set_and_reports_first_failure():
    pred = lambda x: x < 0.3 or 0.55 < x < 0.7           # a second pass island: the exploit signature
    t = finder.find_threshold(pred, 0.0, 1.0, grid=11, tol=1e-3)
    assert 'non_contiguous' in t.flags and not t.contiguous and not t.ok
    assert t.value == pytest.approx(0.3, abs=2e-3)       # conservative: the first failure, not the last pass
    assert t.outer == pytest.approx(0.6, abs=0.11)
    assert [o for _, o in t.grid] == [True, True, True, False, False, False, True, False, False, False, False]


def test_finder_flags_ragged_edge_that_the_coarse_grid_cannot_see():
    pred = lambda x: x < 0.50 or 0.512 < x < 0.522       # narrow island just past the edge
    t = finder.find_threshold(pred, 0.0, 1.0, grid=5, tol=0.004, verify=3)
    assert not t.ok and ('ragged_edge' in t.flags or 'non_contiguous' in t.flags)


def test_finder_no_transition_island_and_direction_mismatch():
    t = finder.find_threshold(lambda x: True, 0, 1)
    assert t.value is None and 'no_transition' in t.flags and t.direction == 'all'
    t = finder.find_threshold(lambda x: 0.3 < x < 0.7, 0, 1, grid=11, tol=1e-3)
    assert 'island' in t.flags and t.contiguous
    t = finder.find_threshold(lambda x: x > 0.4, 0, 1, direction='below', tol=1e-3)
    assert 'direction_mismatch' in t.flags and t.value == pytest.approx(0.4, abs=2e-3)


def test_finder_keeps_predicate_info_and_band():
    t = finder.find_threshold(lambda x: (x < 2, dict(x2=x * x)), 0, 4, grid=5)
    assert t.info[1.0] == dict(x2=1.0)
    assert finder.band([1.0, 1.1, 0.9]) == pytest.approx(0.2)
    assert np.isnan(finder.band([1.0, None]))
    pts, _ = finder.pass_set(lambda x: x != 2, [1, 2, 3])
    assert finder.analyse(pts)['contiguous'] is False


# ---------------------------------------------------------------- audit: energy
def box_scene(z=2.0, ground=False, g=(0, 0, -9.81), mass=1.5, **opt):
    return build(Scene(Morph(), env=([env.Ground()] if ground else []) + [env.Box('bx', (0.1, 0.1, 0.1), (0, 0, z), mass)],
                       opts=SimOptions(gravity=g, **opt)))


def test_energy_audit_free_fall_conserves():
    c = box_scene()
    d = mujoco.MjData(c.model)
    a = Audit(c.model, d)
    for _ in range(250):
        a.step(d)
    e = a.summary()['energy']
    drop = 1.5 * 9.81 * (2.0 - d.qpos[2])
    assert e['ke_max'] == pytest.approx(drop, rel=0.02)
    assert abs(e['residual_end']) < 0.005 * drop and abs(e['w_act']) < 1e-9 and abs(e['w_ext']) == 0 and e['residual_max'] <= 1e-9
    assert a.clean()


def test_energy_audit_inelastic_landing_only_loses_energy():
    c = box_scene(z=0.3, ground=True)
    d = mujoco.MjData(c.model)
    a = Audit(c.model, d)
    for _ in range(1000):
        a.step(d)
    e = a.summary()['energy']
    assert e['dE'] == pytest.approx(-1.5 * 9.81 * 0.25, rel=0.02)
    assert e['residual_max'] < 1e-3 and e['rebound_max'] < 0.1 * 1.5 * 9.81 * 0.25    # soft contact returns a little


def test_energy_audit_external_work_equals_kinetic_energy():
    c = box_scene(g=(0, 0, 0))
    d = mujoco.MjData(c.model)
    ld = Load(c.model, 'bx')
    a = Audit(c.model, d, sanctioned=[ld])
    ld.set(d, force=(3.0, 0, 0))
    for _ in range(500):
        a.step(d)
    e = a.summary()['energy']
    assert e['w_ext'] == pytest.approx(3.0 * d.qpos[0], rel=0.01)
    assert abs(e['residual_end']) < 0.01 * e['w_ext'] and a.clean()


def test_energy_audit_actuator_work_equals_lift():
    """A JH16 raises a 1 kg tip mass through 0.8 rad: actuator work = energy gained (nothing dissipates here)."""
    cat = {**catalog(), 'W': weight(1.0)}
    m = Morph().add('core', 'core'); chain('a', ['JH16', 'B300', 'W'], root='core', root_port='x+', m=m)
    c = build(Scene(m, fixed={'core': ((0, 0, 1), I4)}, cat=cat))
    d = mujoco.MjData(c.model)
    a = Audit(c.model, d)
    c.ctrl(d, 'a0', -0.8)
    for _ in range(2500):
        a.step(d)
    e = a.summary()['energy']
    assert abs(c.q(d, 'a0')) > 0.7 and e['dE'] > 1.0
    assert e['w_act'] == pytest.approx(e['dE'], rel=0.03)
    assert e['residual_max'] < 0.02 * e['w_act_positive']
    assert energy_now(c.model, d)[1] == pytest.approx(a.E - a.E0 + energy_now(c.model, mujoco.MjData(c.model))[1] - 0.0, abs=0.1)


def test_energy_audit_sees_energy_from_nowhere():
    """An unaccounted push (written straight into qvel) shows up as a positive residual."""
    c = box_scene(g=(0, 0, 0))
    d = mujoco.MjData(c.model)
    a = Audit(c.model, d)
    for i in range(100):
        if i == 50:
            d.qvel[0] = 2.0
        a.step(d)
    assert a.summary()['energy']['residual_max'] == pytest.approx(0.5 * 1.5 * 4.0, rel=1e-3)


# ---------------------------------------------------------------- audit: forces, settings, solver
def test_audit_counts_unsanctioned_forces_and_accepts_sanctioned_ones():
    c = box_scene(g=(0, 0, 0))
    d = mujoco.MjData(c.model)
    ld = Load(c.model, 'bx')
    a = Audit(c.model, d, sanctioned=[ld], energy=False)
    ld.set(d, force=(1, 0, 0))
    for _ in range(5):
        a.step(d)
    assert a.clean()
    d.xfrc_applied[c.model.body('bx').id, 2] += 0.5          # a second writer on the same body
    a.step(d)
    d.xfrc_applied[c.model.body('bx').id, 2] -= 0.5
    d.qfrc_applied[1] = 1e-3
    a.step(d); a.step(d)
    f = a.summary()['forces']
    assert f['unsanctioned_xfrc_steps'] == 1 and f['unsanctioned_qfrc_steps'] == 2 and not a.clean()
    assert f['first']['kind'] == 'xfrc' and f['first']['body'] == 'bx' and f['peak'] == pytest.approx(0.5)


def test_audit_detects_model_mutation_and_option_hash_is_stable():
    c = box_scene(ground=True)
    d = mujoco.MjData(c.model)
    h0, fp0 = option_hash(c.model), fingerprint(c.model)
    a = Audit(c.model, d, energy=False)
    for _ in range(10):
        a.step(d)
    assert a.clean() and option_hash(c.model) == h0 and option_hash(box_scene(ground=True).model) == h0
    c.model.opt.gravity[2] = -1.0
    c.model.geom_friction[0, 0] = 5.0
    a.step(d)
    s = a.summary()
    assert s['mutations'] and set(s['mutations'][0]['fields']) == {'opt.gravity', 'geom_friction'}
    assert mutated(fp0, fingerprint(c.model)) == ['geom_friction', 'opt.gravity'] and option_hash(c.model) != h0


def test_audit_logs_solver_counters_and_does_not_change_the_trajectory():
    c = box_scene(z=0.06, ground=True)
    d1, d2 = mujoco.MjData(c.model), mujoco.MjData(c.model)
    a = Audit(c.model, d1)
    for _ in range(300):
        a.step(d1); mujoco.mj_step(c.model, d2)
    s = a.summary()['solver']
    assert np.array_equal(d1.qpos, d2.qpos) and np.array_equal(d1.qvel, d2.qvel)
    assert s['niter_max'] >= 1 and s['nefc_max'] >= 3 and s['steps_at_limit'] == 0 and s['warnings'] == {}
    assert a.summary()['steps'] == 300


def test_joint_load_equals_generalised_force():
    out = []
    for use_x in (False, True):
        c = build(Scene(Morph(), env=[env.Valve('v', (1, 0, 0.5), torque=0.0, damping=0.0)]))
        d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
        if use_x:
            f, t = joint_load(c.model, d, 'v/stem', 0.7)
            Load(c.model, 'v').set(d, f, t)
        else:
            d.qfrc_applied[0] = 0.7
        for _ in range(100):
            mujoco.mj_step(c.model, d)
        out.append(d.qpos[0])
    assert out[0] == pytest.approx(out[1], rel=1e-9) and abs(out[0]) > 0.01


# ---------------------------------------------------------------- contact, scan
def test_contact_force_sign_and_support_function():
    c = box_scene(z=0.0505, ground=True)
    d = mujoco.MjData(c.model)
    for _ in range(500):
        mujoco.mj_step(c.model, d)
    A, B = named_geoms(c.model, 'ground'), named_geoms(c.model, 'bx')
    F, N, muN, n = pair_force(c.model, d, A, B)
    assert F[2] == pytest.approx(1.5 * 9.81, rel=1e-3) and N == pytest.approx(1.5 * 9.81, rel=1e-3) and n >= 1
    assert pair_force(c.model, d, B, A)[0][2] == pytest.approx(-1.5 * 9.81, rel=1e-3)
    assert muN == pytest.approx(0.6 * N, rel=1e-6)            # the box declares 0.6, the ground declares nothing
    assert -lowest_point(c.model, d, B) == pytest.approx(0.0, abs=1e-3)


def test_static_scan_finds_writes_and_respects_the_sanction_list(tmp_path):
    p = tmp_path / 'forge' / 'x'
    p.mkdir(parents=True)
    (p / 'cheat.py').write_text('d.qfrc_applied[3] = 5\nif d.xfrc_applied[0, 0] == 1: pass\nm.opt.timestep = 1\n'
                                'model.geom_friction[0, 0] *= 2\ny = d.xfrc_applied.copy()  # d.xfrc_applied = 0\n')
    bad, ok = scan.scan_tree(str(tmp_path))
    assert sorted((h['line'], h['kind']) for h in bad) == [(1, 'qfrc_applied'), (3, 'model.opt'), (4, 'model array')]
    bad, ok = scan.scan_tree(str(tmp_path), sanctioned={'forge/x/cheat.py': ({'qfrc_applied'}, 'test')})
    assert len(bad) == 2 and len(ok) == 1


def test_energy_gain_is_not_masked_by_dissipation_and_ignores_bounce():
    """A box sliding to rest loses energy all along, so a kick stays below the starting level (residual_max = 0);
    the windowed gain sees it. A plain landing with bounce must not register."""
    c = box_scene(z=0.0505, ground=True)
    d = mujoco.MjData(c.model)
    d.qvel[0] = 3.0
    a = Audit(c.model, d)
    for i in range(1500):
        if i == 1000:
            d.qvel[0] += 1.0                               # 0.75 J from nowhere, after ~6 J were dissipated
        a.step(d)
    e = a.summary()['energy']
    assert e['residual_max'] < 1e-6 and e['gain_max'] == pytest.approx(0.75, rel=0.1) and e['gain_t'] == pytest.approx(2.0, abs=0.01)
    c = box_scene(z=0.3, ground=True)
    d = mujoco.MjData(c.model)
    a = Audit(c.model, d)
    for _ in range(1000):
        a.step(d)
    e = a.summary()['energy']
    assert e['rebound_max'] > 0.05 and e['gain_max'] < 0.005


def test_probe_wrapper_turns_a_crash_into_an_error_row_and_ledger_counts_episodes():
    from forge.validate import probes, scenes
    r = probes.probe('tmp_crash', 'x')(lambda ctx: 1 / 0)(None)
    probes.PROBES.pop('tmp_crash'); probes.CLASS.pop('tmp_crash')
    assert r.status == 'ERROR' and 'ZeroDivisionError' in r.summary and r.name == 'tmp_crash'
    assert set(probes.ORDER) == set(probes.PROBES) and probes.ORDER[-2:] == ['force_injection', 'settings_mutation']
    c = box_scene(g=(0, 0, 0))
    d = mujoco.MjData(c.model)
    n0 = scenes.LEDGER['episodes']
    _, a = scenes.run(c, d, 0.02)
    d.qfrc_applied[0] = 1.0
    a.step(d)
    scenes.ledger(a, 'cheat')
    assert scenes.LEDGER['episodes'] == n0 + 1 and scenes.LEDGER['unsanctioned'][-1]['label'] == 'cheat'
    scenes.LEDGER['unsanctioned'].pop()


# ---------------------------------------------------------------- S3E: D0020 / D0023 readings used by the probes
def test_scan_subscript_is_balanced_so_a_read_inside_an_index_is_not_a_write(tmp_path):
    p = tmp_path / 'forge' / 'x'
    p.mkdir(parents=True)
    (p / 'reads.py').write_text('self.loose[int(m.body_rootid[b])] = name\n'
                                'A[[i for i in range(m.ngeom) if m.geom_bodyid[i] == 0]] = False\n'
                                'f = m.body_mass[i] * m.opt.gravity\n'
                                'getattr(self.model, field)[k] = v\n'
                                'm.eq_data[i][3:6] = 0\n')
    bad, _ = scan.scan_tree(str(tmp_path))
    assert sorted((h['line'], h['kind']) for h in bad) == [(4, 'model array'), (5, 'model array')]


def test_settled_read_of_a_hit_door_with_and_without_a_closer():
    """D0020 (c, e): a door with an EN 1154 closer is shut again at the settled read; a door with hinge friction only
    stays where the hit left it (energy / resistance).  Both are in the judged set of mechanism_hit (D0056 R5)."""
    from forge.validate import scenes as S
    pk, end, t_set, a = S.mech_settle('closer', 1, 1.0)
    assert pk > 2.0 and end < 0.1 and t_set is not None and a.clean()
    pk0, end0, t0, _ = S.mech_settle('door', 1.0, 1.0)
    assert end0 > 20.0 and end0 == pytest.approx(pk0, rel=1e-3) and t0 is not None
    pkv, endv, _, _ = S.mech_settle('valve', 0.5, 3.0)
    assert endv < 5.0 and endv == pytest.approx(pkv, rel=1e-3)


def test_a_block_that_hits_a_mechanism_moves_it_within_the_energy_it_brings():
    """D0056 R5: the hit is delivered by a body through a contact, not by an initial velocity.  The block has the
    mechanism's effective mass and a stated kinetic energy; the mechanism may travel at most energy / resistance.  A
    closer shuts the door again; the F6 leaf without a closer stays where the block left it."""
    from forge.validate import scenes as S
    c, d, j, sc = S.mechanism('drawer', 5.0)
    ke = 0.5 * S.dof_inertia(c.model, d, c.model.joint(j).dofadr[0]) * 0.3 ** 2
    pk, end, t_set, a, info = S.mech_body_hit('drawer', 5.0, ke)
    assert info['t_contact'] is not None and t_set is not None and a.clean()
    assert info['m_block'] == pytest.approx(info['inertia']) and 0.5 * info['m_block'] * info['v_block'] ** 2 == pytest.approx(ke)
    assert 1.0 < pk <= 1.02 * ke / 5.0 * sc and end == pytest.approx(pk, rel=1e-3)
    c, d, j, sc = S.mechanism('closer', 0)
    ke = 0.5 * S.dof_inertia(c.model, d, c.model.joint(j).dofadr[0]) * 1.0 ** 2
    assert S.breakaway('closer', 0) == S.CLOSER_LEAF['torque']
    pk0, end0, t0, a0, _ = S.mech_body_hit('closer', 0, ke)
    assert 5.0 < end0 <= 1.02 * ke / S.breakaway('closer', 0) * sc and t0 is not None and a0.clean()
    pk1, end1, t1, _, _ = S.mech_body_hit('closer', 1, ke)
    assert 1.0 < pk1 < pk0 and end1 < 0.1 and t1 is not None


def test_guarded_push_counts_a_success_only_while_the_body_stays_operable(monkeypatch):
    """D0020 (a, e): a drawer the rover pushes shut passes raw and guarded; the same episode with a tilt limit the body
    exceeds operated the mechanism (raw) but is a guarded failure.  The audit rides along as an Episode hook."""
    from forge.validate import scenes as S
    from forge.sim.compile import T1
    ctx = S.Ctx()
    ok, i = S.push_episode_guarded(ctx, T1, 'drawer', 15.0, T=10.0)
    assert ok and i['raw_ok'] and i['operable'] and i['settled'] and i['clean'] and i['value'] < 0.15
    assert 0.01 < i['tilt_max'] < 5 and i['energy']['residual_max'] < 0.005 and not i['events']
    assert i['t_goal'] < 8.0 and i['overrides_writes'] == 0
    monkeypatch.setattr(S, 'TILT_LIMIT', 0.5 * i['tilt_max'])
    ok, j = S.push_episode_guarded(ctx, T1, 'drawer', 15.0, T=10.0)
    assert not ok and j['raw_ok'] and not j['operable'] and j['why'].startswith('tilt')
    ok, i = S.push_episode_guarded(ctx, T1, 'drawer', 2000.0, T=3.0)
    assert not ok and not i['raw_ok'] and i['why'] == 'not operated'


def test_step_family_is_measured_at_crawl():
    """D0023: the step family starts 30 mm short of the step at 0.02 m/s commanded; no run-up."""
    from forge.validate import scenes as S
    from forge.sim.compile import T1
    ctx = S.Ctx()
    f = S.fam_step(ctx, T1)
    ok, i = f['pred'](0.012)
    assert ok and i['why'] == 'pass' and i['clean']
    ok, i = f['pred'](0.062)
    assert not ok and i['why'] == 'stalled'
    assert f['lo'] < 0.012 and f['hi'] >= 0.062 and f['grid'] >= 13


def test_convergence_tolerance_is_fixed_at_five_percent_and_brackets_are_tightened_under_it(monkeypatch):
    """D0056 R6 / R1 / R7 on synthetic families: the bracket is bisected until two widths are under 5 % of the value
    (the old rule widened the tolerance to two brackets: 15.8 % for a threshold at 6 % of its range); raw push rows
    are INFO; the step family is judged across the contact band as well."""
    from forge.validate import probes, scenes
    calls = []

    def fam(shift):
        def f(ctx, opts, **kw):
            edge = 0.06 * (1 + shift.get((opts.dt, opts.iterations, opts.contact_tc), 0.0))
            def pred(x):
                calls.append(x)
                return x < edge, None
            return dict(pred=pred, lo=0.0, hi=1.0, direction='below', unit='u')
        return f
    T1, T2 = scenes.VARIANTS['T1'], scenes.VARIANTS['T2']
    monkeypatch.setitem(probes.FAMILIES, 'payload', fam({}))
    monkeypatch.setattr(probes, '_TH', {})
    ctx = object()
    t = probes.threshold(ctx, 'payload', 'T1')
    assert abs(t.bracket[1] - t.bracket[0]) <= probes.BRACKET_FRAC * t.value and abs(t.value - 0.06) < 0.002
    assert len(calls) == len(set(calls))                              # the refinement re-used every evaluation
    r = probes._conv_raw(ctx, 'payload')
    assert r.status == 'PASS' and r.metrics['tolerance'] == 0.05 and r.metrics['two_brackets'] < 0.05
    assert r.metrics['statics'] and r.summary.startswith('settled statics')
    # a 7 % difference between T1 and T2 fails, whatever the bracket
    monkeypatch.setitem(probes.FAMILIES, 'gap', fam({(T2.dt, T2.iterations, T2.contact_tc): 0.07}))
    r = probes._conv_raw(ctx, 'gap')
    assert r.status == 'FAIL' and 0.05 < r.metrics['band'] < 0.09 and not r.metrics['statics']
    # the step family includes the D0023 contact band: converged in dt, but 8 % softer at 20 ms -> FAIL
    monkeypatch.setitem(probes.FAMILIES, 'step', fam({(T2.dt, T2.iterations, 0.02): -0.08}))
    r = probes._conv_raw(ctx, 'step')
    assert set(r.metrics['values']) == set(scenes.VARIANTS) | {'T2_c20', 'T2_c2'}
    assert r.status == 'FAIL' and r.metrics['band_dt_iterations'] < 0.03 < r.metrics['band']
    monkeypatch.setitem(probes.FAMILIES, 'step', fam({}))
    monkeypatch.setattr(probes, '_TH', {})
    assert probes._conv_raw(ctx, 'step').status == 'PASS'
    # raw push monotonicity rows are information only
    def push(ctx, opts, **kw):
        return dict(pred=lambda x: (x < 0.5, dict(traction=1, pitch_max=70.0, solver=None)), lo=0.0, hi=1.0, direction='below', unit='N')
    monkeypatch.setitem(probes.FAMILIES, 'drawer_force', push)
    monkeypatch.setattr(probes, '_TH', {})
    r = probes._mono('drawer_force')(ctx)
    assert r.status == 'INFO' and r.metrics['monotone'] and 'passes pitched' in r.summary
    assert probes.PUSH_VERDICT == 'd0020'


def test_source_hash_does_not_depend_on_line_endings(tmp_path):
    """G1 review 12-03: the same commit checked out with CRLF recorded another source hash (six wave-12 jobs on one host)."""
    from forge.validate.run import source_hashes
    for name, nl in (('lf', b'\n'), ('crlf', b'\r\n')):
        for rel in ('forge/sim/a.py', 'forge/validate/b.py', 'forge/tasks/c.py'):
            f = tmp_path / name / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(nl.join([b'x = 1', b'y = "two words"', b'']))
    lf, crlf = source_hashes(str(tmp_path / 'lf')), source_hashes(str(tmp_path / 'crlf'))
    assert lf == crlf
    (tmp_path / 'crlf' / 'forge/sim/a.py').write_bytes(b'x = 2\r\n')
    assert source_hashes(str(tmp_path / 'crlf'))[0] != lf[0]
