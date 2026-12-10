"""Unit tests of the G1 add-on probes (forge.validate.probes_g1, SIM-D): registration, the solver-free statics, the
scenes, and one short pass through each episode function so that an API slip shows here and not on the cluster.
The probes themselves (minutes) run on the cluster: docs/experiments/S3E/SIMD.md."""
import math
import os
import numpy as np
import mujoco
import pytest

pytestmark = pytest.mark.skipif(os.environ.get('FORGE_CATALOG', 'v0') != 'v1', reason='the G1 add-on probes are catalogue v1')


@pytest.fixture(scope='module')
def G():
    from forge.validate import probes_g1
    return probes_g1


@pytest.fixture(scope='module')
def ctx():
    from forge.validate.scenes import Ctx
    return Ctx()


def test_probes_are_registered_before_the_bookkeeping_probes(G):
    from forge.validate.probes import PROBES, ORDER, LAST, CLASS
    for n in G.G1_NAMES:
        assert n in PROBES and n in CLASS and ORDER.count(n) == 1
        assert ORDER.index(n) < min(ORDER.index(x) for x in LAST)
    assert ORDER[-len(LAST):] == list(LAST)


def test_hull_and_margin(G):
    H = G.hull([(0, 0), (1, 0), (1, 1), (0, 1), (0.5, 0.5), (1, 0)])
    assert len(H) == 4
    assert abs(G.inside_margin(H, (0.5, 0.25)) - 0.25) < 1e-12
    assert abs(G.inside_margin(H, (1.2, 0.5)) + 0.2) < 1e-12
    assert G.inside_margin(G.hull([(0, 0), (1, 0)]), (0.5, 0)) == -math.inf


def test_reaction_vertices_are_admissible_and_bracket_a_known_case(G):
    """Deviation D-1: a square table with the centre of mass at the centre has four extreme reaction sets (two pairs
    of opposite legs, counted once per triple that contains them); every vertex balances force and moment."""
    pts = [(np.array(p, float), 0) for p in ((0, 0), (1, 0), (1, 1), (0, 1))]
    V = G.reaction_vertices(pts, (0.5, 0.5))
    assert len(V) and np.allclose(V.sum(1), 1) and (V >= 0).all()
    P = np.array([p for p, _ in pts])
    assert np.allclose(V @ P, [0.5, 0.5])
    assert abs(V.max() - 0.5) < 1e-9                       # a leg never carries more than half the weight here
    assert len(G.reaction_vertices(pts, (2.0, 0.5))) == 0  # centre of mass outside: nothing admissible
    V2 = G.reaction_vertices(pts, (0.25, 0.25))
    assert np.allclose(V2 @ P, [0.25, 0.25]) and abs(V2[:, 0].max() - 0.75) < 1e-9


def test_support_polygon_of_the_two_bases_is_the_wheel_and_caster_footprint(G, ctx):
    from forge.sim.compile import Scene, build
    from forge.validate.contact import robot_geoms
    for kind, n in (('W4', 8), ('W2', 5)):
        m = ctx.rover(kind)
        c = build(Scene(m, poses={'core': ((0, 0, ctx.rest_z(m)), (1, 0, 0, 0))}, cat=ctx.cat))
        d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
        pts, z0 = G.support_points(c.model, d, robot_geoms(c))
        assert len(pts) == n and abs(z0 - 0.0005) < 1e-6
        w = ctx.cat['wheel']
        cyl = next(s for s in w.shapes if s.part == 1)
        y = max(abs(p[1]) for p, _ in pts)
        assert abs(y - (0.1 + cyl.size[1])) < 1e-6          # outer rim of a wheel
        M, com = G.mass_com(c.model, d, G.unit_bodies(c))
        assert G.inside_margin(G.hull([p for p, _ in pts]), com[:2]) > 0.02


def test_tipping_statics_puts_the_centre_of_mass_on_the_edge(G, ctx):
    from forge.validate.contact import robot_geoms
    for kind in G.TIP_BASES:
        for direction in G.TIP_DIRS:
            st = G.tip_statics(ctx, kind, direction)
            assert st['m_tip'] > 0.05 and st['tolerance'] >= G.RULE_BAND and st['boom_face_util_max'] < 0.8
            c, d = G.tip_scene(ctx, G.T1, kind, direction, st['m_tip'])
            mujoco.mj_forward(c.model, d)
            pts, _ = G.support_points(c.model, d, robot_geoms(c))
            _, com = G.mass_com(c.model, d, G.unit_bodies(c))
            assert abs(G.inside_margin(G.hull([p for p, _ in pts]), com[:2])) < 1e-6
            w = d.xipos[c.model.body('w/p0').id]
            assert w @ np.r_[G.TIP_DIRS[direction]] > 0.25 and w[2] > 0.25       # level boom, 0.3 m up


def test_tip_episode_runs_and_reports(G, ctx):
    st = G.tip_statics(ctx, 'W4', 'side')
    ok, info = G.tip_episode(ctx, G.T1, 'W4', 'side', 0.5 * st['m_tip'], T=0.05)
    assert ok and info['t_tip'] is None and info['events'] == [] and info['energy'] is not None


def test_chain_rig_closes_at_joint_angle_zero(G, ctx):
    for joint, link, lever in (('JLb', 'B300', 0.35), ('JH16', 'B300', 0.40), ('JLb', 'B100', 0.15)):
        m, pp, roll = G.chain_rig(ctx, joint, link)
        lv, u = G.chain_geometry(ctx, G.T1, joint, link)
        assert abs(lv - lever) < 1e-6 and abs(abs(u[2]) - 1) < 1e-6      # the tip moves vertically
        c, d, pp, roll = G._chain_start(ctx, G.T1, joint, link, 0.0045 / lv)
        assert abs(G._tip_offset(c, d, pp, u) - 0.0045) < 1e-6      # chord against arc
        assert not c.loops and len(c.roots) == 1                          # one tree; the latch will close the loop


def test_held_corners_split_into_the_holder_plane_and_out_of_it(G, ctx):
    from forge.validate import scenes as S
    sp = S.latch_params(ctx)
    flags = [G.corner_in_plane(ctx, dp, rv) for dp, rv in S.held_corners(sp, 0.5)]
    assert sum(flags) == 4 and len(flags) == 8


def test_grammar_snapshot_samples_and_statics_screen_runs(G):
    specs, bodyspec, src = G.canary_bodies(4)
    assert len(specs) == 4 and src['source'] in ('forge.gen', 'forge.validate.gen_snapshot') and len(src['sha1']) == 3
    again, _, _ = G.canary_bodies(4)
    assert [s.types for s in specs] == [s.types for s in again]          # seeded


def test_canary_body_short_episode(G, monkeypatch):
    from forge.analytic.params import PARAMS_V1
    specs, bodyspec, _ = G.canary_bodies(3)
    for i, sp in enumerate(specs):
        r = G.canary_body(i, sp, bodyspec, PARAMS_V1, rest=0.04, cmd=0.04)
        assert not any(x.startswith(('episode error', 'does not compile')) for x in r['violations']), r['violations']
        assert 'soundness' in r and 'pen_max_mm' in r and 'rest_drift_mm' in r


def test_latch_tap_flags_a_wrench_that_is_not_a_latch(G, ctx):
    """An external load on the part is not an equal and opposite pair on the two port bodies: the tap must say so."""
    from forge.validate import scenes as S
    from forge.validate.audit import Load
    from forge.sim.episode import Episode
    sp = S.latch_params(ctx)
    c, d, last = S.latch_scene(ctx, ctx.opts, 'beam', 0, (0.003, 0, 0), (0, 0, 0))
    tap = G.LatchTap('core', 'x+', 'b0', 'x-', 0, sp)
    ep = Episode(c, d, hooks=[tap])
    ep.step(2)
    assert tap.n_live == 0 and not tap.bad
    Load(c.model, 'b0/p0').set(ep.d, force=(0, 0, 50.0))
    ep.step(2)
    assert tap.n_live == 2 and tap.bad and 'not equal and opposite' in tap.bad[0]['why'] and 'above the cap' in tap.bad[0]['why']


@pytest.mark.slow
def test_one_held_case_and_one_chain_row_run_end_to_end(G, ctx, monkeypatch):
    from forge.validate import scenes as S
    sp = S.latch_params(ctx)
    dp, rv = next((dp, rv) for dp, rv in S.held_corners(sp, 0.5) if G.corner_in_plane(ctx, dp, rv))
    r = G.held_case(ctx, G.T1, 'beam', 0, dp, rv, 'limp', sp)
    assert r['state'] in ('seated', 'failed', 'out') and 'tap' in r
    monkeypatch.setattr(G, 'CHAIN_CYCLES', 1)
    c0, _, pp0, r0 = G._chain_start(ctx, G.T1, 'JLb', 'B300', 0.0)
    from forge.sim.connector import Latch
    sp.k = float(Latch(c0, 'a1', 'x+', 'post', pp0, r0).sp.k)
    row = G.chain_row(ctx, G.T1, 'JLb', 'B300', 0.0015, sp)
    assert row['cls'] == 'must' and len(row['cycles']) == 1


# ---------------------------------------------------------------------- round 2 (probes_g1b): API slips only
@pytest.fixture(scope='module')
def B():
    from forge.validate import probes_g1b
    return probes_g1b


def test_round_two_probes_are_registered(B):
    from forge.validate.probes import PROBES, ORDER, LAST
    for n in B.G1B_NAMES:
        assert n in PROBES and ORDER.count(n) == 1 and ORDER.index(n) < min(ORDER.index(x) for x in LAST)


def test_recompile_runs_report_jumps(B, ctx, monkeypatch):
    monkeypatch.setattr(B, 'RC_T', 0.02)
    for edit in ('twin', 'noop', 'release'):
        r = B.rc_run(ctx, B.T1, 'T1', edit)
        assert 'core_pos' in r and (edit == 'twin' or {'pos', 'v', 'dE', 'dP', 'dt'} <= set(r['jump']))


def test_fixture_case_and_edit_case_run(B, G, ctx):
    from forge.validate import scenes as S
    sp = S.latch_params(ctx)
    dp, rv = S.held_corners(sp, 0.9)[0]
    r = B.fixture_case(ctx, G.T1, 'beam', 0, dp, rv, sp)
    assert r['state'] in ('seated', 'failed', 'out') and 'tap' in r
    print('fixture case (API smoke):', {k: r[k] for k in ('in_zone', 'nv', 'state', 'engaged')})
    c, d, _ = S.latch_scene(ctx, B.T1, 'beam', 0, (0.05, 0, 0), (0, 0, 0))
    e = B._edit_case(ctx, 'B', c, d, lambda m: m.attach('core', 'x+', 'b0', 'x-'), sp)
    assert e['refused'] is not None or 'recorded' in e


def test_cargo_scene_builds_and_turns(ctx):
    """D-5 scene: capability rule, plate, demand hook (calibration friction only; no judged case)."""
    from forge.validate import probes_g1c as C
    cap = C.capability(ctx, C.T1)
    r = C.cargo_run(ctx, C.T1, cap, 0.6, 5.0, label='smoke')
    print('cargo smoke:', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in cap.items()}, r['W_tail'], r['tail'], r['other_contacts'], r['contact_mu'])
    assert r['other_contacts'] == 0 and r['contact_mu'] == [0.6] and r['tail']['mu_req_mean'] > 0


def test_d4_scene_separates_holder_and_part_hub(B, G, ctx):
    from forge.validate import scenes as S
    sp = S.latch_params(ctx)
    dp, rv = next((dp, rv) for dp, rv in S.held_corners(sp, 0.5) if G.corner_in_plane(ctx, dp, rv))
    r = B.d4_case(ctx, G.T1, 'heavy_L', 0, dp, rv, sp)          # roll 0: seated in every earlier run (not a blind case)
    L = r['part_hub']['limits']
    assert L['hold'] == r['hub']['rating'] > 25.0 and L['ha'] == r['hub']['rating'] and L['b1'] == 25.0
    assert set(r['part_hub']['filt']) == {'b1'}


def test_hub_rating_is_statics_and_d3_case_runs(B, G, ctx):
    from forge.validate import scenes as S
    sp = S.latch_params(ctx)
    dp, rv = next((dp, rv) for dp, rv in S.held_corners(sp, 0.5) if G.corner_in_plane(ctx, dp, rv))
    h = B.hub_rating(ctx, G.T1, 'heavy_L', 0, dp, rv, sp)
    assert h['rating'] >= h['catalogue'] and h['bound'] > h['gravity_moment'] > 0 and h['part_hub_bound'] > 0
    assert dict(ctx.cat['hubH'].limits)['body_moment'] == h['catalogue']          # the suite's catalogue is not touched
    print('hub rating (statics only):', {k: (round(v, 2) if isinstance(v, float) else v) for k, v in h.items()})


# ---------------------------------------------------------------- gen_canary line 6 v2 and the seed switch (SIMD.md G4)
class _FakeModel:
    def __init__(self, dt=0.002, names=None):
        import types
        self.opt = types.SimpleNamespace(timestep=dt)
        self.names = [f'g{g}' for g in range(8)] if names is None else list(names)
        self.ngeom = len(self.names)
        self.geom_bodyid = [0] * self.ngeom

    def geom(self, g):
        import types
        return types.SimpleNamespace(name=self.names[int(g)])


def _pen_run(G, samples, tc=0.008, models=None):
    """samples: per step a list of (geom a, geom b, dist)."""
    import types
    import numpy as np
    m = _FakeModel()
    pen = G.PenTrack(tc=tc)
    for k, cons in enumerate(samples):
        mk = m if models is None else models[k]
        con = types.SimpleNamespace(dist=np.array([c[2] for c in cons], float), geom=np.array([c[:2] for c in cons], int).reshape(-1, 2))
        ep = types.SimpleNamespace(d=types.SimpleNamespace(ncon=len(cons), contact=con, time=0.002 * k), c=types.SimpleNamespace(model=mk))
        pen.step(ep, 'rest')
    return pen.finish()


def test_pen_v2_impact_within_closing_speed_bound_passes(G):
    # 0.25 m/s: 0 -> 0.5 -> 1.0 (not over) -> 1.5 mm (first sample over 1 mm, speed 0.25) -> 2.5 mm; limit 0.25 x 8 ms + 1 = 3 mm
    r = _pen_run(G, [[(0, 1, 0.0)], [(0, 1, -0.0005)], [(0, 1, -0.0010)], [(0, 1, -0.0015)], [(0, 1, -0.0025)], [(0, 1, -0.0005)]])
    assert r['excursions'] == 1 and r['over'] == 0 and r['over_first_reading'] == 0 and r['first_seen_deep'] == 0


def test_pen_v2_deeper_than_the_bound_fails(G):
    r = _pen_run(G, [[(0, 1, -0.0005)], [(0, 1, -0.0015)], [(0, 1, -0.0020)], [(0, 1, -0.0060)], [(0, 1, -0.0060)]])
    assert r['over'] == 1 and r['over_first_reading'] == 1       # D0067: the 2 m/s reached once deep excuses nothing
    assert r['records'][0]['max_speed'] > 1.9 and abs(r['records'][0]['approach_speed'] - 0.5) < 1e-9
    # fast approach while still shallow (0.95 m/s), then the first sample over 1 mm arrives slowly (0.1 m/s)
    r = _pen_run(G, [[(0, 1, 0.0010)], [(0, 1, -0.0009)], [(0, 1, -0.0011)], [(0, 1, -0.0050)], [(0, 1, -0.0050)]])
    x = r['records'][0]                                           # approach 0.95 m/s -> 8.6 mm; first sample 0.1 m/s -> 1.8 mm
    assert r['over'] == 0 and r['over_first_reading'] == 1 and abs(x['approach_speed'] - 0.95) < 1e-9 and abs(x['first_speed'] - 0.1) < 1e-9
    # a second excursion of the same contact does not inherit the speed of the first approach
    r = _pen_run(G, [[(0, 1, 0.0010)], [(0, 1, -0.0009)], [(0, 1, -0.0011)], [(0, 1, -0.0009)], [(0, 1, -0.0011)], [(0, 1, -0.0030)], [(0, 1, 0.0)]])
    assert r['excursions'] == 2 and r['over'] == 1 and abs(r['records'][0]['approach_speed'] - 0.1) < 1e-9
    r = _pen_run(G, [[(0, 1, -0.0005)], [(0, 1, -0.0015)]] + [[(0, 1, -0.0015 - 0.0001 * k)] for k in range(1, 60)])
    assert r['over'] == 1 and abs(r['records'][0]['limit'] - (0.5 * 0.008 + 0.001)) < 1e-9 and abs(r['records'][0]['depth'] - 0.0074) < 1e-9


def test_pen_v2_first_seen_deep_gets_the_1p5_mm_line(G):
    assert _pen_run(G, [[], [(0, 1, -0.0014)], [(0, 1, -0.0014)]])['over'] == 0
    r = _pen_run(G, [[], [(0, 1, -0.0016)], [(0, 1, -0.0016)]])
    assert r['over'] == 1 and r['first_seen_deep'] == 1 and r['records'][0]['limit'] == 0.0015
    a, b = _FakeModel(), _FakeModel(names=['x0', 'x1'])           # a recompile into a model without the pair's geoms: what
    r = _pen_run(G, [[(0, 1, -0.0005)], [(0, 1, -0.0020)], [(0, 1, -0.0020)]], models=[a, a, b])    # appears deep is first seen deep
    assert r['excursions'] == 2 and r['first_seen_deep'] == 1 and r['over'] == 1
    r = _pen_run(G, [[(0, 1, -0.0005), (2, 3, -0.0002)], [(0, 1, -0.0005), (2, 3, -0.0030)]])     # every pair, not only the deepest
    assert r['excursions'] == 1 and r['records'] == [] and r['over'] == 0                          # 1.4 m/s x 8 ms + 1 = 12.2 mm


def test_pen_v2_an_impact_that_straddles_a_recompile_is_one_excursion_under_its_onset_speed(G):
    """Ticket T15 (D0091).  A 1 m/s impact: 0 -> 2 -> 4 mm in the old model, then a face breaks and the same two geoms (other ids in
    the new model) go on to 6 mm and back out.  One excursion, onset speed 1 m/s, limit 1 x 8 ms + 1 = 9 mm: not over.  Before the fix
    the second half was a new contact first seen 6 mm deep against 1.5 mm."""
    old = _FakeModel(names=['ground', 'a', 'b', 'c'])
    new = _FakeModel(names=['ground', 'c', 'b', 'a'])            # the recompile renumbers the geoms: 'a' is 1 -> 3, 'b' stays 2
    imp = [[(0, 1, 0.0)], [(0, 1, -0.002)], [(0, 1, -0.004)], [(0, 3, -0.006)], [(0, 3, -0.003)], [(0, 3, -0.0005)]]
    r = _pen_run(G, imp, models=[old] * 3 + [new] * 3)
    assert r['excursions'] == 1 and r['first_seen_deep'] == 0 and r['over'] == 0 and r['over_first_reading'] == 0
    # the same samples with no recompile give the same verdict: the splice is invisible
    assert _pen_run(G, [[(0, 1, c[0][2])] for c in imp]) == r
    # deeper than its own onset allows: over, judged on the 1 m/s of the old model and on the depth reached in the new one
    deep = imp[:3] + [[(0, 3, -0.0095)], [(0, 3, -0.0005)]]
    r = _pen_run(G, deep, models=[old] * 3 + [new] * 2)
    x = r['records'][0]
    assert r['excursions'] == 1 and r['over'] == 1 and x['joined'] == 1 and abs(x['limit'] - 0.009) < 1e-12 and abs(x['depth'] - 0.0095) < 1e-12
    assert abs(x['approach_speed'] - 1.0) < 1e-9 and x['geoms'] == ['ground', 'a']
    # the new model reports the pair in the other order: still the same contact
    r = _pen_run(G, imp[:3] + [[(3, 0, -0.006)], [(3, 0, -0.0005)]], models=[old] * 3 + [new] * 2)
    assert r['excursions'] == 1 and r['over'] == 0
    # a shallow contact carries its last depth too: the closing speed across the recompile opens the excursion with an approach
    r = _pen_run(G, [[(0, 1, -0.0002)], [(0, 3, -0.0030)], [(0, 3, 0.0)]], models=[old, new, new])
    assert r['excursions'] == 1 and r['first_seen_deep'] == 0 and r['over'] == 0          # 1.4 m/s x 8 ms + 1 = 12.2 mm
    # a pair that is not the same contact is not carried: another geom at depth after the recompile is first seen deep,
    lone = _pen_run(G, imp[:3] + [[(0, 2, -0.006)], [(0, 2, -0.0005)]], models=[old] * 3 + [new] * 2)
    assert lone['excursions'] == 2 and lone['first_seen_deep'] == 1 and lone['over'] == 1
    # nor is a geom whose name is not one geom on both sides the same way (two geoms 'a' before, one after): old reading
    two = _FakeModel(names=['ground', 'a', 'a', 'c'])
    r = _pen_run(G, imp, models=[two] * 3 + [new] * 3)
    assert r['excursions'] == 2 and r['first_seen_deep'] == 1 and r['over'] == 1
    # geoms that share a name are told apart by their place among the geoms of that name
    o2, n2 = _FakeModel(names=['ground', 'u/p', 'u/p']), _FakeModel(names=['u/p', 'ground', 'u/p'])
    r = _pen_run(G, [[(0, 2, 0.0)], [(0, 2, -0.002)], [(0, 2, -0.004)], [(1, 2, -0.006)], [(1, 2, 0.0)]], models=[o2] * 3 + [n2] * 2)
    assert r['excursions'] == 1 and r['over'] == 0
    r = _pen_run(G, [[(0, 2, 0.0)], [(0, 2, -0.002)], [(0, 2, -0.004)], [(0, 1, -0.006)], [(0, 1, 0.0)]], models=[o2] * 3 + [n2] * 2)
    assert r['excursions'] == 2 and r['over'] == 1               # the first 'u/p' is another geom


# ---------------------------------------------------------------- limitation L-WINCH (D0092): the audit marks the episode invalid
def test_winch_hold_needs_depth_and_time():
    from forge.validate.audit import WinchHold, WINCH_HOLD_DEPTH, WINCH_HOLD_TIME
    assert (WINCH_HOLD_DEPTH, WINCH_HOLD_TIME) == (0.0015, 0.1)
    dt = 0.002

    def run(seq):
        w = WinchHold()
        for k, deep in enumerate(seq):
            w.sample(dt * k, dt, deep)
        return w
    hit = {'u9/g1.0': (0.004, 'u9/g0.0')}
    w = run([hit] * 50)                                           # 0.100 s: not longer than the line
    assert not w.summary()['invalid'] and w.reason() is None
    w = run([hit] * 51)                                           # 0.102 s
    s = w.summary()
    assert s['invalid'] and s['holds'] == 1 and abs(s['worst']['depth'] - 0.004) < 1e-12 and s['worst']['against'] == 'u9/g0.0'
    assert 'L-WINCH' in w.reason() and 'u9/g1.0 in u9/g0.0' in w.reason()
    w = run([hit] * 40 + [{}] + [hit] * 40)                       # the contact opened in between: two short runs, no hold
    assert not w.summary()['invalid']
    w = run([hit] * 60 + [{'u9/g1.0': (0.020, 'ground')}] * 5)    # one hold; it keeps its deepest sample and what it was against
    s = w.summary()
    assert s['holds'] == 1 and abs(s['worst']['depth'] - 0.020) < 1e-12 and s['worst']['against'] == 'ground' and abs(s['worst']['held_s'] - 0.13) < 1e-9
    w = run([hit] * 60 + [{}] * 3 + [hit] * 60)
    assert w.summary()['holds'] == 2


def test_winch_hold_marks_the_body_236_episode_invalid_and_leaves_a_winchless_body_alone(G, monkeypatch):
    """The reproducer of D0092: canary seed 20261216, body 236.  The bob of its winch is pulled into its own housing 22.6 mm deep
    for 2.6 s from t = 4.13 s.  The audit of that episode says invalid; the probe's verdict on the body is as before.
    s3e-pin2b (D0100/D0101): winch_end_contact is on by default and removes that hold, so the hold is reproduced with the
    option switched off by name (this test is about the invalid-marking path, not the default physics); the same body with
    the option on, as the pin has it, is not invalid for a winch hold."""
    import dataclasses
    from forge.analytic.params import PARAMS_V1
    from forge.validate import scenes as S
    from forge.validate.audit import winch_line_ends
    specs, bodyspec, _ = G.canary_bodies(G.CANARY_N, 20261216)
    assert 'winch' in specs[236].types
    n0 = len(S.LEDGER['invalid'])
    on = G.T1
    assert on.winch_end_contact is True
    monkeypatch.setattr(G, 'T1', dataclasses.replace(on, winch_end_contact=False))
    row = G.canary_body(236, specs[236], bodyspec, PARAMS_V1, seed=20261216, line='v2')
    wh = row['winch_hold']
    print('body 236:', row['invalid'], wh)
    assert wh['invalid'] and len(row['invalid']) == 1 and 'L-WINCH' in row['invalid'][0]
    u = specs[236].uid(list(specs[236].types).index('winch'))
    assert wh['worst']['line_end'].startswith(f'{u}/') and wh['worst']['against'].startswith(f'{u}/')      # in its own housing
    assert wh['worst']['depth'] > 0.015 and wh['worst']['held_s'] > 1.0
    assert len(S.LEDGER['invalid']) == n0 + 1 and S.LEDGER['invalid'][-1]['label'] == 'gen_canary 236'
    assert any(v.startswith('penetration (line v2)') for v in row['violations'])
    i = next(k for k, sp in enumerate(specs) if 'winch' not in sp.types)
    row = G.canary_body(i, specs[i], bodyspec, PARAMS_V1, rest=0.2, cmd=0.4, seed=20261216, line='v2')
    assert row['invalid'] == [] and not row['winch_hold']['invalid'] and len(S.LEDGER['invalid']) == n0 + 1
    monkeypatch.setattr(G, 'T1', on)                              # the pin's default: the line end collides, no hold
    row = G.canary_body(236, specs[236], bodyspec, PARAMS_V1, seed=20261216, line='v2')
    print('body 236, winch_end_contact on:', row['invalid'], row['winch_hold'])
    assert not row['winch_hold']['invalid'] and not any('L-WINCH' in v for v in row['invalid'])


def test_canary_switches(G, monkeypatch):
    seen = []
    monkeypatch.setattr(G, 'canary_body', lambda i, sp, bs, P, **kw: seen.append(kw) or dict(index=i, n=sp.n, violations=[]))
    monkeypatch.setenv('FORGE_CANARY_N', '3')
    monkeypatch.delenv('FORGE_CANARY_SEED', raising=False)
    monkeypatch.delenv('FORGE_CANARY_LINE', raising=False)
    r = G.gen_canary(None)
    assert seen[-1] == dict(seed=1406, line='v1') and r.metrics['seed'] == 1406 and r.metrics['pen_v2'] is None
    first = [s.types for s in G.canary_bodies(3)[0]]
    monkeypatch.setenv('FORGE_CANARY_SEED', '20261215')
    monkeypatch.setenv('FORGE_CANARY_LINE', 'v2')
    r = G.gen_canary(None)
    assert seen[-1] == dict(seed=20261215, line='v2') and r.metrics['line'] == 'v2' and 'seed 20261215, penetration line v2' in r.summary
    assert [s.types for s in G.canary_bodies(3, 20261215)[0]] != first
    monkeypatch.setenv('FORGE_CANARY_LINE', 'v3')
    r = G.gen_canary(None)                                        # the probe wrapper turns the ValueError into a result
    assert r.status not in ('PASS', 'FAIL') and 'FORGE_CANARY_LINE' in r.summary, (r.status, r.summary)


def test_canary_body_short_episode_v2(G):
    from forge.analytic.params import PARAMS_V1
    specs, bodyspec, _ = G.canary_bodies(2, 20261215)
    for i, sp in enumerate(specs):
        r = G.canary_body(i, sp, bodyspec, PARAMS_V1, rest=0.04, cmd=0.04, seed=20261215, line='v2')
        assert not any(x.startswith(('episode error', 'does not compile')) for x in r['violations']), r['violations']
        assert r['pen_v2']['contact_tc'] == 0.008 and 'pen_max_mm' in r
