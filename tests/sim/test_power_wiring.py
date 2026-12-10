"""SIM-E (D0056 item 4, G1 pre-review finding 4): power, energy and sensing are in the two production episodes,
forge.tasks.core.make_task and forge.sim.assembly.Sim, by default.  Each test also runs the case with the models
switched off and requires the exploit to be there, so it fails if the wiring is removed and if the scene stops
exercising it."""
import os
import sys
import mujoco
import numpy as np
import pytest
from forge.sim import env
from forge.sim.bodies import ride_height
from forge.sim.compile import Scene, SimOptions
from forge.sim.morph import Morph
from forge.sim.power import PowerModel
from forge.sim.sense import SenseModel
from forge.sim.assembly.sim import Sim
from forge.tasks import instance
from forge.tasks.core import make_task
from forge.sim import spec as S_

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pw_common as W        # noqa: E402

I4 = (1.0, 0.0, 0.0, 0.0)
INST = dict(D=5.0, payload=3.0, payload_z=0.05, sill=0.0, mu=0.9)
ZERO_G = SimOptions(gravity=(0.0, 0.0, 0.0))


@pytest.fixture(autouse=True)
def _catalogue_v1(monkeypatch):
    """Pin the simulator default to catalogue v1 (the critic's body has a caster), so the file passes under
    FORGE_CATALOG=v0 and =v1 alike."""
    monkeypatch.setattr(S_, 'DEFAULT', 'v1')


def _cat():
    return S_.catalog()


def _task(scene, **kw):
    return make_task(instance('F13', INST), 'probe', scene, T_h=20.0, success=lambda t: (True, {}), g1=False, **kw)


def _x(c, d, u):
    return float(d.xpos[c.model.body(f'{u}/p0').id][0])


def _headless(**kw):
    t = _task(Scene(W.headless_rover(), poses={'hub': ((0, 0, ride_height()), I4)}, env=[env.Ground()], cat=_cat()), **kw)
    f = 0.0
    for _ in range(1500):
        for u in ('wl', 'wr'):
            t.c.ctrl(t.d, u, 0.3 / 0.075)
        t.c.ctrl(t.d, 'j', 0.6)
        t.ep.step()
        f = max(f, float(np.abs(t.d.actuator_force).max()))
    return t, f


def _beams():
    m = Morph().add('b0', 'B300').add('b1', 'B300')
    return Scene(m, poses={'b0': ((0, 0, 1), I4), 'b1': ((0.303, 0.002, 1), I4)}, opts=ZERO_G, cat=_cat())


def _dock(where, **kw):
    m = Morph().add('core', 'core').add('pk', 'packE', to=('core', 'x-', 'x+')).add('part', 'B300')
    pose = dict(front=((0.203, 0.002, 1.0), I4), rear=((-0.303, 0.002, 1.0), I4))[where]
    mate = dict(front=('core', 'x+', 'part', 'x-'), rear=('pk', 'x-', 'part', 'x+'))[where]
    return Sim(Scene(m, fixed={'core': ((0, 0, 1.0), I4)}, poses={'part': pose}, opts=ZERO_G, cat=_cat()), **kw), mate


def test_make_task_carries_power_and_sense_by_default():
    t = _task(_beams())
    assert isinstance(t.power, PowerModel) and isinstance(t.sense, SenseModel) and t.sense.power is t.power
    hk = t.ep.hooks                                      # contact hooks, then power, then sense, then the guards
    assert hk.index(t.power) < hk.index(t.sense) < min(hk.index(g) for g in t.guards)
    assert sum(isinstance(h, SenseModel) for h in t.ep.hooks) == 1
    own = SenseModel()
    t = _task(_beams(), hooks=[own])                     # a family's own sense model (F8) becomes the episode's
    assert t.sense is own and own.power is t.power and sum(isinstance(h, SenseModel) for h in t.ep.hooks) == 1
    t = _task(_beams(), power=False, sense=False)
    assert t.power is None and t.sense is None and t.power_report() is None


def test_coreless_body_cannot_drive_or_lift_in_a_task_episode():
    t, f = _headless()
    assert f == 0.0 and t.power.used_J == 0.0
    assert abs(_x(t.c, t.d, 'hub')) < 0.35 and t.c.q(t.d, 'j') < 0.5
    rep = t.power_report()
    assert 'wl' in rep['dead_units'] and rep['why_dead'] == ['no source']
    g5 = next(g for g in t.guards if g.name == 'G5_audit').report()
    assert g5['ok'] and g5['stats']['mutations'] == 0      # the dead-bus caps are sanctioned overrides
    t0, f0 = _headless(power=False, sense=False)
    assert f0 > 1.0 and _x(t0.c, t0.d, 'hub') > 0.5 and t0.c.q(t0.d, 'j') > 0.5       # the exploit, models off


def test_two_unpowered_beams_do_not_latch_in_a_task_episode_or_in_assembly_sim():
    t = _task(_beams())
    info = t.ep.latch('b0', 'x+', 'b1', 'x-')
    assert info['state'] == 'refused' and not t.c.scene.morph.mates
    assert t.power_report()['latch_refused'] == 1
    s = Sim(_beams())
    x0 = _x(s.c, s.d, 'b1')
    info = s.latch('b0', 'x+', 'b1', 'x-')
    assert info['state'] == 'refused' and info['by'] == 'PowerModel' and info['billed'] == 0.0
    assert not s.c.scene.morph.mates and _x(s.c, s.d, 'b1') == x0 and s.d.time == 0.0
    assert s.meters()['power']['latch_refused'][0]['pair'] == 'b0:x+-b1:x-'
    assert [e['kind'] for e in s.ep.events] == ['latch_refused']
    for off in (_task(_beams(), power=False, sense=False).ep.latch('b0', 'x+', 'b1', 'x-'),
                Sim(_beams(), power=False, sense=False).latch('b0', 'x+', 'b1', 'x-')):
        assert off['state'] == 'seated'                                              # the exploit, models off


def test_assembly_latch_is_billed_and_the_fiducial_rule_refuses_a_rear_dock():
    s, mate = _dock('front')
    e0 = sum(s.power.energy.values())
    info = s.latch(*mate)
    assert info['state'] == 'seated' and len(s.c.scene.morph.mates) == 2
    e_act = 1.0 if s.c.v1 else 0.0                       # catalogue v1: 1 J per actuation
    assert info['billed'] == pytest.approx(e_act + info['work']) and s.e_act == info['billed']
    hotel = s.power.p.core_hotel_w * info['t']
    assert e0 - sum(s.power.energy.values()) == pytest.approx(info['billed'] + hotel, rel=0.05)
    assert s.power.bus_of['part'] is s.power.bus_of['core']              # the models follow the recompile
    assert s.meters()['mutations'] == 0 and s.meters()['unsanctioned'] == 0
    s, mate = _dock('rear')
    info = s.latch(*mate)
    assert info['state'] == 'refused' and info['by'] == 'SenseModel' and 'in view' in info['why']
    assert len(s.c.scene.morph.mates) == 1
    s, mate = _dock('rear', sense=False)                 # power alone allows it: the pack face is powered
    assert s.latch(*mate)['state'] == 'seated'
    s, mate = _dock('rear', sense=SenseModel(known=[{(mate[0], mate[1]), (mate[2], mate[3])}]))
    assert s.sense.power is s.power and s.latch(*mate)['state'] == 'seated'          # a surveyed fixture pose


def test_assembly_release_asks_the_power_model():
    s, mate = _dock('front')
    assert s.latch(*mate)['state'] == 'seated'
    s2, mate2 = _dock('front')                           # a release on a live bus opens and is billed (1 J on v1)
    assert s2.latch(*mate2)['state'] == 'seated'
    e1 = s2.e_act
    ok, _ = s2.release('core', 'part')
    assert ok and s2.e_act - e1 == pytest.approx(1.0) and len(s2.c.scene.morph.mates) == 1
    for u in s.power.energy:
        s.power.energy[u] = 0.0
    for b in s.power.buses:
        s.power._refresh(b, s.d)
    ok, _ = s.release('core', 'part')
    assert not ok and any(e['kind'] == 'release_refused' for e in s.ep.events)
    assert s.meters()['power']['release_refused'] == 1 and 'core' in s.meters()['power']['dead_units']


def test_the_depot_rail_is_a_powered_supply_and_a_cradle_is_not():
    from forge.sim.assembly.depot import Depot, DATUM_Z
    from forge.sim.assembly.sim import rail_supply
    D = Depot(cat=_cat())
    D.plate('rail', (0.9, 0.0, DATUM_Z), (-1, 0, 0))
    D.slot('s0', 'B300', 'x-', (0.0, 1.0, DATUM_Z), (0, -1, 0), uid='new')
    sc = D.scene()
    assert set(rail_supply(sc)) == {'rail'} and rail_supply(sc)['rail'] == pytest.approx(480.0)
    s = Sim(sc)
    assert s.power.powered('rail') and not s.power.powered('new')
    assert s.power.can_latch('rail', 'x-', 'new', 'x-')              # the rail face is powered ...
    ok, by, why = s.can_latch('rail', 'x-', 'new', 'x-')             # ... but nobody sees the fiducial
    assert not ok and by == 'SenseModel' and 'no working camera' in why
    assert not Sim(sc, external={}).power.powered('rail')
