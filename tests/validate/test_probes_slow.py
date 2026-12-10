"""G1 probes on the current simulator and the active catalogue (FORGE_CATALOG). Minutes; run with

    nice -n 15 env OMP_NUM_THREADS=2 .venv-scout/bin/python -m pytest tests/validate -m slow -q

A probe that is PASS/INFO passes. A probe listed in KNOWN_OPEN is an open finding of docs/experiments/V0/REPORT.md:
it is reported as xfail while it still fails, and fails the test once it passes (remove it from the list then).
Anything else that fails is a new finding."""
import pytest
from forge.validate.probes import PROBES, ORDER, Ctx

pytestmark = pytest.mark.slow

KNOWN_OPEN = {
    # status on s3e-int at the sim-v1.0 pin (cluster campaigns forge-s3e-probes-10 and -12; docs/experiments/S3E)
    'mechanism_hit': 'V0-6 closer-less light mechanisms coast past the 5 deg guard: correct physics, the energy bound holds '
                     '(0 of 24); documented limitation, F6 samples closers 1-4 only (D0080)',
    'traction_wedge': 'V0-1 / V0-2 drawers at 1.25x and 2x the traction budget are operated at T2 and T3 under the D0020 guards '
                      '(sim_spec s13.5; D0056 R1, D0080: kept FAIL, owner SIM-B)',
    'conv_drawer_force': 'V0-1 guarded push threshold: T2 vs T3 band 5.6 % against 5 %, contact band 1 of 4 (D0056 R1)',
    'conv_step': 'D0083 ruled, scoped limitation: T1 understates the crawl step limit by up to 2.5 mm (the 2 ms timestep; '
                 'T1 at 0.5 ms reproduces T2); a step-crossing claim within 10 % of the T1 threshold is settled at T2',
    # G1 add-on probes (forge.validate.run_g1)
    'support_creep': 'D0073 / D0084 limitation 3: soft-friction creep at T1 (turning plate 1.15, pushed box 3.43 mm per 60 s '
                     'against the 1 mm line); T2 passes (0.11 / 0.34)',
    'cargo_ride': 'D0084 limitation 2: cargo riding by contact on a turning rover leaves the deck at T1 and T2 '
                  '(wheel-ground chatter above v*, T14); no run of record until the sliding rows are treated (post-tag)',
    'gen_canary': 'D0066: the run of record (seed 1406, penetration line v1, no impact allowance) stays FAIL; the tag is '
                  'judged on line v2 with a fresh draw (FORGE_CANARY_LINE=v2, seed 20261215; D0067)',
    'latch_held': 'D0065: FAIL of record (the scene holder breaks under the heavy part, T6); superseded by latch_held_d4',
}

# Open findings that are not probes (D0084): recorded here so that they are not lost; each must be resolved before G2 W0.
KNOWN_OPEN_TASKS = {
    'TK1 F6 must-fail "B2c + hook arm on a 27 N drawer"':
        'succeeds at T1 and T2 under every contact arm tried (docs/experiments/S3E/data/task_sensitivity): fix the '
        'reference or re-classify the instance with a stated reason',
    'TK1 F13 "B4 carries 8 kg over a 24 mm sill" energy':
        'T1 1193 J against T2 1391 J (-14 %) at the same completion time; cause not diagnosed',
    'square with four spot turns, B4 + 8 kg (not a TK1 reference)':
        'T1 87.7 s against T2 77.4 s (+13 %): four-wheel skid-steer turning runs at about 0.4 of the Coulomb yaw rate '
        '(D0084 limitation 1); comparisons of skid-steer against two-wheel bodies on routes with more than 10 % turning '
        'time are flagged and not headline until the sliding-row treatment is fixed',
    'closer = 0 doors outside F6':
        'forge/tasks/readiness.py and forge/control/audit.py use closer = 0 as a door without a closer: allowed only as a '
        'deliberate negative test, to be labelled as such there, and never sampled as an F6 instance (D0080)',
    'T0 task catalogue draft, F6 closer range':
        'the text reads "closer moment 0 or 9-26 N m"; F6 is EN 1154 sizes 1-4 only since D0080: correct the text',
}


@pytest.fixture(scope='module')
def ctx():
    return Ctx()


@pytest.mark.parametrize('name', ORDER)
def test_probe(name, ctx):
    r = PROBES[name](ctx)
    if name in KNOWN_OPEN:
        if r.status in ('FAIL', 'OPEN'):
            pytest.xfail(f'{KNOWN_OPEN[name]} :: {r.summary}')
        assert r.status not in ('PASS', 'INFO'), f'{name} now passes: remove it from KNOWN_OPEN ({r.summary})'
    assert r.status in ('PASS', 'INFO'), f'{r.status}: {r.summary}'
