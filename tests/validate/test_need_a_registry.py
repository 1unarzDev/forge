"""NEED-A probes are registered for the full-gate harness (no simulation runs here)."""


def test_need_a_probes_are_registered_before_the_bookkeeping_probes():
    from forge.validate import run_g1  # noqa: F401  (imports every add-on module)
    from forge.validate.probes import PROBES, ORDER, LAST
    from forge.validate.probes_need_a import NEED_A_NAMES, HARNESS
    for n in NEED_A_NAMES:
        assert n in PROBES and n in ORDER and ORDER.index(n) < ORDER.index(LAST[0])
        assert HARNESS[n]['mode'] == 'g1' and HARNESS[n]['est_min'] <= 30
    assert ORDER[-len(LAST):] == list(LAST)
    assert HARNESS['need_a_types']['mode'] == 'pytestdirs'
