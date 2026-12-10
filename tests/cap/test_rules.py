from forge.cap import rules


def test_rules_match_numeric_layer():
    rows = rules.check()
    bad = [r for r in rows if not r[4]]
    assert not bad, bad
