"""Per-family value shares and physical-layer counters for bench rows (shared by the runners)."""


def family(tk):
    if tk.kind == 'move':
        return 'tote' if tk.divisible else {2.0: 'litter', 1.2: 'pallet'}.get(tk.length, 'crate')
    return tk.kind


def families(w, log):
    """Value share per task family: 'tote=0.81 litter=0.30 ...' (value received / worth, from the run's log)."""
    got, worth = {}, {}
    root = lambda tk: w.tasks[getattr(tk, 'parent', None) if getattr(tk, 'parent', None) is not None else tk.id]
    for tk in w.tasks:
        if root(tk) is not tk:                  # faults layer: an item reopened at a fault point counts for its task
            continue
        fm = family(tk)
        worth[fm] = worth.get(fm, 0.0) + tk.worth * (tk.n_items if tk.kind == 'move' and tk.divisible else 1)
    for rec in log:
        fm = family(root(w.tasks[rec[2]]))
        got[fm] = got.get(fm, 0.0) + rec[7]
    return ' '.join(f'{k}={got.get(k, 0.0) / v:.3f}' for k, v in sorted(worth.items()) if v > 0)


FX_KEYS = ('faults', 'aborts', 'dock_aborts', 'shortfalls', 'dock_fail_capture', 'dock_fail_latch', 'dock_fail_verify',
           'broken', 'home_trips', 'energy_rejects', 'soc_min')
