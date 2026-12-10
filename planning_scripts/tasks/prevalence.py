"""Analytic-tier prevalence: on unbiased draws, how often does the embodiment choice matter per family?"""
import numpy as np, collections
from models import FAM, best, cost
from gen import sample
N = 4000; r = np.random.default_rng(14)
print(f"{'fam':4} {'infeas':>6} {'1-only':>6} {'nfeas':>5} {'modal':>22} {'share':>5} {'H/Hmax':>6} {'modal_fail':>10} {'modal>25%':>9} {'close2nd':>8} {'distinct':>8}")
tot = collections.Counter()
for f, fn in FAM.items():
    rows = []
    for _ in range(N):
        o = fn(sample(f, r)); w, c = best(o); rows.append((w, c))
    solv = [(w, c) for w, c in rows if w]; cnt = collections.Counter(w for w, _ in solv)
    modal = cnt.most_common(1)[0][0]; p = np.array(list(cnt.values())) / len(solv)
    H = -(p * np.log(p)).sum() / np.log(len(next(iter([fn(sample(f, r))]))))
    mf = np.mean([modal not in c for _, c in solv]); mr = np.mean([modal in c and c[modal] > 1.25 * c[w] for w, c in solv])
    cl = np.mean([len(c) > 1 and sorted(c.values())[1] <= 1.10 * sorted(c.values())[0] for _, c in solv])
    print(f"{f:4} {1 - len(solv) / N:6.2f} {np.mean([len(c) == 1 for _, c in solv]):6.2f} {np.mean([len(c) for _, c in solv]):5.2f} {modal:>22} {cnt[modal] / len(solv):5.2f} {H:6.2f} {mf:10.2f} {mr:9.2f} {cl:8.2f} {sum(v / len(solv) >= 0.05 for v in cnt.values()):8d}")
    tot['solv'] += len(solv); tot['matter'] += sum((modal not in c) or c[modal] > 1.25 * c[w] for w, c in solv); tot['n'] += N
    print("      winners:", ", ".join(f"{k} {v / len(solv):.2f}" for k, v in cnt.most_common()))
print(f"POOLED: solvable {tot['solv'] / tot['n']:.2f}; among solvable, label->modal-embodiment policy fails or loses >25% in {tot['matter'] / tot['solv']:.2f}")
