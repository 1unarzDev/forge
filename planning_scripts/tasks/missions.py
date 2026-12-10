"""Mission-tier analytic checks: allocation prevalence by inventory scale, a starvation witness, reconfiguration break-evens."""
import numpy as np, collections, math
import ref
from models import FAM, cost, nmod
from gen import sample
RATE = dict(base=1.3, batt=1.6, track=0.25, JM=1.6, JL=0.8, JH=0.25, JP=0.15, link=3.5, rlink=1.2, tele=0.4, grip=0.6, cgrip=0.2,
            fork=0.3, hook=0.3, plate=0.4, outr=0.5, anchor=0.15, foot=0.3, sensor=0.4, ft=0.15, cwrist=0.2)
PEN = 600.0
def inventory(r, nu, tight=1.0):
    return {k: int(r.poisson(v * nu * tight)) for k, v in RATE.items()}
def fits(b, inv): return all(inv.get(k, 0) >= v for k, v in b.items())
def take(b, inv):
    inv = dict(inv)
    for k, v in b.items(): inv[k] -= v
    return inv
def options(task):
    f, p = task; o = FAM[f](p)
    return sorted([(cost(b, t), n, b) for n, (ok, b, t) in o.items() if ok], key=lambda z: z[0])
def greedy(opts, inv):
    tot = 0; picks = []
    for op in opts:
        for c, n, b in op:
            if fits(b, inv): inv = take(b, inv); tot += c; picks.append(n); break
        else: tot += PEN; picks.append(None)
    return tot, picks
def optimal(opts, inv):
    bestv = [greedy(opts, inv)[0]]; bestp = [None]
    lb = [min([c for c, _, _ in op] + [PEN]) for op in opts]; suf = np.cumsum(lb[::-1])[::-1].tolist() + [0]
    def rec(i, inv, acc, picks):
        if acc + suf[i] >= bestv[0] - 1e-9: return
        if i == len(opts): bestv[0] = acc; bestp[0] = list(picks); return
        for c, n, b in opts[i]:
            if fits(b, inv): rec(i + 1, take(b, inv), acc + c, picks + [n])
        rec(i + 1, inv, acc + PEN, picks + [None])
    rec(0, inv, 0.0, [])
    return bestv[0], bestp[0]
r = np.random.default_rng(1402); fams = list(FAM)
print("== allocation prevalence: K concurrent tasks from random families, Poisson inventory, no reuse (concurrency extreme)")
print(f"{'scale':>6} {'K':>2} {'tight':>5} {'served_g':>8} {'served_o':>8} {'conflict':>8} {'reg>5%':>6} {'meanreg|>0':>10} {'nonlocal':>8}")
witness = None
for nu, K in ((2, 2), (5, 4), (12, 8)):
    for tight in (0.6, 1.0, 2.0):
        st = collections.Counter(); regs = []; M = 300
        for _ in range(M):
            tasks = [(f, sample(f, r)) for f in r.choice(fams, K)]; opts = [options(t) for t in tasks]; inv = inventory(r, nu, tight)
            gv, gp = greedy(opts, inv); ov, op_ = optimal(opts, inv)
            if op_ is None: op_ = gp
            st['sg'] += sum(x is not None for x in gp); st['so'] += sum(x is not None for x in op_)
            alone = [next((n for c, n, b in o if fits(b, inv)), None) for o in opts]
            st['conf'] += alone != gp
            reg = (gv - ov) / ov; st['r5'] += reg > 0.05
            if reg > 1e-9: regs.append(reg)
            st['nl'] += any(a is not None and b is not None and a != b for a, b in zip(alone, op_))
            if witness is None and K == 2 and gp[1] is None and None not in op_ and gp[0] != op_[0]: witness = (tasks, inv, gp, op_, gv, ov)
        print(f"{nu:6d} {K:2d} {tight:5.1f} {st['sg'] / M / K:8.2f} {st['so'] / M / K:8.2f} {st['conf'] / M:8.2f} {st['r5'] / M:6.2f} {np.mean(regs) if regs else 0:10.2f} {st['nl'] / M:8.2f}")
print("== starvation witness (locally best robot for task A starves task B)")
if witness:
    tasks, inv, gp, op_, gv, ov = witness
    for (f, p), a, b in zip(tasks, gp, op_): print("  ", f, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in p.items()}, "| greedy:", a, "| optimal:", b)
    print("   scarce inventory:", {k: inv[k] for k in ('JH', 'JM', 'tele', 'outr', 'rlink', 'base', 'batt')}, f"| J greedy {gv:.0f} vs optimal {ov:.0f}")
print("== reconfiguration break-evens (HW dock numbers from study 04: couple 6.3 s, decouple 15 s, success 0.78/attempt)")
t_swap = 15 + 6.3 / 0.78
print(f" expected time per module swapped at site: {t_swap:.1f} s; depot round trip at D m, 0.5 m/s: +{2 / 0.5:.0f}*D s")
for k in (1, 2, 4):
    print(f"  swap {k} modules: {k * t_swap:.0f} s on site; with depot at 10 m: {k * t_swap + 40:.0f} s")
m_extra = 1.3; mu_r = 0.01 + 0.0
print(f" carrying an idle tele (1.3 kg) on a 5.5 kg robot: tipping margin a/h_cg changes < 5%; rolling energy +{1.3 / 5.5 * 100:.0f}% of a few W -> ~0 s;"
      f" fetching it later from 10 m: {t_swap + 40:.0f} s. Keep-idle pays iff P(need) > carry_cost/{t_swap + 40:.0f} s")
print(" ramp vs per-robot climbing gear: see thresholds.py F9 (break-even 9-17 crossings, or 1-3 robots in modules)")
for T in (0.0, 10.0, 30.0):
    ref.T_MOD = T; import models; models.T_MOD = T
    rr = np.random.default_rng(14); mat = sol = 0
    for f, fn in FAM.items():
        rows = []
        for _ in range(1500):
            o = fn(sample(f, rr)); c = {k: t + T * nmod(b) for k, (ok, b, t) in o.items() if ok}
            if c: rows.append(c)
        w = collections.Counter(min(c, key=c.get) for c in rows).most_common(1)[0][0]
        mat += sum((w not in c) or c[w] > 1.25 * min(c.values()) for c in rows); sol += len(rows)
    print(f" sensitivity: T_MOD={T:4.0f} s/module -> label->modal policy fails or loses >25% in {mat / sol:.2f} of solvable instances")
