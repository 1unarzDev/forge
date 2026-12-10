"""Toy 5. Price of myopia in reconfiguration timing.
H stages, fleet configurations k in a finite set, stage reward r_h(k), reconfiguration cost d(k,k') <= D (d(k,k)=0).
Myopic: k_h = argmax r_h(k) - d(k_{h-1}, k).   Claim: V* - V_myopic <= (H-1) * D, and the bound is tight.
With an irreversible transition (D = inf) the loss is unbounded."""
import numpy as np
def solve(r, d, k0=0):
    H, K = r.shape
    val = np.full(K, -np.inf); val[k0] = 0.0                                       # forward DP
    for h in range(H): val = (val[:, None] - d + r[h][None, :]).max(0)
    k, vm = k0, 0.0
    for h in range(H):
        j = int(np.argmax(r[h] - d[k])); vm += r[h, j] - d[k, j]; k = j
    return val.max(), vm
rng = np.random.default_rng(0); worst = 0; viol = 0; losses = []
for trial in range(20000):
    H = rng.integers(2, 8); K = rng.integers(2, 6); D = rng.uniform(0.1, 3)
    d = rng.uniform(0, D, (K, K)); np.fill_diagonal(d, 0); r = rng.uniform(0, 3, (H, K))
    vs, vm = solve(r, d); loss = (vs - vm) / ((H - 1) * D); worst = max(worst, loss); viol += loss > 1 + 1e-9; losses.append(loss)
print("random instances: 20000; bound violations: %d; worst (V*-Vmyopic)/((H-1)D) = %.3f; mean = %.3f" % (viol, worst, np.mean(losses)))
print("== tight family: 2 configs, start in A; r(A)=0, r(B)=D-eps every stage; D=1, eps=0.01 ==")
for H in (2, 4, 8, 16):
    D, eps = 1.0, 0.01; r = np.tile([0.0, D - eps], (H, 1)); d = np.array([[0, D], [D, 0]])
    vs, vm = solve(r, d); print("  H=%2d  V*=%.2f  myopic=%.2f  loss=%.2f  bound (H-1)D=%.0f  loss/bound=%.3f" % (H, vs, vm, vs - vm, (H - 1) * D, (vs - vm) / ((H - 1) * D)))
print("== irreversible commitment: stage 1 best body welds/consumes the scarce joint (cannot be recovered); stage 2 needs it ==")
for M in (10, 100, 1000):
    r = np.array([[1.0, 1.01], [float(M), 0.0]]); d = np.array([[0, 0.0], [1e9, 0]])   # config B cannot return to A
    vs, vm = solve(r, d); print("  stage-2 stake M=%4d: V*=%.2f myopic=%.2f ratio=%.0f" % (M, vs, vm, vs / vm))
print("== k-step lookahead on the tight family (H=16): receding-horizon with window W ==")
def lookahead(r, d, W, k0=0):
    H, K = r.shape; k, tot = k0, 0.0
    for h in range(H):
        val = np.zeros(K)                                                          # value-to-go inside the window
        for hh in range(min(H, h + W) - 1, h, -1): val = (r[hh][None, :] - d + val[None, :]).max(1)
        j = int(np.argmax(r[h] - d[k] + val)); tot += r[h, j] - d[k, j]; k = j
    return tot
D, eps, H = 1.0, 0.01, 16; r = np.tile([0.0, D - eps], (H, 1)); d = np.array([[0, D], [D, 0]])
print("  " + "  ".join("W=%d: %.2f" % (W, lookahead(r, d, W)) for W in (1, 2, 3, 4)) + "   (V*=%.2f)" % solve(r, d)[0])
