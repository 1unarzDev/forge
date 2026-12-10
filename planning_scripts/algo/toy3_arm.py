"""Toy 3. The marginal value of a component in a role is contextual, non-additive and can change sign.
2-link planar arm held horizontal (worst case), link length L, massless links, payload P at the tip.
 elbow:    P g L                <= tau_e
 shoulder: g (m_e L + P 2L)     <= tau_s
Joint types: H (40 Nm, 2.0 kg), L (10 Nm, 0.5 kg). Then: Harsanyi dividends, best additive fit, and the brief's
two-high-torque-joint fleet example solved exactly."""
import itertools, numpy as np
g, Ln = 9.81, 0.5
J = {"H": (40.0, 2.0), "L": (10.0, 0.5)}
def cap(s, e):
    tau_s, _ = J[s]; tau_e, m_e = J[e]
    return max(0.0, min(tau_e / (g * Ln), (tau_s / g - m_e * Ln) / (2 * Ln)))
print("== payload capacity [kg] by (shoulder, elbow) ==")
C = {(s, e): cap(s, e) for s in "HL" for e in "HL"}
for k, v in C.items(): print("  shoulder=%s elbow=%s : %.3f" % (k[0], k[1], v))
print("== marginal value of upgrading L->H in a role, by context ==")
print("  H at shoulder | elbow=L : %+.3f" % (C["H", "L"] - C["L", "L"]))
print("  H at shoulder | elbow=H : %+.3f" % (C["H", "H"] - C["L", "H"]))
print("  H at elbow    | shoulder=L : %+.3f   <- negative: the stronger joint makes the arm worse" % (C["L", "H"] - C["L", "L"]))
print("  H at elbow    | shoulder=H : %+.3f   <- same component, same role, opposite sign" % (C["H", "H"] - C["H", "L"]))
# Harsanyi dividends on the lattice {upgrade shoulder, upgrade elbow}
d0 = C["L", "L"]; ds = C["H", "L"] - d0; de = C["L", "H"] - d0; dse = C["H", "H"] - C["H", "L"] - C["L", "H"] + d0
print("== Harsanyi (Moebius) dividends: base %.3f, shoulder %.3f, elbow %.3f, shoulder*elbow synergy %.3f ==" % (d0, ds, de, dse))
# best additive (role-score) model: cap ~ a + b*[s=H] + c*[e=H]
X = np.array([[1, s == "H", e == "H"] for s in "HL" for e in "HL"], float); y = np.array([C[s, e] for s in "HL" for e in "HL"])
coef, *_ = np.linalg.lstsq(X, y, rcond=None); pred = X @ coef
print("best additive role-score fit: coef", np.round(coef, 3), " max abs error %.3f kg (%.0f%% of the range); R^2=%.3f"
      % (np.abs(pred - y).max(), 100 * np.abs(pred - y).max() / (y.max() - y.min()), 1 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()))
print("additive model ranks (L,H)=%.2f above (L,L)=%.2f; truth is %.2f < %.2f" % (pred[2], pred[3], y[2], y[3]))

# Fleet example from brief s5: two H joints, two L joints, two concurrent tasks, each arm needs a shoulder and an elbow.
tasks = {"retrieve(1.5kg, worth 5)": (1.5, 5.0), "heavy-lift(3.0kg, worth 8)": (3.0, 8.0)}
inv = {"H": 2, "L": 2}
def val(task, arm):
    req, w = tasks[task]
    return w if (arm is not None and C[arm] >= req) else 0.0
arms = [None] + list(C)
def use(arm):
    u = {"H": 0, "L": 0}
    if arm:
        for j in arm: u[j] += 1
    return u
names = list(tasks)
best = max(((val(names[0], a) + val(names[1], b), a, b) for a in arms for b in arms
            if all(use(a)[t] + use(b)[t] <= inv[t] for t in inv)), key=lambda x: x[0])
print("== fleet example: inventory H x2, L x2 ==")
print("  joint optimum: value %.1f  retrieve arm=%s  heavy arm=%s" % best)
# greedy best-robot-per-task: retrieval planned first (e.g. it is nearer / arrives first); best robot = max capacity margin
a = max(C, key=lambda k: C[k]); left = {t: inv[t] - use(a)[t] for t in inv}
b = max((k for k in C if all(use(k)[t] <= left[t] for t in inv)), key=lambda k: C[k])
print("  best-robot-first for retrieve: arm=%s (cap %.2f); heavy gets %s (cap %.2f) -> value %.1f"
      % (a, C[a], b, C[b], val(names[0], a) + val(names[1], b)))
# value-ordered greedy: heavy first
a2 = max(C, key=lambda k: C[k]); left = {t: inv[t] - use(a2)[t] for t in inv}
b2 = max((k for k in C if all(use(k)[t] <= left[t] for t in inv)), key=lambda k: C[k])
print("  value-ordered greedy (heavy first): heavy=%s, retrieve gets %s (cap %.2f) -> value %.1f ; sequential sharing (heavy, rebuild, retrieve) -> %.1f minus reconfiguration cost"
      % (a2, b2, C[b2], val(names[1], a2) + val(names[0], b2), 13.0))
