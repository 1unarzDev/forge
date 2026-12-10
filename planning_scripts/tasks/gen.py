"""Unbiased instance sampler (generator spec section 3 of P4). No rejection: infeasible draws are kept and counted."""
import math, numpy as np
def lu(r, a, b): return float(math.exp(r.uniform(math.log(a), math.log(b))))
def sample(f, r):
    U = r.uniform
    if f == 'F1': return dict(h=U(0.3, 1.9), d=U(0.05, 0.7), m=lu(r, 0.1, 10), len=U(0.1, 0.6))
    if f == 'F2': return dict(w=lu(r, 0.07, 0.45), d=U(0.15, 0.9), s=U(0, 0.4), m=lu(r, 0.1, 6), floor=bool(r.random() < 0.5))
    if f == 'F3':
        size = U(0.2, 0.8); return dict(M=lu(r, 2, 60), mu=U(0.15, 0.9), size=size, wp=size + lu(r, 0.03, 1.0), D=U(2, 12))
    if f == 'F4': return dict(m=lu(r, 0.03, 4), Fc=lu(r, 1, 120), mu=U(0.2, 1.0), under=bool(r.random() < 0.5))
    if f == 'F5':
        k = r.choice(['step', 'gap', 'slope']); v = dict(step=U(0.0, 0.35), gap=U(0.0, 0.5), slope=U(0, 40))[k]
        return dict(kind=str(k), v=v, mu=U(0.3, 1.0))
    if f == 'F6': return dict(tau=lu(r, 0.5, 35), turns=lu(r, 0.25, 8), hv=U(0.15, 1.4), vert=bool(r.random() < 0.5), cfree=U(0.3, 1.5))
    if f == 'F7': return dict(W=lu(r, 15, 700), delta=lu(r, 0.01, 0.35), c0=lu(r, 0.01, 0.5))
    if f == 'F8': return dict(Hw=U(0.3, 1.8), ht=U(0, 0.5), x2=U(0.2, 2.0), Rmax=U(1.5, 4.0), lintel=U(0.6, 2.5),
                              bypass=(U(2, 20) if r.random() < 0.5 else 0.0), wa=lu(r, 0.07, 0.6))
    if f == 'F9': return dict(h=U(0.03, 0.4), nr=int(r.integers(1, 7)), nc=int(lu(r, 1, 12)))
    if f == 'F10': return dict(c=lu(r, 0.05e-3, 6e-3), R=U(0.2, 0.9), ch=lu(r, 0.1e-3, 3e-3), Fi=lu(r, 2, 60), fixture=bool(r.random() < 0.5))
    if f == 'F11': return dict(M=lu(r, 1, 30), w=U(0.15, 0.5), H=U(0.2, 0.9), mu=U(0.15, 0.9))
