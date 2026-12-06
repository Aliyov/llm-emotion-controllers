"""Stability under switching: a common quadratic Lyapunov function (LMI).

The presence gate and the rectifier switch the missing input with sigma in {0, 1}; a common P with
A(s)^T P A(s) - P < 0 for s = 0, 1 gives stability for any switching sequence.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import cvxpy as cp
import numpy as np

from emotion_model import Temperament, resonator_coeffs
from stability import critical_gain

OUT = Path(__file__).resolve().parent / "outputs"


def multi_matrix(t: Temperament, sigmas, G: float) -> np.ndarray:
    """n = len(sigmas) people. State per person [L, L_prev, R, M, M_prev], then [A, A_prev]."""
    n = len(sigmas)
    aL1, aL2, bL = resonator_coeffs(t.zeta["love"], t.omega["love"], t.k_love)
    aM1, aM2, bM = resonator_coeffs(t.zeta["missing"], t.omega["missing"])
    aA1, aA2, bA = resonator_coeffs(t.zeta["anger"], t.omega["anger"])
    cm, cma = t.c_m, 0.5
    cal = G / (t.k_love * cm * cma)
    e = t.eta_ref
    N = 5 * n + 2
    A = np.zeros((N, N))
    ia = 5 * n
    for h, s in enumerate(sigmas):
        o = 5 * h
        A[o, o], A[o, o + 1], A[o, ia] = aL1, aL2, -bL * cal
        A[o + 1, o] = 1
        A[o + 2, o], A[o + 2, o + 2] = e, 1 - e
        A[o + 3, o], A[o + 3, o + 2] = -bM * cm * s, bM * cm * s
        A[o + 3, o + 3], A[o + 3, o + 4] = aM1, aM2
        A[o + 4, o + 3] = 1
        A[ia, o + 3] = bA * cma
    A[ia, ia], A[ia, ia + 1], A[ia + 1, ia] = aA1, aA2, 1
    return A


def common_lyapunov(mats, margin: float = 1e-6):
    """Find P >= I with A^T P A - P <= -margin * I for all A. Returns P or None. Checks the result."""
    N = mats[0].shape[0]
    P = cp.Variable((N, N), symmetric=True)
    cons = [P >> np.eye(N)] + [A.T @ P @ A - P << -margin * np.eye(N) for A in mats]
    # feasibility only: minimising trace(P) lands on the boundary where rounding breaks the check
    prob = cp.Problem(cp.Minimize(0), cons)
    for solver in (cp.CLARABEL, cp.SCS):
        try:
            prob.solve(solver=solver, **({"max_iters": 5000} if solver == cp.SCS else {}))
        except cp.SolverError:
            continue
        if P.value is not None and prob.status in ("optimal", "optimal_inaccurate"):
            break
    else:
        return None
    Pv = 0.5 * (P.value + P.value.T)
    # independent numerical check of the certificate
    ok = np.linalg.eigvalsh(Pv).min() > 0 and all(np.linalg.eigvalsh(A.T @ Pv @ A - Pv).max() < 0 for A in mats)
    return Pv if ok else None


def lmi_gain(t: Temperament, n: int = 1, lo: float = 0.0, hi: float = 1.5, iters: int = 18) -> float:
    """Largest G for which a common Lyapunov function exists (bisection)."""
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        mats = [multi_matrix(t, s, mid) for s in itertools.product((0.0, 1.0), repeat=n)]
        lo, hi = (mid, hi) if common_lyapunov(mats) is not None else (lo, mid)
    return lo


def main(n_agents: int = 30):
    rng = np.random.default_rng(77)
    rows = []
    for i in range(n_agents):
        t = Temperament.sample(rng)
        row = {"G_star_nyquist": critical_gain(t), "G_lmi_1person": lmi_gain(t, 1)}
        if i < 10:
            row["G_lmi_2people"] = lmi_gain(t, 2)
        default_ok = common_lyapunov([multi_matrix(t, s, 0.15) for s in itertools.product((0.0, 1.0), repeat=2)])
        row["default_G015_2people_certified"] = default_ok is not None
        rows.append(row)
        print(i, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    g1 = np.array([r["G_lmi_1person"] for r in rows])
    g2 = np.array([r["G_lmi_2people"] for r in rows if "G_lmi_2people" in r])
    ratio = np.array([r["G_lmi_1person"] / r["G_star_nyquist"] for r in rows])
    res = {
        "agents": n_agents,
        "G_lmi_1person": {"min": float(g1.min()), "median": float(np.median(g1)), "max": float(g1.max())},
        "G_lmi_over_G_star": {"min": float(ratio.min()), "max": float(ratio.max())},
        "G_lmi_2people": {"min": float(g2.min()), "max": float(g2.max())},
        "default_G015_2people_all_certified": all(r["default_G015_2people_certified"] for r in rows),
    }
    (OUT / "lyapunov.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
