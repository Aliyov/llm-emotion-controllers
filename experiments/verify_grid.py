"""Dense-grid check of x_max < 1 (G* > 1) over the whole parameter box.
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np

from emotion_model import OMEGA_RANGE, ZETA_RANGE, Temperament

OUT = Path(__file__).resolve().parent / "outputs"


def coeffs(zeta, omega):
    r = np.exp(-zeta * omega)
    th = omega * np.sqrt(1 - zeta**2)
    a1, a2 = 2 * r * np.cos(th), -(r**2)
    return a1, a2, 1 - a1 - a2


def x_max_batch(params: np.ndarray, eta: float, w: np.ndarray) -> np.ndarray:
    """params: (n, 6) = zeta_L, zeta_M, zeta_A, omega_L, omega_M, omega_A. Returns x_max per row."""
    z = np.exp(1j * w)[None, :]
    F = (z - 1) / (z - 1 + eta)
    for i in range(3):
        a1, a2, b = coeffs(params[:, i:i + 1], params[:, i + 3:i + 4])
        F = F * b * z / (z * z - a1 * z - a2)
    im = F.imag
    cross = (im[:, :-1] * im[:, 1:]) < 0
    lam = im[:, :-1] / (im[:, :-1] - im[:, 1:] + 1e-300)
    x = F.real[:, :-1] + lam * (F.real[:, 1:] - F.real[:, :-1])
    x = np.where(cross & (x > 0), x, 0.0)
    return x.max(axis=1)


def main(n_per_dim: int = 8, n_freq: int = 6000, chunk: int = 1500):
    eta = Temperament.sample(np.random.default_rng(0)).eta_ref
    axes = [np.linspace(*ZETA_RANGE, n_per_dim)] * 3 + \
           [np.linspace(*OMEGA_RANGE[e], n_per_dim) for e in ("love", "missing", "anger")]
    grid = np.array(list(itertools.product(*axes)))
    w = np.logspace(-6, np.log10(np.pi), n_freq)
    t0 = time.time()
    xm = np.concatenate([x_max_batch(grid[i:i + chunk], eta, w) for i in range(0, len(grid), chunk)])
    worst = int(xm.argmax())
    res = {
        "points": int(len(grid)), "per_dim": n_per_dim, "frequencies": n_freq, "eta": eta,
        "x_max_max": float(xm.max()), "G_star_min": float(1 / xm.max()),
        "worst_point": dict(zip(["zeta_love", "zeta_missing", "zeta_anger", "omega_love", "omega_missing",
                                 "omega_anger"], grid[worst].round(4).tolist())),
        "all_below_one": bool((xm < 1).all()), "seconds": round(time.time() - t0, 1),
    }
    # sensitivity to the adaptation speed eta at the worst point
    res["eta_sensitivity"] = {f"{e:g}": float(1 / x_max_batch(grid[worst:worst + 1], e, w)[0])
                              for e in (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02)}
    OUT.mkdir(exist_ok=True)
    (OUT / "grid_check.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
