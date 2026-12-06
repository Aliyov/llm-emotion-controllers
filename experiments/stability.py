"""Stability of the absence loop L -> M -> A -> L.

The loop is stable for G < G* = 1 / x_max, where x_max is the largest crossing of the positive
real axis by the normalised loop function F(e^{iw}) (Nyquist).
"""

from __future__ import annotations

import numpy as np

from emotion_model import Temperament, absence_matrix, spectral_radius

STATE_NO_R = [0, 1, 3, 4, 5, 6]          # state indices without R (adaptation off)


def open_loop(t: Temperament, adapt: bool = True):
    """(A_ol, B, C) of the loop opened at anger -> love, normalised to G = 1."""
    t1 = t.replace(c_ma=1.0, c_al=1.0 / (t.k_love * t.c_m), eta_ref=t.eta_ref if adapt else 0.0)
    a_cl = absence_matrix(t1)
    b = np.zeros((7, 1)); b[0, 0] = a_cl[0, 5]
    a_ol = a_cl.copy(); a_ol[0, 5] = 0.0
    c = np.zeros((1, 7)); c[0, 5] = 1.0
    if not adapt:
        a_ol, b, c = a_ol[np.ix_(STATE_NO_R, STATE_NO_R)], b[STATE_NO_R], c[:, STATE_NO_R]
    return a_ol, b, c


def frequency_response(sys, w: np.ndarray) -> np.ndarray:
    a, b, c = sys
    eye = np.eye(a.shape[0])
    return np.array([(c @ np.linalg.solve(np.exp(1j * x) * eye - a, b))[0, 0] for x in w])


DEFAULT_W = np.logspace(-6, np.log10(np.pi), 20000)


def positive_real_crossings(f: np.ndarray) -> list:
    """Real parts where the curve crosses the positive real axis (linear interpolation)."""
    s = np.sign(f.imag)
    out = []
    for i in np.where(s[:-1] * s[1:] < 0)[0]:
        lam = f[i].imag / (f[i].imag - f[i + 1].imag)
        x = (f[i] + lam * (f[i + 1] - f[i])).real
        if x > 0:
            out.append(float(x))
    return out


def critical_gain(t: Temperament, adapt: bool = True, w: np.ndarray = DEFAULT_W) -> float:
    """G* = 1 / x_max from the Nyquist curve."""
    f = frequency_response(open_loop(t, adapt), w)
    xs = positive_real_crossings(f)
    if not adapt:
        xs.append(float(f[0].real))        # DC point F(1) = 1 lies on the axis itself
    return 1.0 / max(xs) if xs else np.inf


def critical_gain_eig(t: Temperament, lo: float = 0.3, hi: float = 3.0, iters: int = 50) -> float:
    """G* by bisection on the spectral radius of the closed loop (for cross-checking)."""
    def rho(g):
        return spectral_radius(t.replace(c_ma=0.5, c_al=g / (t.k_love * t.c_m * 0.5)))
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if rho(mid) < 1.0 else (lo, mid)
    return lo
