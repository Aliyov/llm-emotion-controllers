"""Emotions as coupled second-order subsystems driven by conversation signals.

One step = one message received from anyone. Per person h: love/hate L_h, attachment R_h and
missing M_h; shared: joy J, anger A and fear F. Message quality q = p.m / |p|_1 compares the
message traits m with the agent's random taste p.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

TRAITS = ("politeness", "mercy", "joy", "humor", "interest")



def resonator_coeffs(zeta: float, omega: float, gain: float = 1.0):
    """Discretise x'' + 2 zeta omega x' + omega^2 x = omega^2 gain u with dt = 1 step.

    Poles r e^{+-i theta}, r = exp(-zeta omega), theta = omega sqrt(1 - zeta^2).
    Returns (a1, a2, b) of y[k+1] = a1 y[k] + a2 y[k-1] + b u[k], with DC gain = gain.
    Stable iff r < 1, i.e. zeta > 0 and omega > 0.
    """
    if not (0.0 < zeta < 1.0 and omega > 0.0):
        raise ValueError("need 0 < zeta < 1 and omega > 0")
    r = np.exp(-zeta * omega)
    theta = omega * np.sqrt(1.0 - zeta**2)
    a1 = 2.0 * r * np.cos(theta)
    a2 = -(r**2)
    b = gain * (1.0 - a1 - a2)
    return a1, a2, b


class Resonator:
    def __init__(self, zeta: float, omega: float, gain: float = 1.0):
        self.zeta, self.omega, self.gain = zeta, omega, gain
        self.a1, self.a2, self.b = resonator_coeffs(zeta, omega, gain)
        self.y = 0.0
        self.y_prev = 0.0

    def step(self, u: float) -> float:
        y_new = self.a1 * self.y + self.a2 * self.y_prev + self.b * u
        self.y_prev, self.y = self.y, y_new
        return y_new



# sampling ranges; omega in radians per message
ZETA_RANGE = (0.45, 0.9)
OMEGA_RANGE = {
    "love": (0.01, 0.04),      # slow; how fast love grows and fades differs a lot between agents
    "missing": (0.04, 0.06),
    "anger": (0.045, 0.075),
    "joy": (0.22, 0.38),
    "fear": (0.22, 0.38),
}
PREFERENCE_RANGE = np.array([(0.0, 1.0), (0.0, 1.0), (-1.0, 1.0), (-1.0, 1.0), (0.0, 1.0)])


def message_quality(preference: np.ndarray, traits: np.ndarray) -> float:
    """q = sum p_i m_i / sum |p_i|, in [-1, 1]."""
    return float(preference @ traits / np.abs(preference).sum())


@dataclass
class Temperament:
    zeta: dict
    omega: dict
    preference: np.ndarray        # p_i in [-1, 1] for each trait in TRAITS
    interest: np.ndarray          # agent's topic vector (unit norm), used for the "interest" trait
    k_love: float = 1.0           # love = k_love * average quality at steady state
    beta_quality: float = 0.2     # running-average rate of a person's message quality
    k_joy: float = 0.6
    k_anger: float = 1.0          # anger from disliked messages (q < 0)
    k_fear: float = 1.0
    c_m: float = 1.0              # attachment error -> missing
    c_ma: float = 0.5             # missing -> anger
    c_al: float = 0.3             # anger -> love (inhibition)
    eta_ref: float = 0.002        # speed of attachment R_h
    n_min: int = 30               # "long enough": messages from others before h counts as absent
    # reunion
    p_joy_first: float = 0.6
    reunion_scale: tuple = (0.5, 1.5)   # bounded random amount
    reunion_gain_joy: float = 4.0
    reunion_gain_anger: float = 4.0
    reunion_minor: float = 0.25          # "little joy" in the anger-first mode
    reunion_tau: float = 8.0
    reunion_len: int = 40
    reunion_threshold: float = 0.02

    @staticmethod
    def sample(rng: np.random.Generator, n_topics: int = 8, **overrides) -> "Temperament":
        """Draw a random temperament, rejecting any whose worst-case loop is unstable."""
        while True:
            zeta = {e: rng.uniform(*ZETA_RANGE) for e in OMEGA_RANGE}
            omega = {e: rng.uniform(*r) for e, r in OMEGA_RANGE.items()}
            preference = rng.uniform(PREFERENCE_RANGE[:, 0], PREFERENCE_RANGE[:, 1])
            interest = rng.normal(size=n_topics)
            interest /= np.linalg.norm(interest)
            t = Temperament(zeta=zeta, omega=omega, preference=preference, interest=interest, **overrides)
            if spectral_radius(t) < 1.0:
                return t

    def replace(self, **changes) -> "Temperament":
        return Temperament(**{**self.__dict__, **changes})


def absence_matrix(t: Temperament, n_missing: int = 1) -> np.ndarray:
    """Linear state matrix of the loop L -> M -> A -> L while person h is absent.

    Assumes the gate is open and the rectifier active (worst case: the loop is closed).
    With n_missing people missed at once, anger receives n_missing equal inputs, which
    acts like multiplying c_ma by n_missing.
    State: [L, L_prev, R, M, M_prev, A, A_prev].
    """
    aL1, aL2, bL = resonator_coeffs(t.zeta["love"], t.omega["love"], t.k_love)
    aM1, aM2, bM = resonator_coeffs(t.zeta["missing"], t.omega["missing"])
    aA1, aA2, bA = resonator_coeffs(t.zeta["anger"], t.omega["anger"])
    e = t.eta_ref
    return np.array([
        [aL1, aL2, 0, 0, 0, -bL * t.c_al, 0],                         # L
        [1, 0, 0, 0, 0, 0, 0],                                         # L_prev
        [e, 0, 1 - e, 0, 0, 0, 0],                                     # R
        [-bM * t.c_m, 0, bM * t.c_m, aM1, aM2, 0, 0],                  # M
        [0, 0, 0, 1, 0, 0, 0],                                         # M_prev
        [0, 0, 0, bA * t.c_ma * n_missing, 0, aA1, aA2],               # A
        [0, 0, 0, 0, 0, 1, 0],                                         # A_prev
    ])


def spectral_radius(t: Temperament, n_missing: int = 1) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(absence_matrix(t, n_missing)))))



@dataclass
class Person:
    """A simulated person. `style` holds the mean of politeness, mercy, joy, humor in [-1, 1]."""
    name: str
    style: np.ndarray
    interest: np.ndarray
    noise: float = 0.15

    def message(self, rng: np.random.Generator, agent_interest: np.ndarray) -> np.ndarray:
        """Trait scores m in [-1, 1] of one message, in the order of TRAITS."""
        style = np.clip(self.style + self.noise * rng.normal(size=self.style.shape), -1, 1)
        topic = self.interest + self.noise * rng.normal(size=self.interest.shape)
        cos = float(topic @ agent_interest / np.linalg.norm(topic))
        return np.append(style, cos)


def hostility(traits: np.ndarray) -> float:
    """Rudeness and cruelty: the negative parts of politeness and mercy, in [0, 1]."""
    return 0.5 * (max(0.0, -traits[0]) + max(0.0, -traits[1]))



@dataclass
class Agent:
    t: Temperament
    people: list
    rng: np.random.Generator
    history: dict = field(default_factory=dict)

    def __post_init__(self):
        t = self.t
        names = [p.name for p in self.people]
        self.by_name = {p.name: p for p in self.people}
        self.L = {n: Resonator(t.zeta["love"], t.omega["love"], t.k_love) for n in names}
        self.M = {n: Resonator(t.zeta["missing"], t.omega["missing"]) for n in names}
        self.R = {n: 0.0 for n in names}
        self.quality = {n: None for n in names}   # running average of message quality
        self.silent = {n: 0 for n in names}       # messages from others since n last wrote
        self.J = Resonator(t.zeta["joy"], t.omega["joy"])
        self.A = Resonator(t.zeta["anger"], t.omega["anger"])
        self.F = Resonator(t.zeta["fear"], t.omega["fear"])
        self.pulse_joy = np.zeros(t.reunion_len)
        self.pulse_anger = np.zeros(t.reunion_len)
        self.reunions = []                         # (step, person, mode, amount)
        self.k = 0
        for key in ["J", "A", "F", "q", "sender"] + [f"{s}_{n}" for s in "LMR" for n in names]:
            self.history[key] = []

    def _reunion(self, name: str):
        t, m = self.t, self.M[name].y
        mode = "joy-first" if self.rng.random() < t.p_joy_first else "anger-first"
        s = self.rng.uniform(*t.reunion_scale)
        shape = np.exp(-np.arange(t.reunion_len) / t.reunion_tau)
        if mode == "joy-first":
            self.pulse_joy += s * m * t.reunion_gain_joy * shape
        else:
            self.pulse_anger += s * m * t.reunion_gain_anger * shape
            self.pulse_joy += t.reunion_minor * s * m * t.reunion_gain_joy * shape
        self.reunions.append((self.k, name, mode, s))

    def receive(self, sender: str, traits: np.ndarray | None = None):
        """Process one incoming message from `sender`.

        `traits` are the scores m in [-1, 1]^5 of a real message (in the order of TRAITS);
        if omitted, the simulated Person generates them.
        """
        t = self.t
        if traits is None:
            traits = self.by_name[sender].message(self.rng, t.interest)
        q = message_quality(t.preference, traits)

        if self.silent[sender] >= t.n_min and self.M[sender].y > t.reunion_threshold:
            self._reunion(sender)
        for n in self.silent:
            self.silent[n] = 0 if n == sender else self.silent[n] + 1
        prev = self.quality[sender]
        self.quality[sender] = q if prev is None else prev + t.beta_quality * (q - prev)

        a_now = self.A.y
        love_in = {}
        miss_in = {}
        for n in self.L:
            present = self.quality[n] is not None and self.silent[n] < t.n_min
            love_in[n] = (self.quality[n] if present else 0.0) - t.c_al * a_now
            gap = max(0.0, self.R[n] - self.L[n].y)
            miss_in[n] = t.c_m * gap if self.silent[n] >= t.n_min else 0.0
        host = hostility(traits)
        anger_in = t.k_anger * max(0.0, -q) + t.c_ma * sum(m.y for m in self.M.values()) + self.pulse_anger[0]
        joy_in = t.k_joy * max(0.0, q) + self.pulse_joy[0]
        fear_in = t.k_fear * host

        for n in self.L:
            self.R[n] += t.eta_ref * (self.L[n].y - self.R[n])
            self.L[n].step(love_in[n])
            self.M[n].step(miss_in[n])
        self.A.step(anger_in)
        self.J.step(joy_in)
        self.F.step(fear_in)
        self.pulse_joy = np.append(self.pulse_joy[1:], 0.0)
        self.pulse_anger = np.append(self.pulse_anger[1:], 0.0)

        h = self.history
        h["J"].append(self.J.y); h["A"].append(self.A.y); h["F"].append(self.F.y)
        h["q"].append(q); h["sender"].append(sender)
        for n in self.L:
            h[f"L_{n}"].append(self.L[n].y); h[f"M_{n}"].append(self.M[n].y); h[f"R_{n}"].append(self.R[n])
        self.k += 1

    def run(self, schedule):
        for sender in schedule:
            self.receive(sender)
        return {k: np.array(v) for k, v in self.history.items()}
