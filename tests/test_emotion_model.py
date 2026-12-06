"""Basic checks of the emotion model.  Run:  .venv/bin/pytest"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
from emotion_model import (Agent, Person, Resonator, Temperament,  # noqa: E402
                           message_quality, resonator_coeffs, spectral_radius)


def test_resonator_dc_gain():
    r = Resonator(zeta=0.6, omega=0.1, gain=2.0)
    for _ in range(2000):
        y = r.step(1.0)
    assert y == pytest.approx(2.0, rel=1e-6)


def test_resonator_rejects_bad_parameters():
    with pytest.raises(ValueError):
        resonator_coeffs(zeta=1.2, omega=0.1)


def test_sampled_temperaments_are_stable():
    rng = np.random.default_rng(0)
    for _ in range(50):
        assert spectral_radius(Temperament.sample(rng)) < 1.0


@pytest.mark.parametrize("G", [0.2, 0.5, 0.9, 0.99])
def test_loop_gain_below_one_is_stable(G):
    rng = np.random.default_rng(1)
    for _ in range(50):
        t = Temperament.sample(rng)
        cma = rng.uniform(0.1, 3.0)
        t2 = t.replace(c_ma=cma, c_al=G / (t.k_love * t.c_m * cma))
        assert spectral_radius(t2) < 1.0


def liked_and_opposite(t):
    taste = np.sign(t.preference[:4])
    return Person("a", 0.8 * taste, t.interest.copy()), Person("b", -0.8 * taste, -t.interest)


def middle(t, rng):
    return Person("c", rng.uniform(-0.1, 0.1, size=4), rng.normal(size=t.interest.size))


def test_quality_is_plus_one_for_full_match_and_minus_one_for_opposite():
    p = np.array([0.5, 0.2, -0.7, 0.9, 0.3])
    assert message_quality(p, np.sign(p)) == pytest.approx(1.0)
    assert message_quality(p, -np.sign(p)) == pytest.approx(-1.0)
    assert message_quality(p, np.zeros(5)) == pytest.approx(0.0)


def test_taste_gives_love_neutral_and_hate():
    rng = np.random.default_rng(5)
    t = Temperament.sample(rng)
    a, b = liked_and_opposite(t)
    h = Agent(t, [a, b, middle(t, rng)], rng).run(list(rng.choice(["a", "b", "c"], 1500)))
    assert h["L_a"][-300:].mean() > 0.5        # love
    assert h["L_b"][-300:].mean() < -0.5       # hate
    assert abs(h["L_c"][-300:].mean()) < 0.25  # neutral


def test_love_depends_on_how_not_how_often():
    rng = np.random.default_rng(6)
    t = Temperament.sample(rng)
    style = 0.8 * np.sign(t.preference[:4])
    people = [Person("often", style, t.interest.copy()), Person("rarely", style, t.interest.copy())]
    h = Agent(t, people, rng).run(list(rng.choice(["often", "rarely"], 1500, p=[0.8, 0.2])))
    often, rarely = h["L_often"][-300:].mean(), h["L_rarely"][-300:].mean()
    assert abs(often - rarely) < 0.1 * abs(often)


def test_missing_only_after_n_min_messages_from_others():
    rng = np.random.default_rng(2)
    t = Temperament.sample(rng)
    agent = Agent(t, list(liked_and_opposite(t)), rng)
    h = agent.run(["a"] * 300 + ["b"] * (t.n_min - 1))
    assert np.all(h["M_a"] == 0.0)          # gate still closed
    h = agent.run(["b"] * 200)
    assert h["M_a"].max() > 0.0             # gate open, missing appears


def test_reunion_keeps_states_bounded():
    rng = np.random.default_rng(3)
    t = Temperament.sample(rng)
    agent = Agent(t, list(liked_and_opposite(t)), rng)
    h = agent.run((["a", "b"] * 300 + ["b"] * 400) * 5)
    for key in ("J", "A", "F", "L_a", "M_a"):
        assert np.all(np.isfinite(h[key])) and np.abs(h[key]).max() < 10


def test_nyquist_boundary_matches_eigenvalues():
    from stability import critical_gain, critical_gain_eig
    rng = np.random.default_rng(8)
    for _ in range(5):
        t = Temperament.sample(rng)
        assert critical_gain(t) == pytest.approx(critical_gain_eig(t), abs=1e-4)


def test_without_adaptation_boundary_is_exactly_one_and_adaptation_adds_margin():
    from stability import critical_gain
    rng = np.random.default_rng(9)
    for _ in range(5):
        t = Temperament.sample(rng)
        assert critical_gain(t, adapt=False) == pytest.approx(1.0, abs=1e-6)
        assert critical_gain(t) > 1.0
