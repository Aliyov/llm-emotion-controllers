"""Simulations and figures 1-5.  Run:  python experiments/run_simulations.py
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import itertools

from emotion_model import OMEGA_RANGE, ZETA_RANGE, Agent, Person, Temperament, spectral_radius
from stability import (critical_gain, critical_gain_eig, frequency_response, open_loop,
                       positive_real_crossings)

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "paper" / "figures"
OUT = ROOT / "experiments" / "outputs"
FIG.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colour-blind safe palette
C = {"liked": "#D55E00", "neutral": "#0072B2", "opposite": "#009E73", "joy": "#E69F00",
     "anger": "#CC0000", "missing": "#56B4E9", "fear": "#999999", "ref": "#000000", "purple": "#CC79A7"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})

T_CONTACT, T_ABSENT, T_RETURN = 600, 400, 400     # messages in each phase
LOVE_THRESHOLD = 0.5      # L > theta: love,  L < -theta: hate
results: dict = {}


def make_people(rng, t: Temperament):
    """Three people defined relative to this agent's taste: one fills it, one is the
    complete opposite, one sits in the middle range."""
    ai, taste = t.interest, np.sign(t.preference[:4])
    return [
        Person("liked", 0.8 * taste, ai + 0.3 * rng.normal(size=ai.size)),
        Person("neutral", rng.uniform(-0.2, 0.2, size=4), rng.normal(size=ai.size)),
        Person("opposite", -0.8 * taste, -ai + 0.3 * rng.normal(size=ai.size)),
    ]


def make_schedule(rng):
    # the neutral person writes most often, to show that frequency does not create love
    s = list(rng.choice(["liked", "neutral", "opposite"], T_CONTACT, p=[0.25, 0.5, 0.25]))
    s += list(rng.choice(["neutral", "opposite"], T_ABSENT, p=[0.7, 0.3]))
    s += list(rng.choice(["liked", "neutral", "opposite"], T_RETURN, p=[0.25, 0.5, 0.25]))
    return s


def shade_phases(ax):
    ax.axvspan(T_CONTACT, T_CONTACT + T_ABSENT, color="0.92", zorder=0)
    ax.axvline(T_CONTACT + T_ABSENT, color="0.5", lw=0.6, ls=":")


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


def fig_timeline(seed=0):
    rng = np.random.default_rng(seed)
    t = Temperament.sample(rng)
    agent = Agent(t, make_people(rng, t), rng)
    h = agent.run(make_schedule(rng))
    k = np.arange(len(h["J"]))

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.5, 4.2), sharex=True)
    for n in ["liked", "neutral", "opposite"]:
        a1.plot(k, h[f"L_{n}"], color=C[n], lw=1.2, label=f"$L$, {n} person")
    a1.plot(k, h["R_liked"], color=C["ref"], lw=1, ls="--", label="attachment $R$, liked person")
    for th in (LOVE_THRESHOLD, -LOVE_THRESHOLD):
        a1.axhline(th, color="0.4", lw=0.6, ls=":")
    a1.text(5, LOVE_THRESHOLD + 0.03, "love", fontsize=7, color="0.4")
    a1.text(5, -LOVE_THRESHOLD - 0.13, "hate", fontsize=7, color="0.4")
    a1.set_ylabel("love (+) / hate (-)")
    a1.set_ylim(-1.3, 1.9)
    a1.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0, 0.88), ncol=2, frameon=False)
    shade_phases(a1)

    a2.plot(k, h["M_liked"], color=C["missing"], lw=1.2, label="missing $M$, liked person")
    a2.plot(k, h["A"], color=C["anger"], lw=1.2, label="anger $A$")
    a2.plot(k, h["J"], color=C["joy"], lw=1.0, label="joy $J$")
    a2.set_ylabel("state")
    a2.set_xlabel("messages received (all people)")
    a2.set_ylim(-0.1, 1.45)
    a2.legend(fontsize=7, loc="upper left", ncol=3, frameon=False)
    shade_phases(a2)
    for ax in (a1, a2):
        ax.set_xlim(0, len(k))
    a1.text(T_CONTACT / 2, a1.get_ylim()[1] * 0.98, "contact", ha="center", va="top", fontsize=8)
    a1.text(T_CONTACT + T_ABSENT / 2, a1.get_ylim()[1] * 0.98, "liked person absent", ha="center", va="top", fontsize=8)
    a1.text(T_CONTACT + T_ABSENT + T_RETURN / 2, a1.get_ylim()[1] * 0.98, "return", ha="center", va="top", fontsize=8)
    save(fig, "fig1_timeline")

    end_contact = T_CONTACT - 1
    results["timeline"] = {
        "seed": seed,
        "love_at_end_of_contact": {n: round(float(h[f"L_{n}"][end_contact]), 3) for n in ["liked", "neutral", "opposite"]},
        "peak_missing_liked": round(float(h["M_liked"].max()), 3),
        "peak_missing_step": int(h["M_liked"].argmax()),
        "anger_before_absence": round(float(h["A"][end_contact]), 3),
        "peak_anger_during_absence": round(float(h["A"][T_CONTACT:T_CONTACT + T_ABSENT].max()), 3),
        "missing_at_return": round(float(h["M_liked"][T_CONTACT + T_ABSENT - 1]), 3),
        "reunions": [(int(s), str(n), m, round(float(a), 3)) for s, n, m, a in agent.reunions],
        "spectral_radius": round(spectral_radius(t), 5),
    }


def fig_reunion(seed=0, n_draws=40):
    rng = np.random.default_rng(seed)
    t = Temperament.sample(rng)
    people = make_people(rng, t)
    schedule = make_schedule(rng)
    agent = Agent(t, people, rng)
    agent.run(schedule[: T_CONTACT + T_ABSENT])          # identical past for every draw

    window = 120
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.5, 2.4), sharey=True)
    modes = []
    for d in range(n_draws):
        ag = copy.deepcopy(agent)
        ag.rng = np.random.default_rng(1000 + d)          # only the reunion draw (and message noise) differs
        h = ag.run(schedule[T_CONTACT + T_ABSENT: T_CONTACT + T_ABSENT + window])
        mode = ag.reunions[-1][2]
        modes.append(mode)
        start = T_CONTACT + T_ABSENT
        ax = a1 if mode == "joy-first" else a2
        ax.plot(np.arange(window), h["J"][start:], color=C["joy"], lw=0.7, alpha=0.6)
        ax.plot(np.arange(window), h["A"][start:], color=C["anger"], lw=0.7, alpha=0.6)
    for ax, title in ((a1, "joy-first"), (a2, "anger-first")):
        ax.set_title(f"{title} ({modes.count(title)} of {n_draws} draws)", fontsize=9)
        ax.set_xlabel("messages after the liked person returns")
    a1.set_ylabel("state")
    a1.plot([], [], color=C["joy"], label="joy $J$")
    a1.plot([], [], color=C["anger"], label="anger $A$")
    a1.legend(fontsize=7, frameon=False)
    save(fig, "fig2_reunion")
    results["reunion"] = {"draws": n_draws, "joy_first": modes.count("joy-first"),
                          "anger_first": modes.count("anger-first")}


def fig_stability(seed=0):
    rng = np.random.default_rng(seed)
    t = Temperament.sample(rng)
    cma = np.linspace(0.05, 3, 120)
    cal = np.linspace(0.05, 3, 120)
    rho = np.array([[spectral_radius(t.replace(c_ma=x, c_al=y)) for x in cma] for y in cal])

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.5, 2.6), gridspec_kw={"width_ratios": [1, 1.4]})
    a1.contourf(cma, cal, (rho >= 1).astype(float), levels=[-0.5, 0.5, 1.5], colors=["#DCEBF5", "#F6D5D5"])
    xs = np.linspace(1 / (t.c_m * 3), 3, 200)
    a1.plot(xs, 1 / (t.k_love * t.c_m * xs), color="k", lw=1, ls="--", label=r"$G = c_m c_{ma} c_{al} = 1$")
    a1.contour(cma, cal, rho, levels=[1.0], colors=[C["anger"]], linewidths=1)
    a1.plot([], [], color=C["anger"], lw=1, label=r"exact boundary $\rho(A)=1$")
    a1.set_xlabel(r"missing $\to$ anger  $c_{ma}$")
    a1.set_ylabel(r"anger $\to$ love  $c_{al}$")
    a1.text(0.35, 0.4, "stable", fontsize=8)
    a1.text(1.8, 2.3, "unstable", fontsize=8)
    a1.legend(fontsize=6.5, loc="upper right", frameon=True, framealpha=0.9)

    # anger trajectories for three loop gains, same conversation
    sched_rng = np.random.default_rng(seed + 7)
    schedule = make_schedule(sched_rng)
    for G, col in ((0.15, C["neutral"]), (0.9, C["purple"]), (1.5, C["anger"])):
        r2 = np.random.default_rng(seed)
        t2 = t.replace(c_ma=0.5, c_al=G / (t.k_love * t.c_m * 0.5))
        h = Agent(t2, make_people(np.random.default_rng(seed + 1), t2), r2).run(schedule)
        a2.plot(h["A"], color=col, lw=1.1, label=f"$G={G}$")
    shade_phases(a2)
    a2.set_xlabel("messages received")
    a2.set_ylabel("anger $A$")
    a2.legend(fontsize=7, frameon=False, loc="upper left")
    save(fig, "fig3_stability")

    # numerical check of the conjecture G < 1  =>  stable, over many random temperaments
    rng = np.random.default_rng(123)
    n_stable_when_G_lt_1 = n_G_lt_1 = n_unstable_when_G_ge_12 = n_G_ge_12 = 0
    for _ in range(500):
        tt = Temperament.sample(rng)
        for G in np.linspace(0.1, 2.0, 20):
            x = rng.uniform(0.1, 3.0)
            r = spectral_radius(tt.replace(c_ma=x, c_al=G / (tt.k_love * tt.c_m * x)))
            if G < 1:
                n_G_lt_1 += 1; n_stable_when_G_lt_1 += r < 1
            if G >= 1.2:
                n_G_ge_12 += 1; n_unstable_when_G_ge_12 += r >= 1
    results["stability"] = {
        "temperaments": 500,
        "G_lt_1_cases": n_G_lt_1, "G_lt_1_stable": int(n_stable_when_G_lt_1),
        "G_ge_1.2_cases": n_G_ge_12, "G_ge_1.2_unstable": int(n_unstable_when_G_ge_12),
    }


FIXED_PEOPLE = {   # politeness, mercy, joy, humor
    "polite, kind, cheerful, funny": [0.8, 0.8, 0.8, 0.8],
    "polite, kind, serious, gloomy": [0.8, 0.6, -0.6, -0.7],
    "rude, cheerful, funny": [-0.7, -0.3, 0.5, 0.9],
    "rude, cruel, gloomy": [-0.8, -0.8, -0.6, -0.3],
}


def fig_taste(n_agents=8, seed=0, steps=1200):
    rng = np.random.default_rng(seed + 500)
    names = list(FIXED_PEOPLE)
    topics = [rng.normal(size=8) for _ in names]
    sched = list(rng.choice(names, steps))                   # everyone writes equally often
    love = np.zeros((n_agents, len(names)))
    prefs = []
    for i in range(n_agents):
        r = np.random.default_rng(seed + 10 + i)
        t = Temperament.sample(r)
        people = [Person(n, np.array(FIXED_PEOPLE[n]), topics[j]) for j, n in enumerate(names)]
        h = Agent(t, people, r).run(sched)
        love[i] = [h[f"L_{n}"][-300:].mean() for n in names]
        prefs.append(t.preference)

    fig, (a0, a1) = plt.subplots(1, 2, figsize=(6.8, 3.0), gridspec_kw={"width_ratios": [1.1, 1]})
    im0 = a0.imshow(np.array(prefs), cmap="PuOr", vmin=-1, vmax=1, aspect="auto")
    a0.set_xticks(range(5), ["polite-\nness", "mercy", "joy", "humor", "interest"], fontsize=7)
    a0.set_yticks(range(n_agents), [f"agent {i + 1}" for i in range(n_agents)], fontsize=7)
    a0.set_title("random taste $p$", fontsize=9)
    fig.colorbar(im0, ax=a0, fraction=0.046, pad=0.03)
    im1 = a1.imshow(love, cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
    a1.set_xticks(range(len(names)), names, fontsize=6.5, rotation=30, ha="right")
    a1.set_yticks(range(n_agents), [""] * n_agents)
    for i in range(n_agents):
        for j in range(len(names)):
            a1.text(j, i, f"{love[i, j]:+.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(love[i, j]) > 0.55 else "black")
    a1.set_title("steady love (+) / hate (-)", fontsize=9)
    fig.colorbar(im1, ax=a1, fraction=0.046, pad=0.03)
    save(fig, "fig4_taste")

    # frequency check: identical style, one person writes 3x more often
    r = np.random.default_rng(seed + 900)
    t = Temperament.sample(r)
    style = 0.8 * np.sign(t.preference[:4])
    people = [Person("often", style, t.interest.copy()), Person("rarely", style, t.interest.copy())]
    h = Agent(t, people, r).run(list(r.choice(["often", "rarely"], 1500, p=[0.75, 0.25])))
    results["taste"] = {
        "love_matrix": np.round(love, 3).tolist(), "people": [n.replace("\n", " ") for n in names],
        "loved_pairs": int((love > LOVE_THRESHOLD).sum()), "hated_pairs": int((love < -LOVE_THRESHOLD).sum()),
        "frequency_check": {"writes_75pct": round(float(h["L_often"][-300:].mean()), 3),
                            "writes_25pct": round(float(h["L_rarely"][-300:].mean()), 3)},
    }


def fig_nyquist(n_agents=300, seed=0):
    w = np.logspace(-6, np.log10(np.pi), 5000)
    rng = np.random.default_rng(seed + 321)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.8), gridspec_kw={"width_ratios": [1.1, 1]})
    cols = [C["liked"], C["neutral"], C["purple"]]
    for i, col in enumerate(cols):
        t = Temperament.sample(rng)
        f = frequency_response(open_loop(t), w)
        a1.plot(f.real, f.imag, color=col, lw=1.1, label="with adaptation" if i == 0 else None)
        x = max(positive_real_crossings(f))
        a1.plot([x], [0], "o", color=col, ms=3.5)
        if i == 0:
            f0 = frequency_response(open_loop(t, adapt=False), w)
            a1.plot(f0.real, f0.imag, color=col, lw=1.0, ls="--", label="without adaptation ($\\eta=0$)")
    a1.plot([1], [0], "k+", ms=9, mew=1.4)
    a1.annotate("$+1$", (1, 0), xytext=(1.02, 0.08), fontsize=8)
    a1.axhline(0, color="0.6", lw=0.5); a1.axvline(0, color="0.6", lw=0.5)
    a1.set_xlabel(r"Re $F(e^{i\omega})$"); a1.set_ylabel(r"Im $F(e^{i\omega})$")
    a1.set_title("normalised loop, Nyquist curves", fontsize=9)
    a1.legend(fontsize=7, frameon=False, loc="lower left")

    rng = np.random.default_rng(seed + 654)
    gs, check = [], []
    for k in range(n_agents):
        t = Temperament.sample(rng)
        g = critical_gain(t, w=w); gs.append(g)
        if k < 50:
            check.append(abs(g - critical_gain_eig(t)))
    gs = np.array(gs)
    a2.hist(gs, bins=30, color=C["neutral"], alpha=0.8)
    a2.axvline(1.0, color="k", lw=1, ls="--")
    a2.text(1.003, a2.get_ylim()[1] * 0.92, "no adaptation:\n$G^*=1$", fontsize=7)
    a2.set_xlabel(r"critical loop gain $G^*$"); a2.set_ylabel("agents")
    a2.set_title(f"{n_agents} random temperaments", fontsize=9)
    save(fig, "fig5_nyquist")

    base = Temperament.sample(np.random.default_rng(seed))
    worst = (np.inf, None)
    for zl, zm, za, wl, wm, wa in itertools.product(ZETA_RANGE, ZETA_RANGE, ZETA_RANGE, OMEGA_RANGE["love"],
                                                     OMEGA_RANGE["missing"], OMEGA_RANGE["anger"]):
        t = base.replace(zeta={**base.zeta, "love": zl, "missing": zm, "anger": za},
                         omega={**base.omega, "love": wl, "missing": wm, "anger": wa})
        g = critical_gain(t, w=w)
        if g < worst[0]:
            worst = (g, dict(zeta_love=zl, zeta_missing=zm, zeta_anger=za, omega_love=wl, omega_missing=wm, omega_anger=wa))
    results["nyquist"] = {
        "agents": n_agents,
        "G_star_min": round(float(gs.min()), 4), "G_star_median": round(float(np.median(gs)), 4),
        "G_star_max": round(float(gs.max()), 4),
        "max_abs_diff_nyquist_vs_eigenvalues_50_agents": float(f"{max(check):.2e}"),
        "box_corners_min_G_star": round(float(worst[0]), 4), "box_corner": worst[1],
    }


if __name__ == "__main__":
    fig_timeline()
    fig_reunion()
    fig_stability()
    fig_taste()
    fig_nyquist()
    (OUT / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
