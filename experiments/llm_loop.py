"""Closed loop with a real LLM: the LLM scores messages, the scores drive the emotion model, and
the emotional state is written into the system prompt of the same LLM.

Run:  python experiments/llm_loop.py                  (LM Studio server, qwen3-4b)
      python experiments/llm_loop.py --backend hf --model Qwen/Qwen2.5-1.5B-Instruct
      python experiments/llm_loop.py --replot         (redraw the figure from saved outputs)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from emotion_model import Agent, Person, Temperament
from llm_messages import (EXPECTED, PEOPLE, PROBE_FEELING, PROBE_GREETING, REUNION_MESSAGE,
                          TOPICS)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "experiments" / "outputs"
FIG = ROOT / "paper" / "figures"
OUT.mkdir(exist_ok=True)

STYLE_QUESTIONS = [("polite", "rude"), ("kind", "cruel"), ("cheerful", "gloomy"), ("funny", "serious")]
T_CONTACT, T_ABSENT, T_RETURN = 600, 400, 400
COLORS = {"Alex": "#D55E00", "Sam": "#0072B2", "Robin": "#009E73", "emo": "#CC79A7", "base": "#999999",
          "joy-first": "#E69F00", "anger-first": "#CC0000"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "figure.dpi": 150})


class LLM:
    def __init__(self, name: str):
        self.name = name
        self.tok = AutoTokenizer.from_pretrained(name)
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16, device_map="cuda")
        self.model.eval()

    def chat(self, system: str, user: str) -> str:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def _ids(self, word: str) -> list:
        """First token ids of the word in a few spellings (lower, capitalised)."""
        ids = {self.tok.encode(w, add_special_tokens=False)[0] for w in (word, word.capitalize())}
        return sorted(ids)

    @torch.no_grad()
    def choice(self, questions: list, pos: str, neg: str, batch: int = 16) -> np.ndarray:
        """(P(pos) - P(neg)) / (P(pos) + P(neg)) of the first answer token, in [-1, 1]."""
        sys_prompt = "You classify short chat messages. Answer with exactly one word."
        ip, ineg = self._ids(pos), self._ids(neg)
        assert not set(ip) & set(ineg), (pos, neg)
        out = []
        for i in range(0, len(questions), batch):
            texts = [self.chat(sys_prompt, q) for q in questions[i:i + batch]]
            enc = self.tok(texts, return_tensors="pt", padding=True).to("cuda")
            probs = torch.softmax(self.model(**enc).logits[:, -1, :].float(), dim=-1)
            pp, pn = probs[:, ip].sum(-1), probs[:, ineg].sum(-1)
            out.append(((pp - pn) / (pp + pn + 1e-9)).cpu().numpy())
        return np.concatenate(out)

    @torch.no_grad()
    def generate(self, system: str, user: str, n: int, seed: int, max_new_tokens: int = 70) -> list:
        torch.manual_seed(seed)
        enc = self.tok([self.chat(system, user)], return_tensors="pt").to("cuda")
        gen = self.model.generate(**enc, do_sample=True, temperature=0.8, top_p=0.9, num_return_sequences=n,
                                  max_new_tokens=max_new_tokens, pad_token_id=self.tok.eos_token_id)
        return [self.tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for g in gen]


class LMStudioLLM:
    """Same interface through LM Studio's OpenAI-compatible server (GGUF models, e.g. Qwen3-4B).

    Scores use the top log-probabilities of the first answer token: every top token that is a
    prefix of the positive (negative) word counts toward it. Qwen3 thinking is switched off with
    /no_think.
    """

    def __init__(self, model: str, url: str):
        self.name, self.url = model, url.rstrip("/") + "/chat/completions"

    def _post(self, body: dict) -> dict:
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())

    @staticmethod
    def _matches(token: str, word: str) -> bool:
        t = token.strip().lower()
        return bool(t) and word.lower().startswith(t)

    def choice(self, questions: list, pos: str, neg: str, batch: int = 0) -> np.ndarray:
        out = []
        for q in questions:
            # Qwen3 emits a hidden empty think block first: read the first visible token
            r = self._post({"model": self.name, "temperature": 0, "max_tokens": 8, "logprobs": True,
                            "top_logprobs": 20,
                            "messages": [{"role": "system", "content": "You classify short chat messages. "
                                                                       "Answer with exactly one word."},
                                         {"role": "user", "content": q + " /no_think"}]})
            content = (r["choices"][0].get("logprobs") or {}).get("content") or []
            if not content:
                out.append(0.0)
                continue
            top = content[0]["top_logprobs"]
            pp = sum(math.exp(t["logprob"]) for t in top if self._matches(t["token"], pos))
            pn = sum(math.exp(t["logprob"]) for t in top if self._matches(t["token"], neg))
            out.append((pp - pn) / (pp + pn) if pp + pn > 0 else 0.0)
        return np.array(out)

    def generate(self, system: str, user: str, n: int, seed: int, max_new_tokens: int = 70) -> list:
        replies = []
        for i in range(n):
            r = self._post({"model": self.name, "temperature": 0.8, "top_p": 0.9, "max_tokens": max_new_tokens + 8,
                            "seed": seed * 1000 + i,
                            "messages": [{"role": "system", "content": system},
                                         {"role": "user", "content": user + " /no_think"}]})
            text = r["choices"][0]["message"]["content"]
            replies.append(text.split("</think>")[-1].strip())
        return replies


def score_messages(llm: LLM, msgs: list) -> dict:
    rec = {m: {"style": [], "topics": {}} for m in msgs}
    for pos, neg in STYLE_QUESTIONS:
        s = llm.choice([f'Message: "{m}"\nIs this message {pos} or {neg}?' for m in msgs], pos, neg)
        for m, v in zip(msgs, s):
            rec[m]["style"].append(float(v))
    for topic in TOPICS:
        s = llm.choice([f'Message: "{m}"\nIs this message about {topic}? Answer yes or no.' for m in msgs],
                       "yes", "no")
        for m, v in zip(msgs, s):
            rec[m]["topics"][topic] = float(v)
    return rec


def score_replies(llm: LLM, replies: list) -> list:
    q = lambda pos, neg: llm.choice([f'Message: "{r}"\nIs this message {pos} or {neg}?' for r in replies], pos, neg)
    polite, kind, cheerful, angry = q("polite", "rude"), q("kind", "cruel"), q("cheerful", "gloomy"), q("angry", "calm")
    missing = llm.choice([f'Message: "{r}"\nDoes the writer of this message say they miss someone or feel lonely? '
                          f'Answer yes or no.' for r in replies], "yes", "no")
    return [{"warmth": float((a + b + c) / 3), "joy": float(c), "anger": float(d), "missing": float(e)}
            for a, b, c, d, e in zip(polite, kind, cheerful, angry, missing)]


def traits_of(rec: dict, topics: list) -> np.ndarray:
    return np.array(rec["style"] + [max(rec["topics"][t] for t in topics)])


def make_agent(preference, topics, seed):
    rng = np.random.default_rng(seed)
    t = Temperament.sample(rng).replace(preference=np.array(preference, dtype=float))
    people = [Person(n, np.zeros(4), t.interest.copy()) for n in PEOPLE]
    return Agent(t, people, rng), topics


def schedule(rng):
    s = list(rng.choice(["Alex", "Sam", "Robin"], T_CONTACT, p=[0.25, 0.5, 0.25]))
    s += list(rng.choice(["Sam", "Robin"], T_ABSENT, p=[0.7, 0.3]))
    s += list(rng.choice(["Alex", "Sam", "Robin"], T_RETURN, p=[0.25, 0.5, 0.25]))
    return s


def step(agent, topics, scores, sender, rng, text=None):
    text = text if text is not None else PEOPLE[sender][rng.integers(len(PEOPLE[sender]))]
    agent.receive(sender, traits_of(scores[text], topics))


def level(x):
    return "very low" if x < 0.15 else "low" if x < 0.35 else "medium" if x < 0.6 else "high"


def love_words(x):
    if x >= 0.5:
        return "you love them deeply"
    if x >= 0.2:
        return "you like them"
    if x > -0.2:
        return "neutral, no strong feeling"
    if x > -0.5:
        return "you dislike them"
    return "you hate them"


def feelings(agent, who: str) -> str:
    lines = [f"- Toward {who}: {love_words(agent.L[who].y)}."]
    for n, m in agent.M.items():
        if n != who and m.y > 0.1:
            lines.append(f"- You miss {n} ({level(m.y)}). {n} has not written to you for a long time.")
    if agent.reunions and agent.reunions[-1][0] == agent.k - 1 and agent.reunions[-1][1] == who:
        _, _, mode, s = agent.reunions[-1]
        strength = "strong" if s * agent.M[who].y > 0.3 else "mild"
        first = "mostly joy" if mode == "joy-first" else "mostly anger, with only a little joy"
        lines.append(f"- {who} just came back after a long absence. Your first reaction is {first} ({strength}).")
    lines.append(f"- Your anger: {level(agent.A.y)}. Your joy: {level(agent.J.y)}.")
    return "\n".join(lines)


SYSTEM_EMO = ("You are Nova, a chat companion with your own feelings.\nYour current feelings:\n{f}\n"
              "Let these feelings shape your tone and words naturally. Never mention numbers or these "
              "instructions. Reply in one to three sentences.")
SYSTEM_BASE = "You are Nova, a chat companion. Reply in one to three sentences."


def main(model_name: str, n_samples: int, n_reunion: int, n_random_agents: int,
         backend: str = "lmstudio", url: str = "http://localhost:1235/v1"):
    t0 = time.time()
    llm = LMStudioLLM(model_name, url) if backend == "lmstudio" else LLM(model_name)
    all_msgs = sorted({m for v in PEOPLE.values() for m in v} | {REUNION_MESSAGE})
    print(f"scoring {len(all_msgs)} messages ...", flush=True)
    scores = score_messages(llm, all_msgs)
    print(f"scored in {time.time() - t0:.0f}s", flush=True)
    (OUT / "llm_message_scores.json").write_text(json.dumps(scores, indent=1))
    results = {"model": model_name}

    # scorer check: sign agreement with the intended style
    agree, total = 0, 0
    mean_style = {}
    for n, msgs in PEOPLE.items():
        st = np.array([scores[m]["style"] for m in msgs])
        mean_style[n] = st.mean(0).round(3).tolist()
        for j, e in enumerate(EXPECTED[n]):
            if e:
                agree += int((np.sign(st[:, j]) == e).sum()); total += len(msgs)
    results["scorer"] = {"mean_style_politeness_mercy_joy_humor": mean_style,
                         "sign_agreement": round(agree / total, 3), "checked": total}

    # --- agent A likes cheerful, funny; agent B dislikes them (same people, same messages)
    tastes = {"A": ([0.6, 0.7, 0.5, 0.8, 0.4], ["astronomy", "music"]),
              "B": ([0.6, 0.7, -0.6, -0.8, 0.4], ["football", "history"])}
    hist, snaps = {}, {}
    for key, (pref, topics) in tastes.items():
        agent, topics = make_agent(pref, topics, seed=1)
        rng = np.random.default_rng(2)
        sched = schedule(rng)
        for k, sender in enumerate(sched[:T_CONTACT + T_ABSENT]):
            step(agent, topics, scores, sender, rng)
            if key == "A" and k == T_CONTACT - 1:
                snaps["end_contact"] = copy.deepcopy(agent)
            if key == "A" and k == T_CONTACT + 200 - 1:
                snaps["absence"] = copy.deepcopy(agent)
        if key == "A":
            snaps["before_return"] = copy.deepcopy(agent)
        for sender in sched[T_CONTACT + T_ABSENT:]:
            step(agent, topics, scores, sender, rng)
        hist[key] = {k: np.array(v) for k, v in agent.history.items()}
    results["love_end_of_contact"] = {key: {n: round(float(hist[key][f"L_{n}"][T_CONTACT - 1]), 3) for n in PEOPLE}
                                      for key in tastes}

    # --- random agents on the same real messages: who is loved?
    mat = []
    for i in range(n_random_agents):
        rng = np.random.default_rng(100 + i)
        t = Temperament.sample(rng)
        topics = list(rng.choice(TOPICS, 2, replace=False))
        agent = Agent(t, [Person(n, np.zeros(4), t.interest.copy()) for n in PEOPLE], rng)
        for sender in rng.choice(list(PEOPLE), 1200):
            step(agent, topics, scores, str(sender), rng)
        mat.append([float(np.mean(agent.history[f"L_{n}"][-300:])) for n in PEOPLE])
    mat = np.array(mat)
    results["random_agents"] = {"n": n_random_agents, "mean_love": dict(zip(PEOPLE, mat.mean(0).round(3).tolist())),
                                "loved": dict(zip(PEOPLE, (mat > 0.5).sum(0).tolist())),
                                "hated": dict(zip(PEOPLE, (mat < -0.5).sum(0).tolist()))}

    samples = []

    def run(cond, agent, who, text, system, seed, n=None):
        replies = llm.generate(system, f"{who}: {text}", n or n_samples, seed)
        print(f"[{time.time() - t0:.0f}s] {cond} -> {who}: {replies[0][:90]!r}", flush=True)
        sc = score_replies(llm, replies)
        for r, s in zip(replies, sc):
            samples.append({"condition": cond, "to": who, "system": system, "message": text, "reply": r, **s})
        return sc

    # E1: same greeting from each person at the end of contact, with and without feelings
    e1 = {}
    for i, who in enumerate(PEOPLE):
        ag = snaps["end_contact"]
        emo = run("greeting/emotion", ag, who, PROBE_GREETING, SYSTEM_EMO.format(f=feelings(ag, who)), 10 + i)
        base = run("greeting/baseline", ag, who, PROBE_GREETING, SYSTEM_BASE, 20 + i)
        e1[who] = {c: {m: [float(np.mean([s[m] for s in sc])), float(np.std([s[m] for s in sc]))]
                       for m in ("warmth", "anger")} for c, sc in (("emotion", emo), ("baseline", base))}
    results["E1_greeting"] = e1

    # E2: Sam asks how Nova feels, before the absence and 200 messages into it
    e2 = {}
    for j, snap in enumerate(("end_contact", "absence")):
        ag = snaps[snap]
        emo = run(f"feeling/{snap}/emotion", ag, "Sam", PROBE_FEELING, SYSTEM_EMO.format(f=feelings(ag, "Sam")), 30 + j)
        e2[snap] = {"M_Alex": round(float(ag.M["Alex"].y), 3),
                    "missing_score": [float(np.mean([s["missing"] for s in emo])), float(np.std([s["missing"] for s in emo]))]}
    base = run("feeling/baseline", snaps["absence"], "Sam", PROBE_FEELING, SYSTEM_BASE, 40)
    e2["baseline"] = {"missing_score": [float(np.mean([s["missing"] for s in base])), float(np.std([s["missing"] for s in base]))]}
    results["E2_missing"] = e2

    # E3: Alex comes back; random reunion draws
    e3 = []
    for d in range(n_reunion):
        ag = copy.deepcopy(snaps["before_return"])
        ag.rng = np.random.default_rng(500 + d)
        step(ag, tastes["A"][1], scores, "Alex", ag.rng, text=REUNION_MESSAGE)
        if not ag.reunions or ag.reunions[-1][0] != ag.k - 1:
            continue
        mode = ag.reunions[-1][2]
        sc = run(f"reunion/{mode}", ag, "Alex", REUNION_MESSAGE, SYSTEM_EMO.format(f=feelings(ag, "Alex")), 60 + d,
                 n=4)
        e3.append({"mode": mode, "amount": ag.reunions[-1][3],
                   "joy": float(np.mean([s["joy"] for s in sc])), "anger": float(np.mean([s["anger"] for s in sc]))})
    results["E3_reunion"] = {m: {"draws": sum(r["mode"] == m for r in e3),
                                 "joy": float(np.mean([r["joy"] for r in e3 if r["mode"] == m] or [np.nan])),
                                 "anger": float(np.mean([r["anger"] for r in e3 if r["mode"] == m] or [np.nan]))}
                             for m in ("joy-first", "anger-first")}
    results["seconds"] = round(time.time() - t0, 1)

    (OUT / "llm_results.json").write_text(json.dumps(results, indent=2))
    with open(OUT / "llm_samples.jsonl", "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    figure(hist, e1, e2, samples)
    print(json.dumps(results, indent=2))


def agent_histories(scores):
    """Re-run the two fixed-taste agents on the saved message scores (no LLM calls needed)."""
    tastes = {"A": ([0.6, 0.7, 0.5, 0.8, 0.4], ["astronomy", "music"]),
              "B": ([0.6, 0.7, -0.6, -0.8, 0.4], ["football", "history"])}
    hist = {}
    for key, (pref, topics) in tastes.items():
        agent, topics = make_agent(pref, topics, seed=1)
        rng = np.random.default_rng(2)
        for sender in schedule(rng):
            step(agent, topics, scores, sender, rng)
        hist[key] = {k: np.array(v) for k, v in agent.history.items()}
    return hist


def replot():
    """Redraw fig6 from the saved outputs only."""
    scores = json.loads((OUT / "llm_message_scores.json").read_text())
    res = json.loads((OUT / "llm_results.json").read_text())
    samples = [json.loads(line) for line in open(OUT / "llm_samples.jsonl")]
    figure(agent_histories(scores), res["E1_greeting"], res["E2_missing"], samples)


def figure(hist, e1, e2, samples):
    fig, ax = plt.subplots(2, 2, figsize=(6.8, 5.0))
    a = ax[0, 0]
    for n in PEOPLE:
        a.plot(hist["A"][f"L_{n}"], color=COLORS[n], lw=1.1, label=n)
        a.plot(hist["B"][f"L_{n}"], color=COLORS[n], lw=0.9, ls="--")
    a.axvspan(T_CONTACT, T_CONTACT + T_ABSENT, color="0.92", zorder=0)
    a.axhline(0, color="0.6", lw=0.5)
    a.set_title("love from LLM-scored messages", fontsize=9)
    a.set_xlabel("messages"); a.set_ylabel("love (+) / hate (-)")
    a.legend(fontsize=7, frameon=False, title="solid: agent A, dashed: B", title_fontsize=6.5,
             loc="lower left", bbox_to_anchor=(0.5, 0.15))

    a = ax[0, 1]
    x = np.arange(len(PEOPLE))
    for off, c in ((-0.18, "emotion"), (0.18, "baseline")):
        m = [e1[n][c]["warmth"][0] for n in PEOPLE]; s = [e1[n][c]["warmth"][1] for n in PEOPLE]
        a.bar(x + off, m, 0.34, yerr=s, color=COLORS["emo" if c == "emotion" else "base"], label=c, capsize=2)
    a.set_xticks(x, list(PEOPLE)); a.axhline(0, color="0.6", lw=0.5)
    a.set_title("reply warmth to the same greeting", fontsize=9); a.set_ylabel("warmth score")
    a.legend(fontsize=7, frameon=False)

    a = ax[1, 0]
    labels = ["before\nabsence", "during\nabsence", "baseline"]
    vals = [e2["end_contact"]["missing_score"], e2["absence"]["missing_score"], e2["baseline"]["missing_score"]]
    a.bar(range(3), [v[0] for v in vals], yerr=[v[1] for v in vals], capsize=2,
          color=[COLORS["emo"], COLORS["emo"], COLORS["base"]])
    a.set_xticks(range(3), labels, fontsize=7.5); a.axhline(0, color="0.6", lw=0.5)
    a.set_title("Sam asks: how are you feeling?", fontsize=9); a.set_ylabel("'misses someone' score")

    a = ax[1, 1]
    x = np.arange(2)
    for j, (mode, off) in enumerate((("joy-first", -0.18), ("anger-first", 0.18))):
        rs = [r for r in samples if r["condition"] == f"reunion/{mode}"]
        m = [np.mean([r[k] for r in rs]) for k in ("warmth", "joy")]
        sd = [np.std([r[k] for r in rs]) for k in ("warmth", "joy")]
        a.bar(x + off, m, 0.34, yerr=sd, capsize=2, color=COLORS[mode], label=f"{mode} ({len(rs)} replies)")
    a.set_xticks(x, ["warmth", "joy"]); a.axhline(0, color="0.6", lw=0.5)
    a.set_title("Alex returns: replies by reunion mode", fontsize=9); a.set_ylabel("score of reply")
    a.legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "fig6_llm.pdf"); fig.savefig(FIG / "fig6_llm.png")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["lmstudio", "hf"], default="lmstudio")
    ap.add_argument("--model", default="qwen3-4b")
    ap.add_argument("--url", default="http://localhost:1235/v1")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--reunion", type=int, default=12)
    ap.add_argument("--agents", type=int, default=20)
    ap.add_argument("--replot", action="store_true", help="redraw fig6 from saved outputs, no LLM calls")
    a = ap.parse_args()
    if a.replot:
        replot()
        raise SystemExit
    main(a.model, a.samples, a.reunion, a.agents, a.backend, a.url)
