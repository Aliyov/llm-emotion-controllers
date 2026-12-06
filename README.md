# Coupled Second-Order Affect Dynamics in LLM Agents

Code and data for the paper *"Coupled Second-Order Affect Dynamics in LLM Agents: Person-Specific
Attachment and Stability of the Missing-Anger-Love Loop"* (Ali Aliyev).

Each emotion of a chat agent is modelled as a second-order subsystem (transient, then steady state).
Love or hate toward a person grows from how well that person's messages fit the agent's random taste.
Missing is the gap between a slowly adapting attachment and current love when the person goes silent;
it drives anger, which lowers love. The missing-anger-love loop is stable for loop gain
`G < G* = 1/x_max` (Nyquist).

## Contents

```
experiments/
  emotion_model.py     the model (subsystems, temperament, agent)
  stability.py         Nyquist boundary of the missing -> anger -> love loop
  verify_grid.py       grid check of G* > 1 over the parameter box
  lyapunov.py          stability under switching (common Lyapunov function)
  run_simulations.py   figures 1-5
  llm_loop.py          closed loop with an LLM (figure 6)
  llm_messages.py      messages used in the LLM experiment
  outputs/             numbers reported in the paper, LLM replies
paper/                 LaTeX source and figures
tests/                 pytest checks
```

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python experiments/run_simulations.py    # figures 1-5, outputs/results.json
.venv/bin/python experiments/verify_grid.py        # outputs/grid_check.json
.venv/bin/pytest
```

The switching check and the LLM experiment need Python 3.12 and `requirements-llm.txt`:

```bash
python3.12 -m venv .venv-llm && .venv-llm/bin/pip install -r requirements-llm.txt
.venv-llm/bin/python experiments/lyapunov.py
.venv-llm/bin/python experiments/llm_loop.py       # needs an LM Studio server with qwen3-4b on port 1235
.venv-llm/bin/python experiments/llm_loop.py --replot
```

Build the paper with `cd paper && make` (or upload `paper/` to Overleaf).

## License

MIT, see [LICENSE](LICENSE).
