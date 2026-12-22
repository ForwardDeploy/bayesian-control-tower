# Build plan: bayesian-control-tower v0.1

**One line:** learn how far to trust each agent and check from logged outcomes, including when they share blind spots, then decide whether to act, check, escalate or stop.

## Where the repo is now (`2abbd95`)
- Solid A2A and ADK scaffold. 28 tests pass; lint and mypy are clean.
- No inference yet. `SYSTEM_INSTRUCTION` asks an LLM to "apply Bayesian reasoning", so every posterior is LLM-generated text. The numeric engine is an open spike in the README.
- `BayesianAdviceRequest` and `BayesianAdviceResponse` exist, but the executor passes raw text and never uses them.
- README config is out of step: it gives the default as `litellm/anthropic/claude-sonnet-4-6`, while `config.py` uses `openai/gpt-4o` and the same README says never to use a `litellm/` prefix.

**Decision:** keep the server, build the missing core, and ship the core first.

## v0.1 scope
**In:** fitted evidence model, panel audit report, decision function, one real experiment.

**Out:** LLM-elicited probabilities, PyMC or other MCMC, multi-step planning, dashboards, persistent memory, non-binary signals. The A2A server on the new core is v0.2.

## Public API
```python
from bayesian_control_tower import Tower, Costs

tower = Tower.fit(traces)            # rows of outcome + signals
tower.audit()                        # reliability, error correlation, effective votes
tower.decide({"rev_a": True, "rev_b": True, "rev_c": True},
             costs=Costs(bad_action=50, human=5, missed=10,
                         checks={"tests": 1.0}))
# Decision(action="CHECK", check="tests", p_ok=0.92, losses={...})
```

**Trace format (JSONL):** `{"id": "...", "outcome": true, "signals": {"rev_a": true, "tests": false}}`
**Families (config):** `{"llm": ["rev_a", "rev_b", "rev_c"], "tool": ["tests"]}`. Checks in one family may share blind spots; families are independent of each other given the outcome.

## The maths
Outcome y is good or bad. Check i passes with probability `q[y,i]`.

1. **Reliability:** `q[y,i]` is the Beta(1,1) posterior mean from traces. The prior P(good) likewise.
2. **Shared blind spot:** within a family and given y, each check passes if a standard normal falls below `t = Phi^-1(q[y,i])`. Those normals share one hidden factor with correlation `rho`:
   `P(z | y, rho) = integral of prod_i P(z_i | s) phi(s) ds`, where `P(pass | s) = Phi((t - sqrt(rho) s) / sqrt(1 - rho))`.
   Use 41-point Gauss-Hermite quadrature.
3. **Learning rho:** uniform prior on a 20-point grid from 0 to 0.95. Average predictions over its posterior rather than picking one value. Families with a single check use rho = 0.
4. **Missing checks** are left out of the product. This keeps the model coherent.
5. **Effective votes:** `M / (1 + (M - 1) * r)`, with r the mean pairwise correlation of error indicators. Report a bootstrap interval.

**Decision:** pick the lowest expected loss.
```
ACT       (1 - p) * bad_action
ESCALATE  human
STOP      p * missed
CHECK j   cost_j + expected best of ACT/ESCALATE/STOP after seeing j   (one-step lookahead)
```

## Golden tests
All values come from `docs/prototype_core.py` and are **synthetic**.

**A. The headline case.** P(good) = 0.6. Three LLM reviewers: P(pass|good) = 0.85, P(pass|bad) = 0.25. Tests: 0.95 and 0.05. Costs: bad action 50, human 5, missed 10, reviewer 0.2, tests 1.0. All three reviewers have passed; tests have not run.

| rho | p_ok | Decision |
|---|---|---|
| 0.0 | 0.983 | ACT |
| 0.6 | 0.922 | CHECK tests |

Tolerance 0.002. For this test, put all the weight on the grid point nearest rho.

**B. Coherence.** For any state and check, the expected posterior equals the current posterior to 1e-9.

**C. Independence limit.** With rho = 0, results match plain naive Bayes to 1e-9.

**D. Learned behaviour.** Five reviewers (0.85 and 0.25), fit on 200 labelled rows, tested on 60,000. Act-or-check gate, bad action 25x a check. Mean over 40 fits, check-everything = 100:

| Data generator | Effective votes | Assuming independence | This model |
|---|---|---|---|
| Independent | 4.7 | 67 | 69 |
| Shared factor 0.3 | 2.9 | 107 | 84 |
| Shared factor 0.6 | 2.0 | 164 | 102 |
| Copying 0.4 (not the model's assumption) | 3.0 | 110 | 80 |
| Copying 0.7 (not the model's assumption) | 1.7 | 200 | 100 |

Assert the ordering, and this model within 8 points of the table. Mark as slow.

## Phases
1. **Core.** `core/evidence.py`, `core/decision.py`, `core/schemas.py`. Move ADK, A2A, LLM and uvicorn dependencies to a `[server]` extra, with existing server tests still passing. Done when goldens A to D pass.
2. **Audit.** `bct audit traces.jsonl --families families.yaml` writes a Markdown report and two charts: error correlation heatmap, and nominal vs effective votes. Bundle a synthetic example that runs offline. Rewrite the README around the library and fix the config mismatch.
3. **Real experiment.** Several LLM reviewers judge items with known answers from a public dataset; check its licence first. Compare same-family and mixed-family panels. Write down the prediction and metrics before running. Commit raw outputs. Then release v0.1.
4. **Server (v0.2).** A2A `decide` skill calling the core, with typed input. The LLM becomes an optional explainer, never the source of a number. MCP adapter if there is demand.

## Limits the README must state
- It needs labelled outcomes. A few hundred is a sensible starting point; report intervals so users can see when they have too few.
- **Selection bias:** if checks only ran when something looked wrong, or outcomes are only known for actions taken, the fit is biased. Fit on traces where every check ran.
- Reliability drifts when a model or prompt changes. Refit.
- Where a cheap, strong check exists, just run it. In a prototype run with such a check, modelling shared errors cut total cost by only about 3%. The value is where strong checks are slow, costly or human.
- One shared factor per family is a simplification.

## Prior art to cite
- *Agentic AI orchestration should be Bayes-consistent*, arXiv:2605.00742.
- *Bayesian Control for Coding Agents*, arXiv:2606.24453, with code at `rvz16/bayesian_control_for_coding_agents`. Closest work: coding agents only, critics combined as independent. Verify that against the full paper before publishing.
- *Nine Judges, Two Effective Votes*, arXiv:2605.29800.
- *Agreement Overstates Evidence*, arXiv:2609.22512.
- *Correlated Errors in Large Language Models*, arXiv:2506.07962.
