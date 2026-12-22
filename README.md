# bayesian-control-tower

Learn how far to trust each agent and check from logged outcomes, including when they share blind spots. Then decide whether to **act**, **check**, **escalate** or **stop**.

Three LLM reviewers that all say yes are not three independent votes. If they share a base model, they tend to miss the same things. This library measures that from your own logs and uses it in the decision. No LLM ever produces a probability here: they all come from fitted traces.

## Quickstart

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.11 or later.

```bash
uv sync
uv run python examples/quickstart.py
```

```python
from bayesian_control_tower import Costs, Tower
from bayesian_control_tower.io import read_families, read_traces

tower = Tower.fit(read_traces("traces.jsonl"), read_families("families.yaml"))
tower.decide(
    {"rev_a": True, "rev_b": True, "rev_c": True},
    Costs(bad_action=50, human=5, missed=10, checks={"tests": 2.0}),
)
```

On the bundled **synthetic** traces, the example prints:

```
assuming independence  p_ok=0.968 -> ACT
learned blind spots    p_ok=0.888 -> CHECK tests
llm: 3 checks, worth 1.7 independent votes (95% interval 1.5 to 1.8)
all checks: 4 checks, worth 2.6 independent votes (95% interval 2.4 to 2.9)
```

Both rows see the same three yeses and the same costs. Assuming independence, it acts. Having learned the shared blind spot, it pays for the tests first.

**New here? Start with the tutorial:** [`notebooks/01_tutorial.ipynb`](notebooks/01_tutorial.ipynb), or `make notebook`.

## Inputs

**Traces** are past cases with known outcomes, one JSON object per line. Leave out checks that did not run.

```json
{"id": "pr-101", "outcome": true, "signals": {"rev_a": true, "tests": false}}
```

**Families** say which checks could be wrong for the same reason, such as sharing a base model, vendor, prompt or source data. The names on both sides are your own; each check belongs to exactly one family.

```yaml
llm: [rev_a, rev_b, rev_c]
tool: [tests]
```

You say who *might* share blind spots; how much they do is learned. Different families are treated as independent given the outcome, so if in doubt, group.

**Costs** are in any single unit: a bad action, a person's time, a missed opportunity, and the price of each check you could still run.

## Audit a panel

```bash
uv run bct audit examples/synthetic/traces.jsonl \
  --families examples/synthetic/families.yaml \
  --note "Synthetic data" --out audit
```

This writes `audit/report.md` with each check's reliability, how many independent votes each panel is worth, error correlations, and warnings about thin or incomplete data. Two charts go with it.

## How it works

- **Reliability.** For each check, how often it passes good cases and bad cases, as Beta(1,1) posterior means.
- **Shared blind spots.** Checks in a family share one hidden factor. Its strength, `rho`, is learned from traces, and predictions average over the uncertainty in it.
- **Decision.** The option with the lowest expected loss, looking one check ahead.

[`docs/BUILD_PLAN.md`](docs/BUILD_PLAN.md) has the full maths.

## Limits

- **It needs labelled outcomes.** A few hundred is a sensible start. Read the intervals: wide ones mean you have too few.
- **Selection bias.** If checks only ran when something looked wrong, or outcomes are only known for actions taken, the fit is biased. Fit on traces where every check ran.
- **Drift.** Reliability changes when a model or prompt changes. Refit.
- **A cheap, strong check beats modelling.** If you have one, just run it every time. The value here is where strong checks are slow, costly or human.
- **It avoids overconfidence; it does not add information.** When reviewers share most of their blind spots, the best policy can be close to always running the check.
- **One shared factor per family is a simplification.**

## Install options

| Install | Adds |
|---|---|
| `bayesian-control-tower` | The core: `numpy`, `scipy` and `pydantic` only |
| `[audit]` | `bct audit`: charts and YAML |
| `[server]` | The A2A server |

## Server

An [A2A](https://a2a-protocol.org) server with one skill, `decide`. It fits on your traces at start-up, and needs no API key.

```bash
make demo        # on the bundled synthetic traces, at http://localhost:8000
```

```bash
curl -s http://localhost:8000/message:send \
  -H "Content-Type: application/json" -H "A2A-Version: 1.0" \
  -d '{"message": {"messageId": "1", "role": "ROLE_USER", "parts": [{"data": {
        "signals": {"rev_a": true, "rev_b": true, "rev_c": true},
        "costs": {"bad_action": 50, "human": 5, "missed": 10, "checks": {"tests": 2}}
      }}]}}'
```

The reply holds one data part: the action, the check to run if any, `p_ok`, and the expected loss of every option. Bad input gets a 400 that says what is wrong. The agent card is at `/.well-known/agent-card.json`, and JSON-RPC is served at `/`.

To use your own traces, copy `.env.example` to `.env`, set `TRACES_PATH` and `FAMILIES_PATH`, then `make run`. By default there is no authentication; see below.

**With Docker:**

```bash
make build-image
make run-image DATA=path/to/folder   # holds traces.jsonl and families.yaml; default is synthetic
```

**Authentication.** Set `AUTH_TOKENS` and every request except the agent card needs `Authorization: Bearer <token>`. The card tells A2A clients so.

```bash
AUTH_TOKENS=$(openssl rand -hex 32)   # separate several with commas
```

- Give each client its own token. To revoke or rotate one, change the list and restart.
- Tokens are only safe over HTTPS. The server speaks plain HTTP, so put a gateway or reverse proxy that handles TLS in front of it.
- For several teams or outside callers, let that gateway check OAuth 2.0 tokens instead.
- If `AUTH_TOKENS` is unset, the server logs a warning at start-up. Keep it on a private network.

**Optional explanations.** Set `EXPLAINER_MODEL` to any model name that ADK or [LiteLLM](https://docs.litellm.ai/docs/providers) accepts, along with that provider's API key, and send `"explain": true`. The LLM puts the decision into words after it is made. It cannot change it, and if it fails you still get the decision.

## Development

```bash
make check       # lint, types and tests
make -j3 check   # the same, in parallel
make e2e         # official A2A client against a local server process
make e2e-docker  # the same tests against the built image
```

Branch from `main` and open a PR. CI must pass before merge.

## Prior art

- *Agentic AI orchestration should be Bayes-consistent*, [arXiv:2605.00742](https://arxiv.org/abs/2605.00742)
- *Bayesian Control for Coding Agents*, [arXiv:2606.24453](https://arxiv.org/abs/2606.24453)
- *Nine Judges, Two Effective Votes*, [arXiv:2605.29800](https://arxiv.org/abs/2605.29800)
- *Agreement Overstates Evidence*, [arXiv:2609.22512](https://arxiv.org/abs/2609.22512)
- *Correlated Errors in Large Language Models*, [arXiv:2506.07962](https://arxiv.org/abs/2506.07962)
