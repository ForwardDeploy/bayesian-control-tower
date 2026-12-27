"""Generate the bundled SYNTHETIC traces: three LLM reviewers with a shared blind spot, plus tests.

Run: uv run python examples/make_synthetic.py
"""

import json
from pathlib import Path

import numpy as np
from scipy.special import ndtri

OUT = Path(__file__).parent / "synthetic"
REVIEWERS = ("rev_a", "rev_b", "rev_c")
N_CASES, PRIOR_GOOD, RHO = 400, 0.6, 0.6


def main() -> None:
    rng = np.random.default_rng(7)
    good = rng.random(N_CASES) < PRIOR_GOOD
    shared, own = rng.standard_normal((N_CASES, 1)), rng.standard_normal((N_CASES, 3))
    threshold = np.where(good, ndtri(0.85), ndtri(0.25))[:, None]
    reviews = np.sqrt(RHO) * shared + np.sqrt(1 - RHO) * own < threshold
    tests = rng.random(N_CASES) < np.where(good, 0.95, 0.05)

    rows = [
        {
            "id": f"synthetic-{i:03d}",
            "outcome": bool(good[i]),
            "signals": dict(zip(REVIEWERS, reviews[i].tolist(), strict=True))
            | {"tests": bool(tests[i])},
        }
        for i in range(N_CASES)
    ]
    OUT.mkdir(exist_ok=True)
    (OUT / "traces.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


if __name__ == "__main__":
    main()
