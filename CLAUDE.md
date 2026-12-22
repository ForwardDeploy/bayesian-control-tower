# bayesian-control-tower

Read `docs/BUILD_PLAN.md` before changing anything. It holds the scope, the maths, the golden tests and the phase order.

## Rules
- One phase per branch and PR. Stop for review at the end of each phase. Do not start the next one unasked.
- Write the golden tests first. Never change a golden value or tolerance to make a test pass: stop and explain the mismatch.
- The core (`core/`) is pure: no network, no LLM calls, no file I/O. Every random draw takes a seed.
- No LLM ever produces a probability used in a decision. Probabilities come from fitted traces.
- Core dependencies are `numpy`, `scipy` and `pydantic` only. Everything else is an optional extra.
- `docs/prototype_core.py` is a reference for the maths. Port it to clean, typed code; do not import it.
- Label synthetic numbers as synthetic, everywhere. Every number in the README comes from a script in `examples/`.
- Public data only.

## Commands
- `make check` runs lint, types and tests. It must pass before a phase is called done.
- `uv sync` installs everything for development.

## Style
- British English in docs. Conventional commits (commitizen is configured).
- Small modules, full type hints, no speculative abstractions.
