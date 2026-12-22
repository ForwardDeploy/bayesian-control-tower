FROM python:3.12-slim AS builder

# Build where the app will run: a virtualenv's scripts hold absolute paths.
WORKDIR /app
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy
RUN pip install --no-cache-dir uv

# Dependencies first, so that editing the source does not reinstall them.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --extra server --no-install-project
COPY src/ src/
RUN uv sync --locked --no-dev --extra server --no-editable


FROM python:3.12-slim

WORKDIR /app
RUN useradd --create-home --uid 1001 appuser
COPY --from=builder /app/.venv /app/.venv

# Mount a folder with your traces.jsonl and families.yaml at /data.
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    TRACES_PATH=/data/traces.jsonl \
    FAMILIES_PATH=/data/families.yaml

USER appuser
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s CMD ["python", "-c", \
    "import os, urllib.request as r; r.urlopen(f\"http://127.0.0.1:{os.getenv('PORT', '8000')}/.well-known/agent-card.json\")"]
CMD ["serve"]
