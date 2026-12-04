# Backend image. Build from the repository root (it needs sample_data/):
#   docker build -f backend/Dockerfile -t ai-data-analyst-backend .
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.6 /uv /usr/local/bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app/backend

# Dependencies first, so code changes don't reinstall them.
COPY backend/pyproject.toml backend/uv.lock backend/.python-version ./
RUN uv sync --frozen --no-dev --no-install-project

COPY backend/app ./app
COPY sample_data /app/sample_data

# Run as an unprivileged user; it only needs to write to the data dir.
RUN useradd --create-home --uid 10001 analyst \
    && mkdir -p /app/backend/var \
    && chown -R analyst:analyst /app/backend/var
USER analyst

ENV DATA_DIR=/app/backend/var
VOLUME ["/app/backend/var"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
