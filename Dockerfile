FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.12 /uv /uvx /bin/

WORKDIR /app

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY . .

EXPOSE 8000

CMD ["uvicorn", "Day18.activity1:app", "--host", "0.0.0.0", "--port", "8000"]