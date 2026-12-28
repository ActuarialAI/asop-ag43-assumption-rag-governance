FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml ./
RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir "pytest>=8.0" "ruff>=0.6"

COPY src/ ./src/
COPY tests/ ./tests/
COPY corpus/ ./corpus/
COPY evals/ ./evals/

ENV PYTHONPATH=/app/src

CMD ["pytest", "-q"]
