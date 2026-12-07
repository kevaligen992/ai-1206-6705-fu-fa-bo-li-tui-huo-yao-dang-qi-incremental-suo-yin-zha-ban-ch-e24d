FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    AKI_HOST=0.0.0.0 \
    AKI_PORT=8000 \
    AKI_DB_PATH=/app/data/anneal_kiln.sqlite3 \
    AKI_CONFIG_DIR=/app/configs \
    AKI_JOURNAL_DIR=/app/data/journals

RUN mkdir -p /app/data/journals

COPY configs ./configs
COPY docs ./docs
COPY sample_data ./sample_data
COPY src ./src
COPY tests ./tests

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=3s --start-period=5s --retries=3 \
  CMD ["python3", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2).read()"]

CMD ["python3", "-m", "anneal_kiln_index.server"]
