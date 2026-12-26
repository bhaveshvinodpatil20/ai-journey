# The Telegram bot. Build from the repository root, or let docker-compose.yml do it:
#   docker build -f 09-kisan-mitra/bot/Dockerfile -t kisan-mitra-bot .
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /srv

COPY 09-kisan-mitra/bot/requirements.txt ./requirements.txt
RUN pip install -r requirements.txt

COPY src/common ./common
COPY 09-kisan-mitra/bot ./bot

RUN useradd --create-home appuser
USER appuser

HEALTHCHECK --interval=60s --timeout=5s --start-period=40s --start-interval=3s CMD \
    ["python", "-m", "bot", "--healthy"]
CMD ["python", "-m", "bot"]
