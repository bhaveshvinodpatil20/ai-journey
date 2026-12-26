# The gateway. It has no models: those run on the Space. Build from the repository root, or let
# docker-compose.yml do it:
#   docker build -f 09-kisan-mitra/api/Dockerfile -t kisan-mitra-gateway .
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /srv

COPY 09-kisan-mitra/api/requirements.txt ./requirements.txt
RUN pip install -r requirements.txt

COPY src/common ./common
COPY 09-kisan-mitra/src/__init__.py 09-kisan-mitra/src/contract.py 09-kisan-mitra/src/logs.py \
    09-kisan-mitra/src/privacy.py ./src/
COPY 09-kisan-mitra/api ./api

RUN useradd --create-home appuser && mkdir logs && chown appuser logs
USER appuser

ARG GIT_COMMIT=unknown
ENV GIT_COMMIT=$GIT_COMMIT
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --start-interval=2s CMD \
    ["python", "-c", "import urllib.request as u; u.urlopen('http://localhost:8000/health', timeout=4)"]
CMD ["python", "-m", "api", "--host", "0.0.0.0"]
