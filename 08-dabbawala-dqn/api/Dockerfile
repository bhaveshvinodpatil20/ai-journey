# Build from the repository root, so the shared code is in reach:
#   docker build -f 08-dabbawala-dqn/api/Dockerfile -t dabbawala-dqn-api .
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /srv

# CPU-only PyTorch: the default Linux build carries several GB of CUDA libraries.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY 08-dabbawala-dqn/api/requirements.txt ./requirements.txt
RUN pip install -r requirements.txt

COPY src/common ./common
COPY 08-dabbawala-dqn/src ./src
COPY 08-dabbawala-dqn/api ./api

RUN useradd --create-home appuser
USER appuser

ENV PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD \
    ["python", "-c", "import os, urllib.request as u; u.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/health')"]
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port $PORT"]
