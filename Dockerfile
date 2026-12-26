# Text-to-level planner service (src/planner): CPU only, no torch.
#   docker build -t realmweaver-planner .
#   docker run -p 8000:8000 -e OPENROUTER_API_KEY -e PLANNER_ACCESS_TOKEN realmweaver-planner
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    NUMBA_CACHE_DIR=/home/app/.numba-cache \
    PORT=8000

RUN useradd --create-home app
WORKDIR /app

COPY requirements-service.txt .
RUN pip install -r requirements-service.txt

COPY setup.py .
COPY src/ src/
RUN pip install --no-deps . && rm -rf build

USER app
# Compile the numba solver once at build time, so the first request does not pay for it
RUN python -c "import random; from planner.spec import LevelSpec; from planner.world import build; random.seed(0); build(LevelSpec(width_regions=1, height_regions=1, biomes=['forest'], dominant_biome=None, lakes='few', paths=True), 0)"

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/healthz' % os.environ.get('PORT', '8000'), timeout=3)"
# One worker: the rate limit and daily budget are counted per process
CMD ["sh", "-c", "exec uvicorn planner.service:app --host 0.0.0.0 --port ${PORT} --workers 1"]
