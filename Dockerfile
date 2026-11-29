# Text MMO full-stack image (#71).
# One command: `docker compose up` runs server + dashboard + agents.
# Default image is lean (server + dashboard + ml env + botfarm, no torch).
# Torch profile builds with --build-arg INSTALL_TORCH=1 (CPU wheel).
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Lean runtime deps first (better layer cache).
COPY requirements.txt ./
COPY requirements-train.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Optional PyTorch (CPU) for the torch-farm profile only.
# Kept as a build arg so the default `docker compose up` stays small.
ARG INSTALL_TORCH=0
RUN if [ "$INSTALL_TORCH" = "1" ]; then \
      pip install --no-cache-dir -r requirements-train.txt; \
    fi

# Runtime code: the src tree (game + dashboard + configs + world, TUI and
# launcher, ML env + botfarm + conductor, torch agents, harness).
COPY src/ ./src/
COPY plugins/ ./src/plugins/

# Docker turns a non-existent volume target into a directory; seed the file
# so the opt-in server-scores mount lands on scores.json and saves still rotate.
RUN printf '{}\n' > scores.json

RUN PYTHONPATH=/app/src python -c "import rich, start, tui.app; print('DOCKER_TUI_IMPORT_OK')"

# Scores, guilds, ML weights and checkpoints all write under /app. A dedicated
# unprivileged user owns that tree. The base image leaves /tmp world-writable
# for soak artifacts.
RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid app --home-dir /home/app --create-home app \
    && chown --recursive app:app /app

USER app

EXPOSE 8765 8766 8767

# Liveness probe for compose `depends_on: condition: service_healthy` (#56).
HEALTHCHECK --interval=10s --timeout=5s --start-period=10s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8766/health').read()"

CMD ["python", "src/server.py"]
