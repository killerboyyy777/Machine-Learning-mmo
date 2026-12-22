# Text MMO full-stack image (#71).
# One command: `docker compose up` runs server + dashboard + agents.
# Default image is lean (server + dashboard + ml env + botfarm, no torch).
# Torch profile builds with --build-arg INSTALL_TORCH=1 (CPU wheel).
FROM python:3.14-slim@sha256:03d49e06b761277805c529646a538515c22d7b1e2240fc62b704b0e027a2ae2e

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Lean runtime deps first (better layer cache). requirements-docker.txt is
# the hashed lock of requirements.txt; the install refuses any other file.
COPY requirements-train.txt requirements-docker.txt ./
RUN pip install --no-cache-dir --require-hashes -r requirements-docker.txt

# Optional PyTorch (CPU) for the torch-farm profile only.
# Kept as a build arg so the default `docker compose up` stays small.
ARG INSTALL_TORCH=0
RUN if [ "$INSTALL_TORCH" = "1" ]; then \
      pip install --no-cache-dir --require-hashes -r requirements-train.txt; \
    fi

# Runtime code: the src tree (game + dashboard + configs + world, TUI and
# launcher, ML env + botfarm + conductor, torch agents, harness).
COPY src/ ./src/
COPY plugins/ ./src/plugins/
# The shipped plugins sit beside the code, not in the data dir. Name that
# tree so an installed plugins package in site-packages is never picked, and
# so an operator can override it with their own directory (#2310, #2106).
ENV TEXTMMO_PLUGIN_DIR=/app/src/plugins

# The compose volume (and TEXTMMO_DATA_DIR) points at /app/data. Docker
# creates a missing volume target as root, so the runtime user must own it
# here; the chown below covers that.
RUN mkdir -p /app/data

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
