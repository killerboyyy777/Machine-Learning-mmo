"""Static checks for the compose packaging fixes (#743, #744).

Run from the repo root:  python tests/test_compose_packaging.py

Docker is not available in every environment, so these checks read the
checked-in packaging files directly. No third-party YAML parser is needed.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCKERFILE = (ROOT / "Dockerfile").read_text(encoding="utf-8")
COMPOSE = (ROOT / "compose.yaml").read_text(encoding="utf-8")
README = (ROOT / "README.md").read_text(encoding="utf-8")
WORKFLOW = (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")


def _active(text):
    """Return the non-comment, non-blank lines of a compose block."""
    return [
        line
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def _service(name):
    """Return the indented body of a top-level compose service."""
    lines = COMPOSE.splitlines()
    heading = f"  {name}:"
    start = next((i for i, line in enumerate(lines) if line == heading), None)
    assert start is not None, f"compose service {name!r} is missing"
    body = []
    for line in lines[start + 1 :]:
        if re.match(r"^  \S", line):
            break
        body.append(line)
    return body


def _command(body):
    """Return the scalar args of a compose service's command list."""
    args = []
    in_command = False
    for line in body:
        if line == "    command:":
            in_command = True
        elif in_command:
            match = re.fullmatch(r'      - "(.*)"', line)
            if match:
                args.append(match.group(1))
            elif line.strip() and not line.startswith("      "):
                break
    return args


# #743: the opt-in compose volume mounts a directory, not one file. Docker
# creates a missing mount target as root, so the image must create /app/data
# and the chown must cover it for the runtime user.
docker_lines = DOCKERFILE.splitlines()
assert "WORKDIR /app" in docker_lines, "Dockerfile lost /app workdir"
copy_end = max(i for i, line in enumerate(docker_lines) if line.startswith("COPY "))
makes = [i for i, line in enumerate(docker_lines) if line == "RUN mkdir -p /app/data"]
assert len(makes) == 1, "Dockerfile must create /app/data exactly once"
assert makes[0] > copy_end, "data dir must follow the COPY block"
assert makes[0] < next(
    i for i, line in enumerate(docker_lines) if "chown --recursive app:app /app" in line
), "data dir must exist before the chown"
assert 'TEXTMMO_DATA_DIR: "/app/data"' in COMPOSE, "server data dir changed"
assert "server-data:/app/data" in COMPOSE, "opt-in volume target changed"
print("DOCKERFILE_DATA_DIR_OK")

# #744: soak joins the server netns so the loopback-only GM gate accepts it.
soak = _service("soak")
soak_active = _active("\n".join(soak))
args = _command(soak)
assert any(
    line.startswith("    network_mode: service:server") for line in soak_active
), "soak left the server netns"
assert [a for a in args if a.startswith("ws://")] == [
    "ws://127.0.0.1:8765",
    "ws://127.0.0.1:8767",
], "soak URLs must use loopback"
assert "src/ml/conductor/soak.py" in args, "soak command changed"
assert not any("ws://server:" in a for a in args), "service-name URL remains"

server_active = _active("\n".join(_service("server")))
publishes = []
for line in server_active:
    match = re.match(r'^\s+- "(\d+:\d+)"', line)
    if match:
        publishes.append(match.group(1))
assert {"8765:8765", "8766:8766"} <= set(publishes), publishes
assert not any(p.startswith("8767:") for p in publishes), "GM published to host"
print("SOAK_LOOPBACK_OK")

# #759: every service carries explicit memory and CPU limits.
for name in ("server", "botfarm", "soak", "torch-farm"):
    active = _active("\n".join(_service(name)))
    limits = {}
    for line in active:
        match = re.match(r"^    (mem_limit|cpus):\s*(\S+)", line)
        if match:
            limits[match.group(1)] = match.group(2)
    assert "mem_limit" in limits and "cpus" in limits, (name, limits)
    assert re.fullmatch(r"\d+(?:m|g)", limits["mem_limit"]), (name, limits)
    assert float(limits["cpus"]) > 0, (name, limits)
print("COMPOSE_LIMITS_OK")

# #1391: only server runs the dashboard on 8766. The image HEALTHCHECK is
# inherited by every service, so the workers that never listen there must
# disable it or they report unhealthy while training.
for name in ("botfarm", "torch-farm"):
    active = _active("\n".join(_service(name)))
    assert "    healthcheck:" in active, name
    assert "      disable: true" in active, name
assert any(
    line == "    healthcheck:" for line in server_active
), "server lost its probe"
assert not any(
    line == "      disable: true" for line in server_active
), "server probe disabled"
print("WORKER_HEALTHCHECK_OK")

# The documented compose command still resolves to the soak service.
command = "docker compose --profile soak up soak"
assert command in README, "README dropped the soak command"
assert command in COMPOSE, "compose header dropped the soak command"
assert any(line.startswith('    profiles: ["soak"]') for line in soak_active)
assert "        condition: service_healthy" in soak_active, "health gate changed"
for phrase in (
    "network_mode: service:server",
    "ws://127.0.0.1:8767",
    "loopback-only GM gate",
):
    assert phrase in README, f"README no longer explains {phrase}"
assert "- run: python tests/test_compose_packaging.py" in WORKFLOW, "not in CI"
print("COMPOSE_COMMAND_OK")

# #1724: the documented lock regeneration must fetch a wheel for every
# platform docker-publish.yml builds, or the other architecture's hash is
# silently dropped and the arm64 image fails --require-hashes.
LOCK = (ROOT / "requirements-docker.txt").read_text(encoding="utf-8")
PUBLISH = (ROOT / ".github" / "workflows" / "docker-publish.yml").read_text(
    encoding="utf-8"
)
platforms = re.search(r"platforms:\s*(\S+)", PUBLISH).group(1).split(",")
arch_of = {"amd64": "x86_64", "arm64": "aarch64"}
documented = LOCK.split("#     pip download", 1)[1].split("#     pip hash", 1)[0]
assert "amd64 and arm64" in LOCK, "lock no longer names the published arches"
tags = set(re.findall(r"--platform (manylinux\S+)", documented))
for platform in platforms:
    arch = arch_of[platform.split("/")[1]]
    assert any(tag.endswith("_" + arch) for tag in tags), (platform, tags)
# Both arches must list the same platform families, or one silently keeps
# fewer wheel hashes than the other.
x86 = {tag[: -len("_x86_64")] for tag in tags if tag.endswith("_x86_64")}
arm = {tag[: -len("_aarch64")] for tag in tags if tag.endswith("_aarch64")}
assert x86 == arm and x86, (sorted(x86), sorted(arm))
print("DOCKER_LOCK_PLATFORMS_OK")

# #816: the image must ship the top-level trees imported by probes, the
# conductor and the botfarm entry point.
assert "COPY src/ ./src/" in docker_lines, "Dockerfile lost COPY src/"
assert "COPY plugins/ ./src/plugins/" in docker_lines, "Dockerfile lost COPY plugins/"
# #2310: the shipped plugins are named explicitly, so a wheel's installed
# plugins package in site-packages can never win.
assert (
    "ENV TEXTMMO_PLUGIN_DIR=/app/src/plugins" in docker_lines
), "Dockerfile lost the plugin-dir override"
assert (ROOT / "src" / "harness").is_dir(), "src/harness/ missing from repo"
assert (ROOT / "plugins").is_dir(), "plugins/ missing from repo"

botfarm_args = _command(_service("botfarm"))
assert "src/ml/ml_botfarm.py" in botfarm_args, "botfarm entry point changed"
entry = ROOT / "src" / "ml" / "ml_botfarm.py"
assert entry.is_file(), "botfarm entry point missing"
botfarm_source = entry.read_text(encoding="utf-8")
assert re.search(
    r"^\s*from plugins\.scripted import", botfarm_source, re.M
), "botfarm no longer uses the plugins.scripted fallback"

for name in ("arena_probe.py", "guild_probe.py"):
    probe_source = (ROOT / "src" / "ml" / name).read_text(encoding="utf-8")
    assert re.search(
        r"^from harness\.bridge import", probe_source, re.M
    ), f"{name} no longer uses harness.bridge"

for relative in ("harness/bridge.py", "ml/plugins/scripted.py"):
    assert (ROOT / "src" / relative).is_file(), f"{relative} missing from repo"
print("DOCKERFILE_HARNESS_PLUGINS_OK")

# #1638: the image build is reproducible. The base image is pinned by
# digest, and pip installs the hashed lock instead of resolving at build time.
assert re.search(
    r"^FROM \S+@sha256:[0-9a-f]{64}$", DOCKERFILE, re.M
), "Dockerfile base image is not digest-pinned"
assert (
    "RUN pip install --no-cache-dir --require-hashes -r requirements-docker.txt"
    in DOCKERFILE
), "Dockerfile no longer installs the hashed lock"
LOCK = (ROOT / "requirements-docker.txt").read_text(encoding="utf-8")
REQUIREMENTS = (ROOT / "requirements.txt").read_text(encoding="utf-8")
lock_entries = re.findall(
    r"^([A-Za-z0-9_.-]+)==(\S+) \\\n((?:    --hash=sha256:[0-9a-f]{64}(?: \\)?\n)+)",
    LOCK,
    re.M,
)
locked = {name: version for name, version, _ in lock_entries}
assert len(lock_entries) == len(locked), "duplicate package in the docker lock"
hashes = sum(block.count("--hash=sha256:") for _, _, block in lock_entries)
assert hashes == LOCK.count("--hash=sha256:"), "unparsed lock entry"
for name, version in re.findall(r"^([A-Za-z0-9_.-]+)==(\S+)", REQUIREMENTS, re.M):
    assert (
        locked.get(name) == version
    ), f"{name} drifted: requirements.txt has {version}, lock has {locked.get(name)}"
print("DOCKER_LOCK_OK")

print("ALL_COMPOSE_PACKAGING_OK")
