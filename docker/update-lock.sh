#!/usr/bin/env bash
# Regenerate the hash-pinned lock files after changing requirements*.txt. Run from anywhere: docker/update-lock.sh
#   requirements.lock      Docker image, runtime + dev tools (Python 3.12 of ROS 2 Jazzy / Ubuntu 24.04, numpy < 2)
#   requirements-dev.lock  CI lint + tests job (Python 3.10, same as the local venv)
set -euo pipefail
cd "$(dirname "$0")/.."
owner="$(id -u):$(id -g)"

docker run --rm -v "$PWD":/project -w /project ros:jazzy-ros-base bash -c '
    apt-get update -qq && apt-get install -y -qq python3-venv >/dev/null
    python3 -m venv /tmp/pt && /tmp/pt/bin/pip install -q pip-tools
    /tmp/pt/bin/pip-compile -q --generate-hashes --allow-unsafe --strip-extras \
        -c docker/constraints.txt -o requirements.lock requirements-dev.txt
    chown '"$owner"' requirements.lock'

docker run --rm -v "$PWD":/project -w /project python:3.10-slim bash -c '
    pip install -q pip-tools
    pip-compile -q --generate-hashes --allow-unsafe --strip-extras -o requirements-dev.lock requirements-dev.txt
    chown '"$owner"' requirements-dev.lock'
