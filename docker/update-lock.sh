#!/usr/bin/env bash
# Regenerate requirements.lock for the Docker image (Python of ROS 2 Jazzy / Ubuntu 24.04).
# Run from anywhere: docker/update-lock.sh
set -euo pipefail
cd "$(dirname "$0")/.."
docker run --rm -v "$PWD":/project -w /project osrf/ros:jazzy-desktop bash -c '
    apt-get update -qq && apt-get install -y -qq python3-venv >/dev/null
    python3 -m venv /tmp/pt && /tmp/pt/bin/pip install -q pip-tools
    /tmp/pt/bin/pip-compile -q --generate-hashes --allow-unsafe --strip-extras \
        -c docker/constraints.txt -o requirements.lock requirements.txt
    chown '"$(id -u):$(id -g)"' requirements.lock'
