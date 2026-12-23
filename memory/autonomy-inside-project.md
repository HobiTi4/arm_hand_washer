---
name: autonomy-inside-project
description: In arm_hand_washer work fully autonomously (incl. docker container commands); ask only if something could affect things outside the project
metadata:
  node_type: memory
  type: feedback
  originSessionId: 45d6ea5d-84e8-4bd1-bfb8-d75b27b1907b
  modified: 2026-12-19T22:13:21.397Z
---

In arm_hand_washer, run everything inside the project and its Docker container (build, launch, tests, docker compose run/exec) without asking. Ask only when a command could affect something outside the project (e.g. /code/the work project or other projects). Real-arm commands still go to a person (project CLAUDE.md).

**Why:** the user got repeated permission prompts for in-container commands and found it disruptive (2026-12-19).

**How to apply:** keep shell commands in shapes the harness auto-allows: `docker compose -f docker/compose.yaml run --rm -T ros bash -ic '...'` with relative paths (container .bashrc sources ROS + workspaces), output redirected to a file under ros_ws/log/; avoid container absolute paths, `--device`, `-e`, `timeout -s`, `source /opt/...` in the command line — those triggered prompts. Rules live in .claude/settings.local.json ([[claude-settings-personal]]).
