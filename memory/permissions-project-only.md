---
name: permissions-project-only
description: everything inside arm_hand_washer is pre-approved; never touch folders outside it; avoid $PWD/vars in commands
metadata:
  node_type: memory
  type: feedback
  originSessionId: 2f70be16-6f88-4a6a-84f8-b0b2f157e501
  modified: 2026-12-19T21:46:05.959Z
---

The user allows everything inside /home/logi/projects/arm_hand_washer without prompts (rules in `.claude/settings.local.json`), and forbids touching any folder outside it. Almost any command inside the `arm-ros` container (docker run/compose with the project mounted) is also allowed. Claude cannot write `.claude/settings.local.json` itself (blockWritesOutsideWorkingDirectories blocks settings files), so the user has to add rules there.

**Why:** they were annoyed by a permission prompt for a `docker run -v $PWD:/project ...` in the project (2026-12-19).

**How to apply:** use absolute project paths in commands instead of shell variables like `$PWD` (variable expansion triggers a prompt even though `Bash` is allowed). Don't read/write outside the project (no /tmp — use the project or the session scratchpad only if inside allowed rules). See [[claude-settings-personal]].
