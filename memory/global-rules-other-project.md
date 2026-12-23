---
name: global-rules-other-project
description: in arm_hand_washer ignore the the work project-specific rules of ~/.claude/CLAUDE.md (PR/Jira/Coda/Webots/AMR//simplify/pre-commit/appconfigs/fleet SSH)
metadata:
  node_type: memory
  type: feedback
  originSessionId: 2f70be16-6f88-4a6a-84f8-b0b2f157e501
  modified: 2026-12-20T11:21:05.043Z
---

The global `~/.claude/CLAUDE.md` says "apply to all projects", but most of it belongs to the user's other project (the work project / AMR). In arm_hand_washer these do NOT apply:
- PR rules: Jira key in the title, Coda "Related documentation", Ticket link, "Platform tested on: Webots/AMR", no-backport notes, suggesting `/simplify` before a PR.
- `jira-ticket-flow`, `pre-commit run` before pushing, stale-base merge gate, `appconfigs/` / `DEEP_CV_APPCONFIG`, W2MO, fleet SSH rules.

Still apply: simplicity / reuse before new code, incremental work, root cause over symptom patching, one gate per feature, check `git log -S` before reintroducing removed code, show `git diff --stat` and leave unrelated changes out when committing.

**Why:** the user pointed out that the `/simplify` suggestion on PR #8 (2026-12-20) came from the other project's rules.

**How to apply:** for PRs here follow the project `.claude/CLAUDE.md` (pr-pictures image, English, short description) and the style of earlier PRs (Summary / Result / Test plan). Related: [[pr-descriptions-english]].
