---
name: session-sync-branch
description: "Orphan branch claude-sync carries local Claude rules, memory and session notes between the user's laptops"
metadata:
  node_type: memory
  type: reference
  originSessionId: 8d31f75f-256b-443c-8b47-8da2be2319a7
  modified: 2026-12-19T12:48:20.460Z
---

`claude-sync` (orphan branch in HobiTi4/arm_hand_washer, public repo) holds `settings.local.json`, the `memory/` files and `SESSION_NOTES.md`; `restore.sh <repo path>` installs them on another machine. Session transcripts are NOT in it (public repo).

**How to apply:** when memory or local rules change and the user works on several laptops, refresh the branch (worktree `../claude-sync`, copy, commit, push). Never put secrets or transcripts there. Related: [[claude-settings-personal]].
