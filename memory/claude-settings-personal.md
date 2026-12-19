---
name: claude-settings-personal
description: "Claude Code permissions live only in global ~/.claude/settings.json and the repo's .claude/settings.local.json; nothing shared in git"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 8d31f75f-256b-443c-8b47-8da2be2319a7
  modified: 2026-12-19T12:48:17.848Z
---

Permission rules go to the global settings or `.claude/settings.local.json`. `.claude/settings.json` is gitignored in this repo and must never be committed; approvals the UI writes there stay local.

**Why:** the user wants their approvals to stay personal (2026-12-14). Once a `git reset` un-staged its removal and a settings.json with personal paths got committed; caught before push.

**How to apply:** never `git add` `.claude/settings.json`; after any reset/restage check `git ls-files .claude` before committing. Copies of the local rules are synced via the `claude-sync` branch ([[session-sync-branch]]).
