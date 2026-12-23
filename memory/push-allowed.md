---
name: push-allowed
description: git commit and push to the arm_hand_washer GitHub repo need no confirmation
metadata:
  node_type: memory
  type: feedback
  originSessionId: 45d6ea5d-84e8-4bd1-bfb8-d75b27b1907b
  modified: 2026-12-20T11:22:25.617Z
---

The user allows `git commit` and `git push` to HobiTi4/arm_hand_washer without asking (removed from the ask list in .claude/settings.local.json, 2026-12-20). Force pushes, reset, clean and rm -rf still ask.

**Why:** pushing to the own repo is routine for them; prompts for it were disruptive.

**How to apply:** push PR branches and pr-pictures directly. Keep push targets literal (no shell variables in the refspec), otherwise the harness still prompts. See [[autonomy-inside-project]].
