---
name: gh-account-hobiti4
description: "gh's active account is the work one (<work account>); arm_hand_washer PRs need HobiTi4 via per-command GH_TOKEN"
metadata:
  node_type: memory
  type: reference
  originSessionId: 45d6ea5d-84e8-4bd1-bfb8-d75b27b1907b
  modified: 2026-12-20T11:23:09.945Z
---

`gh` has two accounts: active `<work account>` (work, used by the work project) and `HobiTi4` (owner of HobiTi4/arm_hand_washer). With the active one, `gh pr create` fails with "must be a collaborator".

**How to apply:** don't `gh auth switch` (global, breaks other projects); prefix only the command: `GH_TOKEN=$(gh auth token --user HobiTi4) gh pr ...`. git push itself works (separate credentials). See [[push-allowed]].
