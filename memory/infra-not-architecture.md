---
name: infra-not-architecture
description: "When asked for infrastructure, build only infrastructure; don't invent node architecture, contracts or team rules"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 8d31f75f-256b-443c-8b47-8da2be2319a7
  modified: 2026-12-19T12:48:15.791Z
---

Infrastructure tasks get infrastructure only: build system, Docker, CI, launch wrappers, folder structure. No ROS node skeletons, topic/service contracts, architecture docs or team process rules unless asked.

**Why:** 2026-12 the user rejected a `window_washer` package with node stubs + `contract.py` and an architecture/CONTRIBUTING doc: "це вже не інфраструктура - це вже ідеї". The team (A/B/H) designs the architecture themselves.

**How to apply:** for setup work, stop at the boundary of tooling; propose design pieces in chat instead of creating them. See [[pr-descriptions-english]] for the language split.
