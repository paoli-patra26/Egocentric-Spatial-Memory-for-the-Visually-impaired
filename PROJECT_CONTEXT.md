# PROJECT_CONTEXT

Read this at the start of every Claude session. Then read only your own folder.

## Goal (2-day software plan)

Two modules that each pass their own tests on the laptop, joined only by the message contract in `shared/`.
Hardware, board deployment and live integration come after the 2 days.

Plan: https://claude.ai/artifact/XFFatQ7svUdRexgcpa3KUb
Architecture: `Egocentric Spatial Memory System — Architecture and Two-Account Work Division.pdf`

## Ownership

| Path | Owner | Rule |
| --- | --- | --- |
| `shared/` | Both | Changed only when both agree; bump `schema_version` |
| `perception/` | Person A | B does not edit |
| `memory/` | Person B | A does not edit; no torch imports |
| Root prototype files, `webapp/` | Nobody | Read and import only; do not edit during the 2 days |
| `PROJECT_CONTEXT.md` | Both | Each person appends only to their own section |

## Branches

- `main`: always runnable; merge at checkpoints only.
- `a/perception`: Person A.
- `b/memory`: Person B.

## Safety rules

- Never open, migrate or overwrite `spatial_memory.db` / `spatial_memory.db.bak`.
- Never run `webapp/test_task2.py` (not idempotent; changes the graph).
- No LangChain, LangGraph, AutoGen or Neo4j.
- Every number in a README comes from a logged run, with the hardware named ("laptop CPU").
- End every task with three lines in your section: what changed, tests and results, what remains.

## Decision log

| Date | Decision | Reason |
| --- | --- | --- |
| 2026-12-04 | Continue from the existing prototype; replace offline orchestration with a live pipeline | Graph memory, VLM client and trigger already work |
| 2026-12-04 | Git initialized; baseline commit of the prototype | Two people share one folder |

## Open decisions (hour 1)

- [ ] Class list for the 2 days
- [ ] Fixed location anchor ids
- [ ] Event types used in the 2 days
- [ ] Whether `memory/` wraps or forks the root `graph_memory.py`

## Person A log (perception)

## Person B log (memory)
