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

## Repository and branches

Remote: https://github.com/paoli-patra26/Egocentric-Spatial-Memory-for-the-Visually-impaired
Each person works on their own laptop with their own clone, on their own branch.

| Branch | Who | Rule |
| --- | --- | --- |
| `main` | Both | Always runnable. Changed only by merging a branch at a checkpoint |
| `a/perception` | Person A | Only `perception/` (and `shared/` after agreement) |
| `b/memory` | Person B | Only `memory/` (and `shared/` after agreement) |

**First-time setup (Person A)**

1. Accept the GitHub collaborator invite.
2. `git clone https://github.com/paoli-patra26/Egocentric-Spatial-Memory-for-the-Visually-impaired.git`
3. `git switch a/perception`
4. Use your GitHub noreply email for this repo: `git config user.email "<id>+<username>@users.noreply.github.com"`
   (find it at github.com/settings/emails; private emails are blocked on push).
5. Get the model files from Person B (not in git): `yolo_world_ego.pt`, `yolo26n.pt`, `weights/clip/ViT-B-32.pt`.

**Daily loop**

- Start: `git pull` on your branch, then `git merge origin/main` to pick up merged work.
- Commit small and often, prefix `A:` or `B:`; stage only your folder (`git add perception/` or `git add memory/`).
- Push your branch: `git push`.
- At a checkpoint: open a pull request from your branch into `main`; the other person glances at it, then merge.
- `shared/` changes: agree first, make them on one branch only, merge into `main`, and the other person merges `main` into their branch.
- Never force-push, never rewrite pushed history, never commit databases, weights, videos, photos or PDFs.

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
| 2026-12-04 | One shared folder on `main`, no worktrees; each person stages only their own folder | Keep setup simple for 2 days |
| 2026-12-04 | Superseded: separate laptops, one GitHub repo, a branch per person, merge to `main` at checkpoints | Person A works from her own laptop |
| 2026-12-04 | Photos, PDFs and private emails kept out of the public repo | Repo is public |

## Open decisions (hour 1)

- [ ] Class list for the 2 days
- [ ] Fixed location anchor ids
- [ ] Event types used in the 2 days
- [ ] Whether `memory/` wraps or forks the root `graph_memory.py`

## Person A log (perception)

## Person B log (memory)

- 2026-12-06 changed: completed Milestone 1, message ingestion (`memory/ingest.py`), and Stage 2.1, in-memory graph structures (`memory/graph.py`); commit `5e4add8` (B: add memory ingestion (Milestone 1) and in-memory graph (Stage 2.1)).
  - Ingestion supports: shared V1 message validation; duplicate detection and conflicting `msg_id` handling; capture-time ordering, including delayed VLM responses; VLM request/response linking and failure reporting; camera-gap detection; explicit per-session time-basis selection; wall-time-only and mixed-time sessions reported clearly as unsupported; non-finite capture timestamps rejected.
  - Graph supports: session, track, sighting, location-claim and event nodes; typed and validated relationships; track lifecycle and status handling; camera gaps recorded without marking objects as disappeared; `video_t_s` and `t_capture_mono_ns` time bases.
- 2026-12-06 tests: graph 83 passed; ingestion 43 passed; shared contract 20 passed. Real Person A handoff (`run-20261205-testvideo-02`): 236 accepted, 0 rejected; 7/7 VLM answers linked; session basis `video_t_s`.
- 2026-12-06 remains: no database or prototype integration yet; Stage 2.2 not started.
- 2026-12-06 changed: implemented and reviewed Stage 2.2, batch graph construction (`memory/build_graph.py`): `build_graph(IngestResult)` builds a `MemoryGraph` plus a build report.
  - Creates session, track, sighting, location-claim, event and VLM-answer structures; preserves VLM request/answer links; keeps diagnostic messages (sensor status, errors) separate from sightings; records camera gaps without treating them as object disappearances.
  - Track identity is conservative: class changes and ambiguous appearance events never automatically split an open track. Class changes and appearance events dated after the last detection are reported as `track_identity_ambiguous`; repeated appearance events at or before the last detection are reported as `repeated_appeared_event`. A new track instance follows only a closed one.
  - The build report separates validity (`ok`: the graph refused no change) from information completeness (`complete`: every accepted piece of information is in the graph).
- 2026-12-06 tests: memory 233 passed (graph 101, ingestion 43, build 89); shared contract 20 passed. Real handoff (`run-20261205-testvideo-02`): 236 accepted, 0 rejected; 472 nodes, 465 edges; 7/7 VLM answers linked; `complete` and `ok` true.
- 2026-12-06 remains: Stage 2.2 committed and pushed on `b/memory` at commit `4874020`, awaiting PR review and merge; Stage 2.3 not started.
