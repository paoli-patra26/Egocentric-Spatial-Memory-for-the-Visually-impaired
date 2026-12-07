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
- 2026-12-06 changed: Stage 2.2 merged into `main` (PR #2, merge commit `06b127e`). Implemented Stage 2.3, object identity, deduplication and temporal updates: `memory/objects.py` (new), `memory/graph.py`, `memory/build_graph.py`.
  - Identity: every track instance belongs to exactly one memory object (`ObjectNode`, `INSTANCE_OF`). Instances are merged only when perception gave them the same `object_id` and nothing contradicts it (one id per holder, none identity-ambiguous, all detected, no time overlap, same label). Blocked merges, `track_id` reuse after a close and the same known location anchor give `POSSIBLY_SAME_AS` links with reasons for and against, never merges. A matching class alone never links or merges; sessions are never linked.
  - Deduplication: an exact re-send under a new `msg_id` adds no second memory record (a repeated event or VLM answer is kept as a node marked `EVENT_DUPLICATE_OF` / `ANSWER_DUPLICATE_OF`, its effects not re-applied; a repeated detector object adds no sighting or class vote). Similar but different reports are kept (`conflicting_observation`); an equal `dedup_key` alone is not trusted.
  - Time: `object_state(graph, object, at)` (not_yet_seen / visible / unobserved / unobserved_camera_gap / reported_disappeared / possibly_carried, last seen, camera-gap flags, disappearance report, latest location) and `object_history`, from capture times only; nothing is overwritten. The object layer is added in one graph transaction and rolls back completely on failure.
  - Limitations: merges rest on perception's `object_id` only (no visual re-identification, no scores); identity accuracy is not measured on real data (the handoff has no `object_id` and no known location anchors); `visible` means seen in the latest frame that reported anything; batch only.
- 2026-12-06 tests: memory 290 passed (graph 113, ingestion 43, build 101, objects 33); shared contract 20 passed; all 24 deliberate rule breaks were caught by the tests; output identical across 5 hash seeds. Real handoff (`run-20261205-testvideo-02`, SHA-256 unchanged): build unchanged at 472 nodes, 465 edges, 0 duplicates; 18 memory objects, all single-instance: 0 merges, 0 links, 1 identity-ambiguous (track 25); at session end 5 reported_disappeared, 12 unobserved, 1 visible; 490 nodes, 483 edges with the object layer; `complete` and `ok` true.
- 2026-12-06 remains: Stage 2.3 committed and pushed on `b/memory`, awaiting review and merge into `main`; Stage 2.4 not started.
- 2026-12-06 changed: Stage 2.3 merged into `main` (PR #3, merge commit `e7f42d1`). Implemented Stage 2.4, location and spatial reasoning: `memory/spatial.py` (new), `memory/graph.py`.
  - Location evidence is kept exactly as received and classified as `anchored` (a perception anchor id), `described` (free text only, kept verbatim, never parsed), `relation_only` or `unknown`. Nothing is invented: no coordinates, anchors, distances, directions or movement. Malformed event locations are reported and ignored.
  - Graph: `PlaceNode` per anchor id inside its session (`AT_PLACE`, `EVENT_FROM_PLACE`, `EVENT_TO_PLACE`); evidence-checked `SpatialRelationNode`s between track instances: `co_visible` (observed: detected in the same detector frame, identified by capture time plus the sender's `frame_id` (`source` component and model), or by one message when no `frame_id` was sent; not "near") and `same_place` (inferred: both claimed at one anchor while both claims held; a claim ends at newer location evidence, a reported disappearance or a camera gap). Conflicting claims are kept and never used for inference. `add_location_claim` now enforces the contract's Location rules. The layer is added in one transaction and rolls back completely on failure.
  - Time: `location_at` (unknown / latest / stale / conflicting, with stale reasons and age) and `location_history`, from capture times only; a gap or a missing observation never moves an object; a different later anchor is reported, not called movement. `spatial_facts` exports claims and relations with status, times and evidence for later retrieval.
- 2026-12-06 tests: memory 343 passed (graph 125, ingestion 43, build 101, objects 33, spatial 41); shared contract 20 passed; all 40 deliberate Stage 2.4 rule breaks (including 9 for detector-frame identity) were caught by the tests (one survivor found and closed with a new test), and the 24 Stage 2.3 ones still are; output identical across 5 hash seeds. Real handoff (`run-20261205-testvideo-02`, SHA-256 unchanged): 0 places (no anchor ids), 15 `co_visible` pairs over 315 pair-frames, 0 `same_place`, 6 described VLM locations, 399 unknown sighting locations, 28 unknown event locations; 505 nodes, 513 edges; `complete` and `ok` true.
- 2026-12-06 remains: Stage 2.4 on `b/memory`, awaiting review and merge into `main`. The handoff supports no absolute place, `same_place`, distance, direction or movement (no anchor ids or geometry in it); those rules are tested on synthetic data only. Stage 2.5 not started.
- 2026-12-06 changed: implemented Stage 3, retrieval (`memory/retrieval.py`, new; docs `memory/RETRIEVAL.md`; one row in `memory/README.md`), on branch `b/retrieval` from `b/memory` `496c1bc`. Read-only `Retriever` with a deterministic English parser and structured `RetrievalQuery`: where-is, last/first seen, history, events, visible-at, list/count, objects-at-location (claim text), movement (`object_moved` only). Results cite every item (msg_id, node, capture time, time basis, provenance, frame/image), mark ambiguous references instead of picking one, and flag caveats (absence not proof, VLM-text-only or stale location, reported disappearance not removal, camera gaps, identity links, sessions kept apart, no seconds conversion in mono-ns sessions). No change to `graph.py`, `build_graph.py`, `objects.py` or `shared/`. Stage 2.4 dependency documented: location reading goes through one function.
- 2026-12-06 tests: memory 341 passed, 2 skipped (graph 113, ingestion 43, build 101, objects 33, retrieval 51; the 2 skips are the Stage 2.2/2.3 handoff tests, which look for the handoff at the repo root); shared contract 20 passed. 12 deliberate rule breaks in retrieval were all caught by the tests; identical output across 5 hash seeds. Real handoff (`run-20261205-testvideo-02`, SHA-256 unchanged): "purple book" resolves to track 199 from VLM text, "book" is ambiguous (5 objects), "keys" is not found with `absence_not_proof`, 5 disappearances with their VLM answers; 3.3 to 64.9 ms per question on the laptop CPU.
- 2026-12-06 remains: PR `b/retrieval` -> `b/memory` awaiting review; Stage 2.4 anchors to plug into `_location_evidence()`; Stage 4 consumes `RetrievalResult`; live (Stage 5) may need a cached index.
- 2026-12-06 changed: merged `b/memory` (Stage 2.4) into `b/retrieval` (merge commit `590d244`; docs conflicts resolved keeping both sides) and integrated Stage 3 with Stage 2.4 (`memory/retrieval.py`, `memory/RETRIEVAL.md`, `memory/tests/test_retrieval.py`). Location status now comes from `memory.spatial.location_at` (unknown / latest / stale / conflicting, stale reasons, latest anchored vs latest described, cited claims); objects carry their Stage 2.4 spatial relations (`co_visible` observed, `same_place` inferred) limited to evidence at or before the time asked, with first/last shared-frame or claim evidence; new flags `location_conflict`, `co_visible_not_proximity`, `same_place_inferred`; `Retriever.from_memory` accepts `build_spatial_memory` results. No change to Stage 1–2.4 code or `shared/`.
- 2026-12-06 tests: memory 403 passed, 3 skipped (graph 125, ingestion 43, build 101, objects 33, spatial 41, retrieval 60; the 3 skips are the Stage 2.2/2.3/2.4 handoff tests, which look for the handoff at the repo root); shared contract 20 passed. All 51 earlier retrieval tests pass unchanged. 7 deliberate integration rule breaks were all caught (one survivor closed with a new test). Real handoff with the spatial layer: "purple book" -> track 199, location `vlm_text_only`, Stage 2.4 `stale` (reported disappeared by ev-000029 at 24.7181), co_visible with 200#1 (13 frames) and 168#1 (7 frames); no places or `same_place` (no anchors).
- 2026-12-06 remains: PR #5 awaiting review; Stage 4 QA on `b/qa` builds on this; no place-name to anchor mapping exists yet.
- 2026-12-06 changed: implemented Stage 4, evidence-grounded QA (`memory/qa.py`, new; `memory/tests/test_qa.py`, new; docs `memory/QA.md`; one row in `memory/README.md`), on branch `b/qa` from `b/retrieval` `9a357c0`. Deterministic interpretation into a validated `QuestionFrame` (14 categories incl. relations, before/after, location change, clarification, unsupported), retrieval only through Stage 3 `Retriever.retrieve`, answers built from claims that each cite their own Stage 3 evidence (no-record claims rest on an explicit absence flag), caveats for last-observed-not-current, disappearance-not-removal, co_visible-not-proximity, inferred same_place, candidate identities, weak evidence; `validate_answer` fails closed. No LLM, no change to Stage 1–3 code or `shared/`.
- 2026-12-06 tests: QA 55 passed; memory 458 passed, 3 skipped (graph 125, ingestion 43, build 101, objects 33, spatial 41, retrieval 60, qa 55; the 3 skips are the Stage 2.2/2.3/2.4 handoff tests, which look for the handoff at the repo root); shared contract 20 passed. 10 deliberate QA rule breaks were all caught; identical answers across 3 hash seeds. Real handoff (SHA-256 unchanged): "purple book" -> last seen 24.7 s, VLM location, stale, left view; "book" -> 5 candidates and a clarification question; "keys" -> no record with absence caveat; "blue thing" -> clarification; 4.1 to 74.3 ms per question on the laptop CPU (AMD Ryzen AI 7 350).
- 2026-12-06 remains: PR `b/qa` -> `b/retrieval` awaiting review; English rule-based parser only; no place-name to anchor mapping and no geometry; no conversation context by design.
