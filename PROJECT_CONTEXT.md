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

- 2026-12-05 changed: added `perception/` pipeline (emitter, adapters, online_tracker, vlm_worker, run_video + tests) emitting V1 JSONL; the six decisions implemented; no DB writes, no shared/root edits.
- 2026-12-05 tests: 51/51 perception + 20/20 shared pass (laptop CPU, Ryzen AI 7 350); real qwen2.5vl:3b run on testvideo.mp4 gave 246 valid messages, 8 VLM answers, 9 QUEUE_FULL.
- 2026-12-05 remains: ByteTrack ID switches during camera motion, camera-turn disappearances, live camera source; memory-side consumption test with Person B.
- 2026-12-05 changed: only motion-settled scene changes ask the VLM (`--vlm-scene-reasons`); tests: 52/52 + 20/20 pass; real run: 0 QUEUE_FULL (was 9), all 5 disappearances got a VLM look, 138 s wall (was 286 s); remains: as above.

## Person B log (memory)
