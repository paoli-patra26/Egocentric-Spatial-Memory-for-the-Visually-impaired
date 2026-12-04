# memory/ (Person B)

Graph memory, SQLite (WAL), temporal reasoning, retrieval and answers.
Consumes contract messages from `shared/`. Never edits `perception/` or `shared/` alone.

Rules: no torch / ultralytics imports; never open the root `spatial_memory.db`;
use a new DB file under `memory/data/`.

- `sim/`   scenario simulator that writes contract-valid .jsonl streams
- `tests/` memory tests
