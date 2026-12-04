# shared/

Message contract between perception and memory (contract v1.0).
Changed only when both people agree; bump `schema_version` and update `examples/`.

- `schemas/`  pydantic v2 models for every message
- `examples/` one golden JSON per message type
- `tests/`    contract tests (every example parses, bad ones are rejected)
- `clock.py`  monotonic clock helpers (to be added in hour 1)

Dependencies: pydantic, pyzmq, numpy only.
