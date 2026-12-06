# memory/ (Person B)

Turns the perception message stream (shared V1 contract in `shared/`) into an in-memory graph of what was
seen, when, and with what evidence. Later stages add storage, retrieval and answers.

Rules: no torch / ultralytics imports; never open the root `spatial_memory.db` or its backups; do not edit
`perception/` or `shared/` alone. Nothing here uses a database yet (a future one gets its own new file
under `memory/data/`).

| File | Stage | What it does |
| --- | --- | --- |
| `ingest.py` | Milestone 1 | Reads `messages.jsonl`, validates every line against the contract, drops duplicates, picks each session's time basis, orders messages by capture time, links VLM answers to requests, finds camera gaps. Returns an `IngestResult`. |
| `graph.py` | 2.1 | `MemoryGraph`: typed nodes (session, track instance, sighting, location claim, event, VLM answer), validated edges, track lifecycle, rollback transactions, deterministic `to_dict()`. |
| `build_graph.py` | 2.2 | `build_graph(IngestResult) -> BuildResult(graph, report)`: maps every accepted message into the graph and reports anything it could not represent. |
| `tests/` | | `python -m unittest discover -s memory/tests` |

## Building a graph

```python
from memory.ingest import ingest_file
from memory.build_graph import build_graph

built = build_graph(ingest_file("runs/<session_id>/messages.jsonl"))
graph, report = built.graph, built.report

graph.tracks_in("<session_id>")      # track instances, in order
graph.to_dict()                      # the whole graph as plain, deterministic JSON data
report.summary()                     # counts, as printed by the command line
```

From the command line:

```powershell
.venv\Scripts\python.exe -m memory.build_graph runs\<session_id>\messages.jsonl --issues
```

It prints the report summary as JSON (and every issue with `--issues`). Exit codes: `0` complete (every
accepted piece of information is in the graph, no errors); `1` the graph refused a change (error-level
`build_failure`); `3` incomplete without errors (information was lost, for example an unsupported session or
an object with no track); `2` usage error. When the build is not complete, stderr lists why: each
data-losing issue code with its count.

Stage 2.2 is **batch construction**: one call builds the graph from a complete ingestion result. It is not
a live or incremental pipeline; feeding successive batches into one graph is not supported.

## How messages are mapped

| Message | Graph |
| --- | --- |
| detector / tracker observation | One `SightingNode` per object on the instance of its `track_id` (opened if needed). Only these create tracks, move `first_seen` / `last_seen` (states visible, held, occluded), add class votes (weight = confidence; 0 is kept but does not vote) and set status `visible`. A location other than `unknown` becomes a `LocationClaimNode`. |
| VLM observation | One `VlmAnswerNode` per message, even with zero objects. Each object becomes a VLM sighting (`IN_ANSWER` the answer node) on the existing instance that covers the answer's capture time. A VLM object never creates a track, never moves times, never votes and never changes status. |
| event | One `EventNode` with its evidence, priority, frame refs and send time. Each `track:<n>` reference gets one `ABOUT` edge (a reference listed twice is linked once, `duplicate_event_ref`). `object_appeared`: see Track identity. `object_disappeared` sets `not_currently_visible` (`possibly_carried` for `track_end: carried_out_of_view`) and closes the instance. Other types are stored and linked but change nothing. |
| sensor_status, error | No nodes. Listed in `report.diagnostics`; VLM failures, `QUEUE_FULL` and other errors are classified in `report.issues`. |
| VLM answer → request | `ANSWERS` edge from the answer node to the event whose `msg_id` equals `request_ref` exactly, in the same session, only if that event set `vlm_requested`. |

## Track identity

A `track_id` is a temporary tracker handle inside one session, not a permanent identity. A new track
instance (`#2`, `#3`, ...) is started only after the previous one was closed by `object_disappeared`:

- detector evidence after the close (`track_id_reused_after_close`);
- `object_appeared` after the close (`track_id_reused_after_close`).

An `object_appeared` for an **open** instance is always linked to that instance and never starts a new one,
whatever its time. The shared contract does not guarantee exactly one `object_appeared` per tracker track,
so such an event alone is not evidence that the `track_id` was reused:

- the first `object_appeared` of an instance a detector observation already opened: linked, no issue, or
  `appeared_after_detection` (info) if it is dated after the first detection but not after the last;
- another `object_appeared` dated at or before the instance's last detection: `repeated_appeared_event`;
- any `object_appeared` (first or repeated) dated after the instance's last detection: possible `track_id`
  reuse, `track_identity_ambiguous` (see below).

The builder never splits an open instance on a class change, on elapsed time, on another `object_appeared`
or on any other assumption, and never invents a disappearance. `TrackRecord.superseded_by` is therefore
always empty. When the evidence is suspicious it reports `track_identity_ambiguous` and sets
`TrackRecord.identity_ambiguous`; every observation and event stays on the instance:

- the detector reports a class not seen before under the instance (one object relabelled, or different
  objects under one `track_id` after a track ended silently);
- an `object_appeared` arrives after the last detection of the open instance (a late or repeated event for
  the same object, or a new object reusing the `track_id`).

Each new detector class and each late `object_appeared` gets one warning, on the message that carries it (a
class change and a late `object_appeared` on the same instance are two warnings); the instance is flagged
once. Bounding boxes, class labels, times alone and
`dedup_key` are never used to decide identity.

An instance flagged `identity_ambiguous` may hold more than one physical object: do not treat its sightings
as one object. Limitation: a `track_id` reused for another object of the **same class** with no
`object_appeared` after the last detection cannot be detected and stays merged without a flag.

## Open tracks and status

An open track does **not** mean the object is currently in the camera view. It means the graph has received
no evidence closing that track's lifecycle (`object_disappeared`). Its `status` is the last known state from
detector evidence: an open track can read `visible` long after its last detection, because perception does
not report every track end. Use `last_seen` for when it was last detected.

A closed track (`not_currently_visible`, `possibly_carried`) means perception decided the object left the
view, not that it was physically removed. Camera coverage gaps are recorded on the session only: during a
gap nothing was observed, so no object may be read as gone, moved or removed because of a gap. Neither a
gap nor an unconfirmed disappearance is evidence of physical removal.

## Time bases

Each session uses one capture clock chosen by ingestion: `video_t_s` (seconds into a video file) or
`t_capture_mono_ns` (integer nanoseconds). Times are taken from that field only; they are never converted
and units are never guessed. Sessions with only wall-clock times, or with mixed fields, are reported as
unsupported (every message still gets an outcome) and do not stop other sessions. Times from different
sessions are never compared.

Messages are processed in ingestion's capture order (ties keep send order). A delayed VLM answer is placed
at the capture time of the frame it describes, so it cannot overwrite newer detector state.
`evidence.decided_at_video_t_s` is used only in `video_t_s` sessions; an invalid value is reported and
ignored. Camera gaps are recorded on the session node and never mark an object as gone.

## Reading the report

- `report.messages`: one outcome per accepted message: `full`, `partial` (something not represented),
  `none` or `diagnostic` (by design no node).
- `report.objects`, `report.event_refs`: one entry per object and per event reference, either represented
  (with its node key) or with the issue codes that explain why not.
- `report.issues`: `Issue(code, severity, data_lost, session_id, msg_id, line_no, ref, detail)`. Codes,
  severities and meanings are in `ISSUE_CODES`.
- `report.complete`: every accepted piece of information is in the graph (diagnostics live in the report
  by design). False after any `data_lost` issue (unsupported session, object or reference that could not be
  stored, dropped value, empty detector frame, failed graph unit); `report.incomplete_reasons` counts them.
  Informational notes and warnings that lose nothing, such as `track_identity_ambiguous`, keep it true.
- `report.ok`: validity only, the graph refused no change (no error-level issue). `ok` does not mean
  complete: an unsupported session loses information with `ok` still true.
- `report.vlm_requests`, `report.vlm_answers`: every request (answered, failed, unanswered, not built)
  and every answer: linked, `repeated` (an earlier answer to the same request exists), `after_failure`
  (first answer after a reported VLM failure; not a duplicate), or the reason it is unmatched.
- `report.tracks` (with `identity_ambiguous`), `report.camera_gaps`, `report.unsupported_fields` (no faithful
  place in the graph), `report.uninterpreted_fields` (committed to node metadata but not interpreted, such
  as `object_id`; counted only after the graph accepted the unit), `report.uncommitted` (units and fields the
  graph refused, by kind).
- `report.to_dict()` is deterministic and JSON-ready.

## Example: Person A handoff `run-20261205-testvideo-02`

Logged run on the laptop CPU, 2026-12-06 (the handoff folder is private and not in git):

| | |
| --- | --- |
| Accepted messages | 236 (192 observations, 35 events, 9 sensor_status), 0 rejected |
| Outcomes | 227 full, 0 partial, 0 none, 9 diagnostic |
| Graph | 472 nodes (1 session, 18 track instances, 405 sightings, 6 location claims, 35 events, 7 VLM answers), 465 edges |
| Tracks | 18 instances: 13 open, 5 closed |
| VLM | 7 requests, all answered and linked (7 `ANSWERS` edges), 1 empty answer |
| Issues | 0 errors, 1 warning, 1 info (`empty_vlm_answer`) |
| Identity | 1 instance flagged `track_identity_ambiguous`: track 25 is reported as notebook (20 detections), then as book from 6.0044 s, with no `object_appeared` in between; kept as one instance, not split |
| Completeness | `complete` true, `ok` true; command-line exit code 0 |

## Limitations

- Batch only; no live or incremental updates, no persistence.
- No identity across sessions or across instances (no re-identification); `object_id` is kept but unused.
- A `track_id` reused while its instance is still open is never split; it is only flagged when the class
  changes or an `object_appeared` comes after the last detection (see Track identity).
- Empty detector observations (looked, saw nothing) have no node; they make the build incomplete.
- `object_moved` and `expected_object_missing` are stored and linked but have no state rules yet.
- Event references other than `track:<n>` are kept on the event but not linked.
- Unknown locations are not stored as claims (counted in `report.counts`).
- Wall-clock-only and mixed-time sessions are not built.
