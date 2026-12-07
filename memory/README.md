# memory/ (Person B)

Turns the perception message stream (shared V1 contract in `shared/`) into an in-memory graph of what was
seen, when, and with what evidence. Later stages add storage, retrieval and answers.

Rules: no torch / ultralytics imports; never open the root `spatial_memory.db` or its backups; do not edit
`perception/` or `shared/` alone. Nothing here uses a database yet (a future one gets its own new file
under `memory/data/`).

| File | Stage | What it does |
| --- | --- | --- |
| `ingest.py` | Milestone 1 | Reads `messages.jsonl`, validates every line against the contract, drops duplicates, picks each session's time basis, orders messages by capture time, links VLM answers to requests, finds camera gaps. Returns an `IngestResult`. |
| `graph.py` | 2.1 | `MemoryGraph`: typed nodes (session, track instance, sighting, location claim, event, VLM answer; memory object since 2.3; place and spatial relation since 2.4), validated edges, track lifecycle, rollback transactions, deterministic `to_dict()`. |
| `build_graph.py` | 2.2 | `build_graph(IngestResult) -> BuildResult(graph, report)`: maps every accepted message into the graph and reports anything it could not represent. Since 2.3 it also folds exact re-sends (Deduplication). |
| `objects.py` | 2.3 | `resolve_objects(BuildResult)` / `build_memory(IngestResult)`: memory-level objects over track instances, `POSSIBLY_SAME_AS` identity links with reasons, and time views `object_state` / `object_history`. |
| `spatial.py` | 2.4 | `resolve_spatial(...)` / `build_spatial_memory(IngestResult)`: places named by perception, evidence-checked spatial relations (`co_visible`, `same_place`), location views `location_at` / `location_history`, and `spatial_facts` for later retrieval. |
| `retrieval.py` | 3 | `Retriever.ask(question)` / `retrieve(RetrievalQuery)`: read-only retrieval of objects, events, presence over time and location claims, with cited evidence, ambiguity and caveat flags for Stage 4. See [RETRIEVAL.md](RETRIEVAL.md). |
| `qa.py` | 4 | `QAEngine.answer(question)`: deterministic, evidence-grounded answers through Stage 3 retrieval; every claim cites its own evidence, uncertainty is stated as caveats, vague questions get a clarification question. See [QA.md](QA.md). |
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

## Memory objects (Stage 2.3)

```python
from memory.ingest import ingest_file
from memory.objects import build_memory, object_history, object_state

mem = build_memory(ingest_file("runs/<session_id>/messages.jsonl"))   # build_graph + resolve_objects
graph, report = mem.graph, mem.report                                 # mem.build: the unchanged BuildReport

graph.objects_in("<session_id>")           # ObjectNode per memory object
graph.object_of(track_key)                 # the object a track instance belongs to
object_state(graph, object_key, at=12.5)   # the object as of capture time 12.5 (default: session end)
object_history(graph, object_key)          # its dated evidence, oldest first
report.summary()                           # as printed by the command line
```

```powershell
.venv\Scripts\python.exe -m memory.objects runs\<session_id>\messages.jsonl --objects
```

Exit codes: `0` complete, no errors; `1` the build or the object layer was refused; `3` the build lost
information (identities then rest on incomplete evidence); `2` usage error.

A track instance is the tracker's temporary identity; a memory object (`ObjectNode`, key
`obj:<session>:<track_id>#<instance>` named after its chronologically first instance) is the memory-level
identity. Every track instance belongs to exactly one object (`INSTANCE_OF` edge). The object layer only adds
nodes and edges, in one graph transaction: if the graph refuses any part, all of it is rolled back and
reported as `object_layer_failure`. It runs once per build.

Identity rules, per session. When in doubt, instances are kept apart and the reasons are recorded:

- **Default:** one object per track instance (`single_instance`).
- **Merge** (`perception_object_id`) only when perception gave the instances the same candidate `object_id`
  and nothing contradicts it: no holder carries another `object_id`, none is `identity_ambiguous`, each was
  detected, their detection windows do not overlap, and they have the same known label. The checks and
  the number of sightings carrying the id are stored in the object's `evidence`. One contradiction blocks the
  merge for that `object_id` entirely (`merge_blocked`): its holders are linked instead.
- **Links, never merges:** `POSSIBLY_SAME_AS` edges between instances of different objects, with
  `rules`, `reasons_for` and `reasons_against` in the edge and in `report.links`:
  - `shared_object_id`: same `object_id`, merge blocked (for example tracked at the same time, labels
    differ, an instance is identity-ambiguous or carries several ids);
  - `track_id_reuse`: a `track_id` came back after its instance was closed (`#k` → `#k+1`);
  - `same_location_anchor`: an instance's last location claim and a later instance's first claim name the
    same known `location_id` (not `unknown`), with the same label and no time overlap.
- A matching class alone never merges or links; it only supports another reason. Bounding boxes and
  `dedup_key` are never used for identity.
- Sessions are never linked (independent clocks; the graph forbids cross-session edges). An `object_id`
  seen in several sessions is listed in `report.cross_session` (`object_id_in_several_sessions`).
- An object built on an `identity_ambiguous` instance is flagged (`identity_ambiguous_object`) and never
  merged.

### Object state over time

Nothing about an object is overwritten: `object_state(graph, key, at)` derives the state at capture time
`at` from evidence dated at or before `at` (capture times only, so the arrival order of messages does not
matter; `at` uses the session's time basis and is validated like any capture time). `presence`:

| Presence | Meaning |
| --- | --- |
| `not_yet_seen` | no instance of the object was detected at or before `at` |
| `visible` | detected in the latest detector frame at or before `at` |
| `unobserved` | not reported gone, but later detector frames do not show it, or report it `lost` / `out_of_frame`: temporarily unobserved, not gone |
| `unobserved_camera_gap` | `at` is inside a camera coverage gap; nothing could be observed |
| `reported_disappeared` | perception's `object_disappeared` closed the instance in effect (`track_end` kept; not proof of physical removal) |
| `possibly_carried` | the same, with `track_end: carried_out_of_view` |

It also gives the instance in effect (for a merged object, the latest one detected by `at`), its label from
detections up to `at`, `last_seen`, `since_last_seen`, `in_camera_gap`, `camera_gap_since_last_seen` (a gap
since the last detection: something may have been missed), the `disappearance` report (event, capture time,
`decided_at`, status, `track_end`) and the latest `location` claim. A disappearance counts from its capture
time even if perception decided it later. When a merged object reappears as a later instance, the state
follows the new instance. `object_history` lists the dated evidence: first and last detection per instance,
class changes, non-seen detector states, VLM sightings, location claims, events, status changes and camera
gaps.

## Locations and spatial relations (Stage 2.4)

```python
from memory.ingest import ingest_file
from memory.spatial import build_spatial_memory, location_at, location_history, spatial_facts

res = build_spatial_memory(ingest_file("runs/<session_id>/messages.jsonl"))  # build -> objects -> spatial
graph, report = res.graph, res.report
location_at(graph, object_or_track_key, at=12.5)   # latest location evidence at capture time 12.5
location_history(graph, object_or_track_key)       # every location claim, oldest first
spatial_facts(graph)                               # plain facts with status, times and evidence keys
report.summary()
```

```powershell
.venv\Scripts\python.exe -m memory.spatial runs\<session_id>\messages.jsonl --relations
```

Exit codes as for `memory.objects`: `0` complete, `1` an error (build, object or spatial layer refused), `3`
incomplete without errors, `2` usage error.

**Location evidence is kept exactly as received.** `build_graph` stores every location that is not
`unknown` as a location claim; event `from_location` / `to_location` stay in the event's metadata.
`spatial.py` reads them and classifies each one (`LOCATION_KINDS`):

| Kind | Meaning | Example |
| --- | --- | --- |
| `anchored` | names a place anchor (`location_id` other than `unknown`): an absolute location in the anchor set | `loc_table_1`, ON |
| `described` | no anchor, only free text: a relative description, kept verbatim, never parsed or matched | "on the wooden table" |
| `relation_only` | no anchor and no text, only a relation (e.g. detector geometry NEAR) | NEAR |
| `unknown` | nothing supports a location (the contract default); counted, never a claim or a fact | |

Nothing is invented: no coordinates, anchors, distances, directions or movement. Two identical
descriptions are not the same place; a description never becomes an anchor. An event location is read with
the contract's own `Location` model; one that does not validate is reported (`malformed_event_location`) and
ignored.

**Graph layer** (one graph transaction; if the graph refuses any part, all of it is rolled back and
reported as `spatial_layer_failure`):

- `PlaceNode` per anchor id perception sent, inside its session (`PlaceKey(session, location_id)`;
  `unknown` is never a place). `AT_PLACE` links each anchored claim to it; `EVENT_FROM_PLACE` /
  `EVENT_TO_PLACE` link events whose location names it. The graph checks that the claim or event really
  names that anchor.
- `SpatialRelationNode` between two track instances, `INVOLVES` each of them. The graph re-checks the
  evidence and computes status, first / last time and support from it:
  - `co_visible` (status `observed`): both were detected (visible, held or occluded) in the same detector
    frame. Evidence: the sightings; support: the number of shared frames. It means "in view at the same
    moment", not "near each other": no distance or direction is derived from boxes. A frame is identified
    by `graph.detector_frame()`: the capture time plus the message's `frame_ref.frame_id`, scoped to the
    message's sender (`source.component` and `source.model`). Two different `frame_id`s at the same timestamp
    are two frames, and equal `frame_id`s from different senders are never assumed to be one frame: the
    contract allows two detector components (`detector`, `tracker`) and does not say that they share one
    frame numbering. When a message has no `frame_id`, only the objects of
    that one observation message are known to share a frame: messages without a `frame_id` (or one with and
    one without) are never joined, even at the same timestamp. No frame identity is invented.
    `detail.frame_identity` records which rule identified the shared frames (`frame_id`, `same_message`).
  - `same_place` (status `inferred`): both were claimed at the same anchor while both claims held. A claim
    holds from its capture time until the next location evidence about that instance, its reported
    disappearance, or the start of a camera gap, whichever comes first. `detail.basis` is
    `same_capture_time` or `overlapping_validity`, with `closest_claims_apart`, the claims' bases and
    relations. Claims in conflict are not used; two instances of one memory object are not paired.
  - A relation involving an identity-ambiguous track instance carries `detail.identity_ambiguous` and an
    info issue `relation_with_ambiguous_identity`.
- Relations are between track instances, so they do not depend on identity decisions (Stage 2.3 objects are
  only used to name subjects in reports and facts). The spatial layer can also run on a plain
  `BuildResult`, without objects.

**Location over time** (`location_at`, capture times only, in the session's own time basis, so delayed
VLM answers land where they belong):

| Status | Meaning |
| --- | --- |
| `unknown` | no location claim at or before `at` |
| `latest` | the latest claim is also the latest evidence about it |
| `stale` | newer evidence since: detections without a location, a reported disappearance, or a camera gap (`stale_reasons`, `age`) |
| `conflicting` | the latest claims, made at one capture time, name different anchors; all are kept, none is chosen |

`latest_anchored` (absolute) and `latest_described` (relative) are kept apart. Staleness never means the
object moved, and a camera gap or a missing observation is never treated as movement. A later claim naming
another anchor is reported as `anchor_changed` (info) and marked in `location_history`, but it is not called
movement; only perception's own events (e.g. `object_moved` with its `to_location`) say that, and they are
reported as that event. Same anchor with different relations at one time is `relation_differs`, not a
conflict.

**Facts for retrieval** (`spatial_facts`): `located_at`, `described_location`, `location_relation`,
`event_from_location`, `event_to_location` (status `claimed`, with the verbatim text and basis), and
`co_visible_with` (`observed`) / `same_place_as` (`inferred`), each with times and the evidence keys it rests
on. Subjects are memory objects when resolved, else track instances.

## Deduplication (Stage 2.3)

Ingestion already drops a line repeated with the same `msg_id`. The builder also folds an exact re-send
under a **new** `msg_id`: same session, type and content, only `msg_id` and `t_sent_wall` differ.

- Repeated event: stored as its own `EventNode` (a VLM answer may name it) with `EVENT_DUPLICATE_OF` the
  first report (`duplicate_event`); its references, status changes and closes are not applied again.
- Repeated VLM answer, including a late one: its own `VlmAnswerNode` with `ANSWER_DUPLICATE_OF`, linked to
  its request like any answer (`repeated_vlm_answer` as before), but no second sighting or location claim
  (`duplicate_vlm_answer`).
- Repeated detector object (same capture time, frame, component, `track_id` and content): no second
  sighting or class vote (`duplicate_observation`); its report item points at the stored sighting.
- Only exact copies of a fully represented first report are folded. Anything that differs is kept: another
  report for the same frame, component and track is stored too (`conflicting_observation`, warning);
  events that differ in time, priority, evidence or references are separate reports. An equal `dedup_key`
  alone is not treated as the same happening, because Person A's keys are `track:<n>|<type>|<location>` and
  track ids are reused; such events are kept and counted in `report.counts["event_dedup_key_repeated_kept"]`.
- Duplicates lose nothing (`complete` stays true); `report.summary()["duplicates"]` counts them.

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
not report every track end. Use `last_seen` for when it was last detected, or `object_state` (Stage 2.3),
which separates `visible` from temporarily `unobserved` at any time.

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

## Compatibility changes in Stage 2.3

- New node kind `ObjectNode` / key `ObjectKey`; new edge types `INSTANCE_OF` (structural, so
  `STRUCTURAL_EDGE_TYPES` gained it), `EVENT_DUPLICATE_OF` and `ANSWER_DUPLICATE_OF`. Transactions also
  restore object membership.
- Once instances are merged into one object, `add_sighting` refuses a detection that would make two of
  them overlap in time (`build_graph` never meets this: objects are added after the build).
- `build_graph` folds exact re-sends (see Deduplication). Before, a re-sent event was applied again (a
  second `ABOUT`, `repeated_disappearance` or `repeated_appeared_event`) and a re-sent detector object added
  a second sighting and class vote. A duplicate's report item is represented by the first report's
  sighting or track, so represented items can outnumber sighting nodes. New issue codes:
  `duplicate_observation`, `conflicting_observation`, `duplicate_event`, `duplicate_vlm_answer`; new summary
  key `duplicates`. Three Stage 2.2 tests repeated byte-identical messages; their repeats now differ in
  one field so they still test the Stage 2.2 rules, and exact re-sends have their own tests.

## Compatibility changes in Stage 2.4

- New node kinds `PlaceNode` / `PlaceKey` and `SpatialRelationNode` / `SpatialRelationKey`; new edge types
  `AT_PLACE`, `EVENT_FROM_PLACE`, `EVENT_TO_PLACE` and `INVOLVES` (structural, so `STRUCTURAL_EDGE_TYPES`
  gained it); new constants `SPATIAL_RELATIONS`, `UNKNOWN_LOCATION`, `PLACE_EDGE_TYPES`. The edge-type test
  in `tests/test_graph.py` now also creates these edges.
- `add_location_claim` now enforces the contract's own Location rules: basis `unknown` needs location
  `unknown`, relation `UNKNOWN` and no text; basis `vlm_text` needs text. Perception's validated messages
  always satisfy them, so `build_graph` output is unchanged.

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
| Deduplication (2.3) | 0 duplicate observations, events or VLM answers; 0 conflicting observations; all 35 `dedup_key`s distinct |
| Objects (2.3) | 18 memory objects, all `single_instance`: 0 merges and 0 `POSSIBLY_SAME_AS` links, because the handoff carries no `object_id` and every `location_id` is `unknown`. 1 object flagged `identity_ambiguous_object` (track 25). Presence at the end of the session (38.6283 s): 5 `reported_disappeared` (tracks 25, 65, 115, 199, 214), 12 `unobserved`, 1 `visible`. With the object layer: 490 nodes, 483 edges (18 `ObjectNode`, 18 `INSTANCE_OF`). `memory.objects` exit code 0 |

This handoff exercises none of the merge or link rules, so it says nothing about identity accuracy; those
rules are covered only by synthetic tests (`tests/test_objects.py`).

Spatial layer (2.4) on the same handoff, input SHA-256 unchanged, `memory.spatial` exit code 0:

| | |
| --- | --- |
| Location evidence | 399 sightings with location `unknown`; 6 `described` VLM claims (relation ON, no anchor) for tracks 25, 65, 115, 199 (two) and 214; 28 event locations, all `unknown` (23 `to_location`, 5 `from_location`) |
| Places | 0: no message names an anchor, so no `PlaceNode`, `AT_PLACE` or `EVENT_*_PLACE` |
| Relations | 15 `co_visible` pairs over 315 pair-frames (125 detector frames with 2 to 4 tracks); 0 `same_place`. Every detector message has a `frame_id`, one message per timestamp, so all frames are identified by `frame_id` |
| Location status at session end | the 5 described tracks are `stale`: each description was captured at the same time as that track's disappearance report |
| Issues | 0 errors, 0 warnings; 3 `relation_with_ambiguous_identity` (all involve track 25); 0 conflicts, 0 anchor changes |
| Graph | 505 nodes (+15 `SpatialRelationNode`), 513 edges (+30 `INVOLVES`) |

What this handoff supports: "which objects were in view together, when, and how often" (`co_visible`), and
the VLM's verbatim descriptions of where five objects were. What it cannot support: any absolute place,
`same_place`, distances, directions, movement, or which object is on / near which: those need anchor ids or
geometry that the handoff does not contain. The rules that use them are covered only by synthetic tests
(`tests/test_spatial.py`).

## Limitations

- Batch only; no live or incremental updates, no persistence. Identities are resolved once per build.
- Identity merges rest on perception's `object_id` only (with the consistency checks above); there is no
  visual re-identification and no similarity score (`GraphConfig` is still unused). Links are unscored
  hypotheses. No identity across sessions. Identity accuracy has not been measured on real data: Person A's
  handoff has no `object_id` and no known location anchors.
- `visible` means "in the latest detector frame that reported anything". Frames with no detections are not
  sent, so after the last frame of a scene an object can read `visible` until a later frame or an
  `object_disappeared` arrives; `since_last_seen` shows how old the detection is.
- Deduplication folds exact re-sends only. A copy that differs in any field (for example a re-encoded number)
  is kept as a separate report, and a copy of a report that was not fully stored is processed again.
- A `track_id` reused while its instance is still open is never split; it is only flagged when the class
  changes or an `object_appeared` comes after the last detection (see Track identity).
- Empty detector observations (looked, saw nothing) have no node; they make the build incomplete.
- `object_moved` and `expected_object_missing` are stored and linked but have no state rules yet.
- Event references other than `track:<n>` are kept on the event but not linked.
- Unknown locations are not stored as claims (counted in `report.counts`).
- Spatial relations are only `co_visible` (same detector frame) and `same_place` (same perception anchor).
  There is no geometry: boxes are not turned into near / left of / on top of, and free-text descriptions are
  never parsed. `co_visible` does not mean close together. Without a `frame_id`, objects sent in separate
  messages for one frame are not related, and two senders reporting the same frame are not related
  either (missed, never invented). Person A's pipeline today sends all detections from one sender
  (`tracker`), numbered by its one frame source, so this costs nothing on current data.
- A `same_place` claim holds until newer evidence, a disappearance or a camera gap; detections without a
  location do not end it (they only make it `stale`), so two claims far apart in time can still be paired
  (`closest_claims_apart` shows how far). Anchors are only as good as perception's anchor ids; none have
  been seen on real data yet.
- Wall-clock-only and mixed-time sessions are not built.
