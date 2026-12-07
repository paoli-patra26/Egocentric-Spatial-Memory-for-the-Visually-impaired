# Retrieval (Stage 3)

`memory/retrieval.py` is the retrieval half of GraphRAG. It reads the memory graph (Stages 2.1 to 2.3) and returns
structured, cited evidence for a question. It does not write answers: Stage 4 turns a `RetrievalResult` into
words.

```
messages.jsonl -> ingest -> build_graph -> resolve_objects -> Retriever -> RetrievalResult -> Stage 4 answer
```

## Using it

```python
from memory.ingest import ingest_file
from memory.objects import build_memory
from memory.retrieval import Retriever, RetrievalQuery

retriever = Retriever.from_memory(build_memory(ingest_file("runs/<session_id>/messages.jsonl")))

res = retriever.ask("where is the purple book?")              # English question (rule-based parser)
res = retriever.retrieve(RetrievalQuery("where_is", classes=("book",), attributes=("purple",)))
res = retriever.where_is("book", at=12.5)                      # convenience wrappers
res = retriever.events(event_types=("object_disappeared",))
res = retriever.visible_at(12.5)
res = retriever.history("obj:<session>:25#1")

res.status          # found / partial / ambiguous / not_found / unsupported / invalid_query
res.references      # how each object reference resolved (candidates, best)
res.objects         # ObjectMatch per candidate object
res.events          # EventMatch per event (with linked VLM answers)
res.locations       # LocationHit per matching location claim (objects_at_location)
res.flags           # Flag(code, subject, detail); res.flag_codes() also includes per-item flags
res.evidence()      # every cited EvidenceRef once, ordered by session and capture time
res.subgraph_nodes, res.subgraph_edges                         # the graph context the result rests on
res.to_dict()       # deterministic, JSON-ready
res.context_lines() # one cited text line per evidence item, for a Stage 4 prompt
```

From the command line:

```powershell
.venv\Scripts\python.exe -m memory.retrieval runs\<session_id>\messages.jsonl "where is my laptop?"
.venv\Scripts\python.exe -m memory.retrieval runs\<session_id>\messages.jsonl "what disappeared?" --context
```

`Retriever` needs a graph with the Stage 2.3 object layer (`build_memory` or `resolve_objects`); otherwise it
raises `RetrievalError`. Passing the `BuildReport` (as `from_memory` does) adds `build_incomplete` and
`vlm_failed` flags. Retrieval never changes the graph. It indexes the graph again for every call, so it always
sees the current graph.

## Query types

| Intent | Example | Returns |
| --- | --- | --- |
| `where_is` | "where is my book?", "is the cup still there?" | Matching objects with presence, last detection, location evidence and key evidence, as of `at` (default: session end) |
| `last_seen` | "when did I last see the bottle?" | The same; `last_seen` is the last detection at or before `at` |
| `first_seen` | "when did you first see the laptop?" | The same; `first_seen` is the first detection |
| `object_history` | "what happened to the bottle?" | The same plus `history`: every dated evidence item (`memory.objects.object_history`) |
| `movement` | "did the cup move?" | The object plus `object_moved` events about it; caveats otherwise |
| `events` | "what disappeared?", "what happened between 2 and 5 seconds?" | Events filtered by type, object and window, with linked VLM answers and their sightings |
| `visible_at` | "what was visible at 12 seconds?" | Objects whose presence at that time is `visible` |
| `list_objects` | "how many books have you seen?" | Matching memory objects and `count` |
| `objects_at_location` | "what is on the table?" | Location claims that name the place (`locations`) and the objects behind them |
| `unsupported` | "tell me a joke" | Nothing, status `unsupported` |

The parser (`parse_question`) is deterministic, English-only and rule-based (no model). It recognises:
- class words, with synonyms that mirror Person A's vocabulary (`QUERY_PHRASES`, `QUERY_WORDS`) and whole-word
  matching ("notebook" is not "book"), plus every class present in the graph;
- simple plurals;
- descriptive words (attributes), matched against VLM descriptions and location text;
- unknown object nouns ("my umbrella");
- times in seconds or minutes: at, between, after, before, in the first or last N;
- "now", "still" and "currently";
- event words;
- a place with a relation: on, in, under, near, next to.

Stage 4 or Stage 5 may build a `RetrievalQuery` directly instead.

## Results

Every statement in a result carries its evidence as `EvidenceRef`:

| Field | Meaning |
| --- | --- |
| `kind` | `detection`, `detector_state`, `vlm_sighting`, `location_claim`, `event`, `vlm_answer`, `status`, `camera_gap`, ... |
| `session_id`, `msg_id`, `node` | Source session, source message, graph node key |
| `t`, `time_basis` | **Capture** time, in the session's own basis (`video_t_s` float seconds, or integer `t_capture_mono_ns`) |
| `provenance` | `observed` (detector/tracker), `vlm_interpreted`, `perception_event`, `sensor_status`, `memory_derived` |
| `source_component`, `source_model`, `frame_id`, `image_uri` | As perception sent them |
| `t_sent_wall` | When perception **sent** it (wall clock). Never a capture time, never used for ordering |
| `instance`, `detail` | The track instance it is about; class, state, confidence, bbox, description, location fields, event evidence, raw capture times |

`ObjectMatch` contains:
- the object key and its members (track instances and ids);
- `basis` (`single_instance` or `perception_object_id`);
- `label`, every detector class (`classes`) and every VLM class (`vlm_classes`);
- `match` (how it matched: `label`, `class_history`, `vlm_class`, `vlm_description:<word>`);
- `rank` (0 means among the best equal candidates);
- `first_seen`, `last_seen`, `at`, `presence` (Stage 2.3 `PRESENCES`) and `since_last_seen`;
- camera-gap booleans, `disappearance`, `location` (`LocationEvidence`), `identity_ambiguous` and
  `possibly_same_as`;
- key `evidence`, `history` and `flags`;
- `relations` (`RelationRef`): the Stage 2.4 spatial relations of the object (empty when the graph was built
  without the spatial layer).

`LocationEvidence` comes from Stage 2.4 `memory.spatial.location_at` and contains:
- `status`:
  - `known_anchor`: a `location_id` was given;
  - `vlm_text_only`: free text with `location_id: unknown`;
  - `relation_only`: a relation with no anchor and no text;
  - `conflicting`: the latest claims at one capture time name different anchors, and no location is chosen;
  - `unknown`: no claim.
- `spatial_status`: the Stage 2.4 status, one of `unknown`, `latest`, `stale` or `conflicting`.
- `stale` (true when `spatial_status` is `stale`) and `stale_reasons`. A claim is stale after:
  - later detections without a location;
  - a reported disappearance;
  - a camera gap.
- `anchors`, and `source`: `sighting`, `event_from` or `event_to`.
- `latest_anchored` and `latest_described`, kept apart as cited claims. An anchored claim is absolute; a
  described one is relative free text.
- The latest claim's fields and its `age`.
- Every claim up to `at`.
- Events whose `from_location` / `to_location` has a basis other than `unknown`.

`RelationRef` is one Stage 2.4 `SpatialRelationNode`, limited to its evidence at or before `at`. It holds:
- `relation`: `co_visible` (status `observed`) or `same_place` (status `inferred`).
- The other instance, its object and its label.
- `place` (for `same_place`).
- `first_t` / `last_t`, and `support` (frames or claims up to `at`) next to `support_total`.
- `evidence`:
  - `co_visible`: both sightings of the first and of the last shared frame;
  - `same_place`: every claim.
- The Stage 2.4 `detail` caveats.

**`co_visible` means detected in the same frame. It is never proximity.** A `same_place` that needs a claim made
after `at` is left out, because it did not hold yet.

## Status and flags: rules for Stage 4

| Status | Stage 4 should |
| --- | --- |
| `found` | Answer from the cited evidence, keeping every flag's caveat |
| `ambiguous` | Not pick one; describe the best candidates (`references[i].best`) or ask which one |
| `partial` | Answer the resolved references and say which were not found |
| `not_found` | Say it is not in memory. Never say the object is absent (`absence_not_proof`) |
| `unsupported` | Say the question cannot be answered from memory (see flags) |
| `invalid_query` | Report the problem (unknown session or object, invalid time) |

`FLAG_CODES` in the module lists every flag with its meaning. These need the most care:
- `absence_not_proof`, `term_not_in_memory`: nothing recorded. That is not evidence that the object is absent;
  the detector evaluation shows that small, held or out-of-vocabulary objects are often missed.
- `reported_disappeared`, `possibly_carried`: perception decided the object left the view. That is not removal.
- `unobserved`: not seen in later frames, but not reported gone.
- `location_vlm_text_only`: the location is VLM free text. The VLM does not calibrate it.
- `location_claim_stale`: newer evidence since the claim (detections without a location, a reported
  disappearance or a camera gap), so it may no longer hold.
- `location_conflict`: the latest claims, made at one time, name different anchors. No location is chosen.
- `conflicting_location_claims`: claims name different anchors at some point, possibly over time. A later,
  different anchor is not movement.
- `co_visible_not_proximity`: seen in the same frame, not near each other.
- `same_place_inferred`: inferred by memory from two claims at one anchor while both held, not observed.
- `camera_gap_since_last_seen`, `in_camera_gap`: during a gap nothing was observed. A gap never means moved or
  gone.
- `no_movement_evidence`, `location_claims_differ`: only an `object_moved` event is movement evidence.
- `identity_ambiguous`, `possibly_same_as`, `conflicting_class`: identity is uncertain. Never merge.
- `count_is_memory_objects`: a count of memory objects, not verified physical objects (one book can be several
  tracks).
- `multiple_sessions`: results from independent clocks. Never order or compare their times.
- `as_of_session_end`, `at_after_session_end`, `latest_frame`: "now" is the last evidence time of the session,
  and "visible" means seen in the latest detector frame.
- `time_reference_unsupported`: the question gave seconds for a `t_capture_mono_ns` session. Seconds are never
  converted.
- `vlm_unanswered`, `vlm_failed`, `empty_vlm_answer`: what happened to a VLM request.

## Rules retrieval keeps

- **Sessions:** times are never compared across sessions. With no `session_id`, every session is searched and
  kept apart. A reference that matches in several sessions is `ambiguous`.
- **Capture time:** state at `at` uses only evidence dated at or before `at`. A delayed VLM answer counts at the
  capture time of the frame it describes, not when it arrived. Within a session, evidence is ordered by capture
  time.
- **Time units:** structured times are in the session basis. Parsed seconds apply to `video_t_s` sessions only.
  A time after the session end is evaluated at the session end and flagged.
- **Identity:** retrieval never merges or splits objects. It reports Stage 2.3 identities, links and ambiguity.
- **Locations:** never invented. `unknown` stays unknown. Free text is matched as text (whole words), never
  turned into an anchor.
- **Movement:** only `object_moved` events. Camera gaps, disappearances and differing claims are never treated
  as movement.
- **Duplicates:** re-sent events (`EVENT_DUPLICATE_OF`) are left out unless `include_duplicates=True`.
- **Ambiguity:** candidates are ranked by attribute hits (VLM text), then class tier (`label` < `class_history`
  < `vlm_class`), then the latest detection. Several candidates tied for best give `ambiguous`. Ranking is
  ordering only; there are no scores.

## Stage 2.4 integration (location and spatial reasoning)

Stage 2.4 is owned by the Person B lead. Retrieval reuses it and reimplements none of it.

- **Location status:** `_location_evidence()` calls `memory.spatial.location_at(graph, object, at)`. It keeps
  that function's status, stale reasons, conflicts and the split between latest anchored and latest described
  claims, and adds cited `EvidenceRef`s for every claim.
- **Relations:** `_relation_evidence()` reads the graph's `SpatialRelationNode`s (built by
  `memory.spatial.resolve_spatial`) for the object's track instances. It limits their evidence to `at` and cites
  it.
- **Places:** a `PlaceNode` appears in `subgraph_nodes` when a cited claim names an anchor and the spatial layer
  exists.
- **Building:** `Retriever.from_memory` accepts `build_spatial_memory(...)` (relations included) as well as
  `build_memory(...)` (no relations, same location statuses).
- **Real handoff:**
  - There are no anchors, so `same_place` and absolute places never occur.
  - The 15 `co_visible` relations are reported with their caveat.
  - Locations are `vlm_text_only`, and "stale" after a reported disappearance.
- **Still text-based:** `objects_at_location` matches place words in claim text and anchor ids. There is no
  place-name ↔ anchor mapping yet (for example "the desk" finding `loc_desk_1`); Stage 2.4 does not define
  one either.

## Performance

The index is rebuilt for every call and `object_state` scans the session. This was measured on Person A's
handoff `run-20261205-testvideo-02` (490 nodes and 483 edges with the object layer), laptop CPU (AMD Ryzen AI 7
350), 2026-12-06, as the median of 5 runs per question:

| Question | Median |
| --- | --- |
| "what disappeared?" | 3.3 ms |
| "where is my laptop?" | 6.8 ms |
| "where is the book" | 18.7 ms |
| "what is on the wooden table?" | 24.2 ms |
| "how many notebooks have you seen?" | 29.4 ms |
| "what happened to the black bottle" | 31.1 ms |
| "what was visible at 12 seconds?" | 64.9 ms (one `object_state` per object) |

That is fine for batch use. Stage 5 (live) may need a cached, incrementally updated index.

## Limitations

- The parser is English-only and pattern-based. It ignores number words ("twelve seconds") and some phrasings,
  and has no fuzzy or stem matching ("shelf" does not match "shelving").
- Attribute matching uses VLM free text only (colours or materials named by the VLM), as whole words. It is
  uncalibrated and flagged.
- `objects_at_location` matches place words in claim text and anchor ids. There is no place-name ↔ anchor
  mapping (Stage 2.4 does not define one).
- No geometry: neither Stage 2.4 nor retrieval derives distance, direction or "next to" from boxes.
- `expected_object_missing` and `object_moved` are retrieved as events. Person A does not emit them yet.
- No cross-session identity and no wall-clock questions ("this morning"): sessions keep independent clocks.
- `visible_at` inherits Stage 2.3's meaning of `visible`: detected in the latest frame that reported anything.
