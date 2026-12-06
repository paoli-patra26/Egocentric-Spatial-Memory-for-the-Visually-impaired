# Evidence-grounded QA (Stage 4)

`memory/qa.py` answers a user's question from the memory graph. Each factual statement in an answer comes
with its own evidence. It is deterministic: no language model, no network, no randomness. Retrieval is done
only by Stage 3 (`Retriever.retrieve`). QA writes nothing to the graph.

```
question -> interpret() -> QuestionFrame -> Stage 3 Retriever.retrieve() -> RetrievalResult(s)
         -> claim builders -> Answer (claims + caveats + clarification) -> validate_answer()
```

## Using it

```python
from memory.ingest import ingest_file
from memory.spatial import build_spatial_memory   # or memory.objects.build_memory (no spatial relations)
from memory.qa import QAEngine

qa = QAEngine.from_memory(build_spatial_memory(ingest_file("runs/<session_id>/messages.jsonl")))
ans = qa.answer("where did I last see my purple book?")

ans.status         # answered / qualified / partial / no_record / insufficient_evidence / ambiguous /
                   # needs_clarification / unsupported / error
ans.text           # the spoken answer: claim sentences, then caveat sentences, then the clarification question
ans.claims         # Claim per statement: text, kind, evidence (EvidenceRefs), subjects, times, detail
ans.caveats        # Caveat per qualification (code, fixed text, subjects)
ans.clarification  # the question to ask back, or None
ans.citations()    # per claim: the msg_ids, nodes and capture times behind it
ans.to_dict()      # deterministic, JSON-ready
```

```
python -m memory.qa runs/<session_id>/messages.jsonl "where is my laptop?" [--session ID] [--json]
```

## Question types (`QA_CATEGORIES`)

| category | example | Stage 3 queries |
|---|---|---|
| `object_location` | where is my book? / where did I last see my keys? / is my laptop still there? | `where_is` |
| `last_seen_time`, `first_seen_time` | when did I last (first) see the bottle? | `last_seen` / `first_seen` |
| `object_history` | where was the book earlier? / what do you know about my laptop? | `object_history` |
| `location_change` | has my laptop moved? / is the cup in the same place as before? | `movement` |
| `object_at_place` | was my book on the table? | `where_is` (claims checked for the place word) |
| `object_relation` | what was next to the laptop? / was my cup near the laptop? / where was X relative to Y? | `where_is` per object, `objects_at_location` |
| `temporal_order` | did I see the bottle before or after the laptop? | `where_is` per object |
| `scene_at_place` | what was on the desk? | `objects_at_location` |
| `scene_at_time` | what was visible at 12 seconds? | `visible_at` |
| `events` | what disappeared? | `events` |
| `inventory` | how many books have you seen? | `list_objects` |
| `needs_clarification` | where is my blue thing? / where did I put it? | none |
| `unsupported` | where was my laptop when I entered the room? / tell me a joke | none |

`interpret()` reuses Stage 3's `parse_question` to find object classes, descriptive words, times and event words.
On top of that it decides the category. It also finds a second object or a place after a relation word ("next
to the laptop", "on the table"), and it detects before/after comparisons, vague references and references memory
cannot know about: walking into a room, or clock times such as "3:15". The result is a frozen, validated
`QuestionFrame` that holds the `RetrievalQuery` objects to run. Words naming classes that exist in the graph
are recognised as objects. QA reads only the graph's class names, never facts from it.

## Grounding

- Every `Claim` cites `EvidenceRef`s taken unchanged from the `RetrievalResult` it names: msg_id, graph node,
  capture time, time basis, provenance, frame and image. Claim kinds are `observed` (detector),
  `vlm_reported`, `perception_reported` (events and perception location claims), `inferred` (`same_place`),
  `derived` (QA's comparison of the cited evidence, for example an order, a matching place word or "these
  locations differ") and `no_record`.
- A `no_record` claim cites no evidence. Instead it rests on an explicit absence flag of its result
  (`absence_not_proof`, `location_unknown` or `no_movement_evidence`). When the flag is `absence_not_proof`, the
  "not having a record does not mean it is not there" caveat must be present.
- `validate_answer()` checks every answer before it is returned:
  - each cited reference is in that result's `evidence()`;
  - every claim other than `no_record` has evidence;
  - the claim kind matches the evidence provenance;
  - every time the text states is a time of the claim's own evidence;
  - every subject was returned by retrieval;
  - a claim never mixes sessions;
  - caveat texts are the fixed ones;
  - the answer text is exactly the claims, caveats and clarification.

  If anything fails, the answer is replaced by status `error` with no claims (fail closed). A retrieval error or
  an invalid query also gives `error`, never a guess.

## Wording rules

- **Last observed, not current.** "I last saw your book at 24.7 s into the recording", followed by the caveat
  `last_observed_not_current`. QA never says that something "is now" anywhere.
- **Times.** Capture times appear as recorded: "N s into the recording" (`video_t_s`) or "monotonic capture
  time N ns". A wall-clock time ("camera clock ...") is shown only when the cited evidence carries
  `t_capture_wall`, never from the send time. Two sessions are never compared: a before/after question across
  sessions gets `multiple_sessions` and no comparison.
- **Disappearance.** A reported disappearance is "perception reported that it left the camera view", with the
  caveat that this is not proof it was taken away. A disappearance is never reported as removal.
- **Movement.** Something "moved" only when an `object_moved` event is cited. Different recorded locations
  give "these recorded locations differ, but no movement was reported, so I cannot confirm that it moved".
- **Same frame, not near.** `co_visible` is worded as "seen in the same camera frame N time(s)" with the
  caveat `co_visible_not_proximity`. `same_place` is "memory infers ... at the same place", with the caveat
  `same_place_inferred`. A VLM location text that mentions the reference object is cited only when that word
  names exactly one recorded object: "another book" could be any book. Distances and directions are never
  invented (`no_geometry`).
- **Identity.** Several matching objects are described as candidates (track, last sighting, VLM
  description), followed by "Which one do you mean?". QA never picks one. `possibly_same_as` and
  `identity_ambiguous` are said to be unconfirmed.
- **Confidence.** No thresholds are applied. Detector scores are passed through in each claim's `detail`.
  Weak evidence is named instead: `single_detection`, `vlm_only_class`, `matched_on_vlm_description`,
  `conflicting_class`, VLM-only or stale locations, camera gaps and conflicting location reports.
- **No conversation state.** "it", "this", "my thing" and "my blue thing" get a clarification question. QA
  never guesses the object.

## Tests

`memory/tests/test_qa.py` covers:

- interpretation of every category, including vague and unsupported questions, and frame validation;
- Stage 3 integration (a spy retriever, retrieval errors, invalid queries, with and without the spatial layer,
  read-only, deterministic);
- answers for every category;
- temporal and spatial rules;
- uncertainty;
- validation against fabricated evidence, times, kinds, subjects, absence claims and text, plus the engine
  failing closed;
- the command line;
- a read-only run on the real handoff.

Every answer in the tests is checked by `grounded()`, which re-checks the wording rules above.

## Limitations

- The question parser is rule-based English. Paraphrases outside its patterns are `unsupported` or get a
  clarification question. They are never answered wrongly on a guess.
- A place word ("table") is matched against the recorded location text and anchor ids. No place-name to
  anchor mapping exists.
- No geometry: "relative to", "left of" and distances get the evidence that exists (same-frame sightings, VLM
  text) plus `no_geometry`.
- One question per call; no follow-up context.
- Answers cover one recording at a time for comparisons; other questions list each session's evidence
  separately.
