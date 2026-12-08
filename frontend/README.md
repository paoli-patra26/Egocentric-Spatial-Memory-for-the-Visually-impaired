# Frontend: Spatial Memory Assistant

A static web UI (HTML, CSS and plain JavaScript; no build step, no dependencies). It shows the workflow
camera/perception → observations → spatial memory → GraphRAG retrieval → evidence-grounded answer.

## Run

From the repository root:

```
python -m http.server 5173 --bind 127.0.0.1 --directory frontend
```

Open http://127.0.0.1:5173.

- **Demo mode** is used when no backend is set or the backend does not answer `POST /query`. The page then shows
  hand-written **sample data**, labelled "Demo mode — sample data" in the header and in a banner. Nothing in
  demo mode is live.
- **Connect a backend:** click **API** and enter its base URL, or open
  `http://127.0.0.1:5173/?api=http://127.0.0.1:8000`. The URL is remembered in localStorage. The backend must
  allow CORS from the page's origin.

## Backend contract this UI expects (proposed; nothing is implemented in the backend yet)

| Endpoint | Required | Response |
|---|---|---|
| `POST /query` with body `{"question": str, "session_id": str or null}` | yes | `memory.qa.Answer.to_dict()` unchanged, or `{"answer": <that>}` |
| `GET /status` | optional | `{camera_state, perception_state, session_id, observation_count, last_observation, snapshot_age_s, vlm: {state, pending}}` |
| `GET /observations?limit=50` | optional | `{"observations": [{msg_id, t, time_basis, class, track_id, provenance, event_type?, confidence?, location?: {text?, location_id?, relation?}}]}` |
| `GET /memory` | optional | `{"objects": [{object_key, label, location: {status, location_id?, text?}}], "relations": [{relation, status, a, b, support}]}` |

- An optional endpoint that returns 404 is shown as "not provided by the backend yet".
- In live mode the side panels refresh every 5 s.
- The answer panel reads these fields of `Answer.to_dict()`: `status`, `frame.category`, `claims[].text`,
  `claims[].kind`, `claims[].evidence[]` (`msg_id`, `t`, `time_basis`, `provenance`, `kind`, `node`,
  `detail.confidence`, `detail.capture_times.t_capture_wall`), `claims[].subjects`, `claims[].support_flags`,
  `caveats[]`, `clarification` and `problems`.

## Honesty rules in the UI

- **Last observed, not current:** the `last_observed_not_current` caveat is shown as a separate highlighted
  notice.
- **Kinds are labelled:** observed, VLM reported, perception reported, inferred and derived claims are labelled
  separately. A "no record" claim shows the absence flag it rests on, never proof of absence.
- **Scores:** a confidence is shown only when the evidence includes one.
- **Locations:** unknown locations are written as "location unknown".
- **Relations:** only relations returned by `/memory` are drawn. `co_visible` is labelled "same frame" (not
  "near"), and inferred relations are dashed.
