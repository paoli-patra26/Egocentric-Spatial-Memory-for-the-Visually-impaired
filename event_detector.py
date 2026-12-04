import os
import time
from datetime import datetime
import cv2

import memory_db
from memory_db import create_database, save_observation
from graph_memory import (
    mark_missing_objects_at_location,
    record_movement_event,
    record_person_attributes,
    record_person_sighting,
)
from vlm_to_memory import IMAGE_PATH, analyze_image

# Default configurable event-trigger and settling parameters.
DEFAULT_CHANGE_THRESHOLD = 15.0     # Mean grayscale diff to detect motion start
DEFAULT_SETTLE_THRESHOLD = 5.0      # Max consecutive-frame diff to consider scene stable
DEFAULT_SETTLE_SECONDS = 1.5        # Required stable duration after motion before capture
DEFAULT_COOLDOWN_SECONDS = 2.0      # Minimum time between completed triggers
DEFAULT_MAX_MOTION_SECONDS = None   # Optional max continuous motion duration before fallback sample
DEFAULT_MIN_SAMPLE_DIFF = 12.0      # Minimum grayscale diff from last trigger to avoid near-duplicate fallback samples
DEFAULT_MONITORED_LOCATION = "on the table"


def _now_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def preprocess_frame(frame, size=(320, 240)):
    """Convert a BGR frame (or existing 2D grayscale array) to a small grayscale image."""
    if frame is None:
        raise ValueError("Frame cannot be None.")
    if len(frame.shape) == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame
    if (gray.shape[1], gray.shape[0]) != size:
        return cv2.resize(gray, size)
    return gray.copy()


class EventTriggerStateMachine:
    """
    Two-state event detector (MONITORING -> MOTION_ACTIVE -> settled trigger).
    Separates scene motion onset from post-motion scene settling so the VLM is
    never called on every frame or mid-movement.
    Supports optional bounded continuous-motion fallback sampling (`max_motion_seconds`)
    and near-duplicate frame suppression (`min_sample_diff`), clearly labelling
    fallback triggers as `continuous_motion_fallback` rather than `motion_settled`.
    """

    def __init__(
        self,
        change_threshold=DEFAULT_CHANGE_THRESHOLD,
        settle_threshold=DEFAULT_SETTLE_THRESHOLD,
        settle_seconds=DEFAULT_SETTLE_SECONDS,
        cooldown_seconds=DEFAULT_COOLDOWN_SECONDS,
        max_motion_seconds=DEFAULT_MAX_MOTION_SECONDS,
        min_sample_diff=DEFAULT_MIN_SAMPLE_DIFF,
    ):
        self.change_threshold = float(change_threshold)
        self.settle_threshold = float(settle_threshold)
        self.settle_seconds = float(settle_seconds)
        self.cooldown_seconds = float(cooldown_seconds)
        self.max_motion_seconds = (
            float(max_motion_seconds) if max_motion_seconds is not None else None
        )
        self.min_sample_diff = float(min_sample_diff)

        self.state = "MONITORING"
        self.prev_small = None
        self.baseline_small = None
        self.last_triggered_small = None
        self.motion_start_time = None
        self.settled_since = None
        self.peak_change_score = 0.0
        self.last_trigger_time = None

    def update(self, frame, current_time=None, manual_trigger=False):
        """
        Process one frame and return a decision dictionary:
          {
            "should_trigger": bool,
            "trigger_reason": str or None,
            "state": str,
            "step_change_score": float,
            "baseline_change_score": float,
            "peak_change_score": float,
          }
        """
        now = float(current_time) if current_time is not None else time.time()
        small = preprocess_frame(frame)

        if self.prev_small is None:
            self.prev_small = small
            self.baseline_small = small.copy()
            if manual_trigger:
                self.last_trigger_time = now
                return {
                    "should_trigger": True,
                    "trigger_reason": "manual_one_shot",
                    "state": self.state,
                    "step_change_score": 0.0,
                    "baseline_change_score": 0.0,
                    "peak_change_score": 0.0,
                }
            return {
                "should_trigger": False,
                "trigger_reason": None,
                "state": self.state,
                "step_change_score": 0.0,
                "baseline_change_score": 0.0,
                "peak_change_score": 0.0,
            }

        step_diff = float(cv2.absdiff(self.prev_small, small).mean())
        base_diff = float(cv2.absdiff(self.baseline_small, small).mean())
        self.prev_small = small

        # Manual one-shot trigger always fires immediately and resets baseline.
        if manual_trigger:
            self.state = "MONITORING"
            self.baseline_small = small.copy()
            self.motion_start_time = None
            self.settled_since = None
            self.peak_change_score = step_diff
            self.last_trigger_time = now
            return {
                "should_trigger": True,
                "trigger_reason": "manual_one_shot",
                "state": self.state,
                "step_change_score": step_diff,
                "baseline_change_score": base_diff,
                "peak_change_score": step_diff,
            }

        in_cooldown = (
            self.last_trigger_time is not None
            and (now - self.last_trigger_time) < self.cooldown_seconds
        )

        if self.state == "MONITORING":
            effective_change = max(step_diff, base_diff)
            if not in_cooldown and effective_change >= self.change_threshold:
                self.state = "MOTION_ACTIVE"
                self.motion_start_time = now
                self.settled_since = None
                self.peak_change_score = effective_change
                print(
                    f"[EVENT] Motion started at {now:.2f}s | "
                    f"change_score={effective_change:.2f} "
                    f"(threshold={self.change_threshold:.2f})"
                )
            elif step_diff <= self.settle_threshold:
                # Gently refresh baseline during calm periods to avoid false triggers
                # from gradual ambient lighting drift.
                self.baseline_small = small.copy()

            return {
                "should_trigger": False,
                "trigger_reason": None,
                "state": self.state,
                "step_change_score": step_diff,
                "baseline_change_score": base_diff,
                "peak_change_score": self.peak_change_score,
            }

        # State == "MOTION_ACTIVE": wait for the scene to settle.
        self.peak_change_score = max(self.peak_change_score, step_diff, base_diff)

        if step_diff > self.settle_threshold:
            # Scene is still changing; reset settle timer.
            self.settled_since = None
            if (
                self.max_motion_seconds is not None
                and self.motion_start_time is not None
                and (now - self.motion_start_time) >= self.max_motion_seconds
                and not in_cooldown
            ):
                diff_from_last = (
                    float(cv2.absdiff(self.last_triggered_small, small).mean())
                    if self.last_triggered_small is not None
                    else base_diff
                )
                if diff_from_last >= self.min_sample_diff:
                    peak_score = self.peak_change_score
                    self.baseline_small = small.copy()
                    self.last_triggered_small = small.copy()
                    self.motion_start_time = now
                    self.settled_since = None
                    self.peak_change_score = step_diff
                    self.last_trigger_time = now
                    return {
                        "should_trigger": True,
                        "trigger_reason": "continuous_motion_fallback",
                        "state": self.state,
                        "step_change_score": step_diff,
                        "baseline_change_score": base_diff,
                        "peak_change_score": peak_score,
                    }
            return {
                "should_trigger": False,
                "trigger_reason": None,
                "state": self.state,
                "step_change_score": step_diff,
                "baseline_change_score": base_diff,
                "peak_change_score": self.peak_change_score,
            }

        if self.settled_since is None:
            self.settled_since = now

        settled_duration = now - self.settled_since
        if settled_duration >= self.settle_seconds:
            peak_score = self.peak_change_score
            self.state = "MONITORING"
            self.baseline_small = small.copy()
            self.last_triggered_small = small.copy()
            self.motion_start_time = None
            self.settled_since = None
            self.peak_change_score = 0.0
            self.last_trigger_time = now
            return {
                "should_trigger": True,
                "trigger_reason": "motion_settled",
                "state": self.state,
                "step_change_score": step_diff,
                "baseline_change_score": base_diff,
                "peak_change_score": peak_score,
            }

        return {
            "should_trigger": False,
            "trigger_reason": None,
            "state": self.state,
            "step_change_score": step_diff,
            "baseline_change_score": base_diff,
            "peak_change_score": self.peak_change_score,
        }


class EventMemoryPipeline:
    """
    Coordinates event-triggered snapshot analysis, dual-write persistence
    (flat table + graph), and cautious disappearance checks when monitored
    scene continuity is established.
    """

    def __init__(
        self,
        db_path=None,
        monitored_location=DEFAULT_MONITORED_LOCATION,
        scene_continuity=True,
        snapshot_path=IMAGE_PATH,
        analyze_fn=analyze_image,
        confidence=0.5,
        evidence_type="vlm_image",
    ):
        self.db_path = db_path or memory_db.DB_NAME
        self.monitored_location = (
            monitored_location.strip()
            if isinstance(monitored_location, str) and monitored_location.strip()
            else None
        )
        self.scene_continuity = bool(scene_continuity and self.monitored_location)
        self.snapshot_path = snapshot_path
        self.analyze_fn = analyze_fn
        self.confidence = confidence
        self.evidence_type = evidence_type

        # Track locations for which a valid baseline snapshot has already been recorded.
        self.established_locations = set()
        self.vlm_call_count = 0

    def process_triggered_snapshot(
        self,
        frame=None,
        trigger_reason="motion_settled",
        change_score=0.0,
        timestamp=None,
    ):
        """
        Save the settled snapshot frame (if provided), call the VLM once, save valid
        observations to SQLite + graph, and cautiously check for missing objects if
        scene continuity and a prior baseline exist for the monitored location.
        """
        event_time = timestamp or _now_iso()
        print(
            f"\n[TRIGGER] {event_time} | reason={trigger_reason} | "
            f"change_score={change_score:.2f}"
        )

        create_database(db_path=self.db_path)

        if frame is not None and self.snapshot_path:
            try:
                saved = cv2.imwrite(self.snapshot_path, frame)
                if not saved:
                    print(f"[ERROR] Failed to write snapshot image to {self.snapshot_path}.")
                    return {
                        "status": "image_save_error",
                        "trigger_reason": trigger_reason,
                        "vlm_called": False,
                        "vlm_duration": 0.0,
                        "saved_count": 0,
                        "missing_events": [],
                        "disappearance_checked": False,
                    }
            except Exception as error:
                print(f"[ERROR] Exception saving snapshot image: {error}")
                return {
                    "status": "image_save_error",
                    "trigger_reason": trigger_reason,
                    "vlm_called": False,
                    "vlm_duration": 0.0,
                    "saved_count": 0,
                    "missing_events": [],
                    "disappearance_checked": False,
                }

        t0 = time.perf_counter()
        self.vlm_call_count += 1
        try:
            result = self.analyze_fn(self.snapshot_path)
            vlm_duration = time.perf_counter() - t0
        except Exception as error:
            vlm_duration = time.perf_counter() - t0
            print(
                f"[VLM ERROR] Analysis failed after {vlm_duration:.2f}s: {error}. "
                "Skipping database writes and disappearance checks."
            )
            return {
                "status": "vlm_error",
                "error": str(error),
                "trigger_reason": trigger_reason,
                "vlm_called": True,
                "vlm_duration": vlm_duration,
                "saved_count": 0,
                "missing_events": [],
                "disappearance_checked": False,
            }

        if not isinstance(result, dict) or not isinstance(result.get("observations"), list):
            print(
                f"[VLM ERROR] Malformed VLM result structure after {vlm_duration:.2f}s. "
                "Skipping database writes and disappearance checks."
            )
            return {
                "status": "vlm_error",
                "trigger_reason": trigger_reason,
                "vlm_called": True,
                "vlm_duration": vlm_duration,
                "saved_count": 0,
                "missing_events": [],
                "disappearance_checked": False,
            }

        observations = result["observations"]
        targeted_checks = result.get("targeted_checks") or []
        worn_items = result.get("worn_items") or []
        save_errors = []
        print(
            f"[VLM] Completed in {vlm_duration:.2f}s | "
            f"validated_observations={len(observations)}"
        )

        sightings = result.get("person_sightings")  # None when no tracker identities exist
        for ps in sightings or []:
            try:
                record_person_sighting(ps["person"], timestamp=event_time, status=ps.get("status"),
                                       possibly_same_as=ps.get("possibly_same_as"),
                                       track_ids=ps.get("tracks", ()), db_path=self.db_path)
            except Exception as error:
                save_errors.append(f"person sighting: {error!r}")
                print(f"[SAVE ERROR] Could not record person sighting: {error!r}")
        if worn_items:
            try:
                if sightings is None:
                    record_person_attributes(worn_items, timestamp=event_time, db_path=self.db_path)
                elif result.get("worn_person"):
                    record_person_attributes(worn_items, timestamp=event_time, db_path=self.db_path,
                                             person_key=result["worn_person"])
                else:
                    print("[PERSON] Clothing seen but not attributed: no single identified person in this frame.")
            except Exception as error:
                save_errors.append(f"person attributes: {error!r}")
                print(f"[SAVE ERROR] Could not record person attributes: {error!r}")

        if not observations and not targeted_checks:
            print(
                "[VLM] Empty observation list returned; nothing saved and "
                "no objects marked missing."
            )
            return {
                "status": "empty_observations",
                "trigger_reason": trigger_reason,
                "vlm_called": True,
                "vlm_duration": vlm_duration,
                "saved_count": 0,
                "missing_events": [],
                "disappearance_checked": False,
                "save_errors": save_errors,
            }

        # Save each validated observation through save_observation (updates flat table + graph).
        saved_ids = []
        for item in observations:
            if not isinstance(item, dict):
                continue
            name = (item.get("object_name") or "").strip()
            location = (item.get("location") or "").strip()
            description = (item.get("description") or "").strip()
            item_evidence = (item.get("evidence_type") or self.evidence_type).strip()
            if not name or not location:
                continue

            item_conf = item.get("confidence")
            try:
                rec_id = save_observation(
                    object_name=name,
                    location=location,
                    description=description,
                    confidence=float(item_conf) if isinstance(item_conf, (int, float)) else self.confidence,
                    evidence_type=item_evidence,
                    db_path=self.db_path,
                    observed_at=event_time,
                    movement_corroborated=bool(item.get("movement_corroborated")),
                )
                saved_ids.append(rec_id)
            except Exception as error:
                save_errors.append(f"observation '{name}': {error!r}")
                print(f"[SAVE ERROR] Could not save observation for '{name}': {error!r}")

        carried_events = []
        for check in targeted_checks:
            ver = check.get("verification") if isinstance(check, dict) else None
            if not isinstance(ver, dict) or not ver.get("valid"):
                continue
            if ver.get("state") in ("removed_with_person", "suspected_removed"):
                # VLM: not visible now; tracker: it left together with a person while the scene
                # stayed in view. Destination unknown; the event is placed at the tracker time.
                obj_name = ver.get("object_name") or check.get("object_name")
                try:
                    evt_id = record_movement_event(
                        object_name=obj_name,
                        description=(
                            f"Picked up and taken out of view; destination unknown. {ver.get('evidence')}"
                            if ver.get("state") == "removed_with_person" else
                            f"Suspected: may have been taken out of view; destination unknown. {ver.get('evidence')}"),
                        timestamp=ver.get("event_timestamp") or event_time,
                        confidence=self.confidence if ver.get("state") == "removed_with_person" else 0.35,
                        evidence_type=("tracker_removed_with_person" if ver.get("state") == "removed_with_person"
                                       else "tracker_suspected_removed"),
                        db_path=self.db_path,
                    )
                    if evt_id is not None:
                        carried_events.append({"object_name": obj_name, "event_id": evt_id, "location": None})
                        print(f"[MOVED, DESTINATION UNKNOWN] '{obj_name}' -> movement event {evt_id}.")
                except Exception as error:
                    save_errors.append(f"movement '{obj_name}': {error!r}")
                    print(f"[SAVE ERROR] Could not record movement for '{obj_name}': {error!r}")
                continue
            if ver.get("visible") is True and ver.get("state") == "held/carried":
                obj_name = ver.get("object_name") or check.get("object_name")
                try:
                    evt_id = record_movement_event(
                        object_name=obj_name,
                        description=(
                            f"Object observed being held/carried ({ver.get('location')}: "
                            f"{ver.get('evidence')})"
                        ),
                        timestamp=event_time,
                        confidence=self.confidence,
                        evidence_type="vlm_targeted_verification",
                        db_path=self.db_path,
                    )
                    if evt_id is None:
                        print(f"[CARRIED IGNORED] '{obj_name}' carried but never seen at rest; no known previous location.")
                        continue
                    carried_events.append({
                        "object_name": obj_name,
                        "event_id": evt_id,
                        "location": ver.get("location"),
                    })
                    print(
                        f"[CARRIED MOVEMENT] '{obj_name}' observed in state=held/carried "
                        f"-> recorded movement event {evt_id}."
                    )
                except Exception as error:
                    save_errors.append(f"movement '{obj_name}': {error!r}")
                    print(f"[SAVE ERROR] Could not record movement for '{obj_name}': {error!r}")

        # Cautious disappearance check:
        # Run ONLY if (1) monitored location & scene continuity are established,
        # (2) a prior valid baseline snapshot exists for that monitored location,
        # and (3) the current valid snapshot has usable observations for that location.
        missing_events = []
        disappearance_checked = False

        if not self.scene_continuity or not self.monitored_location:
            print(
                "[DISAPPEARANCE SKIPPED] Scene/location continuity not established; "
                "new observations recorded without making disappearance claims."
            )
        else:
            monitored_key = self.monitored_location.strip().lower()
            usable_at_monitored = [
                obs for obs in observations
                if isinstance(obs, dict)
                and (obs.get("object_name") or "").strip()
                and (obs.get("location") or "").strip().lower() == monitored_key
            ]

            if not usable_at_monitored:
                print(
                    f"[DISAPPEARANCE SKIPPED] Snapshot contained no observations at "
                    f"monitored location '{self.monitored_location}'; skipping disappearance check."
                )
            elif monitored_key not in self.established_locations:
                self.established_locations.add(monitored_key)
                print(
                    f"[BASELINE ESTABLISHED] Recorded initial valid snapshot for "
                    f"monitored location '{self.monitored_location}'."
                )
            else:
                disappearance_checked = True
                missing_events = mark_missing_objects_at_location(
                    location=self.monitored_location,
                    observed_objects=usable_at_monitored,
                    snapshot_valid=True,
                    timestamp=event_time,
                    db_path=self.db_path,
                )
                if missing_events:
                    for evt in missing_events:
                        print(
                            f"[SUSPECTED MOVEMENT] '{evt['object_name']}' not visible at "
                            f"'{self.monitored_location}' -> created {evt['event_id']} "
                            "(destination unknown/unconfirmed)."
                        )
                else:
                    print(
                        f"[DISAPPEARANCE CHECK] All previously observed objects at "
                        f"'{self.monitored_location}' remain accounted for."
                    )

        return {
            "status": "ok",
            "trigger_reason": trigger_reason,
            "vlm_called": True,
            "vlm_duration": vlm_duration,
            "saved_count": len(saved_ids),
            "saved_record_ids": saved_ids,
            "carried_events": carried_events,
            "targeted_checks": targeted_checks,
            "missing_events": missing_events,
            "disappearance_checked": disappearance_checked,
            "save_errors": save_errors,
        }


def run_event_detector(
    camera_source=0,
    db_path=None,
    monitored_location=DEFAULT_MONITORED_LOCATION,
    scene_continuity=True,
    change_threshold=DEFAULT_CHANGE_THRESHOLD,
    settle_threshold=DEFAULT_SETTLE_THRESHOLD,
    settle_seconds=DEFAULT_SETTLE_SECONDS,
    cooldown_seconds=DEFAULT_COOLDOWN_SECONDS,
    show_window=True,
):
    """
    Run the live webcam event-triggered spatial memory loop.
    Keys:
      - 'c': manual one-shot snapshot & VLM analysis
      - 'q': quit
    """
    print("=== Event-Triggered Egocentric Spatial Memory ===")
    print(
        f"Config | change_threshold={change_threshold}, "
        f"settle_threshold={settle_threshold}, "
        f"settle_seconds={settle_seconds}s, "
        f"cooldown_seconds={cooldown_seconds}s, "
        f"monitored_location={monitored_location!r}, "
        f"scene_continuity={scene_continuity}"
    )

    cap = cv2.VideoCapture(camera_source)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    detector = EventTriggerStateMachine(
        change_threshold=change_threshold,
        settle_threshold=settle_threshold,
        settle_seconds=settle_seconds,
        cooldown_seconds=cooldown_seconds,
    )
    pipeline = EventMemoryPipeline(
        db_path=db_path,
        monitored_location=monitored_location,
        scene_continuity=scene_continuity,
    )

    print("Event detector running. Press 'c' for manual snapshot, 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("Failed to read webcam frame.")
                break

            manual_requested = False
            if show_window:
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("c"):
                    manual_requested = True

            decision = detector.update(frame, manual_trigger=manual_requested)

            if show_window:
                status = (
                    "ANALYZING..."
                    if decision["should_trigger"]
                    else decision["state"]
                )
                color = (
                    (0, 0, 255)
                    if decision["state"] == "MOTION_ACTIVE" or decision["should_trigger"]
                    else (0, 255, 0)
                )
                display_frame = frame.copy()
                cv2.putText(
                    display_frame,
                    f"{status} | StepDiff: {decision['step_change_score']:.2f}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2,
                )
                cv2.imshow("Event Detector", display_frame)

            if decision["should_trigger"]:
                pipeline.process_triggered_snapshot(
                    frame=frame,
                    trigger_reason=decision["trigger_reason"],
                    change_score=decision["peak_change_score"],
                )

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        cap.release()
        if show_window:
            cv2.destroyAllWindows()
        print("Event detector stopped.")


if __name__ == "__main__":
    run_event_detector()
