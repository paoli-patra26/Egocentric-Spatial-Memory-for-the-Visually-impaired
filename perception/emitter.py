"""Build, validate and write V1 contract messages.

Every message goes through the shared pydantic models (shared.schemas). An invalid message raises
pydantic.ValidationError and is never written, so the JSONL file only ever holds valid messages.

Time rules (confirmed decision 3):
  - prerecorded video: capture time is ONLY video_t_s = frame_index / fps;
    t_capture_wall and t_capture_mono_ns are left out (we do not know them, and never invent them);
  - t_sent_wall is stamped here, at the moment the message is actually written.
"""
import json
import os
import re
import threading
from datetime import datetime

from shared.clock import wall
from shared.schemas import SCHEMA_VERSION, parse_message, to_json

_PREFIX = {"observation": "obs", "event": "ev", "sensor_status": "st", "error": "err"}


def make_session_id(video_path, runs_dir, day=None):
    """'run-YYYYMMDD-<video stem>-NN', NN = next free number in runs_dir (the date is today's run date)."""
    day = day or datetime.now().strftime("%Y%m%d")
    stem = re.sub(r"[^a-z0-9]+", "", os.path.splitext(os.path.basename(video_path))[0].lower()) or "video"
    base = f"run-{day}-{stem}"
    n = 1
    while os.path.exists(os.path.join(runs_dir, f"{base}-{n:02d}")):
        n += 1
    return f"{base}-{n:02d}"


class JsonlSink:
    """Appends one JSON message per line and flushes, so a crash never leaves half a line behind."""

    def __init__(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path = path
        self._f = open(path, "a", encoding="utf-8", newline="\n")

    def write(self, line):
        self._f.write(line + "\n")
        self._f.flush()

    def close(self):
        if not self._f.closed:
            self._f.close()


class MemorySink:
    """Keeps lines in a list (tests)."""

    def __init__(self):
        self.lines = []

    def write(self, line):
        self.lines.append(line)

    def close(self):
        pass


class Emitter:
    """Creates contract messages for one session and writes them to a sink. Thread-safe (VLM worker)."""

    def __init__(self, session_id, sink, clock=wall):
        self.session_id = session_id
        self.sink = sink
        self._clock = clock
        self._lock = threading.Lock()
        self._counters = {k: 0 for k in _PREFIX}
        self.counts = {k: 0 for k in _PREFIX}

    def next_id(self, msg_type):
        """Reserve a msg_id now (e.g. an event id that a later VLM answer will reference)."""
        with self._lock:
            self._counters[msg_type] += 1
            return f"{_PREFIX[msg_type]}-{self._counters[msg_type]:06d}"

    def emit(self, msg_type, source, capture, msg_id=None, **fields):
        """
        Validate and write one message; returns the pydantic model.
        `capture` holds the capture time(s), e.g. {"video_t_s": 7.071}. Keys that are None are dropped.
        """
        capture = {k: v for k, v in (capture or {}).items() if v is not None}
        with self._lock:
            if msg_id is None:
                self._counters[msg_type] += 1
                msg_id = f"{_PREFIX[msg_type]}-{self._counters[msg_type]:06d}"
            data = {
                "schema_version": SCHEMA_VERSION,
                "msg_id": msg_id,
                "msg_type": msg_type,
                "session_id": self.session_id,
                "source": {"module": "perception", **source},
                **capture,
                "t_sent_wall": self._clock(),  # real send time, only for measuring delay
                **{k: v for k, v in fields.items() if v is not None},
            }
            msg = parse_message(data)  # raises pydantic.ValidationError -> nothing written
            self.sink.write(to_json(msg))
            self.counts[msg_type] += 1
            return msg

    def close(self):
        self.sink.close()


class DebugLog:
    """Local, non-contract JSONL log (e.g. VLM objects that could not be attached to a track)."""

    def __init__(self, path=None):
        self.path = path
        self.entries = []
        self._lock = threading.Lock()

    def write(self, kind, **data):
        entry = {"kind": kind, "t_wall": wall(), **data}
        with self._lock:
            self.entries.append(entry)
            if self.path:
                os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
                with open(self.path, "a", encoding="utf-8", newline="\n") as f:
                    f.write(json.dumps(entry, default=str) + "\n")
