"""Clock helpers for the V1 message contract (see shared/README.md).

now_ns() -> t_capture_mono_ns : time.monotonic_ns(); never jumps backwards. Use it for ordering
                                and age, but ONLY between messages with the same session_id —
                                monotonic clocks of different runs/devices are not comparable.
wall()   -> t_capture_wall / t_sent_wall : ISO 8601 UTC text. Use it for t_capture_wall only when
                                the frame really comes from a live camera at this moment; never
                                invent a capture wall time for prerecorded video (use video_t_s).
"""
import time
from datetime import datetime, timezone


def now_ns() -> int:
    """Monotonic time in nanoseconds. Stamp a frame the moment it arrives."""
    return time.monotonic_ns()


def wall() -> str:
    """Current wall-clock time as ISO 8601 UTC with milliseconds, e.g. 2026-12-04T18:06:12.402Z."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def ns_to_s(ns: int) -> float:
    return ns / 1e9


def age_s(t_mono_ns: int, now: int | None = None) -> float:
    """Seconds between a t_capture_mono_ns value and now (same session / same monotonic clock only)."""
    return ((now if now is not None else now_ns()) - t_mono_ns) / 1e9
