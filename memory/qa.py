"""Stage 4: evidence-grounded question answering over the memory graph.

    question -> interpret() -> QuestionFrame -> Stage 3 Retriever.retrieve() -> RetrievalResult(s)
             -> claim builders -> Answer (claims, each with its own evidence) -> validate_answer()

    from memory.ingest import ingest_file
    from memory.spatial import build_spatial_memory
    from memory.qa import QAEngine

    qa = QAEngine.from_memory(build_spatial_memory(ingest_file("runs/<session>/messages.jsonl")))
    ans = qa.answer("where did I last see my book?")
    ans.status, ans.text, ans.claims, ans.caveats, ans.clarification
    ans.to_dict()        # deterministic, JSON-ready, with every claim's evidence

Design (deterministic: no model, no network)
- interpret(): Stage 3's parse_question() extracts classes, descriptive words, times and event words; this
  module adds only the QA-level reading: the question category (QA_CATEGORIES), a second object or a place
  after a relation word ("next to the laptop", "on the table"), before/after comparisons, location-change
  questions, vague references ("it", "my blue thing"), and references memory cannot know ("entering the
  room"). The result is a typed, validated QuestionFrame holding the Stage 3 RetrievalQuery objects to run.
- Retrieval is ONLY Stage 3 (Retriever.retrieve). QA never reads facts from the graph itself; it reads the
  graph's class names once, to recognise object words.
- An Answer is a list of Claims. Every Claim carries its own evidence: EvidenceRefs taken unchanged from the
  RetrievalResult it came from (msg_id, graph node, capture time, time basis, provenance, frame, image). A
  no_record Claim instead cites its RetrievalResult and an explicit absence flag of that result
  (NO_RECORD_FLAGS). The answer text is assembled ONLY from claim sentences, caveat sentences and the
  clarification question, and validate_answer() re-checks all of this; an answer that fails is replaced by an
  'error' answer with no claims (fail closed).
- Wording keeps the distinctions the memory keeps:
  * last observed is never "is now" (caveat last_observed_not_current);
  * a reported disappearance is "left the camera view", never "removed";
  * movement only from an object_moved event; different recorded locations are "differ", not "moved";
  * co_visible is "seen in the same camera frame", never "next to"; same_place is "inferred";
  * candidate identities (possibly_same_as, identity_ambiguous) are said to be unconfirmed;
  * VLM text is "described by the vision-language model", detector scores are reported as given;
  * no record is never "absent" (caveat absence_not_proof).
- Times are the session's capture times as recorded: "N s into the recording" (video_t_s), or the monotonic
  capture time in ns. A wall-clock time is shown only when the cited evidence itself carries t_capture_wall.
  Times from different sessions are never compared.
- No conversation state: "it", "this object" or "my thing" get a clarification question, never a guess.
- No confidence numbers are invented: detector scores are passed through in claim details; weak evidence is
  named (single detection, VLM-only class, VLM-text match, identity caveats).

Never imports torch, sqlite3, perception or the prototype modules; no file I/O except the command line.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, fields, replace
from types import MappingProxyType
from typing import Any, Mapping, Optional, Union

from memory.graph import MemoryGraph, SightingNode
from memory.objects import ObjectResult
from memory.retrieval import (
    QUERY_PHRASES, QUERY_WORDS, EvidenceRef, ObjectMatch, RetrievalError, RetrievalQuery, RetrievalResult,
    Retriever, parse_question,
)
from memory.spatial import SpatialResult

QA_CATEGORIES = (
    "object_location",     # where is X / where did I last see X / is X still there
    "last_seen_time",      # when did I last see X
    "first_seen_time",     # when did I first see X
    "object_history",      # where was X earlier / what do you know about X
    "location_change",     # has X moved / did its position change / same place as before
    "object_at_place",     # was X on the table
    "object_relation",     # what was next to X / was X near Y / where was X relative to Y
    "temporal_order",      # did I see X before or after Y
    "scene_at_place",      # what was on the desk / what objects were near the door
    "scene_at_time",       # what was visible at 12 s
    "events",              # what disappeared / what happened
    "inventory",           # how many books / what objects have you seen
    "needs_clarification", # the target cannot be identified ("it", "my thing")
    "unsupported",         # not answerable from this memory
)
TARGET_CATEGORIES = frozenset({"object_location", "last_seen_time", "first_seen_time", "object_history",
                               "location_change", "object_at_place", "temporal_order"})
TEMPORAL_MODES = ("last_known", "current", "at_time", "window", "history", "sequence", "none")
ANSWER_STATUSES = (
    "answered",              # claims, no caveats
    "qualified",             # claims with caveats
    "partial",               # some targets answered, others have no record or are ambiguous
    "no_record",             # nothing in memory matches (never "absent")
    "insufficient_evidence", # the target is known but the evidence asked for is not recorded
    "ambiguous",             # several objects match; clarification asked, candidates described
    "needs_clarification",   # the target cannot be identified from the question
    "unsupported",           # the question needs information memory does not record
    "error",                 # retrieval failed or the answer failed validation (no claims)
)
CLAIM_KINDS = (
    "observed",             # detector/tracker detections (provenance observed), incl. co_visible frames
    "vlm_reported",         # the vision-language model's text or classes (uncalibrated)
    "perception_reported",  # perception's event engine or a detector-geometry/manual location claim
    "inferred",             # memory's inference (same_place)
    "derived",              # QA's comparison of the cited evidence (order, matching a place word, differing)
    "no_record",            # nothing recorded; cites a retrieval result and its absence flag
)
# flags of a RetrievalResult that can support a no_record claim
NO_RECORD_FLAGS = frozenset({"absence_not_proof", "location_unknown", "no_movement_evidence"})

# caveat code -> sentence (retrieval flags that matter to a listener, plus QA's own)
CAVEAT_TEXT = MappingProxyType({
    "last_observed_not_current": "This is the last recorded observation, not confirmation of where it is now.",
    "absence_not_proof": "Not having a record does not mean it is not there; the camera can miss objects.",
    "reported_disappeared": "Leaving the camera view is not proof that it was taken away.",
    "possibly_carried": "Being carried out of view is perception's estimate, not proof that it was taken away.",
    "unobserved": "Later camera frames did not show it, so it may simply have been out of view.",
    "location_vlm_text_only": "The location is the vision-language model's description, not a measured "
                              "position.",
    "location_claim_stale": "It was seen again, reported gone, or the camera was interrupted after that location "
                            "was recorded, so it may no longer be there.",
    "location_conflict": "The location reports for that moment disagree, so I cannot say which is right.",
    "conflicting_location_claims": "Its recorded places differ over time; that alone does not confirm it moved.",
    "co_visible_not_proximity": "Being in the same camera frame does not mean the objects were next to each "
                                "other.",
    "same_place_inferred": "'Same place' is inferred from location reports, not directly observed.",
    "identity_ambiguous": "The tracker may have mixed this object up with another one.",
    "possibly_same_as": "Another record may be the same physical object; that is not confirmed.",
    "conflicting_class": "It was not always recognised as the same kind of object.",
    "matched_on_vlm_description": "I matched your description using the vision-language model's wording, which "
                                  "can be wrong.",
    "vlm_only_class": "Only the vision-language model named it that; the detector recorded it differently.",
    "single_detection": "It was detected only once, so this observation is weak.",
    "camera_gap_since_last_seen": "The camera was interrupted after the last sighting, so something may have been "
                                  "missed.",
    "in_camera_gap": "The camera was not recording at that time.",
    "no_movement_evidence": "No movement was reported; that does not confirm it stayed in place.",
    "location_claims_differ": "Different recorded locations alone do not confirm that it moved.",
    "as_of_session_end": "'Now' here means the end of the recording.",
    "at_after_session_end": "That time is after the end of the recording, so I used the end of the recording.",
    "visible_means_latest_frame": "'Visible' means seen in the latest camera frame that reported anything.",
    "latest_frame": "'Visible' means seen in the latest camera frame at or before that time.",
    "count_is_memory_objects": "Counts are of recorded objects; one physical object can be recorded more than "
                               "once.",
    "multiple_sessions": "These come from different recordings, whose times cannot be compared.",
    "time_reference_unsupported": "That recording uses a camera clock in nanoseconds, so a time in seconds "
                                  "cannot be applied to it.",
    "no_geometry": "Memory records no distances or directions between objects.",
    "relation_mismatch": "A recorded location names that place but with a different relation.",
    "empty_vlm_answer": "The vision-language model looked but listed no objects.",
    "vlm_unanswered": "A vision-language check was requested but no answer was recorded.",
    "vlm_failed": "A vision-language check failed.",
    "build_incomplete": "Some recorded data could not be stored, so memory may be incomplete.",
    "unsupported_reference": "Memory does not record that kind of event or place.",
})
# retrieval flags passed through as caveats when they concern what an answer uses
# (relation caveats are added only by relation claims; location caveats only by answers that use a location)
RELATION_FLAGS = frozenset({"co_visible_not_proximity", "same_place_inferred"})
LOCATION_FLAGS = frozenset({"location_vlm_text_only", "location_claim_stale", "location_conflict",
                            "conflicting_location_claims", "relation_mismatch"})
_PASS_FLAGS = frozenset(CAVEAT_TEXT) - RELATION_FLAGS - {"last_observed_not_current", "vlm_only_class",
                                                         "single_detection", "no_geometry", "unsupported_reference"}

_REL_WORDS = (("on top of", "ON"), ("next to", "NEAR"), ("close to", "NEAR"), ("in front of", "GEOMETRY"),
              ("relative to", "GEOMETRY"), ("left of", "GEOMETRY"), ("right of", "GEOMETRY"),
              ("behind", "GEOMETRY"), ("beside", "NEAR"), ("near", "NEAR"), ("by", "NEAR"), ("inside", "IN"),
              ("in", "IN"), ("under", "UNDER"), ("beneath", "UNDER"), ("below", "UNDER"), ("on", "ON"),
              ("at", "AT"))
_REL_SAY = {"ON": "on", "IN": "in", "UNDER": "under", "NEAR": "near", "HELD": "held", "UNKNOWN": "at"}
_VAGUE = frozenset("it its this that these those them thing things stuff something one object item items".split())
_ARTICLES = frozenset("the my a an your our his her their".split())
_PHRASE_STOP = frozenset("""earlier before after now today yesterday currently still recently at between when
while during and or in on of then ago last first seconds second s sec secs minute minutes""".split())
_UNSUPPORTED_REF = re.compile(r"\b(enter\w*|entered|walk\w* in(?:to)?|came in|come in|arriv\w*|left the room|"
                              r"leav\w* the (?:room|house|office)|woke up|this morning|yesterday|last night|"
                              r"o'?clock|\d{1,2}:\d{2})\b")
_GEOMETRY = re.compile(r"\b(relative to|left of|right of|in front of|behind|how far|distance|direction)\b")


_NOW_CATEGORIES = frozenset({"object_location", "object_at_place", "scene_at_place", "object_relation"})
_LATER_FLAGS = frozenset({"reported_disappeared", "possibly_carried", "unobserved", "camera_gap_since_last_seen",
                          "as_of_session_end"})


class QAError(ValueError):
    """Misuse of the QA API (wrong types)."""


# ------------------------------------------------------------------ question representation
@dataclass(frozen=True)
class Target:
    """One object the question is about."""
    text: str  # the user's words
    cls: Optional[str]  # the object class, or None when the word names no known class
    attributes: tuple[str, ...] = ()  # descriptive words ("purple")

    def __post_init__(self):
        if not isinstance(self.text, str) or not self.text:
            raise QAError("Target.text must be a non-empty string")
        if self.cls is not None and (not isinstance(self.cls, str) or not self.cls):
            raise QAError("Target.cls must be a non-empty string or None")
        object.__setattr__(self, "attributes", tuple(self.attributes))


@dataclass(frozen=True)
class QuestionFrame:
    """The interpreted question: what is asked, about what, under which constraints, and the Stage 3 queries
    that fetch the evidence."""
    text: str
    category: str  # one of QA_CATEGORIES
    temporal: str  # one of TEMPORAL_MODES
    targets: tuple[Target, ...] = ()
    reference: Optional[Target] = None  # a second object (relations, comparisons)
    place: tuple[str, ...] = ()  # place words ("table")
    relation: Optional[str] = None  # ON / IN / UNDER / NEAR / AT, or GEOMETRY (directions, distances)
    order: Optional[str] = None  # temporal_order: "before" / "after" / "before_or_after"
    session_id: Optional[str] = None
    queries: tuple[RetrievalQuery, ...] = ()
    needs: tuple[str, ...] = ()  # the evidence the answer requires
    clarification: Optional[str] = None
    notes: tuple[str, ...] = ()

    def __post_init__(self):
        if self.category not in QA_CATEGORIES:
            raise QAError(f"unknown category {self.category!r}")
        if self.temporal not in TEMPORAL_MODES:
            raise QAError(f"unknown temporal mode {self.temporal!r}")
        for name in ("targets", "place", "queries", "needs", "notes"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if not all(isinstance(t, Target) for t in self.targets):
            raise QAError("targets must be Target objects")
        if self.reference is not None and not isinstance(self.reference, Target):
            raise QAError("reference must be a Target")
        if not all(isinstance(q, RetrievalQuery) for q in self.queries):
            raise QAError("queries must be RetrievalQuery objects")
        if self.category in TARGET_CATEGORIES and not self.targets:
            raise QAError(f"category {self.category} needs a target")
        if self.category == "temporal_order" and (self.reference is None or self.order is None):
            raise QAError("temporal_order needs a reference object and an order")
        if self.category == "needs_clarification" and not self.clarification:
            raise QAError("needs_clarification needs a clarification question")
        if self.category not in ("needs_clarification", "unsupported") and not self.queries:
            raise QAError(f"category {self.category} needs at least one retrieval query")


# ------------------------------------------------------------------ answer representation
@dataclass(frozen=True)
class Claim:
    """One factual statement and the evidence that supports it."""
    text: str
    kind: str  # one of CLAIM_KINDS
    result: int  # index of the RetrievalResult in Answer.results the evidence comes from
    evidence: tuple[EvidenceRef, ...]  # Stage 3 evidence, unchanged (empty only for no_record)
    subjects: tuple[str, ...] = ()  # memory object keys the claim is about
    times: tuple[Any, ...] = ()  # capture times the text states (each is an evidence time)
    session_id: Optional[str] = None
    support_flags: tuple[str, ...] = ()  # no_record: the result's absence flag(s) it rests on
    detail: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))  # location, relation,
    #                                                                     detector scores, ...


@dataclass(frozen=True)
class Caveat:
    code: str  # a key of CAVEAT_TEXT
    text: str
    subjects: tuple[str, ...] = ()


@dataclass(frozen=True)
class Answer:
    question: str
    frame: Optional[QuestionFrame]
    status: str  # one of ANSWER_STATUSES
    text: str  # assembled from claims, caveats and the clarification only
    claims: tuple[Claim, ...]
    caveats: tuple[Caveat, ...]
    clarification: Optional[str]
    results: tuple[RetrievalResult, ...]
    problems: tuple[str, ...] = ()  # validation problems (status 'error' only)

    def citations(self) -> list[dict]:
        """Per claim: its text, kind and the msg_ids / nodes / capture times that support it."""
        return [{"claim": c.text, "kind": c.kind, "subjects": list(c.subjects),
                 "evidence": [{"msg_id": r.msg_id, "node": r.node, "t": r.t, "time_basis": r.time_basis,
                               "provenance": r.provenance, "kind": r.kind} for r in c.evidence],
                 "support_flags": list(c.support_flags)} for c in self.claims]

    def to_dict(self) -> dict:
        return {f.name: _plain(getattr(self, f.name)) for f in fields(self)}


def _plain(v):
    if hasattr(v, "__dataclass_fields__"):
        return {f.name: _plain(getattr(v, f.name)) for f in fields(v)}
    if hasattr(v, "to_dict") and callable(v.to_dict):
        return v.to_dict()
    if isinstance(v, Mapping):
        return {str(k): _plain(x) for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


def assemble_text(claims, caveats, clarification) -> str:
    parts = [c.text for c in claims] + [c.text for c in caveats]
    if clarification:
        parts.append(clarification)
    return " ".join(parts)


# ------------------------------------------------------------------ interpretation
def _norm(text: str) -> str:
    t = re.sub(r"[^a-z0-9_.': ]+", " ", text.lower().replace("’", "'"))
    return " " + re.sub(r"(?<!\d)\.|\.(?!\d)", " ", t) + " "


def _class_of(phrase: str, known: dict) -> Optional[str]:
    """The class a phrase names (Stage 3 vocabulary plus classes present in the graph), or None."""
    p = phrase.strip()
    for words, cls in sorted(list(QUERY_PHRASES) + [(k, v) for k, v in known.items() if " " in k],
                             key=lambda wc: -len(wc[0])):
        if re.search(rf"\b{re.escape(words)}s?\b", p):
            return cls
    for w in reversed(p.split()):
        base = w[:-1] if w.endswith("s") and w[:-1] in known else w
        if w in known or base in known:
            return known.get(w, known.get(base))
    return None


def _relation_phrase(t: str) -> Optional[tuple[str, str, str]]:
    """(relation word, relation, phrase after it) for the first relation word followed by an article."""
    best = None
    for word, rel in _REL_WORDS:
        for m in re.finditer(rf"\b{re.escape(word)}\s+(?:the|my|a|an|your|our)\s+([a-z][a-z0-9_ ]*)", t):
            words = []
            for w in m.group(1).split():
                if w in _PHRASE_STOP or w in _ARTICLES:
                    break
                words.append(w)
            if words and (best is None or m.start() < best[0]):
                best = (m.start(), word, rel, " ".join(words))
    return None if best is None else best[1:]


def interpret(text: str, known_classes=(), session_id: Optional[str] = None) -> QuestionFrame:
    """Read an English question into a QuestionFrame (deterministic). known_classes: class names present in
    the graph (QAEngine passes them)."""
    if not isinstance(text, str) or not text.strip():
        raise QAError("question must be a non-empty string")
    base = parse_question(text, session_id, known_classes)  # Stage 3: classes, attributes, times, events
    t = _norm(text)
    known = dict(QUERY_WORDS)
    for c in known_classes:
        known.setdefault(c.lower(), c)
    notes = list(base.notes)
    timeq = dict(at=base.at, start=base.start, end=base.end, last_s=base.last_s, time_unit=base.time_unit,
                 at_is_now=base.at_is_now)
    words = set(t.split())

    # a relation phrase: "on the table", "next to the laptop", "relative to the desk"
    rp = _relation_phrase(t)
    relation, place, reference = None, (), None
    if rp:
        word, relation, phrase = rp
        ref_cls = _class_of(phrase, known)
        if ref_cls is not None:
            reference = Target(phrase, ref_cls)
        else:
            place = (phrase.split()[-1],)
    classes = list(base.classes)
    terms = list(base.terms) if len(base.terms) == len(base.classes) else list(base.classes)
    if reference is not None and reference.cls in classes:  # the reference object is not a target
        i = classes.index(reference.cls)
        classes.pop(i)
        terms.pop(i)
    attrs = tuple(a for a in base.attributes if a not in place)
    targets = [Target(term, cls, attrs) for term, cls in zip(terms, classes)]
    unknown = [u for u in base.unknown_terms if u not in _VAGUE and u not in place]
    targets += [Target(u, None, attrs) for u in unknown]
    vague = bool(words & _VAGUE) or any(u in _VAGUE for u in base.unknown_terms)

    def frame(category, temporal, queries=(), needs=(), clarification=None, **kw):
        return QuestionFrame(text=text, category=category, temporal=temporal, targets=kw.pop("targets", targets),
                             reference=kw.pop("reference", reference), place=place, relation=relation,
                             order=kw.pop("order", None), session_id=session_id, queries=queries, needs=needs,
                             clarification=clarification, notes=tuple(notes))

    def q(intent, cls_list=None, **extra):
        cl = [x for x in (cls_list if cls_list is not None else targets) if x.cls]
        unk = [x.text for x in (cls_list if cls_list is not None else targets) if not x.cls]
        params = dict(timeq)
        params.update(extra)
        return RetrievalQuery(intent, classes=tuple(x.cls for x in cl), terms=tuple(x.text for x in cl),
                              unknown_terms=tuple(unk), attributes=attrs if cl else (), session_id=session_id,
                              text=text, **params)

    temporal = "current" if base.at_is_now else ("at_time" if base.at is not None else
                                                ("window" if base.start is not None or base.end is not None
                                                 or base.last_s is not None else "last_known"))
    # 1. references memory cannot know about
    if _UNSUPPORTED_REF.search(t):
        notes.append("refers to an event or clock time perception does not report")
        return frame("unsupported", "none", needs=("unsupported_reference",))
    # 2. before / after between two objects
    two = len(targets) + (reference is not None) >= 2
    order_m = re.search(r"\b(before or after|after or before|before|after|earlier than|later than|first)\b", t)
    if two and order_m and base.start is None and base.end is None and re.search(r"\b(see|saw|seen|notic\w*)\b", t):
        pair = targets + ([reference] if reference else [])
        a, b = pair[0], pair[1]
        order = {"before or after": "before_or_after", "after or before": "before_or_after", "first":
                 "before_or_after", "earlier than": "before", "later than": "after"}.get(order_m.group(1),
                                                                                         order_m.group(1))
        return frame("temporal_order", "sequence", (q("where_is", [a]), q("where_is", [b])),
                     ("first and last detection of both objects in one session",), targets=(a,), reference=b,
                     order=order)
    category = None
    if re.search(r"\b(move|moved|moving|relocat\w*|position|changed|change|same place|same spot|"
                 r"same location|still in the same)\b", t) and (targets or reference):
        category = "location_change"
    elif rp and reference is not None:
        category = "object_relation"
    elif rp and place and relation != "GEOMETRY":
        category = "object_at_place" if targets else "scene_at_place"
    elif base.intent in ("list_objects", "events", "visible_at") and not re.search(r"\bwhere\b", t) and \
            not re.search(r"\bwhat happened to\b", t):
        category = {"list_objects": "inventory", "events": "events", "visible_at": "scene_at_time"}[base.intent]
    elif re.search(r"\b(when|what time)\b", t):
        category = "first_seen_time" if re.search(r"\bfirst\b", t) else "last_seen_time"
    elif re.search(r"\b(earlier|history|what do you know|tell me about|what happened to|timeline|"
                   r"what about)\b", t):
        category = "object_history"
    elif re.search(r"\bwhere\b|\bstill there\b|\b(have|did) (?:you|i) (?:see|seen)\b|\bis (?:my|the) ", t):
        category = "object_location"
    elif any(x.cls for x in targets):  # a bare object name; unknown words alone are not a question
        category = "object_location"
    # vague or missing targets
    if category in TARGET_CATEGORIES or (category is None and vague):
        if vague and not any(x.cls for x in targets):  # "my blue thing", "where did I put it"
            attrs = attrs + tuple(x.text for x in targets if x.text not in attrs)
            targets = []
        if not targets:
            what = " ".join(w for w in t.split() if w in _VAGUE) or "that"
            desc = " ".join(attrs)
            return frame("needs_clarification", "none", needs=("an identifiable object",),
                         clarification=f"Which object do you mean{' by ' + repr(desc + ' ' + what) if desc else ''}? "
                                       "Please name it, for example 'my keys' or 'the water bottle'.",
                         targets=())
    if category is None:
        notes.append("no supported question type recognised")
        return frame("unsupported", "none", needs=("a supported question type",))
    if category == "object_location":
        return frame(category, temporal, (q("where_is"),), ("last detection", "location claims"))
    if category == "last_seen_time":
        return frame(category, temporal, (q("last_seen"),), ("last detection",))
    if category == "first_seen_time":
        return frame(category, "history", (q("first_seen"),), ("first detection",))
    if category == "object_history":
        return frame(category, "history", (q("object_history"),), ("dated evidence",))
    if category == "location_change":
        tg = targets or [reference]
        return frame(category, "history", (q("movement", tg),),
                     ("object_moved events", "location claims over time"), targets=tuple(tg),
                     reference=None if not targets else reference)
    if category == "object_at_place":
        return frame(category, "history" if "earlier" in words else temporal, (q("where_is"),),
                     ("location claims naming the place",))
    if category == "object_relation":
        qs = [q("where_is", [reference])]
        if targets:
            qs.append(q("where_is", targets[:1]))
        qs.append(RetrievalQuery("objects_at_location", location_terms=(reference.text.split()[-1],),
                                 session_id=session_id, text=text, **{k: v for k, v in timeq.items()
                                                                     if k in ("at", "time_unit", "at_is_now")}))
        return frame(category, temporal, tuple(qs), ("spatial relations", "location claims naming the object"),
                     targets=tuple(targets[:1]))
    if category == "scene_at_place":
        rel = relation if relation in ("ON", "IN", "UNDER", "NEAR") else None
        return frame(category, temporal, (RetrievalQuery(
            "objects_at_location", location_terms=place, relation=rel, session_id=session_id, text=text,
            **{k: v for k, v in timeq.items() if k in ("at", "time_unit", "at_is_now")}),),
            ("location claims naming the place",), targets=())
    if category == "scene_at_time":
        return frame(category, "at_time", (base,), ("detections at that time",), targets=())
    if category == "events":
        return frame(category, temporal if temporal != "last_known" else "history", (base,), ("events",),
                     targets=())
    return frame("inventory", temporal if temporal != "last_known" else "history", (base,),
                 ("memory objects",), targets=())


# ------------------------------------------------------------------ wording helpers
def _num(t) -> str:
    return f"{t:.1f}" if isinstance(t, float) else str(t)


def when(t, time_basis: str, ref: Optional[EvidenceRef] = None) -> str:
    """'at 24.7 s into the recording' (video_t_s) or 'at monotonic capture time N ns'; a wall-clock time is
    added only when the cited evidence itself carries t_capture_wall."""
    s = f"at {_num(t)} s into the recording" if time_basis == "video_t_s" else \
        f"at monotonic capture time {t} ns"
    if ref is not None:
        ct = ref.detail.get("capture_times") or {}
        wall = ct.get("t_capture_wall") if isinstance(ct, Mapping) else None
        if wall:
            s += f" (camera clock {wall})"
    return s


def _label(o: ObjectMatch) -> str:
    return o.label or "object"


def _tracks(o: ObjectMatch) -> str:
    ids = ", ".join(str(i) for i in o.track_ids)
    return f"track {ids}" if len(o.track_ids) == 1 else f"tracks {ids}"


def _detections(o: ObjectMatch) -> list[EvidenceRef]:
    return sorted((r for r in o.evidence if r.kind == "detection"), key=lambda r: (r.t, r.msg_id or ""))


def _score(r: EvidenceRef) -> dict:
    out = {}
    if "confidence" in r.detail:
        out["confidence"] = r.detail["confidence"]
        out["confidence_kind"] = r.detail.get("confidence_kind")
    return out


# ------------------------------------------------------------------ answer construction
class _Builder:
    def __init__(self, frame: QuestionFrame, results: list[RetrievalResult]):
        self.frame = frame
        self.results = results
        self.claims: list[Claim] = []
        self.caveats: dict[str, set] = {}
        self.clarification: Optional[str] = None
        self.outcomes: list[str] = []  # per target: answered / no_record / ambiguous / insufficient
        self.names: dict[str, str] = {}  # object key -> the user's words for it ("purple book")

    def nm(self, o: ObjectMatch) -> str:
        return self.names.get(o.object_key) or _label(o)

    # ---- recording
    def claim(self, text, kind, result, evidence=(), subjects=(), times=(), support_flags=(), **detail):
        ev = tuple(evidence)
        self.claims.append(Claim(text, kind, result, ev, tuple(subjects), tuple(times),
                                 self.results[result].sessions[0] if len(self.results[result].sessions) == 1
                                 else (ev[0].session_id if ev else None), tuple(support_flags),
                                 MappingProxyType({k: v for k, v in detail.items() if v is not None})))

    def caveat(self, code, *subjects):
        self.caveats.setdefault(code, set()).update(s for s in subjects if s)

    def pass_flags(self, res: RetrievalResult, o: Optional[ObjectMatch] = None, skip=frozenset()):
        codes = [f.code for f in res.flags] + ([f.code for f in o.flags] if o else [])
        for c in codes:
            if c == "as_of_session_end" and self.frame.category not in _NOW_CATEGORIES:
                continue
            if c in ("visible_means_latest_frame", "latest_frame") and self.frame.category != "scene_at_time":
                continue
            if c in _PASS_FLAGS and c not in skip:
                self.caveat(c, o.object_key if o else None)

    def no_record(self, text, result, subjects=()):
        res = self.results[result]
        flags = tuple(sorted(set(res.flag_codes()) & NO_RECORD_FLAGS))
        self.claim(text, "no_record", result, (), subjects, (), flags)
        for f in flags:
            if f in CAVEAT_TEXT and f != "location_unknown":
                self.caveat(f, *subjects)

    # ---- shared pieces
    def resolve(self, ri: int, ref_index: int = 0):
        """(status, best matches, all matches for that reference) for one Stage 3 reference."""
        res = self.results[ri]
        if res.status in ("invalid_query", "unsupported") or not res.references:
            return res.status, [], []
        ref = res.references[ref_index]
        cands = [o for o in res.objects if o.matched_term == ref.cls] if ref.cls else []
        best = [o for o in cands if o.object_key in ref.best]
        return ref.status, best, cands

    def describe_candidates(self, ri, target: Target, best):
        for o in best:
            dets = _detections(o)
            last = dets[-1] if dets else None
            ev = [last] if last else []
            desc = next((r for r in o.evidence if r.kind == "vlm_sighting" and r.detail.get("description")), None)
            text = f"One possible {target.cls or target.text} is {_tracks(o)}"
            times = []
            if last:
                text += f", last seen {when(last.t, last.time_basis, last)}"
                times.append(last.t)
            if desc:
                text += f"; the vision-language model described it as '{desc.detail['description']}'"
                ev.append(desc)
            if len(self.results[ri].sessions) > 1:
                text += f" (recording {o.session_id})"
            self.claim(text + ".", "observed" if not desc else "vlm_reported", ri, ev, (o.object_key,), times,
                       **_score(last) if last else {})
            if o.flags and any(f.code == "possibly_same_as" for f in o.flags):
                self.caveat("possibly_same_as", o.object_key)
        n = len(best)
        self.clarification = (f"I have {n} records that could be your {target.text}. Which one do you mean?")

    def handle_unresolved(self, ri, target: Target, status, best) -> bool:
        """Record no-record / ambiguity for a target. True when the target resolved to one object."""
        res = self.results[ri]
        if status == "found" and len(best) == 1:
            if target.cls is not None and target.cls == best[0].label:
                self.names[best[0].object_key] = " ".join(target.attributes + (target.text,))
            return True
        if status == "ambiguous" and best:
            self.describe_candidates(ri, target, best)
            if "multiple_sessions" in res.flag_codes():
                self.caveat("multiple_sessions")
            self.outcomes.append("ambiguous")
            return False
        if status in ("not_found",) or (status == "found" and not best):
            what = target.text if target.cls is None else (target.text if target.text else target.cls)
            self.no_record(f"I have no record of your {what}.", ri)
            self.outcomes.append("no_record")
            return False
        if status == "unsupported":
            self.pass_flags(res)
            self.outcomes.append("unsupported")
            return False
        self.outcomes.append("error")
        return False

    def weak(self, o: ObjectMatch):
        if len(_detections(o)) == 1 and o.first_seen == o.last_seen:
            self.caveat("single_detection", o.object_key)
        if o.match and o.match[0] == "vlm_class":
            self.caveat("vlm_only_class", o.object_key)

    def last_seen_claim(self, ri, o: ObjectMatch, first=False):
        dets = _detections(o)
        if not dets:
            return
        r = dets[0] if first else dets[-1]
        word = "first" if first else "last"
        self.claim(f"I {word} saw your {self.nm(o)} {when(r.t, r.time_basis, r)}.", "observed", ri, [r],
                   (o.object_key,), (r.t,), **_score(r))

    def location_claims(self, ri, o: ObjectMatch):
        loc = o.location
        if loc.status == "unknown":
            self.no_record(f"I have no recorded location for your {self.nm(o)}.", ri, (o.object_key,))
            return False
        pool = list(loc.claims) + list(loc.event_locations)
        group = [r for r in pool if r.t == loc.t]
        if loc.status == "conflicting":
            anchors = ", ".join(loc.anchors)
            self.claim(f"{when(loc.t, o.time_basis, group[0] if group else None).capitalize()}, the location "
                       f"reports disagreed ({anchors}).", "perception_reported", ri, group, (o.object_key,),
                       (loc.t,), anchors=loc.anchors)
            self.caveat("location_conflict", o.object_key)
            return True
        src = next((r for r in group if (r.kind == "location_claim" and
                                         (loc.location_id in (None, "unknown") or
                                          r.detail.get("location_id") == loc.location_id))), None) \
            or (group[0] if group else None)
        if src is None:
            self.no_record(f"I have no recorded location for your {self.nm(o)}.", ri, (o.object_key,))
            return False
        vlm = src.provenance == "vlm_interpreted"
        rel = _REL_SAY.get(loc.relation or "UNKNOWN", "at")
        at_ = when(loc.t, o.time_basis, src)
        if loc.status == "known_anchor":
            who = "the vision-language model" if vlm else "perception"
            text = f"{at_.capitalize()}, {who} reported it {rel} {loc.location_id}"
            text += f" ('{loc.text}')." if loc.text else "."
        elif loc.status == "vlm_text_only":
            text = f"{at_.capitalize()}, the vision-language model described where it was as '{loc.text}'."
        else:
            text = f"{at_.capitalize()}, perception reported it {rel} something, without naming a place."
        self.claim(text, "vlm_reported" if vlm else "perception_reported", ri, [src], (o.object_key,), (loc.t,),
                   location_id=loc.location_id, relation=loc.relation, location_text=loc.text,
                   location_status=loc.status, spatial_status=loc.spatial_status)
        return True

    def presence_claims(self, ri, o: ObjectMatch):
        if o.presence in ("reported_disappeared", "possibly_carried") and o.disappearance:
            ev = [r for r in o.evidence if r.kind == "event" and r.msg_id == o.disappearance.get("event")]
            if ev:
                t = o.disappearance["t"]
                how = "was probably carried out of" if o.presence == "possibly_carried" else "left"
                self.claim(f"Perception reported that it {how} the camera view {when(t, o.time_basis, ev[0])}.",
                           "perception_reported", ri, ev, (o.object_key,), (t,),
                           decided_at=o.disappearance.get("decided_at"))

    # ---- per category
    def object_location(self, current: bool):
        for i, target in enumerate(self.frame.targets):
            status, best, _ = self.resolve(0, i)
            if not self.handle_unresolved(0, target, status, best):
                continue
            o = best[0]
            self.last_seen_claim(0, o)
            has_loc = self.location_claims(0, o)
            self.presence_claims(0, o)
            self.caveat("last_observed_not_current", o.object_key)
            self.pass_flags(self.results[0], o)
            self.weak(o)
            self.outcomes.append("answered" if has_loc else "insufficient")

    def seen_time(self, first: bool):
        for i, target in enumerate(self.frame.targets):
            status, best, _ = self.resolve(0, i)
            if not self.handle_unresolved(0, target, status, best):
                continue
            o = best[0]
            self.last_seen_claim(0, o, first=first)
            if not first:
                self.presence_claims(0, o)
            self.pass_flags(self.results[0], o, LOCATION_FLAGS | (_LATER_FLAGS if first else frozenset()))
            self.weak(o)
            self.outcomes.append("answered")

    def history(self):
        for i, target in enumerate(self.frame.targets):
            status, best, _ = self.resolve(0, i)
            if not self.handle_unresolved(0, target, status, best):
                continue
            o = best[0]
            self.last_seen_claim(0, o, first=True)
            seen = set()
            for r in sorted(o.location.claims, key=lambda r: (r.t, r.msg_id or "")):
                key = (r.detail.get("location_id"), r.detail.get("text"))
                if key in seen:
                    continue
                seen.add(key)
                vlm = r.provenance == "vlm_interpreted"
                if r.detail.get("location_id", "unknown") != "unknown":
                    what = f"reported it {_REL_SAY.get(r.detail.get('relation'), 'at')} {r.detail['location_id']}"
                else:
                    what = f"described where it was as '{r.detail.get('text')}'"
                who = "the vision-language model" if vlm else "perception"
                self.claim(f"{when(r.t, r.time_basis, r).capitalize()}, {who} {what}.",
                           "vlm_reported" if vlm else "perception_reported", 0, [r], (o.object_key,), (r.t,),
                           location_id=r.detail.get("location_id"), relation=r.detail.get("relation"),
                           location_text=r.detail.get("text"))
            if not o.location.claims:
                self.no_record(f"I have no recorded location for your {self.nm(o)}.", 0, (o.object_key,))
            self.last_seen_claim(0, o)
            self.presence_claims(0, o)
            if len(seen) > 1:
                self.caveat("location_claims_differ", o.object_key)
            self.pass_flags(self.results[0], o)
            self.weak(o)
            self.outcomes.append("answered")

    def location_change(self):
        res = self.results[0]
        for i, target in enumerate(self.frame.targets):
            status, best, _ = self.resolve(0, i)
            if not self.handle_unresolved(0, target, status, best):
                continue
            o = best[0]
            moved = [e for e in res.events if o.object_key in e.objects and e.event_type == "object_moved"]
            for e in moved:
                self.claim(f"Perception reported that your {self.nm(o)} moved "
                           f"{when(e.event.t, e.event.time_basis, e.event)}.", "perception_reported", 0, [e.event],
                           (o.object_key,), (e.event.t,))
            distinct, refs = [], []
            for r in sorted(o.location.claims, key=lambda r: (r.t, r.msg_id or "")):
                key = (r.detail.get("location_id"), r.detail.get("text"))
                if key not in distinct:
                    distinct.append(key)
                    refs.append(r)
            for r in refs:
                what = (f"{_REL_SAY.get(r.detail.get('relation'), 'at')} {r.detail['location_id']}"
                        if r.detail.get("location_id", "unknown") != "unknown" else f"'{r.detail.get('text')}'")
                vlm = r.provenance == "vlm_interpreted"
                self.claim(f"{when(r.t, r.time_basis, r).capitalize()}, its location was recorded as {what}"
                           f"{' by the vision-language model' if vlm else ''}.",
                           "vlm_reported" if vlm else "perception_reported", 0, [r], (o.object_key,), (r.t,),
                           location_id=r.detail.get("location_id"), location_text=r.detail.get("text"))
            if len(refs) > 1 and not moved:
                self.claim(f"These {len(refs)} recorded locations differ, but no movement was reported, so I "
                           "cannot confirm that it moved.", "derived", 0, refs, (o.object_key,), (),)
                self.caveat("location_claims_differ", o.object_key)
            if not moved:
                if not o.location.claims:
                    self.no_record(f"I have no recorded location for your {self.nm(o)}, so I cannot tell whether it "
                                   "moved.", 0, (o.object_key,))
                self.no_record("No movement was reported for it.", 0, (o.object_key,))
            self.pass_flags(res, o)
            self.weak(o)
            self.outcomes.append("answered" if (moved or len(refs) > 1) else "insufficient")

    def object_at_place(self):
        words = self.frame.place
        asked = self.frame.relation
        for i, target in enumerate(self.frame.targets):
            status, best, _ = self.resolve(0, i)
            if not self.handle_unresolved(0, target, status, best):
                continue
            o = best[0]
            claims = sorted(o.location.claims, key=lambda r: (r.t, r.msg_id or ""))
            if not claims:
                self.no_record(f"I have no recorded location for your {self.nm(o)}, so I cannot say whether it was "
                               f"{_REL_SAY.get(asked, 'at')} the {' '.join(words)}.", 0, (o.object_key,))
                self.outcomes.append("insufficient")
                continue
            hits = [r for r in claims if all(re.search(rf"\b{re.escape(w)}\b",
                                                       f"{r.detail.get('location_id', '')} "
                                                       f"{r.detail.get('text') or ''}".lower()) for w in words)]
            for r in hits:
                vlm = r.provenance == "vlm_interpreted"
                what = r.detail.get("text") or r.detail.get("location_id")
                self.claim(f"{when(r.t, r.time_basis, r).capitalize()}, "
                           f"{'the vision-language model' if vlm else 'perception'} recorded its location as "
                           f"'{what}'.", "vlm_reported" if vlm else "perception_reported", 0, [r], (o.object_key,),
                           (r.t,), location_id=r.detail.get("location_id"), relation=r.detail.get("relation"),
                           location_text=r.detail.get("text"))
                if asked in ("ON", "IN", "UNDER", "NEAR") and r.detail.get("relation") not in (asked, None):
                    self.caveat("relation_mismatch", o.object_key)
            if hits:
                self.claim(f"So a recorded location of your {self.nm(o)} mentions the {' '.join(words)}.", "derived",
                           0, hits, (o.object_key,))
                if hits[-1] is not claims[-1]:
                    self.caveat("location_claims_differ", o.object_key)
                self.caveat("last_observed_not_current", o.object_key)
                self.outcomes.append("answered")
            else:
                self.claim(f"None of the {len(claims)} recorded location(s) of your {self.nm(o)} mention the "
                           f"{' '.join(words)}.", "derived", 0, claims, (o.object_key,))
                self.caveat("absence_not_proof", o.object_key)
                self.outcomes.append("insufficient")
            self.pass_flags(self.results[0], o)
            self.weak(o)

    def object_relation(self):
        ref_t = self.frame.reference
        status, best, ref_cands = self.resolve(0, 0)
        if not self.handle_unresolved(0, ref_t, status, best):
            return
        r_obj = best[0]
        pair = None
        if self.frame.targets:
            st2, best2, _ = self.resolve(1, 0)
            if not self.handle_unresolved(1, self.frame.targets[0], st2, best2):
                return
            pair = best2[0]
            if pair.session_id != r_obj.session_id:
                self.caveat("multiple_sessions")
                self.outcomes.append("insufficient")
                return
        rels = [x for x in r_obj.relations if pair is None or x.other_object == pair.object_key]
        for x in rels:
            if x.relation == "co_visible":
                self.claim(f"Your {self.nm(r_obj)} and a {x.other_label or 'object'} ({x.other_object}) were seen in "
                           f"the same camera frame {x.support} time(s), from {_num(x.first_t)} to {_num(x.last_t)} s "
                           "into the recording." if x.time_basis == "video_t_s" else
                           f"Your {self.nm(r_obj)} and a {x.other_label or 'object'} ({x.other_object}) were seen in "
                           f"the same camera frame {x.support} time(s), between monotonic capture times "
                           f"{x.first_t} and {x.last_t} ns.", "observed", 0, x.evidence,
                           (r_obj.object_key, x.other_object), (x.first_t, x.last_t), relation="co_visible",
                           relation_node=x.node, support=x.support)
                self.caveat("co_visible_not_proximity", r_obj.object_key)
            else:
                self.claim(f"Memory infers that your {self.nm(r_obj)} and a {x.other_label or 'object'} "
                           f"({x.other_object}) were at the same place ({x.place}).", "inferred", 0, x.evidence,
                           (r_obj.object_key, x.other_object), (), relation="same_place", relation_node=x.node,
                           place=x.place)
                self.caveat("same_place_inferred", r_obj.object_key)
        # VLM descriptions of other objects that mention the reference object
        loc_ri = len(self.results) - 1
        # (only when the reference word names exactly one recorded object; "another book" could be any book)
        mentions = [h for h in self.results[loc_ri].locations
                    if h.object_key != r_obj.object_key and (pair is None or h.object_key == pair.object_key)
                    and h.session_id == r_obj.session_id] if len(ref_cands) == 1 else []
        for h in mentions:
            r = h.claim
            word = ref_t.text.split()[-1]
            self.claim(f"{when(r.t, r.time_basis, r).capitalize()}, the vision-language model described the location "
                       f"of {h.object_key} as '{r.detail.get('text')}', which mentions a {word}.",
                       "vlm_reported" if r.provenance == "vlm_interpreted" else "perception_reported", loc_ri, [r],
                       (h.object_key,), (r.t,), location_text=r.detail.get("text"))
        if self.frame.relation == "GEOMETRY":
            self.caveat("no_geometry", r_obj.object_key)
        if not rels and not mentions:
            subj = f"your {pair.label or 'object'} and your {self.nm(r_obj)}" if pair else \
                f"anything near your {self.nm(r_obj)}"
            text = f"I have no record of {subj} being seen together."
            self.claim_no_relation(text, r_obj)
            self.outcomes.append("insufficient")
        else:
            self.outcomes.append("answered")
        self.pass_flags(self.results[0], r_obj)

    def claim_no_relation(self, text, r_obj):
        """'No relation recorded' rests on the reference object's retrieval (its relations list is empty) and is
        qualified by absence_not_proof; it cites that object's detections, which show what was searched."""
        dets = _detections(r_obj)
        self.claim(text, "derived", 0, dets[-1:] if dets else (), (r_obj.object_key,), ())
        self.caveat("absence_not_proof", r_obj.object_key)

    def temporal_order(self):
        a_t, b_t = self.frame.targets[0], self.frame.reference
        sa, ba, _ = self.resolve(0, 0)
        sb, bb, _ = self.resolve(1, 0)
        ok_a = self.handle_unresolved(0, a_t, sa, ba)
        ok_b = self.handle_unresolved(1, b_t, sb, bb)
        if not (ok_a and ok_b):
            return
        a, b = ba[0], bb[0]
        if a.session_id != b.session_id:
            self.caveat("multiple_sessions", a.object_key, b.object_key)
            self.outcomes.append("insufficient")
            return
        da, db = _detections(a), _detections(b)
        if not da or not db:
            self.outcomes.append("insufficient")
            return
        for ri, o, d in ((0, a, da), (1, b, db)):
            self.claim(f"I saw your {self.nm(o)} from {_num(d[0].t)} to {_num(d[-1].t)} s into the recording."
                       if o.time_basis == "video_t_s" else
                       f"I saw your {self.nm(o)} between monotonic capture times {d[0].t} and {d[-1].t} ns.",
                       "observed", ri, [d[0], d[-1]] if d[0] is not d[-1] else [d[0]], (o.object_key,),
                       (d[0].t, d[-1].t))
        if da[0].t < db[0].t:
            first, second, fd, sd, fi, si = a, b, da, db, 0, 1
        elif db[0].t < da[0].t:
            first, second, fd, sd, fi, si = b, a, db, da, 1, 0
        else:
            first = None
        if first is None:
            self.claim("I first saw both at the same time.", "derived", 0, [da[0]], (a.object_key, b.object_key),
                       (da[0].t,))
        else:
            overlap = not (fd[-1].t < sd[0].t)
            text = f"I first saw your {self.nm(first)} before your {self.nm(second)}"
            text += ", and they were then seen during overlapping periods." if overlap else \
                f"; the last sighting of the {self.nm(first)} was before the first sighting of the " \
                f"{self.nm(second)}."
            self.claim(text, "derived", fi, [fd[0], fd[-1]], (first.object_key, second.object_key), ())
            # the comparison also rests on the other object's first detection, cited from its own result
            self.claim(f"(The {self.nm(second)} was first seen {when(sd[0].t, sd[0].time_basis, sd[0])}.)", "observed",
                       si, [sd[0]], (second.object_key,), (sd[0].t,))
        for o in (a, b):
            self.pass_flags(self.results[0 if o is a else 1], o, LOCATION_FLAGS | {"as_of_session_end"})
            self.weak(o)
        self.outcomes.append("answered")

    def scene_at_place(self):
        res = self.results[0]
        words = " ".join(self.frame.place)
        if not res.locations:
            self.no_record(f"I have no recorded location that mentions the {words}.", 0)
            self.outcomes.append("no_record")
            return
        by_obj = {o.object_key: o for o in res.objects}
        for h in res.locations:
            r = h.claim
            o = by_obj.get(h.object_key)
            name = f"a {self.nm(o)} ({h.object_key})" if o else h.object_key
            vlm = r.provenance == "vlm_interpreted"
            what = r.detail.get("text") or r.detail.get("location_id")
            self.claim(f"{when(r.t, r.time_basis, r).capitalize()}, {'the vision-language model' if vlm else 'perception'}"
                       f" recorded the location of {name} as '{what}'.", "vlm_reported" if vlm else
                       "perception_reported", 0, [r], (h.object_key,), (r.t,), location_id=r.detail.get("location_id"),
                       relation=r.detail.get("relation"), location_text=r.detail.get("text"),
                       latest_claim=h.latest_claim, relation_match=h.relation_match)
            for f in h.flags:
                if f.code in _PASS_FLAGS:
                    self.caveat(f.code, h.object_key)
            if o is not None:
                self.pass_flags(res, o)
        self.caveat("last_observed_not_current")
        self.outcomes.append("answered")

    def scene_at_time(self):
        res = self.results[0]
        if res.status in ("unsupported", "invalid_query"):
            self.pass_flags(res)
            self.outcomes.append("unsupported")
            return
        if not res.objects:
            self.no_record("I have no record of any object in the camera view at that time.", 0)
            self.pass_flags(res)
            self.outcomes.append("no_record")
            return
        for o in res.objects:
            d = _detections(o)
            if not d:
                continue
            r = d[-1]
            self.claim(f"Your {self.nm(o)} ({o.object_key}) was in the camera view {when(r.t, r.time_basis, r)}.",
                       "observed", 0, [r], (o.object_key,), (r.t,), **_score(r))
        self.pass_flags(res)
        self.outcomes.append("answered")

    def events(self):
        res = self.results[0]
        if res.status in ("unsupported", "invalid_query"):
            self.pass_flags(res)
            self.outcomes.append("unsupported")
            return
        if not res.events:
            self.no_record("I have no record of such an event.", 0)
            self.outcomes.append("no_record")
            return
        say = {"object_appeared": "came into view", "object_disappeared": "left the camera view",
               "object_moved": "moved", "scene_change": "the scene changed",
               "expected_object_missing": "an expected object was reported missing"}
        for e in res.events:
            r = e.event
            ev = r.detail.get("evidence") or {}
            cls = ev.get("class") if isinstance(ev, Mapping) else None
            if e.event_type in ("scene_change", "expected_object_missing"):
                text = f"Perception reported that {say[e.event_type]} {when(r.t, r.time_basis, r)}."
            else:
                who = f"a {cls}" if cls else "an object"
                text = f"Perception reported that {who} {say[e.event_type]} {when(r.t, r.time_basis, r)}."
            self.claim(text, "perception_reported", 0, [r], e.objects, (r.t,), event_type=e.event_type)
            for f in e.flags:
                if f.code in _PASS_FLAGS:
                    self.caveat(f.code, *e.objects)
        self.pass_flags(res)
        self.outcomes.append("answered")

    def inventory(self):
        res = self.results[0]
        if not res.objects:
            self.no_record("I have no record of such objects.", 0)
            self.outcomes.append("no_record")
            return
        by_label: dict[str, list] = {}
        for o in res.objects:
            by_label.setdefault(self.nm(o), []).append(o)
        for label, objs in sorted(by_label.items()):
            refs = [d[0] for d in (_detections(o) for o in objs) if d]
            self.claim(f"I have {len(objs)} recorded object(s) labelled {label}.", "observed", 0, refs,
                       tuple(o.object_key for o in objs), ())
        self.pass_flags(res)
        self.caveat("count_is_memory_objects")
        self.outcomes.append("answered")


def _status(b: _Builder, frame: QuestionFrame) -> str:
    """Per-target outcomes -> answer status. Only a fully answered question is 'answered'/'qualified'."""
    out = set(b.outcomes)
    if not out or out == {"unsupported"}:
        return "unsupported"
    if "error" in out:
        return "error"
    if "answered" in out:
        if out & {"no_record", "ambiguous", "unsupported"}:
            return "partial"
        return "qualified" if b.caveats else "answered"
    if "ambiguous" in out:
        return "ambiguous"
    if out == {"no_record"}:
        return "no_record"
    return "insufficient_evidence"  # a mix of insufficient / no_record / unsupported, nothing answered


# ------------------------------------------------------------------ validation
def _ident(r: EvidenceRef) -> tuple:
    return (r.kind, r.node, r.msg_id, r.t, r.instance, r.session_id)


def validate_answer(ans: Answer) -> list[str]:
    """Problems that make an answer untrustworthy (an empty list means valid):
    - every claim kind is known; every claim but no_record cites evidence, and every cited EvidenceRef is one of
      the evidence items of the RetrievalResult the claim names (nothing fabricated);
    - a no_record claim cites no evidence but rests on its result's absence flag(s) (NO_RECORD_FLAGS) and an
      absence caveat is present when the flag is absence_not_proof;
    - observed claims rest on detector evidence; vlm_reported on VLM evidence; inferred on a same_place relation;
    - every time a claim states is one of its evidence times;
    - every subject is an object the results returned; one claim cites one session only;
    - the text is exactly the claims, caveats and clarification."""
    problems = []
    if ans.status not in ANSWER_STATUSES:
        problems.append(f"unknown status {ans.status!r}")
    pools = [{_ident(r) for r in res.evidence()} for res in ans.results]
    keys = {o.object_key for res in ans.results for o in res.objects} | \
           {x.other_object for res in ans.results for o in res.objects for x in o.relations if x.other_object} | \
           {h.object_key for res in ans.results for h in res.locations} | \
           {k for res in ans.results for e in res.events for k in e.objects}
    for i, c in enumerate(ans.claims):
        tag = f"claim {i} ({c.text[:40]!r})"
        if c.kind not in CLAIM_KINDS:
            problems.append(f"{tag}: unknown kind {c.kind!r}")
            continue
        if not 0 <= c.result < len(ans.results):
            problems.append(f"{tag}: result index {c.result} out of range")
            continue
        for r in c.evidence:
            if _ident(r) not in pools[c.result]:
                problems.append(f"{tag}: evidence {r.msg_id} {r.node} is not in retrieval result {c.result}")
        if len({r.session_id for r in c.evidence}) > 1:
            problems.append(f"{tag}: cites more than one session")
        if c.kind == "no_record":
            if c.evidence:
                problems.append(f"{tag}: a no_record claim cites evidence")
            flags = set(ans.results[c.result].flag_codes())
            if not c.support_flags or not set(c.support_flags) <= (flags & NO_RECORD_FLAGS):
                problems.append(f"{tag}: no_record without a supporting absence flag of its result")
            if "absence_not_proof" in c.support_flags and "absence_not_proof" not in {v.code for v in ans.caveats}:
                problems.append(f"{tag}: no_record without the absence caveat")
        else:
            if not c.evidence:
                problems.append(f"{tag}: no evidence")
            prov = {r.provenance for r in c.evidence}
            if c.kind == "observed" and not prov <= {"observed"}:
                problems.append(f"{tag}: observed claim rests on {sorted(prov)}")
            if c.kind == "vlm_reported" and "vlm_interpreted" not in prov:
                problems.append(f"{tag}: vlm_reported claim without VLM evidence")
            if c.kind == "inferred" and c.detail.get("relation") != "same_place":
                problems.append(f"{tag}: inferred claim that is not a same_place relation")
        times = {r.t for r in c.evidence}
        for t in c.times:
            if t not in times:
                problems.append(f"{tag}: states time {t} that none of its evidence has")
        for s in c.subjects:
            if s not in keys:
                problems.append(f"{tag}: subject {s} was not returned by retrieval")
    if ans.text != assemble_text(ans.claims, ans.caveats, ans.clarification):
        problems.append("text is not assembled from the claims, caveats and clarification")
    for v in ans.caveats:
        if v.code not in CAVEAT_TEXT or v.text != CAVEAT_TEXT[v.code]:
            problems.append(f"unknown or altered caveat {v.code!r}")
    return problems


# ------------------------------------------------------------------ engine
class QAEngine:
    """Evidence-grounded QA over a Stage 3 Retriever. Read-only; deterministic."""

    def __init__(self, retriever: Retriever):
        if not isinstance(retriever, Retriever):
            raise QAError(f"retriever must be a Retriever, got {type(retriever).__name__}")
        self.retriever = retriever

    @classmethod
    def from_memory(cls, result: Union[ObjectResult, SpatialResult]) -> "QAEngine":
        return cls(Retriever.from_memory(result))

    def known_classes(self) -> list[str]:
        """Class names in the graph, only to recognise object words in questions (never used as facts)."""
        g: MemoryGraph = self.retriever.graph
        return sorted({n.cls for n in g.nodes() if isinstance(n, SightingNode)})

    def interpret(self, question: str, session_id: Optional[str] = None) -> QuestionFrame:
        return interpret(question, self.known_classes(), session_id)

    def answer(self, question: str, session_id: Optional[str] = None) -> Answer:
        frame = self.interpret(question, session_id)
        return self.answer_frame(frame)

    def answer_frame(self, frame: QuestionFrame) -> Answer:
        if not isinstance(frame, QuestionFrame):
            raise QAError(f"frame must be a QuestionFrame, got {type(frame).__name__}")
        if frame.category in ("needs_clarification", "unsupported"):
            caveats = (Caveat("unsupported_reference", CAVEAT_TEXT["unsupported_reference"]),) \
                if "unsupported_reference" in frame.needs else ()
            text = assemble_text((), caveats, frame.clarification)
            if frame.category == "unsupported" and not caveats:
                text = assemble_text((), (), "I cannot answer that kind of question from memory.")
                return Answer(frame.text, frame, "unsupported", text, (), (),
                              "I cannot answer that kind of question from memory.", ())
            return Answer(frame.text, frame, frame.category if frame.category == "needs_clarification"
                          else "unsupported", text, (), caveats, frame.clarification, ())
        try:
            results = [self.retriever.retrieve(q) for q in frame.queries]
        except RetrievalError as exc:
            return Answer(frame.text, frame, "error", "", (), (), None, (), (f"retrieval failed: {exc}",))
        b = _Builder(frame, results)
        invalid = [r for r in results if r.status == "invalid_query"]
        if invalid:
            return Answer(frame.text, frame, "error", "", (), (), None, tuple(results),
                          tuple(f"retrieval: {f.code}: {f.detail}" for r in invalid for f in r.flags))
        {
            "object_location": lambda: b.object_location(frame.temporal == "current"),
            "last_seen_time": lambda: b.seen_time(first=False),
            "first_seen_time": lambda: b.seen_time(first=True),
            "object_history": b.history,
            "location_change": b.location_change,
            "object_at_place": b.object_at_place,
            "object_relation": b.object_relation,
            "temporal_order": b.temporal_order,
            "scene_at_place": b.scene_at_place,
            "scene_at_time": b.scene_at_time,
            "events": b.events,
            "inventory": b.inventory,
        }[frame.category]()
        caveats = tuple(Caveat(code, CAVEAT_TEXT[code], tuple(sorted(subj)))
                        for code, subj in sorted(b.caveats.items(), key=lambda kv: _CAVEAT_ORDER.get(kv[0], 99)))
        claims = tuple(b.claims)
        status = _status(b, frame)
        ans = Answer(frame.text, frame, status, assemble_text(claims, caveats, b.clarification), claims, caveats,
                     b.clarification, tuple(results))
        problems = validate_answer(ans)
        if problems:  # fail closed: never return claims that do not check out
            return Answer(frame.text, frame, "error", "", (), (), None, tuple(results), tuple(problems))
        return ans


_CAVEAT_ORDER = {code: i for i, code in enumerate(CAVEAT_TEXT)}


# ------------------------------------------------------------------ command line
def main(argv=None) -> int:
    """python -m memory.qa runs/<session>/messages.jsonl "where is my book?" [--session ID] [--json]

    Prints the answer text and one line per claim with its evidence (or the full answer as JSON). Exit code 0,
    or 2 for a usage error."""
    import json
    import sys

    from memory.ingest import ingest_file
    from memory.spatial import build_spatial_memory

    args = list(sys.argv[1:] if argv is None else argv)
    as_json = "--json" in args
    args = [a for a in args if a != "--json"]
    session = None
    if "--session" in args:
        i = args.index("--session")
        if i + 1 >= len(args):
            print("--session needs a value", file=sys.stderr)
            return 2
        session = args[i + 1]
        del args[i:i + 2]
    if len(args) != 2:
        print('usage: python -m memory.qa <messages.jsonl> "<question>" [--session ID] [--json]', file=sys.stderr)
        return 2
    ans = QAEngine.from_memory(build_spatial_memory(ingest_file(args[0]))).answer(args[1], session)
    if as_json:
        print(json.dumps(ans.to_dict(), indent=2, default=str))
        return 0
    print(f"[{ans.status}] {ans.text}")
    for c in ans.citations():
        cites = ", ".join(f"{e['msg_id']}@{e['t']}" for e in c["evidence"]) or \
            "no evidence: " + ",".join(c["support_flags"])
        print(f"  - ({c['kind']}) {c['claim']}  [{cites}]")
    for p in ans.problems:
        print(f"  ! {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
