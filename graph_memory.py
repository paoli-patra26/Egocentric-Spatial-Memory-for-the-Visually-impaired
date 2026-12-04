import logging
import re
import sqlite3
from contextlib import closing
from datetime import datetime

DB_NAME = "spatial_memory.db"
log = logging.getLogger("graph_memory")

# Configurable heuristic thresholds and multipliers for freshness & effective confidence.
# Note: These are initial prototype heuristics, not scientifically calibrated probabilities.
FRESH_MAX_SECONDS = 5 * 60          # < 5 minutes -> "fresh"
AGING_MAX_SECONDS = 60 * 60         # 5 to < 60 minutes -> "aging"; >= 60 minutes -> "stale"

FRESH_CONFIDENCE_MULTIPLIER = 1.0
AGING_CONFIDENCE_MULTIPLIER = 0.8
STALE_CONFIDENCE_MULTIPLIER = 0.5
UNCERTAIN_CONFIDENCE_MULTIPLIER = 0.3

# Distinguishing modifiers that must never be merged if they conflict (e.g. "turquoise" vs "clear").
DISTINGUISHING_MODIFIERS = {
    "blue", "turquoise", "cyan", "teal", "red", "green", "yellow",
    "black", "white", "silver", "gold", "gray", "grey", "brown",
    "pink", "purple", "orange", "clear", "transparent", "translucent",
    "wooden", "metal", "metallic", "plastic", "glass", "leather",
    "cloth", "fabric", "paper", "cardboard",
}

STOPWORDS = {"a", "an", "the", "of", "and", "or", "some", "my"}

# Colour words the VLM uses interchangeably for the same physical object.
COLOR_FAMILIES = {
    "turquoise": "blue", "teal": "blue", "cyan": "blue", "aqua": "blue",
    "gray": "grey", "silver": "grey",
    "transparent": "clear", "translucent": "clear",
}

# Different VLM wordings for the same kind of object (whole-word, applied after canonicalisation).
NAME_SYNONYMS = (
    (r"\b(trash|garbage|rubbish|waste) (can|bin|basket)\b", "dustbin"),
    (r"\bwastebasket\b", "dustbin"),
    (r"\blaptop computer\b", "laptop"),
    (r"\bsneakers\b", "shoes"),
    (r"\bkeys\b", "key"),
)

# Transient state words that do not identify an object ("open laptop" is the same laptop).
STATE_ADJECTIVES = {"open", "opened", "closed"}

# Supporting surfaces used to give LOCATION nodes a stable identity across VLM phrasings.
SURFACE_WORDS = {
    "table": "table", "tabletop": "table", "desk": "table",
    "shelf": "shelf", "shelves": "shelf", "shelving": "shelf", "bookshelf": "shelf",
    "chair": "chair", "seat": "chair", "stool": "chair",
    "floor": "floor", "ground": "floor",
    "cabinet": "cabinet", "cupboard": "cabinet", "drawer": "drawer",
    "counter": "counter", "bed": "bed", "sofa": "sofa", "couch": "sofa", "bench": "bench",
}

CLAUSE_MARKERS = (
    " or ",
    " with ",
    " without ",
    " on top of ",
    " on ",
    " in ",
    " inside ",
    " near ",
    " next to ",
    " beside ",
    " behind ",
    " in front of ",
    " under ",
    " lying ",
    " sitting ",
    " resting ",
    " placed ",
    " stacked ",
    " showing ",
    " having ",
    " that ",
    " which ",
)


def _normalize_key(text):
    """Create a clean, lowercase key from text while keeping specific words."""
    cleaned = " ".join(text.strip().lower().split())
    safe_chars = []
    for ch in cleaned:
        if ch.isalnum():
            safe_chars.append(ch)
        else:
            safe_chars.append("_")
    while "__" in "".join(safe_chars):
        cleaned_str = "".join(safe_chars).replace("__", "_")
        safe_chars = list(cleaned_str)
    return "".join(safe_chars).strip("_")


def canonicalize_object_name(raw_name):
    """
    Reduce a verbose VLM object name (e.g. 'turquoise water bottle with silver cap')
    to its core canonical noun phrase ('turquoise water bottle') while preserving
    distinguishing modifiers like color or material.
    """
    if not isinstance(raw_name, str):
        return ""

    text = " ".join(raw_name.strip().lower().split())
    if not text:
        return ""

    # Cut at comma if the VLM appended a comma-separated clause.
    if "," in text:
        text = text.split(",", 1)[0].strip()

    # Cut at the earliest descriptive/prepositional clause marker.
    earliest_idx = None
    for marker in CLAUSE_MARKERS:
        idx = text.find(marker)
        if idx > 0 and (earliest_idx is None or idx < earliest_idx):
            earliest_idx = idx

    if earliest_idx is not None:
        text = text[:earliest_idx].strip()

    # Strip leading articles ('a ', 'an ', 'the ').
    tokens = [tok for tok in text.split() if tok]
    while tokens and tokens[0] in {"a", "an", "the"}:
        tokens.pop(0)
    if len(tokens) > 1:
        tokens = [tok for tok in tokens if tok not in STATE_ADJECTIVES] or tokens

    text = " ".join(tokens)
    for pattern, replacement in NAME_SYNONYMS:
        text = re.sub(pattern, replacement, text)
    return text


def location_key(location_text):
    """
    Stable identity for a free-text VLM location: '<relation>_<surface>' (e.g. 'on_table',
    'under_table', 'on_shelf'), so 'on the wooden table' and 'table surface next to a notebook'
    share one LOCATION node. Falls back to the full normalised text when no known surface is named.
    """
    text = (location_text or "").strip().lower()
    if not text:
        return ""
    if "unknown" in text:
        return "unknown"
    words = re.findall(r"[a-z]+", text)
    words = [w if w in SURFACE_WORDS or not (w.endswith("s") and w[:-1] in SURFACE_WORDS) else w[:-1]
             for w in words]  # 'desks' -> 'desk'
    surfaces = [(i, SURFACE_WORDS[w]) for i, w in enumerate(words) if w in SURFACE_WORDS]
    if not surfaces:
        return _normalize_key(text)
    idx, surface = surfaces[0]
    start = 0
    if surface == "floor":
        # 'on the floor next to a desk' is described by the furniture it is next to / under.
        later = [(i, s) for i, s in surfaces if i > idx and s != "floor"]
        if not later:
            return "on_floor"
        start = idx + 1
        idx, surface = later[0]
    rel = "on"
    # The relation is the preposition nearest to the surface word.
    for w in reversed(words[start:idx]):
        if w in ("under", "underneath", "beneath", "below"):
            rel = "under"; break
        if w in ("on", "onto", "atop", "top"):
            rel = "on"; break
        if w in ("in", "inside", "into") and not (words[start:idx][-1:] == ["front"]):
            rel = "in"; break
        if w in ("near", "beside", "next", "by", "against"):
            rel = "near"; break
    if start and rel == "on":
        rel = "near"  # 'on the floor ... <furniture>' is floor level by that furniture
    return f"{rel}_{surface}"


def same_place(key_a, key_b):
    """
    Two location keys describe the same physical spot. Floor-level positions next to or under
    the same furniture ('near_table', 'under_table') are treated as one place.
    """
    if not key_a or not key_b:
        return False
    if key_a == key_b:
        return True
    floor_level = ("near_", "under_")
    if key_a.startswith(floor_level) and key_b.startswith(floor_level):
        return key_a.split("_", 1)[1] == key_b.split("_", 1)[1]
    return False


_SURFACE_KEY_RE = re.compile(r"^(on|under|in|near)_(" + "|".join(sorted(set(SURFACE_WORDS.values()))) + r")$")


def is_surface_key(key):
    """True for keys that name a supporting surface ('on_table', 'near_chair', 'on_floor', ...).
    Free-text locations ('on top of a notebook') are inconclusive for movement reasoning."""
    return bool(_SURFACE_KEY_RE.match(key or ""))


def _loc_key_of_node(node_id):
    return (node_id or "")[4:] if (node_id or "").startswith("loc:") else ""


_NOT_PLURAL = {"glass", "dress", "bus", "gas", "lens", "class", "pass", "boss", "cross", "jeans", "scissors", "pants",
               "trousers", "shorts", "headphones", "glasses"}


def singular(word):
    """Conservative English singular: 'notebooks'->'notebook', 'shoes'->'shoe', 'boxes'->'box', 'batteries'->'battery'."""
    w = word.lower()
    if len(w) <= 3 or w in _NOT_PLURAL or w.endswith("ss") or not w.endswith("s"):
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("ches", "shes", "xes", "sses", "zes")):
        return w[:-2]
    return w[:-1]


# 'purple shoes' and 'a purple shoe' are the same pair; 'notebooks' (several) and 'notebook' (one) may be different things.
PAIRED_NOUNS = {"shoe", "sneaker", "sock", "glove", "slipper", "boot", "earphone", "headphone", "key"}


def _norm_token(token):
    sing = singular(token)
    return sing if sing in PAIRED_NOUNS else token


def singular_text(text):
    return " ".join(singular(t) for t in re.findall(r"[a-z0-9]+", (text or "").lower()))


def _extract_tokens_and_modifiers(name_text):
    """Return (content_tokens_list, modifiers_set, head_noun) for an object name (paired nouns are singularised)."""
    canonical = canonicalize_object_name(name_text)
    raw_tokens = _normalize_key(canonical).split("_")
    content_tokens = [_norm_token(COLOR_FAMILIES.get(t, t)) for t in raw_tokens if t and t not in STOPWORDS]
    modifiers = {t for t in content_tokens if t in DISTINGUISHING_MODIFIERS}
    head_noun = content_tokens[-1] if content_tokens else ""
    return content_tokens, modifiers, head_noun


def _names_are_compatible_same_object(candidate_name, existing_label):
    """
    Check whether candidate_name and existing_label refer to the same canonical object
    without merging objects that have conflicting modifiers (e.g., 'turquoise' vs 'clear').
    """
    cand_canonical = canonicalize_object_name(candidate_name)
    exist_canonical = canonicalize_object_name(existing_label)

    if not cand_canonical or not exist_canonical:
        return False

    if _normalize_key(cand_canonical) == _normalize_key(exist_canonical):
        return True

    cand_tokens, cand_mods, cand_head = _extract_tokens_and_modifiers(cand_canonical)
    exist_tokens, exist_mods, exist_head = _extract_tokens_and_modifiers(exist_canonical)

    if not cand_head or cand_head != exist_head:
        return False

    # Never merge if distinguishing modifiers (colors/materials) conflict. A name with no
    # modifier ('water bottle') may still match a more specific one ('black water bottle').
    if cand_mods and exist_mods and cand_mods != exist_mods:
        return False

    cand_set = set(cand_tokens)
    exist_set = set(exist_tokens)
    return cand_set.issubset(exist_set) or exist_set.issubset(cand_set)


def _connect(db_path=None):
    """Open a connection that is always closed when the `with` block exits (also on errors)."""
    conn = sqlite3.connect(db_path or DB_NAME, timeout=10)
    conn.row_factory = sqlite3.Row
    return closing(conn)


def _next_node_id(conn, prefix):
    """Next free '<prefix>:<n>' id. Uses the highest existing number, so gaps never cause collisions."""
    highest = 0
    for row in conn.execute("SELECT node_id FROM graph_nodes WHERE node_id LIKE ?", (prefix + ":%",)):
        tail = row[0][len(prefix) + 1:]
        if tail.isdigit():
            highest = max(highest, int(tail))
    return f"{prefix}:{highest + 1}"


def _insert_edge(conn, source_id, relation, target_id, created_at):
    conn.execute("""
        INSERT OR IGNORE INTO graph_edges (source_id, relation, target_id, created_at)
        VALUES (?, ?, ?, ?)
    """, (source_id, relation, target_id, created_at))


def create_graph_tables(db_path=None):
    """Create SQLite tables for graph nodes and edges without touching existing tables."""
    target_db = db_path or DB_NAME
    conn = sqlite3.connect(target_db)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS graph_nodes (
            node_id TEXT PRIMARY KEY,
            node_type TEXT NOT NULL,
            label TEXT NOT NULL,
            object_key TEXT,
            description TEXT,
            timestamp TEXT,
            confidence REAL,
            evidence_type TEXT,
            source_record_id INTEGER
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS graph_edges (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_id TEXT NOT NULL,
            relation TEXT NOT NULL,
            target_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE(source_id, relation, target_id)
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_edges_source ON graph_edges(source_id, relation)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_edges_target ON graph_edges(target_id, relation)")

    conn.commit()
    conn.close()


def _now_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def add_edge(source_id, relation, target_id, created_at=None, db_path=None):
    """Insert a directed edge (source_id -> relation -> target_id) if not already present."""
    target_db = db_path or DB_NAME
    edge_time = created_at or _now_iso()

    with _connect(target_db) as conn:
        _insert_edge(conn, source_id, relation, target_id, edge_time)
        conn.commit()


def _resolve_object_node_id(conn, object_name):
    """Find the OBJECT node an object name maps to (same rules as get_or_create_object_node)."""
    canonical = canonicalize_object_name(object_name) or object_name.strip().lower()
    node_id = f"obj:{_normalize_key(canonical)}"
    if conn.execute("SELECT 1 FROM graph_nodes WHERE node_id = ?", (node_id,)).fetchone():
        return node_id
    compatible = [
        row["node_id"]
        for row in conn.execute("SELECT node_id, label FROM graph_nodes WHERE node_type = 'OBJECT'")
        if _names_are_compatible_same_object(canonical, row["label"])
    ]
    return compatible[0] if len(compatible) == 1 else None


def get_or_create_object_node(object_name, description="", object_id=None, db_path=None, timestamp=None):
    """
    Create or retrieve a stable OBJECT node using canonical object-name resolution.
    Verbose names (e.g. 'turquoise water bottle with silver cap') resolve to their
    canonical form ('turquoise water bottle'), while conflicting modifiers
    (e.g. 'turquoise water bottle' vs 'clear water bottle') are never merged.
    """
    create_graph_tables(db_path)
    target_db = db_path or DB_NAME

    cleaned_name = object_name.strip()
    if not cleaned_name:
        raise ValueError("object_name cannot be empty.")

    canonical_name = canonicalize_object_name(cleaned_name) or cleaned_name.lower()

    with _connect(target_db) as conn:
        return _get_or_create_object_node(conn, cleaned_name, canonical_name, description, object_id, timestamp)


def _get_or_create_object_node(conn, cleaned_name, canonical_name, description, object_id, timestamp=None):
    if object_id:
        key = _normalize_key(object_id)
        node_id = f"obj:{key}"
        existing = conn.execute(
            "SELECT * FROM graph_nodes WHERE node_id = ?",
            (node_id,)
        ).fetchone()
    else:
        key = _normalize_key(canonical_name)
        node_id = f"obj:{key}"
        existing = conn.execute(
            "SELECT * FROM graph_nodes WHERE node_id = ?",
            (node_id,)
        ).fetchone()

        if existing is None:
            all_objects = conn.execute(
                "SELECT * FROM graph_nodes WHERE node_type = 'OBJECT'"
            ).fetchall()
            compatible = [
                row for row in all_objects
                if _names_are_compatible_same_object(canonical_name, row["label"])
            ]
            if len(compatible) == 1:
                existing = compatible[0]
                node_id = existing["node_id"]

    # If the original name was more verbose than the canonical name and no description
    # was supplied, preserve the full original phrasing as description context.
    effective_description = description.strip() if description else ""
    if not effective_description and cleaned_name.lower() != canonical_name.lower():
        effective_description = cleaned_name

    if existing is None:
        conn.execute("""
            INSERT INTO graph_nodes
            (node_id, node_type, label, object_key, description, timestamp)
            VALUES (?, 'OBJECT', ?, ?, ?, ?)
        """, (node_id, canonical_name, key, effective_description, timestamp or _now_iso()))
        conn.commit()
    elif effective_description and not existing["description"]:
        conn.execute("""
            UPDATE graph_nodes
            SET description = ?
            WHERE node_id = ?
        """, (effective_description, node_id))
        conn.commit()

    return node_id


def get_or_create_location_node(location_name, db_path=None, timestamp=None):
    """
    Create or retrieve a LOCATION node. Nodes are keyed by `location_key`, so different VLM
    phrasings of the same surface share one node; the first phrasing seen becomes the label.
    """
    create_graph_tables(db_path)
    target_db = db_path or DB_NAME

    cleaned_location = location_name.strip()
    if not cleaned_location:
        raise ValueError("location_name cannot be empty.")

    node_id = f"loc:{location_key(cleaned_location)}"

    with _connect(target_db) as conn:
        existing = conn.execute(
            "SELECT 1 FROM graph_nodes WHERE node_id = ?",
            (node_id,)
        ).fetchone()

        if existing is None:
            conn.execute("""
                INSERT INTO graph_nodes
                (node_id, node_type, label, timestamp)
                VALUES (?, 'LOCATION', ?, ?)
            """, (node_id, cleaned_location, timestamp or _now_iso()))
            conn.commit()

    return node_id


def _unresolved_events(conn, object_node_id, before=None):
    """
    MOVEMENT_EVENT nodes of this object (linked directly via HAS_MOVEMENT_EVENT, or via
    OBSERVATION -> FOLLOWED_BY for older data) that have no RESULTED_IN edge yet.
    With `before`, only events strictly earlier than that timestamp are returned.
    """
    rows = conn.execute("""
        SELECT DISTINCT evt.node_id, evt.timestamp
        FROM graph_nodes evt
        LEFT JOIN graph_edges res
          ON res.source_id = evt.node_id AND res.relation = 'RESULTED_IN'
        WHERE evt.node_type = 'MOVEMENT_EVENT'
          AND res.id IS NULL
          AND (
            evt.node_id IN (SELECT target_id FROM graph_edges
                            WHERE source_id = ? AND relation = 'HAS_MOVEMENT_EVENT')
            OR evt.node_id IN (SELECT fb.target_id FROM graph_edges fb
                               JOIN graph_edges has_obs ON has_obs.target_id = fb.source_id
                               WHERE has_obs.source_id = ? AND has_obs.relation = 'HAS_OBSERVATION'
                                 AND fb.relation = 'FOLLOWED_BY')
          )
        ORDER BY evt.timestamp ASC, evt.node_id ASC
    """, (object_node_id, object_node_id)).fetchall()
    return [r["node_id"] for r in rows if before is None or r["timestamp"] < before]


def _get_unresolved_movement_events(object_node_id, db_path=None):
    """Public wrapper kept for existing callers."""
    with _connect(db_path or DB_NAME) as conn:
        return _unresolved_events(conn, object_node_id)


def _latest_observation(conn, object_node_id, before=None, at_or_before=None):
    """Latest OBSERVATION of the object (with its LOCATION id), optionally bounded in time."""
    sql = """
        SELECT obs.node_id AS observation_id, obs.timestamp AS observed_at,
               obs_at.target_id AS location_node_id, loc.label AS location
        FROM graph_edges has_obs
        JOIN graph_nodes obs ON obs.node_id = has_obs.target_id AND obs.node_type = 'OBSERVATION'
        LEFT JOIN graph_edges obs_at ON obs_at.source_id = obs.node_id AND obs_at.relation = 'OBSERVED_AT'
        LEFT JOIN graph_nodes loc ON loc.node_id = obs_at.target_id
        WHERE has_obs.source_id = ? AND has_obs.relation = 'HAS_OBSERVATION'
    """
    params = [object_node_id]
    if before is not None:
        sql += " AND obs.timestamp < ?"
        params.append(before)
    if at_or_before is not None:
        sql += " AND obs.timestamp <= ?"
        params.append(at_or_before)
    sql += " ORDER BY obs.timestamp DESC, obs.rowid DESC LIMIT 1"
    return conn.execute(sql, params).fetchone()


def _create_movement_event(conn, object_node_id, from_obs, description, timestamp,
                           confidence, evidence_type):
    """
    Insert a MOVEMENT_EVENT and its edges:
      OBJECT -HAS_MOVEMENT_EVENT-> EVENT, PREV_OBSERVATION -FOLLOWED_BY-> EVENT,
      EVENT -MOVED_FROM-> previous LOCATION.
    The destination stays unknown until an EVENT -RESULTED_IN-> OBSERVATION edge is added.
    """
    evt_node_id = _next_node_id(conn, "evt")
    conn.execute("""
        INSERT INTO graph_nodes
        (node_id, node_type, label, description, timestamp, confidence, evidence_type)
        VALUES (?, 'MOVEMENT_EVENT', 'movement_event', ?, ?, ?, ?)
    """, (evt_node_id, description, timestamp, confidence, evidence_type))
    _insert_edge(conn, object_node_id, "HAS_MOVEMENT_EVENT", evt_node_id, timestamp)
    if from_obs is not None:
        _insert_edge(conn, from_obs["observation_id"], "FOLLOWED_BY", evt_node_id, timestamp)
        if from_obs["location_node_id"]:
            _insert_edge(conn, evt_node_id, "MOVED_FROM", from_obs["location_node_id"], timestamp)
    return evt_node_id


def record_graph_observation(
    object_name,
    location,
    description="",
    observed_at=None,
    confidence=0.5,
    evidence_type="vlm_image",
    source_record_id=None,
    object_id=None,
    db_path=None,
    corroborated=False,
):
    """
    Record a new OBSERVATION node in the graph without overwriting prior observations.
    Creates:
      - OBJECT -> HAS_OBSERVATION -> OBSERVATION
      - OBSERVATION -> OBSERVED_AT -> LOCATION
      - MOVEMENT_EVENT -> RESULTED_IN -> OBSERVATION for movement events that happened
        strictly before this observation and are still unresolved
      - if no movement was pending but the object is now seen on a different surface than
        its previous observation, an explicit 'inferred_location_change' MOVEMENT_EVENT
        (FOLLOWED_BY from the previous observation, RESULTED_IN this one)
    """
    create_graph_tables(db_path)
    target_db = db_path or DB_NAME

    if not isinstance(object_name, str) or not object_name.strip():
        raise ValueError("object_name must be a non-empty string.")
    if not isinstance(location, str) or not location.strip():
        raise ValueError("location must be a non-empty string.")

    if source_record_id is not None:
        with _connect(target_db) as conn:
            existing_obs = conn.execute(
                """
                SELECT node_id FROM graph_nodes
                WHERE node_type = 'OBSERVATION' AND source_record_id = ?
                LIMIT 1
                """,
                (source_record_id,)
            ).fetchone()
        if existing_obs is not None:
            return existing_obs[0]

    obs_time = observed_at or _now_iso()
    obj_node_id = get_or_create_object_node(
        object_name=object_name,
        description=description,
        object_id=object_id,
        db_path=target_db,
        timestamp=obs_time,
    )
    loc_node_id = get_or_create_location_node(
        location_name=location,
        db_path=target_db,
        timestamp=obs_time,
    )

    with _connect(target_db) as conn:
        return _insert_observation(
            conn, obj_node_id, loc_node_id, object_name, location, description,
            obs_time, confidence, evidence_type, source_record_id, corroborated,
        )


def _insert_observation(conn, obj_node_id, loc_node_id, object_name, location, description,
                        obs_time, confidence, evidence_type, source_record_id, corroborated=False):
    dup_obs = conn.execute("""
        SELECT obs.node_id
        FROM graph_edges has_obs
        JOIN graph_nodes obs
          ON obs.node_id = has_obs.target_id
         AND obs.node_type = 'OBSERVATION'
        JOIN graph_edges obs_at
          ON obs_at.source_id = obs.node_id
         AND obs_at.relation = 'OBSERVED_AT'
        WHERE has_obs.source_id = ?
          AND has_obs.relation = 'HAS_OBSERVATION'
          AND obs_at.target_id = ?
          AND obs.timestamp = ?
        LIMIT 1
    """, (obj_node_id, loc_node_id, obs_time)).fetchone()
    if dup_obs is not None:
        return dup_obs[0]

    obj_label_row = conn.execute(
        "SELECT label FROM graph_nodes WHERE node_id = ?",
        (obj_node_id,)
    ).fetchone()
    canonical_label = obj_label_row[0] if obj_label_row else object_name.strip()

    unresolved_events = _unresolved_events(conn, obj_node_id, before=obs_time)
    previous = _latest_observation(conn, obj_node_id, before=obs_time)
    same_frame = _latest_observation(conn, obj_node_id, at_or_before=obs_time)
    if same_frame is not None and same_frame["observed_at"] == obs_time:
        # The object was already recorded in this same snapshot: keep this as an extra
        # observation but let the first sighting of the frame drive movement inference.
        previous = None

    obs_node_id = _next_node_id(conn, "obs")

    conn.execute("""
        INSERT INTO graph_nodes
        (node_id, node_type, label, description, timestamp,
         confidence, evidence_type, source_record_id)
        VALUES (?, 'OBSERVATION', ?, ?, ?, ?, ?, ?)
    """, (
        obs_node_id,
        f"{canonical_label} @ {location.strip()}",
        description,
        obs_time,
        confidence,
        evidence_type,
        source_record_id,
    ))
    _insert_edge(conn, obj_node_id, "HAS_OBSERVATION", obs_node_id, obs_time)
    _insert_edge(conn, obs_node_id, "OBSERVED_AT", loc_node_id, obs_time)

    for evt_id in unresolved_events:
        _insert_edge(conn, evt_id, "RESULTED_IN", obs_node_id, obs_time)

    new_key = _loc_key_of_node(loc_node_id)
    if (
        not unresolved_events
        and previous is not None
        and previous["location_node_id"]
        and is_surface_key(new_key)
        and is_surface_key(_loc_key_of_node(previous["location_node_id"]))
    ):
        prev_key = _loc_key_of_node(previous["location_node_id"])
        if not same_place(prev_key, new_key):
            # A different place without any observed pick-up. Accept it as a relocation only when
            # independent evidence corroborates it (tracker saw a person handle this object type);
            # otherwise it stays a single conflicting sighting until seen there again.
            if corroborated:
                _record_inferred_move(conn, obj_node_id, previous, obs_node_id, location, obs_time,
                                      confidence, "tracker saw a person handle the object")
        else:
            # Seen at the same new place twice in a row: the earlier, unconfirmed sighting is now
            # confirmed as a relocation from the place before it.
            before_prev = _latest_observation(conn, obj_node_id, before=previous["observed_at"])
            already = conn.execute(
                "SELECT 1 FROM graph_edges WHERE target_id = ? AND relation = 'RESULTED_IN'",
                (previous["observation_id"],),
            ).fetchone()
            if (
                before_prev is not None and not already and before_prev["location_node_id"]
                and is_surface_key(_loc_key_of_node(before_prev["location_node_id"]))
                and not same_place(_loc_key_of_node(before_prev["location_node_id"]), new_key)
            ):
                _record_inferred_move(conn, obj_node_id, before_prev, previous["observation_id"],
                                      previous["location"], previous["observed_at"], confidence,
                                      "seen at the new place in consecutive snapshots")

    conn.commit()
    return obs_node_id


def _record_inferred_move(conn, obj_node_id, from_obs, to_obs_id, to_location, when, confidence, basis):
    evt_id = _create_movement_event(
        conn, obj_node_id, from_obs,
        description=(
            f"Seen at a new location ({to_location.strip()}); previously at {from_obs['location']}. "
            f"The move itself was not observed ({basis})."
        ),
        timestamp=when,
        confidence=confidence,
        evidence_type="inferred_location_change",
    )
    _insert_edge(conn, evt_id, "RESULTED_IN", to_obs_id, when)
    return evt_id


TONE_FAMILIES = {
    "black": "dark", "purple": "dark", "brown": "dark", "grey": "dark",
    "white": "light", "silver": "light", "clear": "light",
}


def link_possible_duplicate_objects(db_path=None, max_gap_s=20.0):
    """
    Conservative duplicate detection between OBJECT nodes that entity resolution (correctly) refused
    to merge because their colour words conflict. Two objects get OBJECT -POSSIBLY_SAME_AS-> OBJECT
    (later -> earlier, like people) only when ALL of this holds:
      same singular head noun AND either different colour words from the SAME tone family (black vs purple:
      one dark pair of shoes described two ways) or a singular/plural mismatch ('notebook' vs 'notebooks');
      never observed in the same snapshot (so they cannot be two things seen together); observations at
      most `max_gap_s` seconds apart.
    The objects stay separate nodes; nothing is merged or deleted. Idempotent. Returns the new links.
    """
    create_graph_tables(db_path)
    made = []
    with _connect(db_path or DB_NAME) as conn:
        objs = conn.execute("SELECT node_id, label FROM graph_nodes WHERE node_type = 'OBJECT'").fetchall()
        times = {}
        for o in objs:
            rows = conn.execute("""
                SELECT obs.timestamp FROM graph_edges e JOIN graph_nodes obs ON obs.node_id = e.target_id
                WHERE e.source_id = ? AND e.relation = 'HAS_OBSERVATION'
            """, (o["node_id"],)).fetchall()
            times[o["node_id"]] = sorted(r["timestamp"] for r in rows)
        for a, b in itertools_combinations(objs):
            _, ma, ha = _extract_tokens_and_modifiers(a["label"])
            _, mb, hb = _extract_tokens_and_modifiers(b["label"])
            if not ha or not hb or singular(ha) != singular(hb):
                continue
            number_mismatch = ha != hb
            colour_conflict = bool(ma) and bool(mb) and ma != mb
            if colour_conflict:
                tones = {TONE_FAMILIES.get(m) for m in ma | mb}
                if None in tones or len(tones) != 1:
                    continue
            elif not number_mismatch:
                continue
            ta, tb = times[a["node_id"]], times[b["node_id"]]
            if not ta or not tb or set(ta) & set(tb):
                continue
            gap = min(abs((datetime.fromisoformat(x) - datetime.fromisoformat(y)).total_seconds()) for x in ta for y in tb)
            if gap > max_gap_s:
                continue
            later, earlier = (a, b) if ta[0] > tb[0] else (b, a)
            _insert_edge(conn, later["node_id"], "POSSIBLY_SAME_AS", earlier["node_id"], max(ta[0], tb[0]))
            made.append((later["label"], earlier["label"], round(gap, 1)))
        conn.commit()
    return made


def itertools_combinations(seq):
    for i in range(len(seq)):
        for j in range(i + 1, len(seq)):
            yield seq[i], seq[j]


def link_observation_record(obs_node_id, record_id, db_path=None):
    """
    Make sure the OBSERVATION node points at a flat-table row. Returns the record id the node is
    linked to (an already-linked node keeps its original row).
    """
    with _connect(db_path or DB_NAME) as conn:
        row = conn.execute(
            "SELECT source_record_id FROM graph_nodes WHERE node_id = ?", (obs_node_id,)
        ).fetchone()
        if row is None:
            raise ValueError(f"Observation node '{obs_node_id}' does not exist.")
        if row["source_record_id"] is not None:
            return row["source_record_id"]
        conn.execute(
            "UPDATE graph_nodes SET source_record_id = ? WHERE node_id = ?", (record_id, obs_node_id)
        )
        conn.commit()
        return record_id


def sync_observations_to_graph(db_path=None):
    """
    Import any rows from the flat `observations` table that are not yet linked
    in `graph_nodes` (via `source_record_id`), preserving full history.
    """
    create_graph_tables(db_path)
    target_db = db_path or DB_NAME

    conn = sqlite3.connect(target_db)
    conn.row_factory = sqlite3.Row

    table_check = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='observations'"
    ).fetchone()
    if table_check is None:
        conn.close()
        return 0

    rows = conn.execute("""
        SELECT o.*
        FROM observations o
        LEFT JOIN graph_nodes g
          ON g.node_type = 'OBSERVATION'
         AND g.source_record_id = o.id
        WHERE g.node_id IS NULL
        ORDER BY o.observed_at ASC, o.id ASC
    """).fetchall()
    conn.close()

    synced_count = 0
    for row in rows:
        record_graph_observation(
            object_name=row["object_name"],
            location=row["location"],
            description=row["description"] or "",
            observed_at=row["observed_at"],
            confidence=row["confidence"],
            evidence_type=row["evidence_type"],
            source_record_id=row["id"],
            db_path=target_db,
        )
        synced_count += 1

    return synced_count


def record_movement_event(
    object_name=None,
    from_observation_id=None,
    description="Suspected movement detected",
    timestamp=None,
    confidence=0.5,
    evidence_type="frame_diff",
    object_id=None,
    db_path=None,
):
    """
    Record a MOVEMENT_EVENT for an object:
      - OBJECT -> HAS_MOVEMENT_EVENT -> MOVEMENT_EVENT
      - latest (or specified) OBSERVATION -> FOLLOWED_BY -> MOVEMENT_EVENT
      - MOVEMENT_EVENT -> MOVED_FROM -> previous LOCATION
    Never invents a destination: the event stays unresolved until a later observation
    adds MOVEMENT_EVENT -> RESULTED_IN -> OBSERVATION. If the object already has an
    unresolved movement event, that event is returned instead of creating a duplicate.
    """
    create_graph_tables(db_path)
    target_db = db_path or DB_NAME
    evt_time = timestamp or _now_iso()

    if from_observation_id is None and not object_name and not object_id:
        raise ValueError("Provide either object_name/object_id or from_observation_id.")

    with _connect(target_db) as conn:
        from_obs = None
        if from_observation_id is not None:
            owner = conn.execute(
                "SELECT source_id FROM graph_edges WHERE target_id = ? AND relation = 'HAS_OBSERVATION'",
                (from_observation_id,),
            ).fetchone()
            if owner is None:
                raise ValueError(f"Observation '{from_observation_id}' is not linked to an object.")
            obj_node_id = owner["source_id"]
            from_obs = conn.execute("""
                SELECT obs.node_id AS observation_id, obs.timestamp AS observed_at,
                       obs_at.target_id AS location_node_id, loc.label AS location
                FROM graph_nodes obs
                LEFT JOIN graph_edges obs_at ON obs_at.source_id = obs.node_id AND obs_at.relation = 'OBSERVED_AT'
                LEFT JOIN graph_nodes loc ON loc.node_id = obs_at.target_id
                WHERE obs.node_id = ?
            """, (from_observation_id,)).fetchone()
        else:
            if object_id:
                obj_node_id = f"obj:{_normalize_key(object_id)}"
            else:
                obj_node_id = _resolve_object_node_id(conn, object_name)
            from_obs = None
            if obj_node_id is not None:
                from_obs = (
                    _latest_observation(conn, obj_node_id, at_or_before=evt_time)
                    or _latest_observation(conn, obj_node_id)
                )
            if from_obs is None:
                # Never seen at rest: there is no known location it could have been moved from.
                log.info("'%s' seen being carried but never seen at rest; no movement event.", object_name or object_id)
                return None

        pending = _unresolved_events(conn, obj_node_id)
        if pending:
            log.info("Movement for %s already pending as %s; not creating a duplicate.", obj_node_id, pending[-1])
            return pending[-1]

        dup_evt = conn.execute("""
            SELECT evt.node_id
            FROM graph_edges e
            JOIN graph_nodes evt ON evt.node_id = e.target_id AND evt.node_type = 'MOVEMENT_EVENT'
            WHERE e.source_id = ? AND e.relation = 'HAS_MOVEMENT_EVENT'
              AND evt.description = ? AND evt.timestamp = ?
            LIMIT 1
        """, (obj_node_id, description, evt_time)).fetchone()
        if dup_evt is not None:
            return dup_evt["node_id"]

        evt_node_id = _create_movement_event(
            conn, obj_node_id, from_obs, description, evt_time, confidence, evidence_type,
        )
        conn.commit()
        return evt_node_id


def mark_missing_objects_at_location(
    location,
    observed_objects,
    snapshot_valid=True,
    timestamp=None,
    db_path=None,
):
    """
    After a valid VLM snapshot of a monitored location, check whether any objects
    whose latest observation was at `location` are missing from `observed_objects`.
    For each missing object, create a suspected MOVEMENT_EVENT with an unknown
    destination (never a confirmed relocation).

    Safety requirement: Never interpret a failed, incomplete, or empty VLM response
    as proof that objects are missing.
    """
    if not snapshot_valid or observed_objects is None:
        return []

    if not isinstance(location, str) or not location.strip():
        return []

    # Accept either {"observations": [...]} or a list of dicts/strings.
    if isinstance(observed_objects, dict):
        if not isinstance(observed_objects.get("observations"), list):
            return []
        raw_items = observed_objects["observations"]
    elif isinstance(observed_objects, list):
        raw_items = observed_objects
    else:
        return []

    # Do not mark objects missing on an empty observation list.
    if not raw_items:
        return []

    monitored_loc_key = location_key(location)
    monitored_loc_id = f"loc:{monitored_loc_key}"

    present_canonical_names = []
    for item in raw_items:
        if isinstance(item, str):
            name = item.strip()
            item_loc = location.strip()
        elif isinstance(item, dict):
            name = (item.get("object_name") or "").strip()
            item_loc = (item.get("location") or location).strip()
        else:
            continue

        if not name:
            continue

        if location_key(item_loc) == monitored_loc_key:
            present_canonical_names.append(canonicalize_object_name(name) or name.lower())

    # If no valid objects were parsed for the monitored location, treat the snapshot
    # as inconclusive rather than marking everything missing.
    if not present_canonical_names:
        return []

    create_graph_tables(db_path)
    target_db = db_path or DB_NAME
    evt_time = timestamp or _now_iso()

    candidates = []
    with _connect(target_db) as conn:
        obj_rows = conn.execute(
            "SELECT node_id, label FROM graph_nodes WHERE node_type = 'OBJECT'"
        ).fetchall()
        for obj in obj_rows:
            latest_obs = _latest_observation(conn, obj["node_id"])
            if latest_obs and latest_obs["location_node_id"] == monitored_loc_id:
                candidates.append({
                    "object_id": obj["node_id"],
                    "object_name": obj["label"],
                    "latest_observation_id": latest_obs["observation_id"],
                })

    flagged_events = []
    for cand in candidates:
        still_present = any(
            _names_are_compatible_same_object(present_name, cand["object_name"])
            for present_name in present_canonical_names
        )
        if still_present:
            continue

        # Avoid adding duplicate unresolved movement events on the same observation.
        unresolved = _get_unresolved_movement_events(cand["object_id"], db_path=target_db)
        if unresolved:
            continue

        evt_id = record_movement_event(
            from_observation_id=cand["latest_observation_id"],
            description=(
                f'Object not visible in subsequent snapshot of "{location.strip()}"; '
                "suspected movement to unknown destination"
            ),
            timestamp=evt_time,
            confidence=0.5,
            evidence_type="missing_from_snapshot",
            db_path=target_db,
        )
        flagged_events.append({
            "object_id": cand["object_id"],
            "object_name": cand["object_name"],
            "from_observation_id": cand["latest_observation_id"],
            "event_id": evt_id,
        })

    return flagged_events


def record_person_sighting(person_key, timestamp=None, status="new", possibly_same_as=None,
                           track_ids=(), db_path=None):
    """
    Ensure a persistent PERSON node 'person:<key>' exists for a re-identified person identity
    (P1, P2, ...). Tracker ids are stored only as context; they are not identities.
    An identity that could not be confirmed as an earlier person gets
    PERSON -POSSIBLY_SAME_AS-> PERSON instead of being merged.
    """
    create_graph_tables(db_path)
    seen_at = timestamp or _now_iso()
    person_id = f"person:{person_key}"
    with _connect(db_path or DB_NAME) as conn:
        if conn.execute("SELECT 1 FROM graph_nodes WHERE node_id = ?", (person_id,)).fetchone() is None:
            note = {"new": "first appearance", "reidentified": "re-identified by appearance",
                    "uncertain": "identity uncertain (could not be confirmed as an earlier person)"}.get(status, status)
            conn.execute("""
                INSERT INTO graph_nodes (node_id, node_type, label, description, timestamp, evidence_type, confidence)
                VALUES (?, 'PERSON', ?, ?, ?, 'tracker_person_reid', ?)
            """, (person_id, f"person {person_key}",
                  f"Person {person_key}: {note}; tracker tracklets {list(track_ids)}",
                  seen_at, 0.5 if status == "uncertain" else 1.0))
        if possibly_same_as:
            _insert_edge(conn, person_id, "POSSIBLY_SAME_AS", f"person:{possibly_same_as}", seen_at)
        conn.commit()
    return person_id


def record_person_attributes(attributes, timestamp=None, person_label="person", db_path=None, person_key=None):
    """
    Attach clothing the VLM reported as worn on a body to a person entity:
      PERSON -WEARING-> ATTRIBUTE (e.g. 'orange shirt', 'blue jeans').
    Clothing is never stored as a separate OBJECT. With `person_key` (a re-identified identity such
    as 'P1') it goes to that PERSON; without tracker identities (legacy) it goes to 'person:1'.
    `attributes` is a list of {"object_name", "description"} dicts. Returns the PERSON node id.
    """
    items = [a for a in (attributes or []) if isinstance(a, dict) and (a.get("object_name") or "").strip()]
    if not items:
        return None
    create_graph_tables(db_path)
    seen_at = timestamp or _now_iso()
    person_id = f"person:{person_key}" if person_key else "person:1"
    with _connect(db_path or DB_NAME) as conn:
        if conn.execute("SELECT 1 FROM graph_nodes WHERE node_id = ?", (person_id,)).fetchone() is None:
            conn.execute("""
                INSERT INTO graph_nodes (node_id, node_type, label, description, timestamp, evidence_type)
                VALUES (?, 'PERSON', ?, 'Person visible in the video (clothing attached as attributes)', ?, 'vlm_image')
            """, (person_id, f"person {person_key}" if person_key else person_label, seen_at))
        for item in items:
            name = canonicalize_object_name(item["object_name"]) or item["object_name"].strip().lower()
            attr_id = f"attr:{_normalize_key(name)}"
            if conn.execute("SELECT 1 FROM graph_nodes WHERE node_id = ?", (attr_id,)).fetchone() is None:
                conn.execute("""
                    INSERT INTO graph_nodes (node_id, node_type, label, description, timestamp, evidence_type)
                    VALUES (?, 'ATTRIBUTE', ?, ?, ?, 'vlm_image')
                """, (attr_id, name, (item.get("description") or "").strip(), seen_at))
            _insert_edge(conn, person_id, "WEARING", attr_id, seen_at)
        conn.commit()
    return person_id


def get_person_attributes(db_path=None, up_to=None):
    """Return [{'person_id', 'label', 'first_seen', 'clothing': [...]}] from PERSON/WEARING nodes."""
    create_graph_tables(db_path)
    with _connect(db_path or DB_NAME) as conn:
        people = conn.execute("SELECT * FROM graph_nodes WHERE node_type = 'PERSON' ORDER BY rowid").fetchall()
        out = []
        for p in people:
            if up_to is not None and p["timestamp"] > up_to:
                continue
            attrs = conn.execute("""
                SELECT a.label, e.created_at AS seen_at FROM graph_edges e
                JOIN graph_nodes a ON a.node_id = e.target_id
                WHERE e.source_id = ? AND e.relation = 'WEARING'
                ORDER BY e.id
            """, (p["node_id"],)).fetchall()
            maybe = conn.execute("""
                SELECT n.label FROM graph_edges e JOIN graph_nodes n ON n.node_id = e.target_id
                WHERE e.source_id = ? AND e.relation = 'POSSIBLY_SAME_AS'
            """, (p["node_id"],)).fetchall()
            out.append({
                "person_id": p["node_id"], "label": p["label"], "first_seen": p["timestamp"],
                "clothing": [a["label"] for a in attrs if up_to is None or a["seen_at"] <= up_to],
                "possibly_same_as": [m["label"] for m in maybe],
            })
        return out


def _format_age_seconds(total_seconds):
    """Convert a non-negative integer number of seconds into a readable age string."""
    if total_seconds < 0:
        return "0 seconds ago"

    if total_seconds < 60:
        unit = "second" if total_seconds == 1 else "seconds"
        return f"{total_seconds} {unit} ago"

    total_minutes = total_seconds // 60
    if total_minutes < 60:
        unit = "minute" if total_minutes == 1 else "minutes"
        return f"{total_minutes} {unit} ago"

    total_hours = total_minutes // 60
    remaining_minutes = total_minutes % 60
    if total_hours < 24:
        hour_unit = "hour" if total_hours == 1 else "hours"
        min_unit = "minute" if remaining_minutes == 1 else "minutes"
        return f"{total_hours} {hour_unit}, {remaining_minutes} {min_unit} ago"

    total_days = total_hours // 24
    remaining_hours = total_hours % 24
    day_unit = "day" if total_days == 1 else "days"
    hour_unit = "hour" if remaining_hours == 1 else "hours"
    return f"{total_days} {day_unit}, {remaining_hours} {hour_unit} ago"


def calculate_freshness_and_confidence(
    observed_at_text,
    base_confidence,
    has_unresolved_movement=False,
    reference_time=None,
):
    """
    Compute freshness tier ('fresh', 'aging', 'stale', or 'uncertain') and
    heuristic effective confidence at recall time using observation confidence,
    age, and unresolved movement status.
    """
    recorded_conf = float(base_confidence) if base_confidence is not None else 0.5
    age_seconds = None
    age_text = None

    if observed_at_text:
        try:
            observed_dt = datetime.fromisoformat(observed_at_text)
            if reference_time is not None:
                ref_dt = (
                    datetime.fromisoformat(reference_time)
                    if isinstance(reference_time, str)
                    else reference_time
                )
            else:
                ref_dt = (
                    datetime.now().astimezone()
                    if observed_dt.tzinfo is not None
                    else datetime.now()
                )
            age_seconds = max(0, int((ref_dt - observed_dt).total_seconds()))
            age_text = _format_age_seconds(age_seconds)
        except (ValueError, TypeError):
            age_seconds = None
            age_text = None

    if has_unresolved_movement or age_seconds is None:
        tier = "uncertain"
        multiplier = UNCERTAIN_CONFIDENCE_MULTIPLIER
    elif age_seconds < FRESH_MAX_SECONDS:
        tier = "fresh"
        multiplier = FRESH_CONFIDENCE_MULTIPLIER
    elif age_seconds < AGING_MAX_SECONDS:
        tier = "aging"
        multiplier = AGING_CONFIDENCE_MULTIPLIER
    else:
        tier = "stale"
        multiplier = STALE_CONFIDENCE_MULTIPLIER

    effective_conf = round(recorded_conf * multiplier, 2)

    return {
        "freshness_tier": tier,
        "effective_confidence": effective_conf,
        "recorded_confidence": recorded_conf,
        "age_seconds": age_seconds,
        "age_text": age_text,
    }


def find_matching_graph_objects(query_name, db_path=None):
    """
    Find OBJECT nodes matching query_name via canonical resolution or
    case-insensitive substring matching.
    """
    create_graph_tables(db_path)
    target_db = db_path or DB_NAME

    cleaned = query_name.strip()
    canonical_query = canonicalize_object_name(cleaned) or cleaned.lower()

    conn = sqlite3.connect(target_db)
    conn.row_factory = sqlite3.Row

    all_objects = conn.execute("""
        SELECT node_id, label, object_key, description
        FROM graph_nodes
        WHERE node_type = 'OBJECT'
        ORDER BY LOWER(label) ASC, node_id ASC
    """).fetchall()
    conn.close()

    # 0. An exact canonical label match wins over looser matches.
    exact = [dict(r) for r in all_objects if r["label"].lower() == canonical_query.lower()]
    if exact:
        return exact

    # 1. Check for substring matches against raw or canonical query (plural-insensitive).
    q_raw, q_can = singular_text(cleaned), singular_text(canonical_query)
    substring_matches = [
        dict(r) for r in all_objects
        if q_raw in singular_text(r["label"]) or q_can in singular_text(r["label"])
    ]
    if substring_matches:
        return substring_matches

    # 2. Check for canonical compatibility (e.g. verbose query matching shorter stored label).
    compatible_matches = [
        dict(r) for r in all_objects
        if _names_are_compatible_same_object(canonical_query, r["label"])
    ]
    return compatible_matches


def get_object_graph_history(object_node_id, db_path=None):
    """
    Traverse the graph for a given OBJECT node and return its ordered observation
    and movement history.
    """
    create_graph_tables(db_path)
    target_db = db_path or DB_NAME

    conn = sqlite3.connect(target_db)
    conn.row_factory = sqlite3.Row

    obj_row = conn.execute(
        "SELECT * FROM graph_nodes WHERE node_id = ? AND node_type = 'OBJECT'",
        (object_node_id,)
    ).fetchone()

    if obj_row is None:
        conn.close()
        return None

    obs_rows = conn.execute("""
        SELECT
            obs.node_id AS observation_id,
            obs.description AS description,
            obs.timestamp AS observed_at,
            obs.confidence AS confidence,
            obs.evidence_type AS evidence_type,
            obs.source_record_id AS source_record_id,
            loc.node_id AS location_node_id,
            loc.label AS location
        FROM graph_edges has_obs
        JOIN graph_nodes obs
          ON obs.node_id = has_obs.target_id
         AND obs.node_type = 'OBSERVATION'
        LEFT JOIN graph_edges obs_at
          ON obs_at.source_id = obs.node_id
         AND obs_at.relation = 'OBSERVED_AT'
        LEFT JOIN graph_nodes loc
          ON loc.node_id = obs_at.target_id
         AND loc.node_type = 'LOCATION'
        WHERE has_obs.source_id = ?
          AND has_obs.relation = 'HAS_OBSERVATION'
        ORDER BY obs.timestamp ASC, obs.rowid ASC
    """, (object_node_id,)).fetchall()

    observations = []
    for obs in obs_rows:
        obs_dict = dict(obs)

        events = conn.execute("""
            SELECT
                evt.node_id AS event_id,
                evt.description AS description,
                evt.timestamp AS timestamp,
                evt.confidence AS confidence,
                evt.evidence_type AS evidence_type,
                res_obs.node_id AS resulted_in_observation_id,
                res_loc.label AS resulted_in_location
            FROM graph_edges fb
            JOIN graph_nodes evt
              ON evt.node_id = fb.target_id
             AND evt.node_type = 'MOVEMENT_EVENT'
            LEFT JOIN graph_edges res
              ON res.source_id = evt.node_id
             AND res.relation = 'RESULTED_IN'
            LEFT JOIN graph_nodes res_obs
              ON res_obs.node_id = res.target_id
             AND res_obs.node_type = 'OBSERVATION'
            LEFT JOIN graph_edges res_at
              ON res_at.source_id = res_obs.node_id
             AND res_at.relation = 'OBSERVED_AT'
            LEFT JOIN graph_nodes res_loc
              ON res_loc.node_id = res_at.target_id
             AND res_loc.node_type = 'LOCATION'
            WHERE fb.source_id = ?
              AND fb.relation = 'FOLLOWED_BY'
            ORDER BY evt.timestamp ASC, evt.rowid ASC
        """, (obs_dict["observation_id"],)).fetchall()

        obs_dict["movement_events"] = [dict(e) for e in events]
        observations.append(obs_dict)

    conn.close()

    return {
        "object": dict(obj_row),
        "observations": observations,
    }


def _format_display_timestamp(ts_text):
    """Format video-relative epoch timestamps (2000-01-01T...) as 't=11.0s', leaving wall-clock timestamps as-is."""
    if not ts_text or not isinstance(ts_text, str):
        return str(ts_text or "")
    if ts_text.startswith("2000-01-01T"):
        try:
            dt = datetime.fromisoformat(ts_text)
            epoch = datetime(2000, 1, 1, tzinfo=dt.tzinfo)
            sec = max(0.0, (dt - epoch).total_seconds())
            return f"t={sec:.1f}s"
        except Exception:
            pass
    return ts_text


def recall_from_graph(query_name, db_path=None, reference_time=None):
    """
    Retrieve an object's spatial memory through graph relationships and
    distinguish:
      - Last observed location
      - Suspected movement
      - Unknown or unconfirmed destination
      - Newly observed location
      - Freshness tier ('fresh', 'aging', 'stale', 'uncertain') and effective confidence
    """
    cleaned = query_name.strip()
    if not cleaned:
        return {
            "status": "invalid_input",
            "message": "Please enter a valid object name.",
        }

    matches = find_matching_graph_objects(cleaned, db_path=db_path)
    if not matches:
        return {
            "status": "not_found",
            "query": cleaned,
            "message": f'No recorded observations found for "{cleaned}".',
        }

    if len(matches) > 1:
        return {
            "status": "ambiguous",
            "query": cleaned,
            "matching_objects": [m["label"] for m in matches],
            "message": (
                f'Multiple objects match "{cleaned}". '
                "Please enter a more specific object name:"
            ),
        }

    obj_node_id = matches[0]["node_id"]
    history_data = get_object_graph_history(obj_node_id, db_path=db_path)
    observations = history_data["observations"] if history_data else []

    if reference_time is not None:
        ref_iso = reference_time if isinstance(reference_time, str) else reference_time.isoformat()
        observations = [obs for obs in observations if obs["observed_at"] <= ref_iso]
        for obs in observations:
            obs["movement_events"] = [
                dict(evt, resulted_in_observation_id=(
                    evt["resulted_in_observation_id"]
                    if any(o["observation_id"] == evt["resulted_in_observation_id"] for o in observations)
                    else None
                ))
                for evt in obs.get("movement_events", [])
                if evt.get("timestamp") <= ref_iso
            ]

    if not observations:
        return {
            "status": "not_found",
            "query": cleaned,
            "message": f'Object "{matches[0]["label"]}" has no recorded observations up to {reference_time or "now"}.',
        }

    def _key(o):
        return _loc_key_of_node(o.get("location_node_id"))

    resolved_into = {
        evt["resulted_in_observation_id"]
        for o in observations for evt in o.get("movement_events", []) if evt.get("resulted_in_observation_id")
    }
    # Conflicting evidence: a single sighting at a different place with no movement evidence
    # (no pick-up event resolved into it, not yet seen there twice) does not replace the last
    # known location; it is reported separately as unconfirmed.
    conflicting = []
    while len(observations) > 1:
        cand = observations[-1]
        earlier = [o for o in observations[:-1] if o["observed_at"] < cand["observed_at"]]
        if (
            earlier and cand["observation_id"] not in resolved_into
            and is_surface_key(_key(cand)) and is_surface_key(_key(earlier[-1]))
            and not same_place(_key(cand), _key(earlier[-1]))
        ):
            conflicting.insert(0, cand)
            observations = observations[:-1]
            continue
        break

    latest_obs = observations[-1]
    previous_obs = observations[:-1]

    # Check if the latest observation has an unconfirmed movement event after it.
    unconfirmed_events = [
        evt for evt in latest_obs["movement_events"]
        if evt["resulted_in_observation_id"] is None
    ]
    has_unresolved_movement = len(unconfirmed_events) > 0

    freshness_info = calculate_freshness_and_confidence(
        observed_at_text=latest_obs["observed_at"],
        base_confidence=latest_obs["confidence"],
        has_unresolved_movement=has_unresolved_movement,
        reference_time=reference_time,
    )

    # Check if the latest observation is a newly observed location compared to prior history
    # or confirmed a prior movement event.
    # Observations from the same snapshot as the latest one are not "previous" locations.
    earlier_obs = [o for o in previous_obs if o["observed_at"] < latest_obs["observed_at"]]
    newly_observed_location = None
    prior_location = None
    returned_to_previous = False
    def _differs(a, b):
        # Only two named surfaces can show a change of place; free-text phrases are inconclusive.
        return is_surface_key(_key(a)) and is_surface_key(_key(b)) and not same_place(_key(a), _key(b))

    if earlier_obs:
        prior_location = earlier_obs[-1]["location"]
        if _differs(latest_obs, earlier_obs[-1]):
            newly_observed_location = latest_obs["location"]
        else:
            # The contiguous run of sightings at the current place, and the place before it.
            run_ids = {latest_obs["observation_id"]}
            moved_from = None
            for o in reversed(earlier_obs):
                if not _differs(o, latest_obs):
                    run_ids.add(o["observation_id"])
                else:
                    moved_from = o
                    break
            arrived_by_move = bool(run_ids & resolved_into)
            if arrived_by_move and moved_from is not None:
                newly_observed_location = latest_obs["location"]
                prior_location = moved_from["location"]
            elif arrived_by_move:
                returned_to_previous = True

    if has_unresolved_movement:
        latest_evt = unconfirmed_events[-1]
        evt_ts_display = _format_display_timestamp(latest_evt["timestamp"])
        suspected_movement = (
            f"Yes ({latest_evt['description']} at {evt_ts_display}, "
            f"evidence: {latest_evt['evidence_type']})"
        )
        destination_status = "Unknown / unconfirmed destination (no post-movement observation yet)"
    else:
        suspected_movement = "No unconfirmed movement after latest observation"
        if newly_observed_location is not None:
            destination_status = f"Confirmed at newly observed location: {newly_observed_location}"
        elif returned_to_previous:
            destination_status = f"Moved and seen again at its previous location: {latest_obs['location']}"
        else:
            destination_status = "No movement pending; last known location is from latest observation"

    return {
        "status": "ok",
        "object_id": obj_node_id,
        "object_name": matches[0]["label"],
        "last_observed_location": latest_obs["location"],
        "previously_observed_location": (
            prior_location
            if prior_location is not None
            else "None (no earlier observation recorded)"
        ),
        "newly_observed_location": (
            f"{newly_observed_location} (moved from {prior_location})"
            if newly_observed_location is not None
            else "None (only one location recorded so far)"
        ),
        "suspected_movement": suspected_movement,
        "destination_status": destination_status,
        "freshness_tier": freshness_info["freshness_tier"],
        "effective_confidence": freshness_info["effective_confidence"],
        "recorded_confidence": freshness_info["recorded_confidence"],
        "observation_age": freshness_info["age_text"],
        "latest_observation": latest_obs,
        "observation_count": len(observations),
        "history": observations,
        "conflicting_observations": [
            {"location": c["location"], "observed_at": c["observed_at"], "evidence_type": c["evidence_type"]}
            for c in conflicting
        ],
        "disclaimer": (
            "Note: This result is based on historical observations in the spatial memory graph "
            "(with heuristic freshness/confidence weighting), not confirmation that the object "
            "is currently present at this location."
        ),
    }


def format_graph_recall(result):
    """Format the dictionary returned by recall_from_graph for terminal display."""
    status = result.get("status")

    if status == "invalid_input":
        return result["message"]

    if status == "not_found":
        return f"\n{result['message']}"

    if status == "ambiguous":
        lines = [f"\n{result['message']}"]
        for name in result["matching_objects"]:
            lines.append(f"- {name}")
        return "\n".join(lines)

    latest = result["latest_observation"]
    lines = [
        "\n=== Graph Spatial Memory Recall ===",
        f"Object: {result['object_name']} ({result['object_id']})",
        f"Last observed location: {result['last_observed_location']}",
        f"Previously observed location: {result.get('previously_observed_location', 'None')}",
        f"Newly observed location: {result['newly_observed_location']}",
        f"Suspected movement: {result['suspected_movement']}",
        f"Destination status: {result['destination_status']}",
        f"Freshness tier: {result['freshness_tier']}",
        f"Effective confidence (heuristic): {result['effective_confidence']} (recorded: {result['recorded_confidence']})",
        f"Latest description: {latest['description'] or 'No description recorded'}",
        f"Latest timestamp: {_format_display_timestamp(latest['observed_at'])}",
    ]
    if result.get("observation_age") is not None:
        lines.append(f"Observation age: {result['observation_age']}")
    lines.extend([
        f"Evidence type: {latest['evidence_type']}",
        f"Source record ID: {latest['source_record_id'] if latest['source_record_id'] is not None else 'N/A'}",
        f"Total observations in history: {result['observation_count']}",
    ])

    has_events = any(obs.get("movement_events") for obs in result["history"])
    if len(result["history"]) > 1 or has_events:
        lines.append("\nObservation trail:")
        for idx, obs in enumerate(result["history"], 1):
            lines.append(
                f"  {idx}. [{_format_display_timestamp(obs['observed_at'])}] {obs['location']} "
                f"(evidence: {obs['evidence_type']}, conf: {obs['confidence']})"
            )
            for evt in obs["movement_events"]:
                evt_ts_disp = _format_display_timestamp(evt["timestamp"])
                if evt["resulted_in_observation_id"]:
                    lines.append(
                        f"     -> FOLLOWED_BY movement ({evt_ts_disp}) "
                        f"-> RESULTED_IN {evt['resulted_in_observation_id']} "
                        f"at {evt['resulted_in_location']}"
                    )
                else:
                    lines.append(
                        f"     -> FOLLOWED_BY movement ({evt_ts_disp}) "
                        "-> destination unconfirmed"
                    )

    lines.append(f"\n{result['disclaimer']}")
    return "\n".join(lines)


if __name__ == "__main__":
    print("=== Graph Spatial Memory Recall ===")
    try:
        user_query = input("Which object do you want to recall from the graph? ")
    except (EOFError, KeyboardInterrupt):
        print("\nRecall cancelled.")
    else:
        recall_result = recall_from_graph(user_query)
        print(format_graph_recall(recall_result))
