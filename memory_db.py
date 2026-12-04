import logging
import sqlite3
from datetime import datetime
from graph_memory import link_observation_record, record_graph_observation

DB_NAME = "spatial_memory.db"
log = logging.getLogger("memory_db")


def create_database(db_path=None):
    target_db = db_path or DB_NAME
    conn = sqlite3.connect(target_db)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS observations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            object_name TEXT NOT NULL,
            location TEXT NOT NULL,
            description TEXT,
            observed_at TEXT NOT NULL,
            confidence REAL,
            evidence_type TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()


def save_observation(object_name, location, description,
                     confidence, evidence_type="manual", db_path=None,
                     observed_at=None, movement_corroborated=False):
    if not isinstance(object_name, str) or not object_name.strip():
        raise ValueError("object_name must be a non-empty string.")
    if not isinstance(location, str) or not location.strip():
        raise ValueError("location must be a non-empty string.")

    target_db = db_path or DB_NAME
    create_database(db_path=target_db)

    conn = sqlite3.connect(target_db)

    if not observed_at:
        observed_at = datetime.now().astimezone().isoformat(
            timespec="seconds"
        )

    existing = conn.execute("""
        SELECT id FROM observations
        WHERE LOWER(object_name) = LOWER(?)
          AND LOWER(location) = LOWER(?)
          AND observed_at = ?
        LIMIT 1
    """, (object_name.strip(), location.strip(), observed_at)).fetchone()

    inserted = existing is None
    if existing is not None:
        record_id = existing[0]
        conn.close()
    else:
        cursor = conn.execute("""
            INSERT INTO observations
            (object_name, location, description,
             observed_at, confidence, evidence_type)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            object_name.strip(),
            location.strip(),
            description,
            observed_at,
            confidence,
            evidence_type
        ))
        record_id = cursor.lastrowid
        conn.commit()
        conn.close()

    try:
        obs_node_id = record_graph_observation(
            object_name=object_name.strip(),
            location=location.strip(),
            description=description or "",
            observed_at=observed_at,
            confidence=confidence,
            evidence_type=evidence_type,
            source_record_id=record_id,
            db_path=target_db,
            corroborated=movement_corroborated,
        )
        # Keep the flat table and the graph 1:1. If the graph already held this sighting
        # (same object, same location, same snapshot, different wording) drop the extra row.
        linked_id = link_observation_record(obs_node_id, record_id, db_path=target_db)
        if inserted and linked_id != record_id:
            _delete_observation_row(target_db, record_id)
            record_id = linked_id
        print("Observation saved successfully (flat table and graph memory)!")
    except Exception:
        if inserted:
            _delete_observation_row(target_db, record_id)
        log.exception(
            "Graph memory update failed for '%s' @ '%s'; flat-table row rolled back.",
            object_name, location,
        )
        raise

    return record_id


def _delete_observation_row(db_path, record_id):
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("DELETE FROM observations WHERE id = ?", (record_id,))
        conn.commit()
    finally:
        conn.close()


def get_latest_observation(object_name, db_path=None):
    target_db = db_path or DB_NAME
    conn = sqlite3.connect(target_db)
    conn.row_factory = sqlite3.Row

    result = conn.execute("""
        SELECT *
        FROM observations
        WHERE LOWER(object_name) = LOWER(?)
        ORDER BY observed_at DESC, id DESC
        LIMIT 1
    """, (object_name,)).fetchone()

    conn.close()
    return result


def find_matching_objects(object_name, db_path=None):
    target_db = db_path or DB_NAME
    conn = sqlite3.connect(target_db)
    conn.row_factory = sqlite3.Row

    rows = conn.execute("""
        SELECT object_name
        FROM observations
        WHERE LOWER(object_name) LIKE '%' || LOWER(?) || '%'
        GROUP BY LOWER(object_name)
        ORDER BY LOWER(object_name) ASC
    """, (object_name,)).fetchall()

    conn.close()
    return [row["object_name"] for row in rows]


if __name__ == "__main__":
    create_database()

    print("=== Spatial Memory ===")
    print("1. Save an observation")
    print("2. Recall an object")
    choice = input("Choose 1 or 2: ")

    if choice == "1":
        obj = input("Object name: ")
        location = input("Where was it observed? ")
        description = input("Description: ")
        confidence = float(input("Confidence (0 to 1): "))

        if not 0 <= confidence <= 1:
            print("Confidence must be between 0 and 1.")
        else:
            save_observation(
                obj, location, description, confidence
            )

    elif choice == "2":
        obj = input("Which object are you looking for? ")
        result = get_latest_observation(obj)

        if result:
            print("\nLast recorded observation:")
            print("Object:", result["object_name"])
            print("Location:", result["location"])
            print("Description:", result["description"])
            print("Observed at:", result["observed_at"])
            print("Recorded confidence:", result["confidence"])
            print("Evidence:", result["evidence_type"])
            print("Note: This is the last recorded observation,")
            print("not confirmation of the object's current location.")
        else:
            print("No observations found for this object.")

    else:
        print("Invalid choice.")
