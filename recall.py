from datetime import datetime
import memory_db
from memory_db import (
    create_database,
    find_matching_objects,
    get_latest_observation,
)
from graph_memory import (
    format_graph_recall,
    recall_from_graph,
    sync_observations_to_graph,
)


def calculate_observation_age(observed_at_text):
    """Return a human-readable age string if the timestamp can be parsed."""
    if not observed_at_text:
        return None

    try:
        observed_time = datetime.fromisoformat(observed_at_text)

        if observed_time.tzinfo is not None:
            now = datetime.now().astimezone()
        else:
            now = datetime.now()

        total_seconds = int((now - observed_time).total_seconds())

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

    except (ValueError, TypeError):
        return None


def _flat_table_recall(cleaned_name, db_path=None):
    """Fallback recall using the flat SQLite observations table."""
    target_db = db_path or memory_db.DB_NAME
    create_database(db_path=target_db)

    matching_names = find_matching_objects(cleaned_name, db_path=target_db)

    if not matching_names:
        print(f'\nNo recorded observations found for "{cleaned_name}".')
        return None

    if len(matching_names) > 1:
        print(
            f'\nMultiple objects match "{cleaned_name}". '
            "Please enter a more specific object name:"
        )
        for name in matching_names:
            print(f"- {name}")
        return None

    observation = get_latest_observation(cleaned_name, db_path=target_db)
    if observation is None:
        observation = get_latest_observation(matching_names[0], db_path=target_db)

    if observation is None:
        print(f'\nNo recorded observations found for "{cleaned_name}".')
        return None

    description = observation["description"] or "No description recorded"
    observed_at = observation["observed_at"]
    age = calculate_observation_age(observed_at)

    print("\n=== Last Recorded Observation (Flat Table Fallback) ===")
    print(f"Object: {observation['object_name']}")
    print(f"Last observed location: {observation['location']}")
    print(f"Description: {description}")
    print(f"Timestamp: {observed_at}")
    if age is not None:
        print(f"Observation age: {age}")
    print(f"Evidence type: {observation['evidence_type']}")
    print(
        "\nNote: This result is the last recorded observation, "
        "not confirmation of the object's current location."
    )
    return dict(observation)


def recall_object(object_name, db_path=None, reference_time=None):
    """
    Look up and display the spatial memory for an object using the graph layer,
    with automatic sync from flat observations and a safe fallback to flat-table recall.
    """
    if not isinstance(object_name, str):
        print("Please enter a valid object name.")
        return None

    cleaned_name = object_name.strip()

    if not cleaned_name:
        print("Please enter a valid object name.")
        return None

    target_db = db_path or memory_db.DB_NAME
    create_database(db_path=target_db)

    try:
        sync_observations_to_graph(db_path=target_db)
        result = recall_from_graph(
            cleaned_name,
            db_path=target_db,
            reference_time=reference_time,
        )
        if not isinstance(result, dict):
            raise RuntimeError("Graph recall did not return a valid result dictionary.")

        print(format_graph_recall(result))
        return result

    except Exception as error:
        print(
            f"\nWarning: Graph retrieval failed ({error}). "
            "Falling back to flat-table recall."
        )
        return _flat_table_recall(cleaned_name, db_path=target_db)


def main():
    print("=== Spatial Memory Object Recall ===")
    try:
        user_input = input("Which object do you want to find? ")
    except (EOFError, KeyboardInterrupt):
        print("\nRecall cancelled.")
        return

    recall_object(user_input)


if __name__ == "__main__":
    main()
