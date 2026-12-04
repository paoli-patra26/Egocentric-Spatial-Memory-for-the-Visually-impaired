 
import cv2
import ollama
import json
import os

from memory_db import create_database, save_observation
from graph_memory import _names_are_compatible_same_object

MODEL_NAME = "qwen2.5vl:3b"
IMAGE_PATH = os.path.abspath("vlm_memory_test.jpg")
DEFAULT_WATCHLIST = ("black water bottle",)
MAX_VLM_IMAGE_DIM = 960
DEFAULT_OLLAMA_TIMEOUT_S = 180.0


def _get_ollama_client(timeout_s=DEFAULT_OLLAMA_TIMEOUT_S):
    return ollama.Client(timeout=timeout_s)


def check_ollama_available(model_name=MODEL_NAME, timeout_s=5.0):
    """
    Verify that the local Ollama daemon is reachable and that `model_name` is installed locally.
    Returns (ok: bool, message: str).
    """
    try:
        client = _get_ollama_client(timeout_s=timeout_s)
        listing = client.list()
        models = getattr(listing, "models", None)
        if models is None and isinstance(listing, dict):
            models = listing.get("models", [])
        names = []
        for m in models or ():
            n = getattr(m, "model", None) or getattr(m, "name", None) or (m.get("model") or m.get("name") if isinstance(m, dict) else "")
            if n:
                names.append(str(n))
        target = (model_name or MODEL_NAME).strip().lower()
        if any(n.lower() == target or n.lower().startswith(target + ":") for n in names):
            return True, f"Ollama online ({model_name} available)"
        return False, f"Local Ollama is running, but model '{model_name}' is not installed (available: {', '.join(names) or 'none'})."
    except Exception as err:
        return False, f"Local Ollama service is unreachable ({err}). Start Ollama with '{model_name}' before running new VLM analysis."


def prepare_image_for_vlm(image_path, max_dim=MAX_VLM_IMAGE_DIM):
    """
    Downscale large frames before sending them to Ollama so CPU vision-encoder
    preprocessing is faster while preserving full semantic detail.
    Returns the path to the prepared image (or original image_path if already <= max_dim).
    """
    if not image_path or not os.path.isfile(image_path):
        return image_path
    try:
        img = cv2.imread(image_path)
        if img is None:
            return image_path
        h, w = img.shape[:2]
        if max(h, w) <= max_dim:
            return image_path
        scale = float(max_dim) / float(max(h, w))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        base, ext = os.path.splitext(image_path)
        resized_path = f"{base}_vlm{ext or '.jpg'}"
        if cv2.imwrite(resized_path, resized, [int(cv2.IMWRITE_JPEG_QUALITY), 90]):
            return resized_path
    except Exception:
        pass
    return image_path


def _is_worn_on_body_location(location_text):
    """Return True when the location describes clothing worn on a person's body rather than a spatial surface."""
    if not location_text:
        return False
    low = location_text.strip().lower()
    return any(
        phrase in low
        for phrase in (
            "upper body",
            "lower body",
            "woman's body",
            "man's body",
            "person's body",
            "worn by",
            "wearing",
        )
    )


def capture_image():
    """Capture a webcam frame after allowing the camera to warm up."""
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        camera.release()
        raise RuntimeError("Could not open webcam. Check camera access.")

    try:
        # Discard initial frames while the camera adjusts.
        for _ in range(5):
            camera.read()

        success, frame = camera.read()

        if not success or frame is None:
            raise RuntimeError("Could not capture a webcam frame.")

        saved = cv2.imwrite(IMAGE_PATH, frame)

        if not saved:
            raise RuntimeError("Could not save the captured image.")

        print(f"Image captured: {IMAGE_PATH}")
        return IMAGE_PATH

    finally:
        camera.release()


def analyze_image(image_path):
    """Ask the VLM for structured observations and validate its output."""

    prompt = """
    Look carefully at this image and describe only what is actually
    visible. Do not assume that any particular surface or piece of
    furniture is present.

    Identify every distinct small everyday object you can clearly see,
    such as bottles, phones, books, notebooks, laptops, bags, dustbins,
    containers, shoes, or keys. Include objects resting on tables, desks,
    chairs, shelves, or the floor, and objects held or carried by a person.
    Do not list furniture, walls, or people themselves as objects, and do
    not list clothing currently worn on a person's body.

    List each object as a separate entry in "observations".
    Do not combine two different objects into a single description.

    For each object you can actually see, return:
    - object_name: a short name that includes its colour when visible
    - location: where the object is, based only on what is visible.
      Name the physical supporting surface and what it looks like, for example
      "on the wooden table", "on the grey shelving unit", "under the desk",
      or "on the floor". IMPORTANT: If a person is holding, carrying, or
      tucking the object under their arm, report location as "held by a person"
      even if a table, desk, or shelf is nearby in the background. If you
      cannot tell where it is, use "unknown location".
    - description: a brief visual description

    Do not guess objects you cannot identify.
    Return at most 8 objects. List each distinct object only once.

    Return JSON in this format:
    {
      "observations": [
        {
          "object_name": "<object name>",
          "location": "<location based on visible evidence>",
          "description": "<brief visual description>"
        }
      ]
    }
    """

    vlm_img_path = prepare_image_for_vlm(image_path)
    response = _get_ollama_client().chat(
        model=MODEL_NAME,
        format="json",
        keep_alive="30m",
        options={
            "temperature": 0,
            "num_predict": 400,
            "repeat_penalty": 1.2
        },
        messages=[
            {
                "role": "user",
                "content": prompt,
                "images": [vlm_img_path]
            }
        ]
    )

    print(f"Analyzing image with {MODEL_NAME}...")

    raw_output = response["message"]["content"]

    print("\nRaw VLM response:")
    print(raw_output)

    try:
        result = json.loads(raw_output)
    except json.JSONDecodeError as error:
        raise ValueError(
            "The VLM did not return valid JSON."
        ) from error

    if not isinstance(result, dict):
        raise ValueError("VLM output must be a JSON object.")

    observations = result.get("observations")

    if not isinstance(observations, list):
        raise ValueError(
            "VLM output must contain an observations list."
        )

    validated = []
    worn_items = []
    seen = set()

    for item in observations:
        if not isinstance(item, dict):
            print("Skipping malformed observation.")
            continue

        name = item.get("object_name")
        location = item.get("location")
        description = item.get("description", "")

        if not isinstance(name, str) or not isinstance(location, str):
            print("Skipping observation with invalid fields.")
            continue

        name = name.strip()
        location = location.strip()

        if not name or not location:
            print("Skipping observation with empty name/location.")
            continue

        if not isinstance(description, str):
            description = ""

        description = description.strip()

        if _is_worn_on_body_location(location):
            # Clothing is an attribute of the visible person, not a separate object.
            print(f"Clothing worn on body kept as person attribute: {name} ({location})")
            worn_items.append({"object_name": name, "location": location, "description": description})
            continue

        # Avoid saving the same object/location pair twice
        # in one image analysis.
        key = (name.casefold(), location.casefold())

        if key in seen:
            continue

        seen.add(key)

        validated.append({
            "object_name": name,
            "location": location,
            "description": description,
        })

    return {"observations": validated, "worn_items": worn_items}


def validate_targeted_verification(raw_data, object_name):
    """
    Validate structured JSON from a targeted object verification call.
    Requires a plain-text location when visible=True; rejects incomplete
    or contradictory responses rather than inventing a location.
    """
    target_name = (object_name or "").strip()
    if not isinstance(raw_data, dict):
        return {
            "valid": False,
            "visible": None,
            "object_name": target_name,
            "state": "uncertain",
            "location": None,
            "image_position": None,
            "evidence": "",
            "reason": "response_not_a_json_object",
        }

    visible = raw_data.get("visible")
    if not isinstance(visible, bool):
        return {
            "valid": False,
            "visible": None,
            "object_name": target_name,
            "state": "uncertain",
            "location": None,
            "image_position": None,
            "evidence": str(raw_data.get("evidence") or "").strip(),
            "reason": "missing_or_non_boolean_visible",
        }

    evidence = str(raw_data.get("evidence") or "").strip()
    raw_pos = raw_data.get("image_position")
    image_position = (
        str(raw_pos).strip()
        if isinstance(raw_pos, str) and raw_pos.strip().lower() not in {"", "null", "none"}
        else None
    )

    if not visible:
        return {
            "valid": True,
            "visible": False,
            "object_name": target_name,
            "state": "not_visible",
            "location": None,
            "image_position": None,
            "evidence": evidence or "Object not clearly visible in scene.",
            "reason": "confirmed_absent_in_frame",
        }

    raw_loc = raw_data.get("location")
    location = str(raw_loc).strip() if isinstance(raw_loc, str) else ""
    invalid_locs = {"", "null", "none", "n/a", "not visible", "absent", "false"}
    if location.lower() in invalid_locs:
        return {
            "valid": False,
            "visible": True,
            "object_name": target_name,
            "state": "uncertain",
            "location": None,
            "image_position": image_position,
            "evidence": evidence,
            "reason": "missing_or_contradictory_location_when_visible",
        }

    # Contradiction check: evidence claims not visible while visible=True.
    ev_lower = evidence.lower()
    if "no " + target_name.lower() in ev_lower or "not present" in ev_lower or "not visible" in ev_lower:
        return {
            "valid": False,
            "visible": True,
            "object_name": target_name,
            "state": "uncertain",
            "location": location,
            "image_position": image_position,
            "evidence": evidence,
            "reason": "contradictory_evidence_for_visible_true",
        }

    raw_state = str(raw_data.get("state") or "").strip().lower()
    combined_text = f"{location} {evidence}".lower()
    if raw_state in {"held", "carried", "held/carried"} or any(
        kw in combined_text
        for kw in (
            "in hand",
            "held by",
            "holding",
            "carried",
            "carrying",
            "person's hand",
            "under arm",
            "under her arm",
            "under his arm",
            "picked up",
        )
    ):
        state = "held/carried"
    elif raw_state in {"being_placed", "placing"} or any(
        kw in combined_text for kw in ("being placed", "placing on", "setting down")
    ):
        state = "being_placed"
    elif raw_state == "uncertain" or "unknown" in location.lower() or "uncertain" in location.lower():
        state = "uncertain"
    else:
        state = "resting"

    return {
        "valid": True,
        "visible": True,
        "object_name": target_name,
        "state": state,
        "location": location,
        "image_position": image_position,
        "evidence": evidence,
        "reason": "ok",
    }


def verify_object_in_image(image_path, object_name):
    """
    Targeted verification for a named object using the same Ollama model and settings.
    Asks whether the object is visibly present, what state it is in (resting,
    held/carried, being_placed, or uncertain), and its visible plain-text location.
    """
    target_name = (object_name or "").strip()
    if not target_name:
        raise ValueError("object_name must be a non-empty string.")

    prompt = f"""Inspect the entire image carefully. Is a {target_name} visible anywhere in the scene? Do not assume it is present.
If visible:
1. Report its state as:
   - "resting" (physically resting on a static surface/furniture with no person holding it),
   - "held/carried" (in a person's hand, tucked under an arm, or being carried by a person — choose "held/carried" even if a table or desk is in the background),
   - "being_placed" (a person is actively placing or setting it onto a surface), or
   - "uncertain" (support/state is ambiguous).
2. Describe its approximate position in the image using plain words.
3. State its actual supporting surface or visible location in plain text (for example "on the wooden table", "on the grey shelving unit", "under the desk", or "held by a person"). Never leave location null when visible=true.
If it is not clearly visible, return visible=false. Do not invent an object or location.

Return structured JSON (do not use schema placeholders as evidence that the object exists; rely only on the image):
{{
  "visible": <true or false>,
  "object_name": "{target_name}",
  "state": "<resting, held/carried, being_placed, uncertain, or not_visible>",
  "image_position": "<approximate position in image if visible, else null>",
  "location": "<plain-text supporting surface or location if visible, else null>",
  "evidence": "<brief description of visible visual evidence, or brief explanation if not visible>"
}}"""

    vlm_img_path = prepare_image_for_vlm(image_path)
    response = _get_ollama_client().chat(
        model=MODEL_NAME,
        format="json",
        keep_alive="30m",
        options={
            "temperature": 0,
            "num_predict": 400,
            "repeat_penalty": 1.2,
        },
        messages=[
            {
                "role": "user",
                "content": prompt,
                "images": [vlm_img_path],
            }
        ],
    )

    raw_output = response["message"]["content"]
    try:
        parsed = json.loads(raw_output)
    except json.JSONDecodeError as error:
        raise ValueError("Targeted VLM verification did not return valid JSON.") from error

    validated = validate_targeted_verification(parsed, target_name)
    validated["raw_output"] = raw_output
    return validated


def analyze_image_with_watchlist(
    image_path,
    watchlist=DEFAULT_WATCHLIST,
    general_fn=analyze_image,
    targeted_fn=verify_object_in_image,
):
    """
    Run general enumeration first, then run targeted verification ONLY for watched
    objects that were not detected or whose location is uncertain.
    """
    general_res = general_fn(image_path)
    general_obs = list(general_res.get("observations", []))
    combined_obs = []
    for item in general_obs:
        entry = dict(item)
        entry.setdefault("evidence_type", "vlm_image")
        combined_obs.append(entry)

    targeted_checks = []
    for watched_name in watchlist or ():
        watched_clean = (watched_name or "").strip()
        if not watched_clean:
            continue

        matched_general = [
            obs for obs in general_obs
            if _names_are_compatible_same_object(obs.get("object_name", ""), watched_clean)
        ]
        has_certain_general = any(
            obs.get("location", "").strip().lower() not in {"", "unknown location", "unknown", "uncertain"}
            for obs in matched_general
        )

        if has_certain_general:
            targeted_checks.append({
                "object_name": watched_clean,
                "triggered": False,
                "reason": "already_detected_in_general_enumeration",
                "verification": None,
            })
            continue

        ver = targeted_fn(image_path, watched_clean)
        targeted_checks.append({
            "object_name": watched_clean,
            "triggered": True,
            "reason": "missing_or_uncertain_in_general_enumeration",
            "verification": ver,
        })

        if ver.get("valid") and ver.get("visible") is True and ver.get("state") in ("resting", "being_placed"):
            combined_obs.append({
                "object_name": watched_clean,
                "location": ver["location"],
                "description": ver.get("evidence") or "",
                "evidence_type": "vlm_targeted_verification",
                "state": ver.get("state"),
            })
        elif ver.get("valid") and ver.get("visible") is True and ver.get("state") == "uncertain" and ver.get("location"):
            combined_obs.append({
                "object_name": watched_clean,
                "location": ver["location"],
                "description": ver.get("evidence") or "",
                "evidence_type": "vlm_targeted_verification",
                "state": "uncertain",
                "confidence": 0.3,
            })

    return {
        "observations": combined_obs,
        "general_observations": general_obs,
        "targeted_checks": targeted_checks,
        "worn_items": list(general_res.get("worn_items") or []),
    }


def main():
    create_database()

    try:
        print("Capturing webcam image...")
        image_path = capture_image()

        result = analyze_image(image_path)
        observations = result["observations"]

        if not observations:
            print("\nNo useful observations returned.")
            print("Nothing was saved to the database.")
            return

        print(f"\nValidated observations: {len(observations)}")

        for item in observations:
            print(f"\nObject: {item['object_name']}")
            print(f"Location: {item['location']}")
            print(f"Description: {item['description']}")

            save_observation(
                object_name=item["object_name"],
                location=item["location"],
                description=item["description"],
                confidence=0.5,
                evidence_type="vlm_image",
            )

        print("\nDone! Observations saved to SQLite.")
        print("Reminder: JSON validation does not prove")
        print("that the VLM's visual claims are correct.")

    except Exception as error:
        print(f"\nPipeline error: {error}")


if __name__ == "__main__":
    main()
