"""The task that you have chosen, and its data. Every other file asks this one."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # kit.py lies one folder higher
import kit  # noqa: E402

TASK = "clothes"  # "clothes", "messages", "photos", or a name for your own data

# Only for your own data: where it comes from, and its licence. Both must stand in the report too.
SOURCE_URL = ""
LICENCE = ""

WORDS = kit.vocabulary(kit.messages("train")[0]) if TASK == "messages" else None


def load(part):
    """Inputs and classes of "train", "val" or "test". Only final.py may ask for "test"."""
    if TASK == "clothes":
        return kit.clothes(part)
    if TASK == "messages":
        texts, topics = kit.messages(part)
        return kit.encode(texts, WORDS), topics
    if TASK == "photos":
        photos, labels = kit.photos(part)
        return photos, labels
    raise SystemExit("Write here how your own data are loaded. Split them once, with a fixed seed.")


def save_result(name, value):
    """Writes one entry into results.json and leaves the others as they are."""
    path = HERE / "results.json"
    found = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    found.update({"task": TASK, name: value})
    if SOURCE_URL:
        found.update({"source_url": SOURCE_URL, "licence": LICENCE})
    path.write_text(json.dumps(found, indent=2) + "\n", encoding="utf-8")
