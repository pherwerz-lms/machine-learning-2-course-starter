"""Looks for the usual faults before you hand in. Run it in your project folder: python check_handin.py

It checks less than the site does. If it finds nothing, that does not mean that the work is good.
"""

import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = ["task.py", "baseline.py", "train.py", "one_batch.py", "final.py"]
MADE = ["runs.csv", "curves.csv", "results.json", "test_predictions.csv"]
faults = []

total = 0
for name in CODE + MADE + ["report.md", "debugging.md"]:
    path = HERE / name
    if not path.is_file():
        faults.append(f"{name} is missing.")
        continue
    text = path.read_text(encoding="utf-8")
    total += len(text)
    if path.stat().st_size >= 200_000:
        faults.append(f"{name} has {path.stat().st_size:,} bytes. The site leaves out files above 200,000.")
    if "TODO" in text:
        faults.append(f"{name} still holds a TODO.")
if total > 280_000:
    faults.append(f"All files together have {total:,} characters. The site takes 300,000.")

if (HERE / "runs.csv").is_file():
    with open(HERE / "runs.csv", encoding="utf-8", newline="") as file:
        runs = list(csv.DictReader(file))
    if len(runs) < 8:
        faults.append(f"runs.csv has {len(runs)} runs. At least 8 are needed.")
    for row in runs:
        if len(row["note"].split()) < 5:
            faults.append(f"Run {row['run']} needs a note: one sentence about what you learned.")
if (HERE / "results.json").is_file():
    found = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    for name, script in (("baseline", "baseline.py"), ("one_batch", "one_batch.py"), ("final", "final.py")):
        if name not in found:
            faults.append(f"results.json has no entry {name}. Run {script}.")
if (HERE / "report.md").is_file():
    text = re.sub(r"```.*?```", " ", (HERE / "report.md").read_text(encoding="utf-8"), flags=re.S)
    lines = [line for line in text.split("\n") if not line.strip().startswith(("|", "![", "#"))]
    words = len([word for word in " ".join(lines).split() if re.search(r"\w", word)])
    if not 400 <= words <= 1000:
        faults.append(f"report.md has about {words} words. Two pages are 400 to 1,000.")

print("\n".join(faults) if faults else "No usual fault found.")
sys.exit(bool(faults))
