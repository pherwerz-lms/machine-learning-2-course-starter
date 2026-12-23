"""Your network, its training, and the list of your experiments.

python train.py 1          trains run 1 and writes it down
python train.py table      writes the table again, after you have changed a note
"""

import csv
import json
import sys
import time

import torch
from torch import nn

from task import HERE, kit, load

# One entry for each run. Run 1 names all settings. Every other run names the run that it is compared with, and the
# ONE setting that it changes. Write the note after the run: one sentence about what you have learned.
EXPERIMENTS = [
    {"run": 1, "than": None, "change": "the first network", "settings": {"hidden": 64, "lr": 0.001, "batch": 64, "epochs": 5, "seed": 0}, "note": "TODO"},
]


def make_model(settings):
    """Builds the network from the settings."""
    raise SystemExit("TODO: build your network here.")


def train(settings, path):
    """Trains one network. Keeps the weights of the best epoch in the file `path`, together with the settings.

    Gives a list with one dictionary for each epoch: epoch, train_loss, val_loss, val_right, seconds.
    """
    raise SystemExit("TODO: write the training here: seed, model, optimiser, loop, validation, best checkpoint.")


# ---------------------------------------------------------------- the book-keeping: nothing to change from here on

LOG = HERE / "log.json"


def entry(run):
    found = [one for one in EXPERIMENTS if one["run"] == run]
    if len(found) != 1:
        raise SystemExit(f"EXPERIMENTS should have exactly one entry for run {run}.")
    return found[0]


def settings_of(run):
    one = entry(run)
    if one["than"] is None:
        return dict(one["settings"])
    before = settings_of(one["than"])
    changed = [name for name, value in one["settings"].items() if name not in before or before[name] != value]
    if len(changed) != 1:
        raise SystemExit(f"Run {run} should change exactly one setting of run {one['than']}. It changes: {changed or 'nothing'}.")
    return before | one["settings"]


def write_tables(log):
    runs = sorted(log, key=int)
    names = list(dict.fromkeys(name for run in runs for name in log[run]["settings"]))
    with open(HERE / "runs.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["run", "than", "change", *names, "best_epoch", "train_loss", "val_loss", "val_right", "seconds", "note"])
        for run in runs:
            history, one = log[run]["history"], entry(int(run))
            best = min(history, key=lambda row: row["val_loss"])
            writer.writerow([run, log[run]["than"] or "", one["change"], *(log[run]["settings"].get(name, "") for name in names), best["epoch"],
                             f"{best['train_loss']:.4f}", f"{best['val_loss']:.4f}", best["val_right"], round(history[-1]["seconds"], 1), one["note"]])
    with open(HERE / "curves.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["run", "epoch", "train_loss", "val_loss", "val_right"])
        for run in runs:
            for row in log[run]["history"]:
                writer.writerow([run, row["epoch"], f"{row['train_loss']:.4f}", f"{row['val_loss']:.4f}", row["val_right"]])


if __name__ == "__main__":
    log = json.loads(LOG.read_text(encoding="utf-8")) if LOG.exists() else {}
    for word in sys.argv[1:]:
        if word != "table":
            settings = settings_of(int(word))
            print("run", word, settings)
            history = train(settings, HERE / f"best_{word}.pt")
            log[word] = {"than": entry(int(word))["than"], "settings": settings, "history": history}
            LOG.write_text(json.dumps(log), encoding="utf-8")
    write_tables(log)
    print(f"runs.csv and curves.csv now hold {len(log)} runs")
