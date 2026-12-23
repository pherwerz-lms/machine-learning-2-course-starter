"""Draws the loss curves of some runs into curves.png, for the report: python plot.py 1 4 7"""

import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from task import HERE

wanted = sys.argv[1:]
with open(HERE / "curves.csv", encoding="utf-8", newline="") as file:
    rows = list(csv.DictReader(file))
wanted = wanted or sorted({row["run"] for row in rows}, key=int)
figure, axes = plt.subplots(1, len(wanted), figsize=(4 * len(wanted), 3.2), sharey=True, squeeze=False)
for axis, run in zip(axes[0], wanted):
    mine = [row for row in rows if row["run"] == run]
    epochs = [int(row["epoch"]) for row in mine]
    axis.plot(epochs, [float(row["train_loss"]) for row in mine], label="training")
    axis.plot(epochs, [float(row["val_loss"]) for row in mine], "--", label="validation")
    axis.set(title=f"run {run}", xlabel="epoch")
axes[0][0].set_ylabel("loss")
axes[0][0].legend()
figure.tight_layout()
figure.savefig(HERE / "curves.png", dpi=110)
print("curves.png shows the runs", ", ".join(wanted))
