"""Opens the test set, once, for the run that you have chosen and for the baseline. Run it as the very last thing: python final.py"""

import csv
import json

import torch

from baseline import fit_baseline
from task import HERE, load, save_result
from train import make_model

RUN = None  # the number of the run that you have chosen, by its validation results

if RUN is None:
    raise SystemExit("Write the number of your chosen run into RUN.")
results = HERE / "results.json"
if results.exists() and "final" in json.loads(results.read_text(encoding="utf-8")):
    raise SystemExit("The test set has been opened already. The result stands in results.json.")

saved = torch.load(HERE / f"best_{RUN}.pt")
model = make_model(saved["settings"])
model.load_state_dict(saved["model"])
model.eval()
x, y = load("test")
with torch.no_grad():
    guess = torch.cat([model(part) for part in x.split(100)]).argmax(dim=1).tolist()
name, predict = fit_baseline()
simple = [int(one) for one in predict(x)]
truth = y.tolist()

with open(HERE / "test_predictions.csv", "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["row", "truth", "network", "baseline"])
    writer.writerows(zip(range(len(truth)), truth, guess, simple))
right, simple_right = (sum(a == b for a, b in zip(one, truth)) for one in (guess, simple))
save_result("final", {"run": RUN, "network_right": right, "baseline_right": simple_right, "test_total": len(truth)})
print(f"network {right} of {len(truth)}, {name} {simple_right} of {len(truth)}")
