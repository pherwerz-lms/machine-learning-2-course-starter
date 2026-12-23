"""Practice of module 4: three optimisers, one problem. Run it in the folder dl-course: python practice/optimisers.py

The same network, the same digits and the same order of the batches, three times. Only the optimiser differs.
"""

import math
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import kit  # noqa: E402

EPOCHS, BATCH, WARMUP = 10, 64, 21
OPTIMISERS = {
    "SGD": lambda weights: torch.optim.SGD(weights, lr=0.05),
    "momentum": lambda weights: torch.optim.SGD(weights, lr=0.05, momentum=0.9),
    "AdamW": lambda weights: torch.optim.AdamW(weights, lr=0.01, weight_decay=0.01),
}


def share(step, total):
    """Which share of the largest rate is used in this step: a straight line up, and then half a cosine down."""
    if step < WARMUP:
        return (step + 1) / WARMUP
    return 0.5 * (1 + math.cos(math.pi * (step - WARMUP) / (total - WARMUP)))


def compare():
    kit.start(seed=0)
    train, val = kit.digits("train"), kit.digits("val")
    total = EPOCHS * math.ceil(len(train[1]) / BATCH)
    results = {}
    for name, make in OPTIMISERS.items():
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))
        optimiser = make(model.parameters())
        schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda step: share(step, total))
        results[name] = kit.fit(model, optimiser, train, val, EPOCHS, batch_size=BATCH, schedule=schedule, show=False)
    return total, results


if __name__ == "__main__":
    total, results = compare()
    print(total, "steps in all")
    print("epoch  " + "  ".join(f"{name:>8}" for name in results))
    for epoch in range(EPOCHS):
        print(f"{epoch + 1:5}  " + "  ".join(f"{history[epoch]['val_loss']:8.3f}" for history in results.values()))
