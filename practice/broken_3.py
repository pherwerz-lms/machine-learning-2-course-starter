"""Practice of module 10: this script has one bug. It gives no error message. Run it in the folder dl-course: python practice/broken_3.py

Sorts the digits. A healthy network is right for more than 230 of 250.
"""

import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import kit  # noqa: E402

kit.start(seed=0)
x, y = kit.digits("train")
x_val, y_val = kit.digits("val")

model = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))
optimiser = torch.optim.SGD(model.parameters(), lr=0.2)

for epoch in range(10):
    model.train()
    x = x[torch.randperm(len(y))]
    for start in range(0, len(y), 32):
        loss = nn.functional.cross_entropy(model(x[start:start + 32]), y[start:start + 32])
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()

loss, right = kit.measure(model, x_val, y_val)
print(f"right {right} of 250")
