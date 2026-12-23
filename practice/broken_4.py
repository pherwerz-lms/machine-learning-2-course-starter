"""Practice of module 10: this script has one bug. It gives no error message. Run it in the folder dl-course: python practice/broken_4.py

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


def make_model(hidden):
    return nn.Sequential(nn.Linear(64, hidden), nn.ReLU(), nn.Linear(hidden, 10))


model = make_model(hidden=16)
optimiser = torch.optim.SGD(model.parameters(), lr=0.2)
model = make_model(hidden=32)  # 32 is better than 16

for epoch in range(10):
    model.train()
    for rows in torch.randperm(len(y)).split(32):
        loss = nn.functional.cross_entropy(model(x[rows]), y[rows])
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()

loss, right = kit.measure(model, x_val, y_val)
print(f"right {right} of 250")
