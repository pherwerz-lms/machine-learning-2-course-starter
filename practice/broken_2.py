"""Practice of module 10: this script has one bug. It gives no error message. Run it in the folder dl-course: python practice/broken_2.py

Predicts how much ink a digit has: the mean of its 64 numbers, scaled to mean 0 and spread 1.
The mean miss should be below 0.2.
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
ink, ink_val = x.mean(dim=1), x_val.mean(dim=1)
mean, spread = ink.mean(), ink.std()
ink, ink_val = (ink - mean) / spread, (ink_val - mean) / spread

model = nn.Linear(64, 1)
optimiser = torch.optim.Adam(model.parameters(), lr=0.05)

for epoch in range(30):
    model.train()
    for rows in torch.randperm(len(ink)).split(32):
        guess = model(x[rows])
        loss = ((guess - ink[rows]) ** 2).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()

model.eval()
with torch.no_grad():
    miss = (model(x_val)[:, 0] - ink_val).abs().mean().item()
print(f"mean miss {miss:.2f}")
