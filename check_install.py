"""Says whether everything that the course needs is there. Run it in the folder dl-course: python check_install.py"""

import sys
from importlib.metadata import version
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
WANTED = {"torch": "2.16.0", "torchvision": "0.29.2", "numpy": "2.5.5", "matplotlib": "3.11.2", "scikit-learn": "1.10.0"}
faults = []

print("Python", sys.version.split()[0])
for name, wanted in WANTED.items():
    found = version(name).split("+")[0]  # 2.16.0+cpu is the CPU build of 2.16.0
    print(f"{name} {found}")
    if found != wanted:
        faults.append(f"{name} should be {wanted}. Run: pip install -r requirements.txt")

torch.set_num_threads(1)
print("threads:", torch.get_num_threads())

left = torch.tensor([[1, 2], [3, 4]])
right = torch.tensor([[5, 6], [7, 8]])
print("sum of the product:", (left @ right).sum().item())

for name in ("clothes.npz", "photos.npz", "messages.csv"):
    if not (HERE / "data" / name).is_file():
        faults.append(f"data/{name} is missing. Get the course folder again.")

print("\n".join(faults) if faults else "Everything is ready.")
sys.exit(bool(faults))
