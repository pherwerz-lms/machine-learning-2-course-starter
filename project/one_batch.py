"""Can your network learn 32 examples by heart? If not, look for a mistake before you go on. Run: python one_batch.py"""

import torch
from torch import nn

from task import kit, load, save_result
from train import make_model, settings_of


def overfit(settings, steps=300):
    """Trains on one batch only. Gives the last loss, and how many of its 32 examples are right."""
    raise SystemExit("TODO: train on the first 32 training examples, again and again, without dropout.")


if __name__ == "__main__":
    loss, right = overfit(settings_of(1))
    save_result("one_batch", {"examples": 32, "loss": round(loss, 4), "right": right})
    print(f"one batch: loss {loss:.4f}, right {right} of 32")
