"""Small helpers of the course: the data, and the training loop that you write in module 3.

There is nothing secret in here. Every function is explained in the lesson that uses it first.
"""

import csv
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

DATA = Path(__file__).resolve().parent / "data"
CLOTHES = ["T-shirt", "trousers", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "ankle boot"]
TOPICS = ["delivery", "payment", "product", "app"]


def start(seed=0):
    """One thread and a fixed seed: the same numbers in each run. Call it first."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)


# --- the data. part is "train", "val" or "test"

def digits(part):
    """8x8 pictures of handwritten digits, as rows of 64 numbers from 0 to 1. 1,297 / 250 / 250."""
    from sklearn.datasets import load_digits
    x, y = load_digits(return_X_y=True)
    order = np.random.RandomState(0).permutation(len(y))
    rows = {"train": order[:1297], "val": order[1297:1547], "test": order[1547:]}[part]
    return torch.tensor(x[rows] / 16, dtype=torch.float32), torch.tensor(y[rows], dtype=torch.int64)


def clothes(part):
    """28x28 pictures of clothes, one channel, from 0 to 1. 8,000 / 1,000 / 1,000. The names are in CLOTHES."""
    file = np.load(DATA / "clothes.npz")
    return torch.from_numpy(file[f"x_{part}"]).unsqueeze(1).float() / 255, torch.from_numpy(file[f"y_{part}"]).long()


def photos(part):
    """64x64 colour photos from a satellite, as whole numbers from 0 to 255. 600 / 200 / 200."""
    file = np.load(DATA / "photos.npz")
    return torch.from_numpy(file[f"x_{part}"]), torch.from_numpy(file[f"y_{part}"]).long()


def photo_names():
    return np.load(DATA / "photos.npz")["names"].tolist()


def messages(part):
    """Messages to Kora Foods, and their topics as numbers. 1,400 / 300 / 300. The names are in TOPICS."""
    with open(DATA / "messages.csv", encoding="utf-8", newline="") as file:
        rows = [row for row in csv.DictReader(file) if row["part"] == part]
    return [row["text"] for row in rows], torch.tensor([TOPICS.index(row["label"]) for row in rows])


def vocabulary(texts, least=2):
    """The word list of module 7: 0 is the filling, 1 is an unknown word, then all words seen at least `least` times."""
    words = {"<pad>": 0, "<unk>": 1}
    for word, count in Counter(word for text in texts for word in text.split()).most_common():
        if count >= least:
            words[word] = len(words)
    return words


def encode(texts, words, longest=24):
    """Texts as rows of IDs, all of the same length, filled up with 0."""
    rows = [[words.get(word, 1) for word in text.split()][:longest] for text in texts]
    return torch.tensor([row + [0] * (longest - len(row)) for row in rows])


# --- training and measuring

def measure(model, x, y, batch_size=250):
    """The mean loss and the number of right answers, in evaluation mode and without gradients."""
    model.eval()
    loss, right = 0.0, 0
    with torch.no_grad():
        for begin in range(0, len(y), batch_size):
            scores = model(x[begin:begin + batch_size])
            truth = y[begin:begin + batch_size]
            loss += nn.functional.cross_entropy(scores, truth, reduction="sum").item()
            right += (scores.argmax(dim=1) == truth).sum().item()
    return loss / len(y), right


def fit(model, optimiser, train, val, epochs, batch_size=64, seed=0, schedule=None, clip=None, change=None, show=True):
    """The training loop of module 3. Gives a list with one dictionary for each epoch.

    schedule: a scheduler of torch.optim.lr_scheduler that moves after each step.
    clip:     the largest length that the gradient may have.
    change:   a function that is applied to each training batch, for augmentation.
    """
    x, y = train
    generator = torch.Generator().manual_seed(seed)
    history, began = [], time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for rows in torch.randperm(len(y), generator=generator).split(batch_size):
            batch = x[rows] if change is None else change(x[rows])
            loss = nn.functional.cross_entropy(model(batch), y[rows])
            optimiser.zero_grad()
            loss.backward()
            if clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimiser.step()
            if schedule is not None:
                schedule.step()
            total += loss.item() * len(rows)
        val_loss, right = measure(model, *val)
        history.append({"epoch": epoch, "train_loss": total / len(y), "val_loss": val_loss, "val_right": right, "seconds": time.perf_counter() - began})
        if show:
            print(f"epoch {epoch:2}  train loss {total / len(y):.3f}  val loss {val_loss:.3f}  right {right} of {len(val[1])}")
    return history
