"""Practice of module 10: a network with four blocks. In one of them something is wrong. Find it with hooks.

Use it from a script of your own in the folder dl-course: from practice.hooked import make_model
"""

import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.linear = nn.Linear(features, features)
        self.act = nn.ReLU()

    def forward(self, x):
        return x + self.act(self.linear(x))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.enter = nn.Linear(64, 32)
        self.one = Block(32)
        self.two = Block(32)
        self.three = Block(32)
        self.four = Block(32)
        self.leave = nn.Linear(32, 10)

    def forward(self, x):
        return self.leave(self.four(self.three(self.two(self.one(self.enter(x))))))


def make_model():
    torch.manual_seed(0)
    model = Net()
    with torch.no_grad():
        model.three.linear.bias.fill_(-50.0)
    return model
