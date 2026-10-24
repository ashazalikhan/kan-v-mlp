import torch
import torch.nn as nn
import torch.nn.functional as F


class CustomLeakyReLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(0.01))

    def forward(self, x):
        return torch.where(x > 0, x, self.alpha * x)


class CustomSwish(nn.Module):
    def __init__(self):
        super().__init__()
        self.beta = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        return x * torch.sigmoid(self.beta * x)


class CustomMish(nn.Module):
    def __init__(self):
        super().__init__()
        self.gamma = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        return x * torch.tanh(F.softplus(self.gamma * x))
