import torch
import torch.nn as nn
import torch.nn.functional as F


def _broadcast_param(param: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    if param.dim() == 0:
        return param
    return param.view(1, -1)


class CustomLeakyReLU(nn.Module):
    def __init__(self, num_neurons: int | None = None):
        super().__init__()
        if num_neurons is None:
            self.alpha = nn.Parameter(torch.tensor(0.01))
        else:
            self.alpha = nn.Parameter(torch.full((num_neurons,), 0.01))

    def forward(self, x):
        alpha = _broadcast_param(self.alpha, x)
        return torch.where(x > 0, x, alpha * x)


class CustomSwish(nn.Module):
    def __init__(self, num_neurons: int | None = None):
        super().__init__()
        if num_neurons is None:
            self.beta = nn.Parameter(torch.tensor(1.0))
        else:
            self.beta = nn.Parameter(torch.ones(num_neurons))

    def forward(self, x):
        beta = _broadcast_param(self.beta, x)
        return x * torch.sigmoid(beta * x)


class CustomMish(nn.Module):
    def __init__(self, num_neurons: int | None = None):
        super().__init__()
        if num_neurons is None:
            self.gamma = nn.Parameter(torch.tensor(1.0))
        else:
            self.gamma = nn.Parameter(torch.ones(num_neurons))

    def forward(self, x):
        gamma = _broadcast_param(self.gamma, x)
        return x * torch.tanh(F.softplus(gamma * x))


ACTIVATION_CLASSES = {
    "leakyrelu": CustomLeakyReLU,
    "swish": CustomSwish,
    "mish": CustomMish,
}


def make_activation(name: str, num_neurons: int | None = None) -> nn.Module:
    cls = ACTIVATION_CLASSES[name.lower()]
    return cls(num_neurons=num_neurons)
