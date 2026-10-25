import torch
import torch.nn as nn
import torch.nn.functional as F


def _broadcast_param(param: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    if param.dim() == 0:
        return param
    return param.view(1, -1)


class CustomLeakyReLU(nn.Module):
    def __init__(
        self,
        num_neurons: int | None = None,
        alpha_init: float = 0.01,
        freeze: bool = False,
    ):
        super().__init__()
        if num_neurons is None:
            self.alpha = nn.Parameter(torch.tensor(alpha_init))
        else:
            self.alpha = nn.Parameter(torch.full((num_neurons,), alpha_init))
        if freeze:
            self.alpha.requires_grad_(False)

    def forward(self, x):
        alpha = _broadcast_param(self.alpha, x)
        return torch.where(x > 0, x, alpha * x)


class CustomSwish(nn.Module):
    def __init__(
        self,
        num_neurons: int | None = None,
        beta_init: float = 1.0,
        freeze: bool = False,
    ):
        super().__init__()
        if num_neurons is None:
            self.beta = nn.Parameter(torch.tensor(beta_init))
        else:
            self.beta = nn.Parameter(torch.full((num_neurons,), beta_init))
        if freeze:
            self.beta.requires_grad_(False)

    def forward(self, x):
        beta = _broadcast_param(self.beta, x)
        return x * torch.sigmoid(beta * x)


class CustomMish(nn.Module):
    def __init__(
        self,
        num_neurons: int | None = None,
        gamma_init: float = 1.0,
        freeze: bool = False,
    ):
        super().__init__()
        if num_neurons is None:
            self.gamma = nn.Parameter(torch.tensor(gamma_init))
        else:
            self.gamma = nn.Parameter(torch.full((num_neurons,), gamma_init))
        if freeze:
            self.gamma.requires_grad_(False)

    def forward(self, x):
        gamma = _broadcast_param(self.gamma, x)
        return x * torch.tanh(F.softplus(gamma * x))


ACTIVATION_CLASSES = {
    "leakyrelu": CustomLeakyReLU,
    "swish": CustomSwish,
    "mish": CustomMish,
}


def make_activation(
    name: str,
    num_neurons: int | None = None,
    freeze: bool = False,
    activation_init: float | None = None,
) -> nn.Module:
    key = name.lower()
    cls = ACTIVATION_CLASSES[key]
    if key == "leakyrelu":
        alpha_init = activation_init if activation_init is not None else 0.01
        return cls(num_neurons=num_neurons, alpha_init=alpha_init, freeze=freeze)
    if key == "swish":
        beta_init = activation_init if activation_init is not None else 1.0
        return cls(num_neurons=num_neurons, beta_init=beta_init, freeze=freeze)
    gamma_init = activation_init if activation_init is not None else 1.0
    return cls(num_neurons=num_neurons, gamma_init=gamma_init, freeze=freeze)
