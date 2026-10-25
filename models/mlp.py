import torch.nn as nn

from models.activations import make_activation


class MLP(nn.Module):
    """Feed-forward MLP with fixed ReLU or learnable activations (shared / layer / neuron)."""

    def __init__(
        self,
        layer_sizes: list[int],
        activation_mode: str = "relu",
        activation_name: str = "swish",
        freeze_activation: bool = False,
        activation_init: float | None = None,
    ):
        super().__init__()
        if len(layer_sizes) < 2:
            raise ValueError("layer_sizes must have at least input and output dimensions")

        self.activation_mode = activation_mode
        self.linears = nn.ModuleList()
        hidden_widths = layer_sizes[1:-1]

        for in_f, out_f in zip(layer_sizes[:-1], layer_sizes[1:]):
            self.linears.append(nn.Linear(in_f, out_f))

        if activation_mode == "relu":
            self.shared_act = nn.ReLU()
            self.layer_acts = None
        elif activation_mode == "shared":
            self.shared_act = make_activation(
                activation_name,
                num_neurons=None,
                freeze=freeze_activation,
                activation_init=activation_init,
            )
            self.layer_acts = None
        elif activation_mode == "layer":
            self.shared_act = None
            self.layer_acts = nn.ModuleList(
                make_activation(
                    activation_name,
                    num_neurons=None,
                    freeze=freeze_activation,
                    activation_init=activation_init,
                )
                for _ in hidden_widths
            )
        elif activation_mode == "neuron":
            self.shared_act = None
            self.layer_acts = nn.ModuleList(
                make_activation(
                    activation_name,
                    num_neurons=w,
                    freeze=freeze_activation,
                    activation_init=activation_init,
                )
                for w in hidden_widths
            )
        else:
            raise ValueError(f"Unknown activation_mode: {activation_mode}")

    def _hidden_act(self, x, layer_idx: int):
        if self.activation_mode in ("relu", "shared"):
            return self.shared_act(x)
        return self.layer_acts[layer_idx](x)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        n_hidden = len(self.linears) - 1
        for i, linear in enumerate(self.linears):
            x = linear(x)
            if i < n_hidden:
                x = self._hidden_act(x, i)
        return x
