from torch import Tensor
import torch.nn as nn


class MLP(nn.Module):
    """
    MLP defined by layer dims: [in, h1, h2, ..., out]
    Applies activation + dropout after each hidden Linear.
    Output layer has no activation by default (good for logits/regression).
    """

    def __init__(
        self,
        layer_dims: list[int],
        activation: nn.Module | None = None,
        dropout: float = 0.0,
        activate_last: bool = False,
    ) -> None:
        super().__init__()
        if len(layer_dims) < 2:
            raise ValueError("layer_dims must have at least [in_dim, out_dim]")

        self.layers = nn.ModuleList(
            [nn.Linear(din, dout) for din, dout in zip(layer_dims[:-1], layer_dims[1:])]
        )
        self.activation = activation if activation is not None else nn.ReLU()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.activate_last = activate_last

    def forward(self, x: Tensor) -> Tensor:
        last = len(self.layers) - 1
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if (i != last) or self.activate_last:
                x = self.activation(x)
                x = self.dropout(x)
        return x
