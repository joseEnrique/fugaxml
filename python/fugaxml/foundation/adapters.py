"""Parameter-efficient adapters for the PyTorch backend."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LoRA:
    """Low-Rank Adaptation (Hu et al., 2021): every targeted linear layer `W`
    gains a trainable update `(alpha / rank) * B @ A`, with `B` starting at
    zero so that the model is unchanged until it learns. `W` stays frozen.

    `target_modules` are the names of the linear layers inside each attention
    block; for T5, "q", "k", "v" and "o". `dropout` is applied to the input
    of the update while training (it uses PyTorch's global random generator).

    `mixing_layers=True` (Chronos-2 and Chronos-3) also adapts the layers
    in which the variables of one instance attend to each other. They only
    do so with `joint=True` or when forecasting several variables.
    """

    rank: int = 8
    alpha: float = 16.0
    dropout: float = 0.0
    target_modules: tuple = ("q", "v")
    mixing_layers: bool = False

    def __post_init__(self):
        if self.rank < 1 or self.alpha <= 0 or not 0 <= self.dropout < 1 or not self.target_modules:
            raise ValueError("LoRA needs rank >= 1, alpha > 0, 0 <= dropout < 1 and at least one target module")


def inject(module, config: LoRA, generator):
    """Wraps the targeted linear layers of `module` in place and returns the
    wrappers. The original weights are frozen by the caller."""
    import torch
    from torch import nn

    class LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear):
            super().__init__()
            self.base = base
            self.scale = config.alpha / config.rank
            self.active = False  # dropout only during an update
            a = torch.randn(config.rank, base.in_features, generator=generator) / config.rank**0.5
            self.lora_a = nn.Parameter(a.to(base.weight.device))
            self.lora_b = nn.Parameter(torch.zeros(base.out_features, config.rank, device=base.weight.device))

        def forward(self, x):
            h = nn.functional.dropout(x, config.dropout, training=self.active)
            return self.base(x) + self.scale * (h @ self.lora_a.T) @ self.lora_b.T

    # Chronos-2 and Chronos-3 also attend across the series of a group. When
    # every series is its own group those layers have nothing to mix, so
    # they are adapted only on request.
    group = set() if config.mixing_layers else {id(m) for g in module.modules() if type(g).__name__ == "GroupSelfAttention" for m in g.modules()}
    wrapped = []
    for parent in list(module.modules()):
        if id(parent) in group:
            continue
        for name, child in list(parent.named_children()):
            if type(child).__name__ == "LoRALinear":
                raise ValueError("this model already has an adapter; load the model again for a new learner")
            if name in config.target_modules and isinstance(child, nn.Linear):
                wrapper = LoRALinear(child)
                setattr(parent, name, wrapper)
                wrapped.append(wrapper)
    if not wrapped:
        raise ValueError(f"no linear layer named {config.target_modules} in the encoder")
    return wrapped
