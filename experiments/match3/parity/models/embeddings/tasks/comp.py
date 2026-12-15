import torch
import torch.nn as nn
import math


class CompositionEmbedding(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        embedding_norm_scalar: float = 1.0,
        dtype: torch.dtype = torch.float64,
        device: str = "cpu",
        is_edge: bool = False,
    ):
        super(CompositionEmbedding, self).__init__()

        self.theoretical_dim = 6
        self.hidden_dim = hidden_dim
        self.embedding_norm_scalar = embedding_norm_scalar
        self.dtype = dtype
        self.is_edge = is_edge
        self.device = device

        self.in_proj = nn.Linear(
            self.theoretical_dim, hidden_dim, dtype=dtype, device=device
        )

    def forward(self, batch: dict) -> torch.Tensor:

        B, N, _, _ = batch["am"].shape

        x = batch["am"].to(self.dtype).to(self.device)
        pos_i = batch["pos_i"].to(self.dtype).to(self.device)
        pos_j = batch["pos_j"].to(self.dtype).to(self.device)

        if not self.is_edge:
            x = x.reshape(B, N * N, 1)
            pos_i = pos_i.reshape(B, N * N, 1)
            pos_j = pos_j.reshape(B, N * N, 1)


        input_embd = torch.cat(
            [
                x,
                torch.cos(2 * math.pi * pos_i / (self.embedding_norm_scalar)),
                torch.sin(2 * math.pi * pos_i / (self.embedding_norm_scalar)),
                torch.cos(2 * math.pi * pos_j / (self.embedding_norm_scalar)),
                torch.sin(2 * math.pi * pos_j / (self.embedding_norm_scalar)),
                torch.ones_like(x),
            ],
            dim=-1,
        )

        if self.hidden_dim != self.theoretical_dim:
            input_embd = self.in_proj(input_embd)

        return input_embd
