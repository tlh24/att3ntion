import torch
import torch.nn as nn
import math


class ECCNEmbedding(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        embedding_norm_scalar: float = 1.0,
        dtype: torch.dtype = torch.float64,
        device: str = "cpu",
        is_edge: bool = False,
    ):
        super(ECCNEmbedding, self).__init__()

        self.theoretical_dim = 10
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
        ci = batch["ci"].to(self.dtype).to(self.device)
        cj = batch["cj"].to(self.dtype).to(self.device)
        pos_i = batch["pos_i"].to(self.dtype).to(self.device)
        pos_j = batch["pos_j"].to(self.dtype).to(self.device)

        if not self.is_edge:
            x = x.reshape(B, N * N, 1)
            ci = ci.reshape(B, N * N, 1)
            cj = cj.reshape(B, N * N, 1)
            pos_i = pos_i.reshape(B, N * N, 1)
            pos_j = pos_j.reshape(B, N * N, 1)

        square_norm_factor = self.embedding_norm_scalar * self.embedding_norm_scalar

        input_embd = torch.cat(
            [
                x,
                torch.sin(2 * math.pi * ci / (square_norm_factor)),
                torch.cos(2 * math.pi * ci / (square_norm_factor)),
                torch.sin(2 * math.pi * cj / (square_norm_factor)),
                torch.cos(2 * math.pi * cj / (square_norm_factor)),
                torch.cos(2 * math.pi * pos_i / (square_norm_factor)),
                torch.sin(2 * math.pi * pos_i / (square_norm_factor)),
                torch.cos(2 * math.pi * pos_j / (square_norm_factor)),
                torch.sin(2 * math.pi * pos_j / (square_norm_factor)),
                torch.ones_like(x),
            ],
            dim=-1,
        )

        if self.hidden_dim != self.theoretical_dim:
            input_embd = self.in_proj(input_embd)

        return input_embd
