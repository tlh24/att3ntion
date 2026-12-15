import torch
import torch.nn as nn
import math

class FunctCompositionEmbedding(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        embedding_norm_scalar: float = 1.0,
        dtype: torch.dtype = torch.float64,
        device: str = "cpu",
    ):
        super(FunctCompositionEmbedding, self).__init__()

        self.theoretical_dim=5
        self.hidden_dim=hidden_dim
        self.embedding_norm_scalar=embedding_norm_scalar
        self.dtype=dtype
        self.device=device

        self.in_proj=nn.Linear(
            self.theoretical_dim, hidden_dim, dtype=dtype, device=device
        )

    def forward(self, batch: dict) -> torch.Tensor:
        x = batch["seq"].to(self.dtype).to(self.device)
        x_embd = x.double()

        position = batch['position'].to(self.dtype).to(self.device).unsqueeze(-1)

        input_embd = torch.cat(
            [   
                torch.cos(2 * math.pi * position / (self.embedding_norm_scalar)),
                torch.sin(2 * math.pi * position / (self.embedding_norm_scalar)),
                torch.cos(2 * math.pi * x_embd / (self.embedding_norm_scalar)),
                torch.sin(2 * math.pi * x_embd / (self.embedding_norm_scalar)),
                torch.ones_like(x_embd),
            ],
            dim=-1,
        )
        if self.hidden_dim != self.theoretical_dim:
            input_embd = self.in_proj(input_embd)

        return input_embd
