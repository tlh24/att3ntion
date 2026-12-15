import torch
import torch.nn as nn
import math

class MATCH3Embedding(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        embedding_norm_scalar: float = 1.0,
        dtype: torch.dtype = torch.float64,
        device: str = "cpu",
    ):
        super(MATCH3Embedding, self).__init__()

        self.theoretical_dim=4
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

        position = batch["position"].to(self.dtype).to(self.device)
        position = position.to(self.dtype)
        embedding_norm_factor = self.embedding_norm_scalar**2

        input_embd = torch.cat(
            [
                position/embedding_norm_factor,
                x_embd/embedding_norm_factor,
                (x_embd**2)/embedding_norm_factor,
                torch.ones_like(x_embd),
            ],
            dim=-1,
        )
        if self.hidden_dim != self.theoretical_dim:
            input_embd = self.in_proj(input_embd)

        return input_embd
