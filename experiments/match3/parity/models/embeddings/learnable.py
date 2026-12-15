import torch
import torch.nn as nn
import torch.nn.functional as F
from models.embeddings.tasks.cogs import COGSEmbedding

class LearnableEmbedding(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        embedding_norm_scalar: float = 1.0,
        mode: str = None,
        dtype: torch.dtype = torch.float64,
        device: str = "cpu",
        is_edge: bool = False,
    ):
        super(LearnableEmbedding, self).__init__()
    
        self.mode = mode

        if self.mode == "cogs":
            self.embedding = COGSEmbedding(
                hidden_dim=hidden_dim,
                embedding_norm_scalar=embedding_norm_scalar,
                dtype=dtype,
                device=device,
                is_edge=is_edge,
                positional_encoding=True,
            )


    def forward(self, batch: dict) -> torch.Tensor:
        return self.embedding(batch)