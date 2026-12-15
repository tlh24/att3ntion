import torch
import torch.nn as nn
import math

class COGSEmbedding(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        embedding_norm_scalar: float = 1.0,
        dtype: torch.dtype = torch.float64,
        device: str = "cpu",
        is_edge: bool = False,
		dropout_rate: float = 0.1,
		vocabulary_size: int = 747,
        positional_encoding: bool = True,
    ):
        super(COGSEmbedding, self).__init__()

        self.hidden_dim = hidden_dim
        self.embedding_norm_scalar = embedding_norm_scalar
        self.dtype = dtype
        self.is_edge = is_edge
        self.device = device
        self.dropout = torch.nn.Dropout(dropout_rate)
        self.positional_encoding = positional_encoding
		
        self.word_emb = nn.Embedding(vocabulary_size,
                                     hidden_dim,
                                     padding_idx=1,
                                     device=device,
                                     dtype=torch.float64)
        
        if self.positional_encoding:
              self.pe = PositionalEncoding(
                    hidden_dim=hidden_dim,
                    dtype=dtype,
                    device=device,
                    dropout=0, #zero
                    max_len= 200
                )
        
        

    def forward(self, batch: dict) -> torch.Tensor:
        
        inputs = batch["tokens"].to(self.device)
        inputs = self.word_emb(inputs) #embedding table
        if self.positional_encoding:
              inputs = self.pe(inputs) #positional encoding
        inputs = self.dropout(inputs) #dropout	
        return inputs


class PositionalEncoding(nn.Module):

	def __init__(self,
		    	 hidden_dim: int,
                 dtype: torch.dtype = torch.float64,
                 device: str = "cpu",
                 dropout=0.1,
				 max_len=20,):
		super(PositionalEncoding, self).__init__()
		self.dropout = nn.Dropout(p=dropout)

		pe = torch.zeros(max_len, hidden_dim)
		position = torch.arange(0, max_len, dtype=dtype).unsqueeze(1)
		div_term = torch.exp(torch.arange(0, hidden_dim, 2).float() * (-math.log(10000.0) / hidden_dim))
		pe[:, 0::2] = torch.sin(position * div_term)
		pe[:, 1::2] = torch.cos(position * div_term)
		pe = pe.unsqueeze(0)
		self.register_buffer('pe', pe)

	def forward(self, x):
		x = x + self.pe[:,:x.size(1), :]
		return self.dropout(x)