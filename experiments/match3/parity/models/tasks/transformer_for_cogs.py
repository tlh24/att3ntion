import torch
import torch.nn as nn

from models.backbone_transformer_encoder import BackboneTransformerEncoder

class TransformerEncoderForCOGS(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_layers: int = 1,
        num_heads: int = 1,
        dropout_rate: float = 0.1,
        embedding_norm_scalar: float = 1.0,
        use_norm: bool = False,
        use_attention_dropout: bool = True,
        mode: str = "cogs",
        eps: float = 1e-6,
        share_layers: bool = False,
        device: str = "cpu",
        embedding_type: str = "theoretical",
        attention_type: str = "standard",
        out_parent_dim: int = 1,
        out_role_dim: int = 1,
        out_category: int = 1,
        out_noun_type: int = 1,
        out_verb_name: int = 1,
    ) -> None:

        super(TransformerEncoderForCOGS, self).__init__()

        self.name = "{}_{}_{}_{}_{}_{}_{}_{}_{}_{}".format(
            self.__class__.__name__.lower(),
            hidden_dim,
            num_layers,
            num_heads,
            dropout_rate,
            embedding_norm_scalar,
            use_norm,
            share_layers,
            embedding_type,
            attention_type,
        )

        self.mode = mode
        self.decoder_q=nn.Linear( hidden_dim,hidden_dim, device=device,  bias=True, dtype=torch.float64 )
        self.decoder_k=nn.Linear( hidden_dim,hidden_dim, device=device,  bias=True, dtype=torch.float64 )

        self.decode_role=nn.Linear( hidden_dim, out_role_dim, device=device,  bias=True, dtype=torch.float64)
        self.decode_category= nn.Linear( hidden_dim, out_category, device=device,    bias=True, dtype=torch.float64)
        self.decode_noun_type = nn.Linear( hidden_dim, out_noun_type, device=device,    bias=True, dtype=torch.float64)
        self.decode_verb_name = nn.Linear( hidden_dim, out_verb_name, device=device,    bias=True,dtype=torch.float64 )

        self.encoder = BackboneTransformerEncoder(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout_rate=dropout_rate,
            embedding_norm_scalar=embedding_norm_scalar,
            use_norm=use_norm,
            use_attention_dropout = use_attention_dropout,
            eps=eps,
            share_layers=share_layers,
            device=device,
            mode=mode,
            embedding_type=embedding_type,
            attention_type=attention_type,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        if self.mode == "cogs_relational":
            x["batch_mask"] = {"attention_mask": x["rel_mask"],"mask":None}
        else:
            x["batch_mask"] = {"attention_mask": x["mask"],"mask":None}


        encoder_output = self.encoder(x)
       
        if self.mode == "cogs_relational":
            B, N, D =encoder_output.size(0), int(encoder_output.size(1)**0.5),encoder_output.size(-1)
            encoder_output = torch.stack([ encoder_output.reshape(B,N,N,D)[:,i,i,:] for i in range(N) ], dim=1) 
        
        q = self.decoder_q(encoder_output)
        k = self.decoder_k(encoder_output)
        pair_logits = torch.bmm(q,k.transpose(1,2))

        role_logits = self.decode_role(encoder_output)
        category_logits = self.decode_category(encoder_output)
        noun_type_logits = self.decode_noun_type(encoder_output)
        verb_logits = self.decode_verb_name(encoder_output)

        return pair_logits,role_logits,category_logits,noun_type_logits,verb_logits