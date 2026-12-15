import torch
import torch.nn as nn

from models.backbone_transformer_encoder import BackboneTransformerEncoder
from models.feed_forward_networks.seqclassifier import SequenceClassification


class TransformerEncoderForFunctionComposition(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_layers: int = 1,
        num_heads: int = 1,
        dropout_rate: float = 0.1,
        embedding_norm_scalar: float = 1.0,
        use_norm: bool = False,
        use_attention_dropout: bool = True,
        eps: float = 1e-6,
        share_layers: bool = False,
        device: str = "cpu",
        embedding_type: str = "theoretical",
        attention_type: str = "standard",
        output_dim: int = 1,
    ) -> None:

        super(TransformerEncoderForFunctionComposition, self).__init__()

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

        self.classifier = SequenceClassification(
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            device=device,
            dropout_rate=dropout_rate,
            bias=True,
        )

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
            mode="func_composition",
            embedding_type=embedding_type,
            attention_type=attention_type,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        encoder_output = self.encoder(x)

        y_hat = torch.sigmoid(self.classifier(encoder_output))

        return y_hat, encoder_output
