"""att3ntion attention mechanisms wrapped in the paper harness's interface.

The paper's attention modules take `(hidden_state, batch_mask)` and return
`(output, weights)`; att3ntion's take `(x, rotary_emb, mask)` and return the
output alone. This module bridges the two and registers the result in
`BackboneAttention`'s class table under names the config can select.

Two structural differences are deliberate and must be reported alongside any
result, not silently absorbed:

1. att3ntion's modules end in an output projection Wo (plus a QuickGELU on the
   gathered values); the paper's return the concatenated heads directly. That
   is d_model^2 extra parameters per layer for every att3ntion arm.
2. The paper masks with a large finite negative (-1e4); att3ntion masks with
   -inf and then nan_to_num's the all-masked rows to zero. The two differ only
   on fully-padded query rows, whose labels are -100 and excluded from the loss.

Mask conventions are inverted between the two codebases: the paper's
`attention_mask` is True at PADDING and is [B, N]; att3ntion wants a [B, N, N]
mask that is True where attention is ALLOWED.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from att3ntion._naive import (  # noqa: E402
    _GraphAttentionNaive,
    _HypergraphAttentionNaive,
    PolyAttention,
)


class _Att3ntionAdapter(nn.Module):
    """Common shim: build the inner module, translate mask, drop the tuple."""

    #: subclasses set this to a callable (d_model, n_heads, **linear_kwargs)
    factory = None

    def __init__(self, hidden_dim, num_heads=1, dropout_rate=0.0,
                 dtype=torch.float64, bias=False, mask_padding_value=-1e4,
                 device="cpu", use_dropout=True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"
        self.inner = type(self).factory(
            hidden_dim, num_heads, dtype=dtype, device=device
        )

    @staticmethod
    def _to_allowed_mask(attention_mask, batch, ntok, device):
        if attention_mask is None:
            return None
        # [B, N] True-at-padding  ->  [B, N, N] True-where-allowed
        allowed = ~attention_mask.flatten(1).to(device=device, dtype=torch.bool)
        return allowed[:, None, :].expand(batch, ntok, ntok)

    def forward(self, hidden_state, batch_mask=None):
        attention_mask = None if batch_mask is None else batch_mask["attention_mask"]
        b, n, _ = hidden_state.shape
        mask = self._to_allowed_mask(attention_mask, b, n, hidden_state.device)
        return self.inner(hidden_state, None, mask), None


class HypergraphAdapter(_Att3ntionAdapter):
    factory = staticmethod(lambda d, h, **kw: _HypergraphAttentionNaive(
        d, h, head_subspaces=True, scatter=False, **kw))


class HypergraphSingleGatherAdapter(_Att3ntionAdapter):
    factory = staticmethod(lambda d, h, **kw: _HypergraphAttentionNaive(
        d, h, head_subspaces=True, scatter=False, single_gather=True, **kw))


class HypergraphScatterAdapter(_Att3ntionAdapter):
    factory = staticmethod(lambda d, h, **kw: _HypergraphAttentionNaive(
        d, h, head_subspaces=True, scatter=True, **kw))


class PolyTensorAdapter(_Att3ntionAdapter):
    factory = staticmethod(lambda d, h, **kw: PolyAttention(
        d, h, head_subspaces=True, polynomial="tensor", **kw))


class PolyStrassenAdapter(_Att3ntionAdapter):
    factory = staticmethod(lambda d, h, **kw: PolyAttention(
        d, h, head_subspaces=True, polynomial="strassen", **kw))


class PolyTreeAdapter(_Att3ntionAdapter):
    factory = staticmethod(lambda d, h, **kw: PolyAttention(
        d, h, head_subspaces=True, polynomial="tree", **kw))


class GraphAdapter(_Att3ntionAdapter):
    factory = staticmethod(lambda d, h, **kw: _GraphAttentionNaive(
        d, h, head_subspaces=True, **kw))


#: Selectable via ATTENTION_TYPE. The paper's own four ("standard", "smarter",
#: "third_order", "triangular") stay reachable and untouched.
ATT3NTION_ATTENTIONS = {
    "att3_hypergraph": HypergraphAdapter,
    "att3_hypergraph_1g": HypergraphSingleGatherAdapter,
    "att3_hypergraph_scatter": HypergraphScatterAdapter,
    "att3_tensor": PolyTensorAdapter,
    "att3_strassen": PolyStrassenAdapter,
    "att3_tree": PolyTreeAdapter,
    "att3_standard": GraphAdapter,
}


def register():
    """Install the adapters into the vendored BackboneAttention class table."""
    from models.attentions import backbone_attention
    backbone_attention.EXTRA_ATTENTIONS.update(ATT3NTION_ATTENTIONS)
