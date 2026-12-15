"""The single_gather ablation, and the refactor that made room for it.

`_HypergraphAttentionNaive.forward` used to spell out the three role
normalizations one after another; it now runs them through one `normalize`
closure so that the Yr/Ys pair can be skipped. `_ref_forward` below is the
old spelling, kept verbatim as the yardstick: the three-gather path must stay
bit-comparable to it, or every hypergraph number recorded before this change
silently means something different.
"""
import math
import os
import sys

import pytest
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from att3ntion._naive import _HypergraphAttentionNaive


def _project(layer, x):
    """Q/R/S/V exactly as forward() builds them (non-scatter path)."""
    b, n, _ = x.shape
    h, dh, dv = layer.n_heads, layer.d_head, layer.d_val

    def heads(t, d):
        return t.reshape(b, n, h, d).permute(0, 2, 1, 3)

    return (
        heads(layer.Wq(x), dh), heads(layer.Wr(x), dh), heads(layer.Ws(x), dh),
        heads(layer.Wv_q(x), dv), heads(layer.Wv_r(x), dv), heads(layer.Wv_s(x), dv),
    )


def _ref_forward(layer, x, mask=None):
    """Pre-refactor three-gather forward, transcribed from git history."""
    x = x.float()
    b, n, _ = x.shape
    Q, R, S, Vq, Vr, Vs = _project(layer, x)

    dot = torch.einsum('bhid,bhjd,bhkd->bhijk', Q, R, S) / math.sqrt(layer.d_head)
    dp_q = dot.flatten(3, 4)
    dp_r = dot.permute(0, 1, 3, 2, 4).flatten(3, 4)
    dp_s = dot.permute(0, 1, 4, 2, 3).flatten(3, 4)

    if mask is not None:
        m = mask[None, :, :] if mask.ndim == 2 else mask
        valid3 = (m[:, :, :, None] & m[:, :, None, :]).flatten(2, 3)
        invalid3 = ~(valid3[:, None, :, :])
        dp_q = dp_q.masked_fill(invalid3, float('-inf'))
        dp_r = dp_r.masked_fill(invalid3, float('-inf'))
        dp_s = dp_s.masked_fill(invalid3, float('-inf'))

    Aq = torch.nan_to_num(torch.softmax(dp_q, dim=-1).reshape(dot.shape), nan=0.0)
    Ar = torch.nan_to_num(torch.softmax(dp_r, dim=-1).reshape(dot.shape).permute(0, 1, 3, 2, 4), nan=0.0)
    As = torch.nan_to_num(torch.softmax(dp_s, dim=-1).reshape(dot.shape).permute(0, 1, 3, 4, 2), nan=0.0)

    y = (layer.gelu(torch.einsum('bhijk,bhjd,bhkd->bhid', Aq, Vr, Vs))
         + layer.gelu(torch.einsum('bhijk,bhid,bhkd->bhjd', Ar, Vq, Vs))
         + layer.gelu(torch.einsum('bhijk,bhid,bhjd->bhkd', As, Vq, Vr)))
    return layer.Wo(y.permute(0, 2, 1, 3).reshape(b, n, layer.d_model))


def _ref_single_gather(layer, x, mask=None):
    """Yq-only forward, written out independently of forward()'s control flow."""
    x = x.float()
    b, n, _ = x.shape
    Q, R, S, _, Vr, Vs = _project(layer, x)

    dot = torch.einsum('bhid,bhjd,bhkd->bhijk', Q, R, S) / math.sqrt(layer.d_head)
    logits = dot.flatten(3, 4)
    if mask is not None:
        m = mask[None, :, :] if mask.ndim == 2 else mask
        valid3 = (m[:, :, :, None] & m[:, :, None, :]).flatten(2, 3)
        logits = logits.masked_fill(~(valid3[:, None, :, :]), float('-inf'))

    Aq = torch.nan_to_num(torch.softmax(logits, dim=-1).reshape(dot.shape), nan=0.0)
    y = layer.gelu(torch.einsum('bhijk,bhjd,bhkd->bhid', Aq, Vr, Vs))
    return layer.Wo(y.permute(0, 2, 1, 3).reshape(b, n, layer.d_model))


def _layer(single_gather, d_model=16, n_heads=2, seed=0):
    # fp32 throughout: forward() calls x.float(), so the module cannot be run
    # in fp64 even if its weights are. The parity harness has to live with this.
    torch.manual_seed(seed)
    return _HypergraphAttentionNaive(
        d_model, n_heads, head_subspaces=True, single_gather=single_gather
    )


def _masks(b, n):
    causal = torch.tril(torch.ones(n, n, dtype=torch.bool))
    keep = torch.ones(b, n, dtype=torch.bool)
    keep[:, -2:] = False                      # two padded positions
    padding = keep[:, None, :].expand(b, n, n).clone()
    return {"none": None, "causal": causal, "padding": padding}


@pytest.mark.parametrize("mask_name", ["none", "causal", "padding"])
def test_three_gather_matches_pre_refactor(mask_name):
    b, n = 3, 6
    layer = _layer(single_gather=False)
    x = torch.randn(b, n, layer.d_model, dtype=torch.float32)
    mask = _masks(b, n)[mask_name]

    got = layer(x, None, mask)
    want = _ref_forward(layer, x, mask)
    torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.parametrize("mask_name", ["none", "causal", "padding"])
def test_single_gather_matches_yq_only(mask_name):
    b, n = 3, 6
    layer = _layer(single_gather=True)
    x = torch.randn(b, n, layer.d_model, dtype=torch.float32)
    mask = _masks(b, n)[mask_name]

    got = layer(x, None, mask)
    want = _ref_single_gather(layer, x, mask)
    torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_single_gather_differs_from_three_gather():
    """Guards against the flag silently doing nothing."""
    b, n = 2, 5
    one, three = _layer(True, seed=7), _layer(False, seed=7)
    three.load_state_dict(one.state_dict())
    x = torch.randn(b, n, one.d_model, dtype=torch.float32)
    assert not torch.allclose(one(x, None), three(x, None))


def test_single_gather_keeps_parameter_shapes():
    """The ablation removes gathers, not projections: shapes must be identical."""
    one, three = _layer(True, seed=3), _layer(False, seed=3)
    assert ({k: v.shape for k, v in one.state_dict().items()}
            == {k: v.shape for k, v in three.state_dict().items()})


def test_single_gather_leaves_wv_q_unused():
    """Wv_q feeds only Yr/Ys, so the ablation must strand it with no gradient.

    Recorded so the parameter count in the write-up can be corrected by this
    many weights when reporting *active* capacity.
    """
    layer = _layer(single_gather=True)
    x = torch.randn(2, 5, layer.d_model, dtype=torch.float32)
    layer(x, None).sum().backward()
    assert layer.Wv_q.weight.grad is None
    assert layer.Wv_r.weight.grad is not None


def test_single_gather_rejects_scatter():
    with pytest.raises(ValueError):
        _HypergraphAttentionNaive(16, 2, head_subspaces=True,
                                  single_gather=True, scatter=True)


def test_flops_drop_with_single_gather():
    one, three = _layer(True), _layer(False)
    x = torch.zeros(2, 8, one.d_model)
    assert one.calcFlops(x) < three.calcFlops(x)
