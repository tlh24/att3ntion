"""Two properties of the Match3 parity harness that would corrupt results quietly.

Gradient accumulation: Match3 sequences differ in length, so the obvious
mean-of-microbatch-means is not the full-batch mean -- it weights a batch of
short sequences the same as a batch of long ones. The harness normalizes by the
window's true token count instead. If that regresses, every parity number is
computed against a different objective than the paper's and nothing warns.

Mask translation: the paper's mask is [B, N] and True at padding; att3ntion's
is [B, N, N] and True where attention is allowed. Getting the polarity backwards
trains on padding and still produces a plausible-looking curve.
"""
import os
import sys

import numpy as np
import pytest
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MATCH3 = os.path.join(PROJECT_ROOT, "experiments", "match3")
for d in (PROJECT_ROOT, MATCH3, os.path.join(MATCH3, "parity")):
    if d not in sys.path:
        sys.path.insert(0, d)

pytest.importorskip("opt_einsum")

import adapters  # noqa: E402

adapters.register()

from parity.train import build_model, forward_loss, make_batch  # noqa: E402
from gen_data import PAD_LABEL, match3_targets  # noqa: E402

DEVICE = torch.device("cpu")
DTYPE = torch.float64


def _window(lengths, width=12, seed=0):
    """A batch whose sequences deliberately differ in length."""
    rng = np.random.default_rng(seed)
    n = len(lengths)
    seqs = np.zeros((n, width), dtype=np.int64)
    labels = np.full((n, width), PAD_LABEL, dtype=np.int64)
    for i, L in enumerate(lengths):
        s = rng.integers(1, 37, size=L)
        seqs[i, :L] = s
        labels[i, :L] = match3_targets(s)
    return seqs, labels, np.asarray(lengths, dtype=np.int64)


def _grads(model):
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def _worst_rel(a, b):
    return max((a[n] - b[n]).abs().max().item() / max(a[n].abs().max().item(), 1e-30)
               for n in a)


@pytest.mark.parametrize("attn", ["att3_hypergraph", "att3_hypergraph_1g", "third_order"])
def test_accumulation_equals_full_batch(attn):
    seqs, labels, lens = _window([5, 5, 12, 12, 8, 8])
    idx = np.arange(len(lens))
    tokens = int((labels != PAD_LABEL).sum())

    torch.manual_seed(0)
    model = build_model(attn, 8, 1, 2, 0.0, DEVICE, DTYPE).eval()

    model.zero_grad(set_to_none=True)
    batch, label = make_batch(seqs, labels, lens, idx, DEVICE, DTYPE)
    loss, _, _ = forward_loss(model, batch, label, DTYPE)
    (loss / tokens).backward()
    full = _grads(model)

    model.zero_grad(set_to_none=True)
    for start in range(0, len(idx), 2):
        batch, label = make_batch(seqs, labels, lens, idx[start:start + 2], DEVICE, DTYPE)
        loss, _, _ = forward_loss(model, batch, label, DTYPE)
        (loss / tokens).backward()
    assert _worst_rel(full, _grads(model)) < 1e-12


def test_mean_of_means_is_actually_different():
    """Guards the guard: if this ever passes, the test above proves nothing."""
    seqs, labels, lens = _window([5, 5, 12, 12, 8, 8])
    idx = np.arange(len(lens))
    tokens = int((labels != PAD_LABEL).sum())

    torch.manual_seed(0)
    model = build_model("att3_hypergraph", 8, 1, 2, 0.0, DEVICE, DTYPE).eval()

    model.zero_grad(set_to_none=True)
    batch, label = make_batch(seqs, labels, lens, idx, DEVICE, DTYPE)
    loss, _, _ = forward_loss(model, batch, label, DTYPE)
    (loss / tokens).backward()
    full = _grads(model)

    model.zero_grad(set_to_none=True)
    n_micro = len(idx) // 2
    for start in range(0, len(idx), 2):
        batch, label = make_batch(seqs, labels, lens, idx[start:start + 2], DEVICE, DTYPE)
        loss, _, t = forward_loss(model, batch, label, DTYPE)
        (loss / t.numel() / n_micro).backward()
    assert _worst_rel(full, _grads(model)) > 1e-3


@pytest.mark.parametrize("attn", ["att3_hypergraph", "att3_hypergraph_1g", "att3_standard"])
def test_padding_cannot_reach_real_positions(attn):
    seqs, labels, lens = _window([6, 9, 12])
    idx = np.arange(len(lens))
    torch.manual_seed(0)
    model = build_model(attn, 8, 1, 2, 0.0, DEVICE, DTYPE).eval()

    batch, _ = make_batch(seqs, labels, lens, idx, DEVICE, DTYPE)
    with torch.no_grad():
        base, _ = model(batch)
        pad = batch["batch_mask"]["attention_mask"]
        batch["seq"] = batch["seq"] + 17 * pad.unsqueeze(-1).to(batch["seq"].dtype)
        moved, _ = model(batch)
    real = ~pad
    assert (base - moved).abs()[real].max().item() == 0.0


def test_adapter_mask_polarity():
    """[B, N] True-at-padding must become [B, N, N] True-where-allowed."""
    pad = torch.tensor([[False, False, True]])
    allowed = adapters._Att3ntionAdapter._to_allowed_mask(pad, 1, 3, torch.device("cpu"))
    assert allowed.shape == (1, 3, 3)
    assert allowed[0, :, 0].all() and allowed[0, :, 1].all()
    assert not allowed[0, :, 2].any()


def test_build_model_does_not_touch_global_dtype():
    """build_model once called torch.set_default_dtype, which is process-wide.

    Nothing in a single training run noticed, because each run is its own
    process -- but it silently retyped every model built afterwards in the same
    interpreter, which showed up as unrelated tests failing only when run in
    the same session.
    """
    before = torch.get_default_dtype()
    build_model("att3_hypergraph", 8, 1, 2, 0.0, DEVICE, torch.float64)
    assert torch.get_default_dtype() == before
