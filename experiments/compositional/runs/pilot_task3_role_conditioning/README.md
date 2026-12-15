# Pilot: does role-conditioned gather improve learning?

Task 3 (pointer-argument modular arithmetic, 24 tokens), 2026-08-24.
Run on one H100 (`strange-loop/att3ntion`, `single-admin`).

## Question

Does symmetric three-role tensor attention `Yq + Yr + Ys` learn better than
query-only `Yq` **because of its role-conditioned normalizations**, rather than
because it simply does more computation or holds more parameters?

## Verdict

**No — the success criterion is not met.** The advantage of `Yq+Yr+Ys` over a
single `Yq` is fully accounted for by having three gathers. A control with three
*independently parameterized* query-only gathers, matched on parameters, learns
exactly as fast (4600 steps to 95% for both) with **tighter** variance, and is
**1.34x cheaper in wall-clock**. Do not scale this comparison up as specified.

## Arms

All arms: 3 layers (the automatic 3-vs-6 rule is disabled), 4 heads, FFN
`3*d + ReLU`, RMSNorm, AdamW lr=1e-3 amsgrad, grad-clip 1.0, batch 32, 10 epochs
(15000 steps), **fp32** (no AMP), scale `1/sqrt(d_head)` for every arm.

| arm | impl | width | d_head | params | attn GFLOP/batch | vs arm 2 |
|---|---|---|---|---|---|---|
| 1 single `Yq` | `tensor` | 64 | 16 | 157,504 | 0.656 | 0.93x par, 0.53x flop |
| 2 symmetric `Yq+Yr+Ys` | `hypergraph` (scatter off) | 64 | 16 | 169,408 | 1.239 | reference |
| 3a ensemble x3, param-match | `tensor_ens3` | 48 | 12 | 160,192 | 1.475 | 0.95x par, 1.19x flop |
| 3b ensemble x3, flop-match | `tensor_ens3` | 44 | 11 | 135,232 | 1.362 | 0.80x par, 1.10x flop |
| 4 standard attention | `standard` | 64 | 16 | 132,736 | 0.092 | 0.78x par, 0.07x flop |

Arm 3 is three independently parameterized `Yq` modules summed **before** a
shared `Wo` — structurally identical to arm 2 except that arm 2's three terms
share one logit tensor under three different normalizations, while arm 3's are
three independent logit tensors all normalized query-wise. That is the exact
contrast the pilot is meant to isolate.

Matching both parameters and FLOPs at once is impossible by width alone
(width must stay a multiple of `n_heads`), so the two configs are reported
separately as the brief anticipated. Note both give the control **more** FLOPs
than arm 2, so the control is never compute-starved.

## Protocol

Smoke seed (replicate 1) first, then replicates 1-5 as the five paired seeds.
Data and init are seeded by `1000*task + replicate`, so within a replicate every
arm sees identical training and validation data. Validation every 250 steps on a
fixed 1024-sample subset; full validation set at the end.

## Results (5 seeds)

Cells are mean / median / [min, max] / +-95% CI.

| arm | final val acc | steps to 90% | steps to 95% | tokens to 95% | s / 15000 steps |
|---|---|---|---|---|---|
| 2 symmetric | 99.98% / 100.00% / [99.90, 100.00] / ±0.04 | 4500 / 4250 / [2500, 6500] / ±1603 | **4600** / 4500 / [2750, 6500] / ±1539 | 3.53M | 180 |
| 1 single `Yq` | 99.98% / 100.00% / [99.90, 100.00] / ±0.04 | 7500 / 5750 / [1750, 14500] / ±5097 | 7600 / 6000 / [1750, 14750] / ±5148 | 5.84M | 128 |
| 3a ens param-match | 100.00% / 100.00% / [99.99, 100.00] / ±0.00 | 4400 / 4500 / [3750, 4750] / ±367 | **4600** / 4500 / [4000, 5250] / ±454 | 3.53M | 134 |
| 3b ens flop-match | 100.00% / 100.00% / [99.99, 100.00] / ±0.01 | 4950 / 3500 / [3250, 8250] / ±1944 | 5150 / 3750 / [3500, 8500] / ±1914 | 3.96M | 127 |
| 4 standard | 100.00% / 100.00% / [100.00, 100.00] / ±0.00 | 6550 / 6000 / [2250, 12250] / ±3477 | 6550 / 6000 / [2250, 12250] / ±3477 | 5.03M | 104 |

Wall-clock is a separate **uncontended serial pass** (one run alone on the GPU);
the sweep's own `train_seconds` are inflated 3x by 10-way contention and must not
be used.

![comparison](comparison.png)

## Findings, including the negative ones

1. **The task saturates.** Every arm reaches ~100% held-out accuracy within 10
   epochs, so final accuracy discriminates nothing. The entire comparison rests
   on learning speed, which is the weaker of the two criteria in the brief.
2. **Role-conditioned normalization contributes nothing measurable here.**
   Symmetric gather and the param-matched three-`Yq` ensemble both hit 95% at
   4600 steps. The ensemble gets 19% *more* attention FLOPs and 5% fewer
   parameters, so if anything it is the stingier control on capacity — and it
   still ties.
3. **Symmetric gather does not reliably beat single `Yq` either.** The means
   favour it (4600 vs 7600) but `a1_yq`'s per-seed values are
   [1750, 6000, 12750, 14750, 2750] — a ±5148 CI that swallows the gap. On one
   seed single `Yq` was the fastest arm of all.
4. **Symmetric gather is the most expensive arm in wall-clock** (180 s vs 134 s
   for the param-matched control) despite having *fewer* attention FLOPs. The
   naive `_HypergraphAttentionNaive` materializes three permuted N^3 tensors and
   runs three softmaxes over them; it is memory-bound, not FLOP-bound.
5. **Standard attention is by far the most compute-efficient** — see the
   loss-vs-FLOPs panel, where it reaches low loss roughly an order of magnitude
   earlier. It is slower than the tensor arms in *steps* (6550) but ~13x cheaper
   per step in attention FLOPs.
6. **The "tensor plateaus at ~31%" anchor does not survive fp32 + 10 epochs.**
   `a1_yq` sits near 31% for thousands of steps and then breaks through on every
   seed. It is a slow, high-variance phase transition, not a plateau.
7. **The smoke seed was misleading.** Replicate 1 alone gave symmetric 6500 vs
   ensemble 3750 — it happened to be symmetric's worst seed and the ensemble's
   best. n=1 is worthless for this metric.

## Bugs fixed to make the comparison possible

- `_GraphAttentionNaive` (the `standard` / `graph` arm) crashed on the 2D causal
  mask (`mask[:,None,:,:]` on an `ndim==2` tensor). It now routes through
  `_normalize_self_attn_mask` like the other impls.
- `_GraphAttentionNaive` had **no `1/sqrt(d_head)` scaling** while every other
  impl divides by it — the baseline was running a sharper softmax. Now scaled.
  This changes established `graph`/`standard` behaviour.
- `calcFlops` for hypergraph and graph attention was dimensionally wrong
  (`d_model**2 * n_heads * d_model` for a projection, off by ~`d*h`). All three
  attention classes plus `SimpleCompModel.calcFlops` were rewritten on one
  consistent convention (2 flops per MAC, 5 per softmax element, 6 per GELU);
  FLOP-matching would have been meaningless otherwise.

## Caveats

- **n=5 is underpowered.** Steps-to-threshold is governed by a sharp phase
  transition whose timing is strongly seed-dependent; CIs are ±10-70% of the
  mean. Distinguishing a real 20% effect needs many more seeds.
- **The "held-out" set is not a compositional split.** `genData3` accepts a
  `validation=` argument and ignores it, so the validation set is a fresh i.i.d.
  draw from the same generator. This measures fit, not generalization.
- Threshold resolution is 250 steps, on a 1024-sample eval subset (~±1% acc).
- Arm 3's `d_head` is 12 / 11 rather than 16, a consequence of matching by
  width; the softmax temperature therefore differs slightly from arms 1/2/4.
- FLOPs are analytic forward counts; the compute axis assumes fwd+bwd = 3x fwd.

## What to do instead

The pilot answered its question, and the answer is negative — but it answered it
at a difficulty where every arm succeeds. Before drawing a mechanism conclusion:

1. **Move to an unsaturated regime** so final accuracy discriminates again:
   fewer epochs, a longer sequence, or a harder task (4 / 7).
2. **Raise the seed count** to 15-20. Each run is ~2 min uncontended, so this is
   cheap on a multi-GPU node.
3. **Fix the validation split** to be genuinely held-out if the claim is about
   generalization rather than optimization speed.

## Reproducing

```bash
cd experiments/compositional
./run_comparison.sh --tasks 3 --nrepl 5 --epochs 10 --batch-size 32 \
  --heads 4 --layers 3 --no-amp --eval-every 250 --eval-batches 32 \
  --log-name pilot \
  --attns tensor:64:a1_yq,hypergraph:64:a2_sym,tensor_ens3:48:a3_pmatch,tensor_ens3:44:a3_fmatch,standard:64:a4_std \
  --parallel --max-parallel 10
python analyze_pilot.py --task 3 --log-name pilot
```

`logs/` holds the raw per-step loss logs, the per-250-step metrics CSVs, the
per-run summary JSONs (config, param counts, FLOPs, wall-clock, thresholds), and
the uncontended timing pass.
