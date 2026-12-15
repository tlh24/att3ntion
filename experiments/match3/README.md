# Match3: does the 3-gather structure of hypergraph attention matter?

Match3 asks, for every token of a sequence, whether it takes part in any triple
summing to zero mod M:

    y_i = 1  iff  there exist j, k with (x_i + x_j + x_k) = 0 (mod M)

with M = 37, values in [1, 36], and sequences of 30 to 35 tokens. It is the
task the Strassen Attention paper (NeurIPS 2025, arXiv:2501.19215) uses to
separate mechanisms that can bind three positions at once from ones that
cannot: one layer of standard pairwise attention provably fails, while
third-order and Strassen attention succeed.

That makes it the right place to ask whether hypergraph attention's three
gathers (`Yq + Yr + Ys`) buy anything over a single gather (`Yq`) -- a question
the [task-3 role-conditioning pilot](../compositional/runs/pilot_task3_role_conditioning/README.md)
could not answer, because every arm saturated at ~100% and the comparison
collapsed onto a noisy learning-speed metric.

## Two harnesses

**Tier 1, `parity/`** runs Match3 inside the paper's own model stack, vendored
unedited: their theoretical embedding, residual layer, depth-3 ReLU FFN, token
classifier, and sigmoid + BCE objective. Only the attention module is swapped.
This buys external validity -- numbers here are comparable to published ones.

**Tier 2, task 8 of `../compositional/`** runs the same cached sequences
through our harness, whose invariants (RMSNorm, 3*d ReLU FFN, AdamW amsgrad,
grad clip 1.0, fp32, paired seeds `1000*task + replicate`) are held fixed
across every mechanism we have ever compared. This buys internal validity.

A result that shows up in both is about the mechanism. A result that shows up
in only one is about a codebase.

## Arms

| arm | what it is | harness |
|---|---|---|
| `smarter` | Strassen attention, the paper's own code | parity |
| `third_order` | third-order attention, the paper's own code | parity |
| `standard` | pairwise attention, the paper's own code | parity |
| `att3_hypergraph` | `Yq + Yr + Ys`, `_HypergraphAttentionNaive` | parity |
| `att3_hypergraph_1g` | `Yq` only, every projection kept | parity |
| `hypergraph` / `hypergraph_1g` | the same pair | task 8 |
| `standard` at 1 / 2 / 6 layers | so the baseline is not a strawman | task 8 |
| `tensor`, `strassen` | our PolyAttention versions of the paper's two | both |
| `tensor_ens3` | param-matched three-independent-`Yq` control | task 8 |

`att3_*` arms carry `d_model^2` extra parameters per layer that the paper's do
not: att3ntion's attention modules end in an output projection `Wo` and a
QuickGELU, theirs return the concatenated heads directly. At d=128 that is
16384 weights, and it is reported per arm rather than tuned away.

## Precision

Every arm within a harness runs at one precision. The paper's stack is fp64
throughout, so the parity tier is fp64 -- `_HypergraphAttentionNaive` used to
force fp32 and now passes fp64 through. The in-house tier is fp32 with AMP off,
following the pilot, which found AMP changes triple-attention learning dynamics.

The CUDA kernel is deliberately excluded from both. It is bf16 by construction,
and the role-conditioning pilot showed precision changes learning dynamics for
triple attention, so a bf16 arm next to fp32/fp64 arms would confound the
mechanism comparison. Its speed is measured separately.

## The gate

The parity tier runs in two stages, and the order is not negotiable: first
`standard`, `smarter`, `third_order` alone. The hypergraph arms run only after
those reproduce the paper's published behaviour.

**What the paper actually reports matters here, because it is easy to overshoot.**
Match3 is *not* solved by anything in the paper. Figure 3's Match3 panel
(arXiv:2501.19215, p.16) is scaled 0.6-0.8, and the Strassen and third-order
curves plateau just above 0.8 while standard attention sits below them. The
paper's own words are that Strassen "displays slight advantages ... on Match3",
not that it solves it. So the gate is a test of *ordering and plateau height*:

    standard  <  third_order  <=  smarter,  all in the 0.7-0.85 band

Reading "one layer of standard attention provably fails" as "standard should be
at chance" would be wrong -- it is a statement about exact solvability, not
about how far a trained model gets. Standard attention reaches about 73% here,
far above the 51% base rate, and that is consistent with the paper.

The metric is theirs: validation accuracy, median across the same 8 seeds, taken
as the maximum over epochs (`plots/main_figure.py` uses `PER_EVAL='val'`,
`METRIC_OBJ='acc'`, `max(median across seeds)`).

## Data

`gen_data.py` drives the paper's generator (`vendor/dataset.py`, unedited) and
then recomputes every label with an independent O(n^2) checker, refusing to
write the cache on any disagreement. All four splits pass.

| split | n | length | positive rate |
|---|---|---|---|
| train | 45000 | 30-35 | 0.5133 |
| val | 5000 | 30-35 | 0.5173 |
| test | 5000 | 29 | 0.5223 |
| test_above | 5000 | 36 | 0.5039 |

The generator is adversarial by construction: at each step it draws the next
value from the set that does *not* complete a triple. Without that, sequences
this long would be almost entirely positive -- at n=30 a uniform draw leaves a
position unmatched with probability about `(36/37)^900`, which is around 1e-11.
Only about 5000 sequences per split are generated from scratch; the rest are
permutations of those, which preserve labels exactly because the property is
permutation-invariant. That caps the effective diversity of the data and is a
property of the paper's protocol, not of this port.

Two bugs in the published runner were fixed in the port, both documented at the
top of `parity/train.py`: it indexes a `MAX_LEN["train"]` key its own config
does not define, and then asks for a `dataloaders["test"]` its override block
never builds.

## Reproducing

```bash
python gen_data.py --seed 45                      # ~7 min, writes data/
./run_parity.sh --attns standard,smarter,third_order   # the gate, 8 seeds
./run_parity.sh --attns att3_hypergraph,att3_hypergraph_1g
python analyze_parity.py

cd ../compositional && ./run_comparison.sh --tasks 8 --nrepl 8 \
  --hidden 128 --heads 2 --no-amp --eval-every 250 --log-name match3 \
  --attns hypergraph:128:hg:1,hypergraph_1g:128:hg1g:1,tensor:128:tensor:1,strassen:128:strassen:1,standard:128:std_1L:1,standard:128:std_2L:2,standard:128:std_6L:6 \
  --parallel --max-parallel 8
```

## Results

8 seeds everywhere. Parity tier: 500 epochs, fp64, effective batch 2500 by
gradient accumulation, the paper's own seed list. In-house tier: 40 epochs,
fp32, batch 32, paired seeds `1000*task + replicate`.

### Tier 1 -- the paper's harness

`paperMax` is their metric: validation accuracy, median across seeds, maximum
over epochs.

| arm | params | paperMax | test len-29 | test len-36 | s/run |
|---|---|---|---|---|---|
| `att3_hypergraph` `Yq+Yr+Ys` | 182145 | **85.63** | 74.08 | 77.78 | 1510 |
| `att3_hypergraph_1g` `Yq` only | 182145 | 81.76 | 72.09 | 75.72 | 764 |
| `att3_tensor` | 166017 | 81.47 | 72.56 | 75.97 | 765 |
| `att3_strassen` | 166017 | 80.64 | 72.28 | 75.76 | 669 |
| `third_order` (paper) | 149249 | 80.48 | 71.72 | 75.26 | 777 |
| `smarter` Strassen (paper) | 149249 | 80.21 | 71.96 | 75.11 | 641 |
| `standard` (paper) | 116481 | 72.98 | 67.42 | 70.11 | 277 |

**The gate passed.** Separation of +7.2 to +7.5 points between the paper's
triple mechanisms and standard attention, at a plateau just above 0.8 -- both
matching their Figure 3. Their *timing* claim also reproduces: Strassen is
1.21x faster per run than third-order (641 s vs 777 s). Their claim that
Strassen is slightly *more accurate* than third-order does not: we get
third-order ahead by 0.27 points, which is a tie, not a contradiction.

**Our port is not accidentally advantaged.** `att3_strassen` (80.64) and
`att3_tensor` (81.47) sit within ~1 point of the paper's own `smarter` (80.21)
and `third_order` (80.48), and that margin tracks their 11% larger parameter
count -- att3ntion's attention modules end in `Wo` + QuickGELU, the paper's do
not. The mechanisms agree; the implementations agree.

**Hypergraph is the best cubic mechanism here**, +5.2 over the best published
one, though at +22% parameters, so this particular number is not param-matched.
The param-matched version of the same contrast is Tier 2.

Every arm scores higher on the length-36 test set than the length-29 one,
uniformly. That is a property of the task, not of any mechanism.

### Tier 2 -- the in-house harness

| arm | params | attn GF | val acc | ms/step | s to 90% |
|---|---|---|---|---|---|
| `standard` 6L | 990597 | 0.15 | **99.46%** | 11.00 | **34.4** |
| `standard` 2L | 331141 | 0.05 | 95.59% | 4.93 | 82.6 |
| `standard` 2L param-matched (d102) | 210839 | 0.04 | 95.07% | 4.82 | **75.9** |
| 3x independent `Yq` (d84) | 157253 | 2.14 | 92.29% | 4.25 | 94.1 |
| `hypergraph` `Yq+Yr+Ys` | 215301 | 2.16 | 90.97% | 5.69 | 177.7 |
| `hypergraph` `Yq` only | 215301 | 1.08 | 85.94% | 4.12 | never |
| `tensor` single `Yq` | 199173 | 1.08 | 85.17% | 4.27 | never |
| `strassen` | 199173 | 0.59 | 84.59% | 4.43 | 207.2 |
| `standard` 1L | 166277 | 0.03 | 80.64% | 3.30 | never |

ms/step is an uncontended pass, one arm alone on one GPU (`timing_pass.sh`).
The sweep's own `train_seconds` are inflated by 8-way contention and are not
used. Paired contrasts, all 8/8 or 0/8 seeds, sign test p=0.0078:

| contrast | mean | seeds favouring the first arm |
|---|---|---|
| `hg` - `hg1g` | **+4.99** | 8/8 |
| `hg` - 3x independent `Yq` | **-1.41** | 0/8 |
| `hg` - `standard` 2L param-matched | **-3.93** | 0/8 |
| `hg` - `standard` 6L | **-8.59** | 0/8 |

## What this answers

**1. Gather count matters.** Three gathers beat one by +4.99 points in-house
and +3.87 in the paper's harness -- two harnesses, two precisions, two
optimisers, same direction. The obvious confound is ruled out: `hg1g` keeps
`Wv_q` as dead weight (it feeds only `Yr`/`Ys`, and a test asserts it receives
no gradient), so its *active* parameter count is 198917 rather than 215301 --
but `tensor`, an independent single-gather mechanism with no dead weights and
essentially the same active count, lands on top of it in both harnesses.

**2. Role-conditioned normalization does not explain it.** Three
*independently parameterized* query-only gathers reach 92.29% against
hypergraph's 90.97%, with **27% fewer parameters** at matched attention FLOPs,
winning on all 8 paired seeds. Hypergraph's distinguishing feature -- one logit
tensor normalized three different ways -- is not what is buying the gain; the
gain is in the count. This is the **second** time: the task-3 role-conditioning
pilot found a tie, and it was reasonable then to blame saturation. This run is
unsaturated and the control wins outright. Treat the hypothesis as refuted.

**3. Cubic attention is the wrong tool for Match3.** A 2-layer standard
transformer with *fewer* parameters than the 1-layer hypergraph arm reaches
95.07% against 90.97%, and a 6-layer one solves the task at 99.46%. The
one-layer lower bound the paper proves is real, but brittle: it falls to one
extra cheap layer, not to a cubic mechanism. Match3 needs pair-sums computed
and then matched, and depth 2 supplies exactly that.

Note the last claim is about **wall-clock**, not FLOPs. Analytic attention
FLOPs make `standard` 6L look 14x cheaper than `hg`, but per *step* it is the
slowest arm in the table -- at N=35 the cubic arms are memory- and launch-bound
rather than FLOP-bound, so FLOPs badly overstate their real cost. The
conclusion survives on the honest axis anyway: 34.4 s to 90% versus 177.7 s,
because depth needs 10x fewer steps.

## Limitations

- The decisive control for claim 2 exists only in Tier 2. The parity harness
  fixes `d_model=128` across embedding, FFN and classifier, so a 3-ensemble
  there carries 263k attention parameters against hypergraph's 115k -- a 2.3x
  mismatch, and an unmatched control is worse than none.
- Tier 1's hypergraph arms carry +22% parameters over the paper's, from `Wo`
  and QuickGELU. Reported, not tuned away.
- The paper's 50k sequences are ~5k distinct plus label-preserving
  permutations, so effective diversity is far below the headline count. That is
  their protocol, inherited here so the comparison stays valid.
- Tier 2 runs 40 epochs, chosen from a probe rather than tuned per arm. Arms
  that never reach 90% might with a much longer budget.
- The CUDA kernel is excluded from both tiers by design (bf16 would confound a
  mechanism comparison against fp32/fp64 arms) and still needs its own
  wall-clock pass for the blog.
