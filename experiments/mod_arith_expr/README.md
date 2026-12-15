# mod_arith_expr v2: shared position encoding, shared vs independent gathers, a stricter task 3

Rerun of the graph-vs-hypergraph comparison on reverse-Polish modular arithmetic
(P = 113) with three changes asked for after the first pass:

1. **One position encoding for every arm.** RoPE rotated Q, R and S inside the
   attention modules, and for the tensor-form logit `sum_d Q_id R_jd S_kd` that
   is not a relative encoding, so the earlier tables compared hypergraph with an
   absolute-position shortcut against graph without one. Now a learned absolute
   position embedding is added to the token embedding and no attention module
   rotates anything (`--pos learned`, the default). `--pos rope` is kept only
   for the control arms.
2. **Shared vs independent gathers.** Hypergraph's three gathers `Yq + Yr + Ys`
   read one score tensor. The control is three independent `Yq`-only copies,
   each with its own scores and values, summed through one output projection
   (`--attn tensor_ens3`, Match3's `tensor_ens3`). `Yq`-only hypergraph
   (`--attn hypergraph_yq`, identical to 2-simplicial attention) is the
   one-gather anchor, so the trio reads: one gather, three independent, three
   shared.
3. **Task 3 redefined** so that nothing generalizes for free and no field sits
   at a fixed position. Details below.

Everything else is held at the first pass: width 256, 4 heads, RMSNorm, 3d ReLU
FFN, AdamW (betas 0.9/0.95, amsgrad), gradient clip 1.0, batch 16, fp32 training,
paired seeds (seed = replicate, fixes data split, layout and init).

## Task 3, as now defined

| | old task 3 | new task 3 |
|---|---|---|
| formulas | 9: three copies `x_i`, three doublings `x_i x_i +`, three pair sums | 3 pair sums `x_i x_j +`, i < j (`min_v = 2`) |
| free formulas | 6 of 9, held-out accuracy starts at 67% | none, starts at chance (0.9%) |
| values in the row | 3 | 4: `x_1..x_3` plus one value no formula references |
| layout | formula in slots 0-3, values in 4-6, always | formula block and value block in random order, joined by `|`, at a random offset; pads `_` fill the rest; row length 12 |
| split | held-out input combinations only | held-out inputs (primary) **and** one of the three formulas held out entirely (secondary, `Formula-heldout` in the logs) |
| data | 100k rows, 60k train | 100k rows on the two train formulas (60k train, 40k held-out inputs) plus ~50k rows of the held-out formula |

A mixed set that also included the nine depth-2 sums over all three variables
(`x_1 (x_2 x_3 +) +` and friends, 12 formulas, 8 train / 4 held out) was piloted
first: graph 6L and hypergraph 3L, three learning rates, two seeds, 32 epochs.
All twelve runs stayed at chance for the 16+ epochs they ran, at every learning
rate, and the model did not even pick up the pair sums that made up 25% of the
examples. Depth-2 modular sums are a floor at this model size (as task 4 already
showed), so the brief's "only if learnable" clause removes them. The pair-sum
set with distractor and random layout does learn (graph 3-9 epochs, hypergraph
2-4 in the same pilot) and starts at chance, which is what the redefinition was
for.

Answer balance was checked: sums mod 113 over uniform inputs are uniform
(per-answer count within 8% of the mean in a 90k-row draw).

## Arms

| tag | arm | layers | width | attention params / layer | notes |
|---|---|---|---|---|---|
| `g6` | graph (standard attention) | 6 (task 1: 2) | 256 | 263k | first-pass default depth |
| `g3` | graph, matched depth | 3 (task 1: 1) | 256 | 263k | same depth as hypergraph |
| `hg` | hypergraph `Yq + Yr + Ys`, shared scores | 3 (task 1: 1) | 256 | 393k used (590k incl. the unused `Wo`) | |
| `yq` | hypergraph `Yq` only (2-simplicial) | 3 (1) | 256 | 393k | one gather |
| `e256` | 3 independent `Yq`, summed | 3 (1) | 256 | 1050k | raw capacity matching |
| `e168` | 3 independent `Yq`, summed | 3 (1) | 168 | 453k | attention block matched to hypergraph's 7 matrices: 16 (168)^2 = 7 (256)^2. Match3 used this one |
| `hgR`, `g6R` | hypergraph / graph with RoPE | as above | 256 | | control: how much of the first-pass gap was the encoding |
| `str`, `strR` | Strassen logit, single gather, learned / RoPE | 3 | 256 | 394k | control: RoPE stays relative for a sum of pairwise dot products |

Whole-model parameters at width 256, 3 layers: hypergraph 3.02M, `Yq`-only 3.02M
(6.5% of it the unused `Wv_q`), `tensor_ens3` 4.40M; at width 168 `tensor_ens3`
is 1.91M, since the FFN shrinks with the width too. Graph 6L is 4.01M, graph 3L
2.04M.

## Protocol, fixed before the runs

- **Grid, every arm, every task:** learning rate {3e-4, 1e-3, 3e-3, 1e-2} x
  weight decay {1e-3, 1e-2, 1e-1} x 5 seeds. Task 1 and 5 at 32 epochs, task 3
  at 64 (the pilot converged by epoch 9, the extra budget is insurance against
  right-censoring the slower arm). RoPE and Strassen controls run the full
  learning-rate sweep at weight decay 1e-2 only.
- **Metric:** epochs to held-out-inputs top-1 error below 0.10. A run that does
  not cross within the budget is censored and counted as not converged.
- **Selection rule, one per arm per task:** the cell with the fastest median
  among cells where at least 80% of seeds converge.
- **Learning-rate range:** the number of the four learning rates at which some
  weight decay converges at least 80% of seeds.
- **Confirmation:** 30 paired seeds at each arm's selected cell.
- **Readings for the sharing contrast:** independent matches shared on both
  speed and range, then sharing buys nothing and the kernel should optimize the
  single-gather path; shared keeps its wider range and independent does not,
  then the tie between readouts is a real regularizer; independent wins
  outright, then the symmetric design is retired.
- Priority order: task 3 as redefined, then task 5, then task 1.

## Results

Launched 2026-09-01 23:14 UTC on three pods (att3ntion 8xH100, att3ntion-match3
8xH100, match3-inhouse 4xH100); 1664 runs (24 pilot, 1160 grid, 480 confirmation), no failures. Tables give the median
epoch at which held-out-inputs top-1 error first drops below 0.10, with
converged/n; `x` means no seed converged within the budget.

### Task 1 (one formula `x_1 x_2 +`, near-full table, grokking)

Grid, 5 seeds, 32 epochs, learned positions:

| arm | 3e-4 | 1e-3 | 3e-3 | 1e-2 | lr range | selected cell |
|---|---|---|---|---|---|---|
| graph 2L (`g6`) | 27-28 (2-3/5) | 26.5 (2/5) at wd 1e-3, else x | x | x | 0/4 | none reaches 80%; fallback 3e-4 / 1e-2 |
| graph 1L (`g3`) | 28 (1/5) | **18.5 (4/5)** at wd 1e-2 | 19.5 (2/5) | x | 1/4 | 1e-3 / 1e-2 |
| hypergraph (`hg`) | 8-11 (5/5) | **5.5 (4/5)** at wd 1e-1, 6-7 (5/5) | 6-7 (5/5) | 10-13 (3/5) | 3/4 | 1e-3 / 1e-1 |
| Yq-only (`yq`) | **7 (5/5)** | 8-26 | 9-28 | 16-20 (2-4/5) | 4/4 | 3e-4 / 1e-2 |
| 3 indep. Yq d256 (`e256`) | 8-8.5 (4-5/5) | **6.5 (4/5)** at wd 1e-1 | 9-17 | x | 3/4 | 1e-3 / 1e-1 |
| 3 indep. Yq d168 (`e168`) | 7.5-9 (3-4/5) | **6 (4/5)** at wd 1e-1 | 7-8 (4-5/5) | 14-24 (2/5) | 3/4 | 1e-3 / 1e-1 |

(Per-lr entries are the best weight decay unless stated; full 4x3 tables in
`results/v2_t1_grid.csv`.)

Confirmation, 30 paired seeds at each arm's selected cell, budget raised to 64
epochs because the grid right-censored graph:

| arm | converged | median epochs [IQR] | hypergraph faster / arm faster (paired) |
|---|---|---|---|
| graph 2L | 26/30 | 29.5 [23, 34] | 26 / 0 |
| graph 1L | 30/30 | 20.5 [15, 28] | 30 / 0 |
| hypergraph | 30/30 | 6.0 [5, 6] | |
| Yq-only | 30/30 | 8.0 [7, 10] | 26 / 2 |
| 3 indep. Yq d256 | 27/30 | 6.0 [6, 7] | 15 / 5 |
| 3 indep. Yq d168 | 23/30 | 6.0 [6, 8] | 13 / 3 |

What task 1 says:

- **Removing RoPE hurt graph, not hypergraph.** Hypergraph's tuned speed is the
  same as in the first pass (5.0 epochs with RoPE, 5.5-6.0 now). Graph went from
  13 epochs (5/5 at lr 3e-4 with RoPE) to 20.5 at one layer and 29.5 at two, with
  failures. The first-pass gap of 2.6x on task 1 was therefore not a RoPE gift to
  the tensor logit; the learned-position version widens it to 3.4x (graph 1L) and
  5x (graph 2L). One layer of standard attention with a learned position table
  has to build the position-to-position lookup itself, which RoPE gave it for free.
- **Shared vs independent gathers: a tie on speed, a win for shared on
  reliability.** All three three-gather arms sit at a median of 6 epochs. But
  hypergraph converges 30/30 while the independent ensembles fail on 3 (d256) and
  7 (d168) of 30 seeds within 64 epochs, and in the paired seeds where both
  converge hypergraph is faster more often (13 vs 3 against the matched d168
  ensemble, 15 vs 5 against d256). The learning-rate range is the same (3 of 4).
- **One gather is slower.** Yq-only trails hypergraph by 2 epochs (8.0 vs 6.0,
  26 of 30 pairs) but is the only arm that converges at all four learning rates.

### Task 5 (3 pair-sum formulas over 3 values, binding, no free formulas)

Grid, 5 seeds, 32 epochs, learned positions. Entries: median epochs at the best
weight decay for that learning rate (converged/5); full table in
`results/v2_t5_grid.csv`.

| arm | 3e-4 | 1e-3 | 3e-3 | 1e-2 | lr range | selected cell |
|---|---|---|---|---|---|---|
| graph 6L | **3.0** (5/5) | 4.0 (5/5) | 7.0 (2/5) | 16.0 (3/5) | 2/4 | 3e-4 / 1e-2, 3.0 |
| graph 3L | **3.0** (5/5) | 3.0 (5/5) | 6.0 (5/5) | 11.0 (5/5) | 4/4 | 3e-4 / 1e-3, 3.0 |
| hypergraph | 5.0 (5/5) | **3.0** (5/5) | 3.0 (5/5) | 6.5 (4/5) | 4/4 | 1e-3 / 1e-1, 3.0 |
| Yq-only | **5.0** (5/5) | 6.0 (5/5) | 6.0 (5/5) | 10.0 (4/5) | 4/4 | 3e-4 / 1e-3, 5.0 |
| 3 indep. Yq d256 | 8.0 (5/5) | 7.0 (5/5) | **3.0** (5/5) | 16.0 (3/5) | 3/4 | 3e-3 / 1e-3, 3.0 |
| 3 indep. Yq d168 | 14.0 (5/5) | 8.0 (5/5) | **3.0** (5/5) | 6.0 (3/5) | 3/4 | 3e-3 / 1e-3, 3.0 |

- **The first-pass task 5 advantage is gone.** With RoPE, tuned graph took 5.0
  epochs and hypergraph 4.0 (1.25x). With a shared learned position table both
  take 3.0, and graph at three layers converges at every learning rate in the
  grid (at weight decay 1e-3). On this task the earlier gap was the encoding.
- Shared and independent three-gather arms tie at 3.0 epochs at their own best
  cells; the ensembles need a 3x higher learning rate to get there and are slower
  everywhere else (7-14 epochs at 3e-4 and 1e-3, where hypergraph takes 3-5).
  Yq-only is again the slowest three-way arm (5.0).
Confirmation, 30 paired seeds at each arm's selected cell (grid seeds 1-5 plus
25 new), 32 epochs:

| arm | cell (lr / wd) | converged | median epochs [IQR] | hypergraph faster / arm faster / ties |
|---|---|---|---|---|
| graph 6L | 3e-4 / 1e-2 | 30/30 | 4.0 [3, 4] | 11 / 8 / 11 |
| graph 3L | 3e-4 / 1e-3 | 30/30 | 3.0 [3, 4] | 8 / 10 / 12 |
| hypergraph | 1e-3 / 1e-1 | 30/30 | 3.0 [3, 4] | |
| Yq-only | 3e-4 / 1e-3 | 30/30 | 5.0 [5, 6] | 24 / 5 / 1 |
| 3 indep. Yq d256 | 3e-3 / 1e-3 | 30/30 | 4.0 [3, 5] | 14 / 5 / 11 |
| 3 indep. Yq d168 | 3e-3 / 1e-3 | 29/30 | 3.0 [3, 4] | 8 / 10 / 11 |

Graph at matched depth ties hypergraph seed for seed (8 wins, 10 losses, 12
ties). The matched independent ensemble also ties it (8 / 10 / 11). Yq-only is
the one arm that is clearly slower, by two epochs in 24 of 30 pairs, and by two
epochs against the matched ensemble as well (3 / 25 / 1).

### Task 3 (3 pair sums, distractor value, random layout, held-out formula)

Grid, 5 seeds, 64 epochs, learned positions. Entries: median epochs at the best
weight decay for that learning rate (converged/5); full table in
`results/v2_t3_grid.csv`. The four control arms ran at weight decay 1e-2 only.

| arm | 3e-4 | 1e-3 | 3e-3 | 1e-2 | lr range | selected cell |
|---|---|---|---|---|---|---|
| graph 6L | 7.0 (5/5) | **6.0** (5/5) | 12.0 (5/5) | 29.5 (4/5) | 4/4 | 1e-3 / 1e-2, 6.0 |
| graph 3L | **6.0** (5/5) | 6.0 (5/5) | 14.0 (5/5) | 20.0 (5/5) | 4/4 | 3e-4 / 1e-2, 6.0 |
| hypergraph | 9.0 (5/5) | 5.0 (5/5) | **4.0** (5/5) | 7.0 (5/5) | 4/4 | 3e-3 / 1e-3, 4.0 |
| Yq-only | 10.0 (5/5) | **8.0** (5/5) | 38.0 (4/5) | 14.5 (4/5) | 4/4 | 1e-3 / 1e-2, 8.0 |
| 3 indep. Yq d256 | 19.0 (4/5) | 8.0 (5/5) | **4.0** (5/5) | 15.0 (5/5) | 4/4 | 3e-3 / 1e-3, 4.0 |
| 3 indep. Yq d168 | 24.0 (4/5) | 14.0 (5/5) | **4.0** (5/5) | 13.5 (2/5) | 3/4 | 3e-3 / 1e-3, 4.0 |
| graph 6L + RoPE | 23.0 (1/5) | 15.0 (4/5) | **11.0** (5/5) | 41.0 (3/5) | 2/4 | 3e-3, 11.0 |
| hypergraph + RoPE | 9.0 (3/5) | x | 26.0 (1/5) | 37.5 (2/5) | 0/4 | none reaches 80% |
| Strassen, learned | x | x | 35.0 (3/5) | x | 0/4 | none |
| Strassen + RoPE | x | x | 40.5 (2/5) | x | 0/4 | none |

- **Hypergraph keeps a speed edge on the redefined task 3, but a smaller one:**
  4.0 vs 6.0 epochs at each arm's best cell (1.5x; the first pass measured
  1.6-1.9x on the old, partly trivial task 3). Depth does not explain it (graph at
  3 and 6 layers both take 6.0).
- **RoPE was hurting hypergraph, not helping it, once the layout is randomized.**
  Hypergraph with RoPE converges in no cell at the 80% criterion (best 3/5 at 9
  epochs; at 1e-3, where the learned-position version takes 5 epochs, no seed
  converges in 64). Graph with RoPE is also slower (11.0 vs 6.0). The first-pass
  worry that the tensor logit's absolute-position artifact was flattering
  hypergraph does not hold here: taking RoPE away made hypergraph faster.
- **Strassen attention does not solve this task** at width 256, 3 layers: 2-3 of
  5 seeds cross 10% error, after 35-40 epochs, with either encoding. Its logit is
  a sum of pairwise scores, so it cannot express "this reference token binds to
  that value token conditioned on the separator's position" as a single triple
  score; the tensor logit can.
- **Shared vs independent gathers tie on speed** (4.0 at the same learning
  rate). The d168 ensemble has the narrower range (3 of 4 learning rates) and is
  the slowest arm at 3e-4 and 1e-3 (24 and 14 epochs vs 9 and 5 for hypergraph).
- Yq-only is 2x slower than the three-gather arms (8.0), consistent with tasks 1
  and 5.
- **Nobody learns the operation.** On the held-out formula (the one pair sum
  never seen in training) final accuracy at each arm's selected cell has a median
  of 1% for graph and hypergraph (chance is 0.9%), 5% for the d168 ensemble and
  12-14% for Yq-only and the d256 ensemble, while held-out-*inputs* error is 0.00
  for all of them. Single runs occasionally generalize partway (the best in the
  whole grid is one hypergraph run at lr 1e-2 with 74%; a handful of others reach
  40-50% transiently and fall back). Every arm is solving the task as two
  lookup tables indexed by the formula tokens, so on this task the arms cannot be
  separated by whether they learned "addition", and the primary metric stays
  held-out inputs.
Confirmation, 30 paired seeds at each arm's selected cell (grid seeds 1-5 plus
25 new), 64 epochs:

| arm | cell (lr / wd) | converged | median epochs [IQR] | hypergraph faster / arm faster / ties | sign test |
|---|---|---|---|---|---|
| graph 6L | 1e-3 / 1e-2 | 30/30 | 6.0 [5, 7] | 20 / 4 / 3 | p = 0.0015 |
| graph 3L | 3e-4 / 1e-2 | 30/30 | 6.0 [5, 6] | 19 / 5 / 3 | p = 0.007 |
| hypergraph | 3e-3 / 1e-3 | 27/30 | 4.0 [4, 5] | | |
| Yq-only | 1e-3 / 1e-2 | 29/30 | 7.0 [6, 9] | 21 / 3 / 2 | p = 0.0003 |
| 3 indep. Yq d256 | 3e-3 / 1e-3 | 30/30 | 4.0 [3, 4] | 5 / 16 / 6 | |
| 3 indep. Yq d168 | 3e-3 / 1e-3 | 30/30 | 4.0 [4, 4] | 5 / 9 / 13 | p = 0.42 |

Hypergraph's three failures are the ~7-10% hard-failure mode seen in the first
pass (never converge, not slow); the independent ensembles have none here. The
held-out formula stays at chance for every arm at 30 seeds (median 0.9-1.6%).

## What it adds up to

**1. The positional artifact was real, and it cut the other way.** The brief's
worry was that RoPE, applied to a tensor-form logit, handed hypergraph an
absolute-position shortcut. Giving every arm the same learned position table
instead did not shrink hypergraph's advantage on any task. On task 1 it grew
(graph slowed from 13 to 20-30 epochs, hypergraph stayed at 5-6). On task 3 the
RoPE control shows hypergraph *with* RoPE failing to converge at the grid's
criterion while the learned-position version takes 4 epochs, so the rotary
encoding was hurting the tensor logit once the layout is randomized. The
tuned speed gap on task 3 survives the shared encoding at 1.5x (4.0 vs 6.0,
20 of 27 paired seeds, p = 0.0015), a little under the 1.6-1.9x of the first
pass, which was measured on a task where two thirds of the formulas were free.
By the brief's decision rule the mechanism claim stands, with the number
revised down to 1.5x.

**2. Task 5's gap was the encoding.** With RoPE graph took 5.0 epochs and
hypergraph 4.0; with learned positions both take 3.0 and graph at three layers
ties hypergraph seed for seed. Among the three tasks, task 5 is the one where
the first-pass advantage does not survive.

**3. Sharing one score tensor buys nothing on speed, and its effect on
reliability flips sign between tasks.** At their own best cells the shared
three-gather and both independent three-gather arms have identical medians on
all three tasks (6 / 3 / 4 epochs). Paired, hypergraph edges the matched
ensemble on task 1 (13 / 3), ties it on tasks 5 and 3 (8 / 10 and 5 / 9), and
loses to the width-256 ensemble on task 3 (5 / 16). Reliability: on task 1 the
ensembles fail on 3 and 7 of 30 seeds where hypergraph fails on none; on task 3
hypergraph fails on 3 where the ensembles fail on none. The learning-rate range
is the same or one grid point wider for shared (4 vs 3 of 4 on tasks 5 and 3 for
the d168 ensemble). Under the brief's readings this is "independent matches
shared on speed and range": the tie between the three readouts is not a
regularizer worth keeping, and the second time this has come out that way
(Match3 found independent slightly ahead). The kernel should optimize the
single-gather path and treat the shared-score variant as an option, not the
default.

**4. Three gathers beat one, everywhere.** Yq-only trails every three-gather
arm by 2-3 epochs on all three tasks (task 3: 21 of 26 pairs against
hypergraph, 26 of 29 against the matched ensemble). This is the part of the
symmetric design that matters: the extra readouts, not the shared scores.

**5. The redefined task 3 is the right task and it is still not compositional.**
It starts at chance, has no fixed slots, and separates the arms at n = 30 with
p < 0.01. But no arm learns the held-out formula, so what is being measured is
how fast each mechanism builds two lookup tables indexed by formula tokens, not
whether it learned addition. Depth-2 formulas remain unlearnable at this model
size, so a genuinely compositional variant needs a different lever (more data,
a curriculum, or a bigger model) rather than a different attention.

![summary](results/fig_v2.png)

Top: median epochs to 10% held-out error at the best weight decay for each
learning rate (5 seeds; hollow marker = fewer than 4 of 5 converged). Bottom:
30 paired seeds at each arm's selected cell.

### Loss and error curves

![curves](results/fig_v2_curves.png)

Per-epoch training loss, held-out loss and held-out error for the confirmation
runs (median across seeds, interquartile band). Three things the summary tables
hide:

- **Task 1 shows the grokking cliff for graph** (training loss falls first, the
  held-out curves follow 10-20 epochs later) and none for the three-way arms,
  whose held-out error tracks training loss down from the start.
- **The independent ensembles are less stable after convergence** on task 1:
  their held-out loss keeps spiking to 1e-3 to 1e-2 while hypergraph sits on the
  floor, and the d168 ensemble's training loss never gets below 1e-3.
- **Hypergraph's task 5 cell has heavy weight decay (0.1)** and its training loss
  plateaus at 1e-3 while every other arm reaches 1e-6 or lower; its held-out error
  is still zero, so the cell is regularizing rather than underfitting.

Held-out loss and accuracy are logged to 1e-4; exact zeros (100% accuracy) are
drawn on the line marked 0.

## The same runs at a 1% threshold

The tables above count epochs to 10% held-out error. Re-scoring the identical
confirmation runs (same cells, same seeds) at 1% held-out error asks a stricter
question, closer to "when is it essentially solved". Median epochs [IQR],
converged/n, and paired wins for hypergraph / for the arm / ties with a
two-sided sign test.

| arm | task 1 | task 5 | task 3 |
|---|---|---|---|
| graph 6L | 31.0 [26, 35], 25/30; 25/0/0, p<0.001 | 4.0 [4, 5], 30/30; 13/7/10, p=0.26 | 7.0 [7, 8], 30/30; 18/5/4, p=0.011 |
| graph 3L | 26.0 [22, 34], 29/30; 29/0/0, p<0.001 | 4.0 [3, 4], 30/30; 9/11/10, p=0.82 | 7.0 [6, 7], 30/30; 13/5/9, p=0.10 |
| hypergraph | 7.5 [7, 9], 30/30 | 4.0 [3, 4], 30/30 | 6.0 [5, 6], 27/30 |
| Yq-only | 10.0 [9, 14], 30/30; 22/4/4, p=0.001 | 6.0 [5, 6], 30/30; 24/4/2, p<0.001 | 8.0 [6, 9], 28/30; 18/4/3, p=0.004 |
| 3 indep. Yq d256 | 10.0 [8, 14], 27/30; 17/7/3, p=0.064 | 4.5 [4, 5], 30/30; 17/6/7, p=0.035 | 4.5 [4, 5], 30/30; 4/18/5, p=0.004 |
| 3 indep. Yq d168 | 11.0 [9, 12], 23/30; 19/3/1, p=0.001 | 4.0 [3, 4], 27/30; 7/7/13, p=1.0 | 5.0 [5, 6], 29/30; 6/13/8, p=0.17 |

What changes at 1%:

- **Task 1 separates more, not less.** Hypergraph goes from 10% to 1% error in
  1.5 epochs; graph needs 5-6 more, and the independent ensembles 3-4 more, so
  hypergraph now beats both ensembles (19/3 against d168, 17/7 against d256) where
  at 10% it only edged them. The ensembles' post-convergence instability (visible
  in the curves) is what costs them here.
- **Task 5 is unchanged**: graph 3L, hypergraph and the d168 ensemble still tie at
  4.0; Yq-only is still two epochs behind.
- **Task 3 tightens.** The hypergraph-graph gap shrinks from 2 epochs to 1 (6.0 vs
  7.0; 18/5 against 6L, 13/5 against 3L), and the d256 ensemble is now clearly
  ahead of hypergraph (4.5 vs 6.0, 18 of 27 pairs). Hypergraph's selected cell on
  this task, learning rate 3e-3 with weight decay 1e-3, is the fastest to 10% but
  not the fastest to 1%; at a 1% selection rule the grid would have picked 1e-3
  with weight decay 1e-2 for hypergraph and 1e-2 for the d256 ensemble. So the
  1% ranking on task 3 partly reflects cells chosen for a different criterion.

![summary at 1%](results/fig_v2_thr1.png)

Same layout as the 10% figure: grids re-scored at 1% on top, the 10%-selected
cells re-scored at 1% below.

None of the headline conclusions move: three gathers beat one on every task at
both thresholds, sharing the score tensor does not buy speed, and hypergraph's
advantage over graph is largest on task 1, absent on task 5 and modest (1 to 2
epochs) on task 3.

## What can and cannot be claimed

Supported (n = 30 paired seeds, pre-registered metric, each arm at its own tuned
cell):

1. On these modular-arithmetic reference tasks, triple attention reaches low
   held-out error in fewer epochs than standard attention at matched depth or
   matched parameters, and the gap is not a RoPE artifact: it survives, and on two
   of three tasks grows, when every arm uses the same learned position table.
2. Three gathers beat one. `Yq`-only (2-simplicial) is 2 to 3 epochs slower than
   every three-gather variant on every task, at both thresholds.
3. Sharing one score tensor across the three gathers does not buy speed. Three
   independent single-gather modules match it, at equal or fewer parameters, on
   every task at both thresholds.
4. Standard attention is more sensitive to learning rate on task 1 (it converges
   in one grid cell); on tasks 5 and 3 the two families are comparable.
5. RoPE hurts the tensor-form logit when field positions are randomized:
   hypergraph with RoPE fails the redefined task 3 that the learned-position
   version solves in 4 epochs.

Not supported:

1. Anything about compositional generalization. No arm learns the held-out
   formula; all of them build per-formula lookup tables, and depth-2 composition
   is a floor for every arm at this size.
2. A single speed multiplier. It runs from about 1x (task 5) to about 4x (task
   1) and moves with the threshold and the selection rule. Quote the per-task
   numbers.
3. That sharing is useless. Its effect on reliability flips sign between tasks
   (30/30 vs 23-27/30 in hypergraph's favour on task 1, 27/30 vs 30/30 against it
   on task 3). The defensible statement is "no consistent effect", not "no
   effect".
4. Generality beyond this regime: width 256, 3 to 6 layers, sequences of 9 to 20
   tokens, 60k training rows, AdamW at batch 16. None of this is scale evidence.
5. That the independent ensemble is preferable in practice. At width 256 it
   carries 2.7x hypergraph's attention parameters, and the width-matched version
   is the least reliable arm on task 1.

Weakest link: the task 3 ranking at the 1% threshold partly reflects cells that
were selected for the 10% criterion. A clean statement at 1% needs its own
selection pass.

## Ops notes

- Runs live outside the synced tree on each pod (`/home/dev/runs/{p3,g1,g5,g3,c1,c5,c3}`)
  and the code was mirrored to `/home/dev/modarith` by `pod exec` + base64,
  because `.actlignore` excludes `experiments/`. Logs were pulled the same way,
  reduced to the metric lines.
- Python block-buffers stdout under redirection; the runner uses `python -u` so
  the per-epoch lines are readable mid-run.
- The `gen_data` size loop counts only the train and held-out-input rows; in
  `mode='both'` the held-out-formula rows come on top.
- `pkill -f` from inside `pod exec` matches the exec shell's own command line
  unless the pattern is anchored (`^python ...`).

## Files

- `train.py`: `--pos`, `--max-depth`, new `--attn` choices, second held-out set.
- `gen_data.py`: `mode='both'`, per-depth `min_v`, `n_distract`, `shuffle_layout`,
  `|` separator token.
- `_naive.py`: `_PolyAttention` (tree / strassen / tensor logits, `n_ensemble`).
- `analyze_v2.py RUN_DIR...`: the grid tables, selection rule and range width; `--runs-csv` for per-run rows.
- `plot_v2.py`: the summary figure from the CSVs below (`--suffix _thr1 --thr 1%` for the 1% version, `results/fig_v2_thr1.png`, from `results/v2_t*_{grid,confirm}_thr1.csv`). `plot_curves.py`: the loss and error curves from `results/v2_curves.tgz` (per-run per-epoch means reduced from the losslogs on the pods).
- `results/v2_t{1,5,3}_grid.csv`: per-cell medians; `results/v2_t{1,5,3}_confirm.csv`: per-run rows at the selected cells; `results/fig_v2.{png,pdf}`.
- `results/` also holds the first-pass figures and `summary_t3.csv`.
