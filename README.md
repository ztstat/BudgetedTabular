# BudgetedTabular: Feedback-Guided Synthetic Data Generation

## Overview

When a dataset needs equal numbers of reviews from each group, the group with the fewest accepted reviews limits the size of the dataset. BudgetedTabular tracks how many reviews pass screening in each group and shifts the next batch of requests toward the largest shortfalls.

We fine-tuned three 7B instruction models and a 0.5B baseline with BF16 LoRA on a single NVIDIA L40S. With 160 online requests per run, feedback-guided allocation increased mean balanced review yield by **6.9%–15.8%** over calibrated static allocation across the three 7B models.

## Fixed-budget review generation

Each run generates five batches of 32 three-star reviews. We report counts in the order Dresses/No, Dresses/Yes, Tops/No and Tops/Yes, where No and Yes indicate whether the reviewer recommends the product. **Q@160** is four times the smallest accepted group count after 160 requests.

**Uniform allocation (DU)** requests eight reviews per group in every batch. **Calibrated static allocation (DS)** plans requests using only the pass rates observed during calibration. **Feedback allocation (DF)** updates those rates after screening each batch and uses the observed shortfalls to allocate the next 32 requests.

| Model | Fine-tuning | DU | DS | DF | DF − DS | Peak VRAM (GiB) | Update time (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5 7B | BF16 LoRA | 76.0 | 77.3 | 82.7 | +5.3 (+6.9%) | 19.9 | 44.1 |
| Mistral 7B v0.3 | BF16 LoRA | 74.7 | 77.3 | 86.7 | +9.3 (+12.1%) | 19.2 | 48.5 |
| OLMo 2 7B | BF16 LoRA | 78.7 | 76.0 | 88.0 | +12.0 (+15.8%) | 19.7 | 47.3 |
| Qwen2.5 0.5B | BF16 LoRA | 69.3 | 54.7 | 80.0 | +25.3 (+46.3%) | 3.2 | 28.9 |

![Mean Q@160 and three paired decoding runs for each model and allocation policy](results/balanced.png)

**How feedback changes a batch.** With Qwen2.5 7B and seed 41101, DS and DF both accepted `(1, 6, 6, 6)` in the first batch. DS requested `(8, 8, 7, 9)` in the next batch, while DF shifted requests toward Dresses/No with `(17, 5, 4, 6)`. Both accepted 86 reviews in total, but DF raised the smallest group count from 17 to 19, increasing balanced yield from **68 to 76**.

**Across the three 7B models**, each policy made 1,440 online requests over nine paired runs. DF beat DS in seven runs, tied in one and lost in one (Qwen2.5 7B, seed 41121, 84 to 80). DS and DF accepted 818 and 826 reviews in total, respectively. Summing the nine per-run Q@160 values gives **692 balanced reviews for DS and 772 for DF**.

The table averages Q@160 over three paired decoding seeds that share one adapter per model. Differences and percentages use unrounded means. On Qwen2.5 0.5B, DS underperformed DU, making the relative gain over DS particularly sensitive to the choice of baseline.

DS and DF shared 128 additional calibration requests per model. DU required none. These results measure balanced yield at a fixed online budget. Equal-cost performance, semantic quality and downstream utility require separate evaluation. A single fit per model cannot isolate the effect of model size.

[Per-seed counts](results/trajectories.csv) · [Timing](results/summary.md) · [CPU replay](#rebuild-the-review-results) · [Run one model](EXPERIMENTS.md#run-one-model)

## Research Contributions

[REAL-Syn](https://github.com/ztstat/REAL-Syn) studies which synthetic observations to accept for downstream estimation. BudgetedTabular extends **marginal data valuation** to a decision made before the next sample exists. We estimate the value of each generation condition under uncertainty and update it as the sample grows.

The objective determines which conditions matter. For reviews, we aim to balance accepted counts. For synthetic session tables, we aim to recover a regression model fitted to real sessions.

## Method

### Experiment 1 — Feedback-guided review generation

We split the data by product and sampled 2,048 reviews, including 675 three-star examples. We fine-tuned each model once with rank-8 LoRA, using the same training order and 256 optimizer updates. Peak VRAM measures peak allocated GPU memory during training. Update time excludes model loading, checkpoint I/O and generation.

The [decoder](budgeted/reviews/portfolio/native.py) fixes the requested department, rating and recommendation, constrains class and age, then samples a title and body. A shared [screen](budgeted/reviews/screen.py) checks length, repetition, training overlap, duplicates and agreement with the recommendation label.

For feedback allocation, the [allocator](budgeted/allocation.py) assigns one request at a time to the group with the fewest projected passes. It adds the expected passes from requests already planned for that batch to the number actually accepted so far. All 32 requests are fixed before the next screening step.

### Experiment 2 — Downstream model recovery from synthetic tables

A [conditional GRU](budgeted/tables/model.py) samples 13 session fields given a five-part request. Under a fixed draw budget, we seek a weighted synthetic table that recovers the ridge regression model fitted to real sessions.

#### Problem A — Optimal Weighting of Generated Samples

Which weights $w$ on the generated rows $S$ best recover the real-data fit $\hat{\theta}_R$? Let $g_i$ be the penalized loss gradient for row $i$ at $\hat{\theta}_R$ and $H_R$ the penalized Hessian on the real training set. We [minimize the weighted gradient mismatch](budgeted/tables/geometry.py)

$$
D(S) = \min_{w_i \ge 0,\ \sum_i w_i = 1}
\left(\sum_i w_i g_i\right)^\top H_R^{-1}
\left(\sum_i w_i g_i\right).
$$

When $D(S)=0$, the weighted ridge gradient vanishes at $\hat{\theta}_R$, so strict convexity gives exact recovery. For positive $D(S)$, the mismatch is a proxy for recovery. We measure predictive performance separately by held-out MSE.

#### Problem B — Adaptive Generation of Future Samples

Given the optimal weights from Problem A, how should we choose sampling probabilities $\pi$ over conditions to favor draws with high expected marginal value? For a known candidate $z$, full reweighting improves the objective by $\Delta(z;S)=D(S)-D(S\cup\lbrace z\rbrace)$.

Write $H_R^{-1}=LL^\top$. Let $v=L^\top\sum_i w_i^* g_i$ be the current residual and $u=L^\top g(z)$ the candidate's transformed gradient. A cheaper [surrogate](budgeted/tables/policy.py) preserves the relative weights of existing rows and optimizes only the new row's temporary weight $\alpha$.

$$
\mathrm{Gain}(u;v) = \lVert v\rVert^2 -
\min_{0\le\alpha\le 1}\lVert(1-\alpha)v+\alpha u\rVert^2.
$$

For a known candidate, $0\le\mathrm{Gain}(u;v)\le\Delta(z;S)$. Setting $\alpha=0$ preserves the current objective, and full reweighting includes every point on this segment.

Before generation, we approximate each condition's expected gain by the mean gain of its 32 nearest real training rows. Every four draws, the [policy](EXPERIMENTS.md#conditional-value-and-sampling) weights each condition's empirical frequency by the fourth power of its estimated gain, then mixes in 10% exploration from the empirical distribution. This feedback rule has no guarantee of global optimality.

**Connection to REAL-Syn.** Both methods use the target model's statistical structure to turn data values into probabilities. REAL-Syn derives its acceptance rule from a covariance-based risk surrogate. Each candidate's value combines a density ratio with a score norm defined by the inverse score covariance $V_p^{-1}$. For model recovery, the inverse penalized Hessian $H_R^{-1}$ scales the aggregate gradient mismatch. We estimate the surrogate gain conditional on each request to set its sampling probability.

## Installation

The project requires Python 3.11 or later. Run the commands below from the repository root in a fresh virtual environment.

The [fixed-budget runs](EXPERIMENTS.md#run-one-model) used Python 3.12.4, PyTorch 2.8.0+cu128 and CUDA 12.8 on one NVIDIA L40S. The [earlier time-budget runs](EXPERIMENTS.md#inputs-and-training) used Python 3.13.7 on an RTX 4060 Laptop GPU.

```bash
python -m pip install .
python -m budgeted verify
python -m unittest discover -s tests -v
```

Verification uses the [recorded counts and scores](budgeted/data) offline. Model tests skip until the corresponding dependencies are installed.

### Rebuild the review results

Use the saved [batch counts](results/batches) to reproduce the fixed-budget summary, per-run table and figure on CPU. Choose a new output directory to preserve the recorded results.

```bash
python -m pip install matplotlib==3.11.0
python -B -m budgeted.reviews.portfolio.report --batches results/batches --out ../replay
```

## Data preparation

For a new fixed-budget run, follow the [single-model instructions](EXPERIMENTS.md#run-one-model) for the review data and pinned model snapshots.

For the archived experiments, the commands below fetch the [UCI Online Shoppers dataset](https://doi.org/10.24432/C5F88Q) or [Women's E-Commerce Clothing Reviews](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews) with Qwen2.5 0.5B. Run only the command you need. Omit `--download` to check local files against the pinned SHA-256 digests.

```bash
python -m budgeted.inputs tables --download
python -m budgeted.inputs reviews --download
```

## Experiments

For review generation on a BF16-capable CUDA device, see the [fixed-budget protocol](EXPERIMENTS.md#fixed-budget-reviews) and the [archived time-budget study](EXPERIMENTS.md#review-generation). For the GRU, train on CPU and compare all eight blocks with the recorded trials.

```bash
python -m pip install ".[tables]"
python -m budgeted.tables.run --uci inputs/shoppers.zip --out runs/uci
python -m budgeted.tables.compare runs/uci
```

For a small CPU test without external data, run `python -m budgeted.tables.run --out runs/toy`. Run the test command again after installing model dependencies.

## Archived results

| Experiment | Budget | Control | Feedback | Relative change |
|---|---|---:|---:|---:|
| Log-duration MSE | 40 candidate rows | 0.90382 | 0.82530 | −8.69% |

**Reviews.** The [earlier time-budget study](EXPERIMENTS.md#allocation-and-evaluation) used three fits of Qwen2.5 0.5B and a 17.5 s deadline after calibration. Charging the entire pilot to a single run reversed the advantage over uniform allocation. Higher yield did not improve held-out recommendation macro F1.

**Sessions.** The control uses swapped requests. MSE measures prediction error on real held-out log durations, averaged over 100 trials within each of eight blocks. A simpler linear policy reached 0.82721. In a [separate timing experiment](EXPERIMENTS.md#weighted-session-tables), a larger batch of fixed requests ran faster and achieved lower error.

## References

- Hu et al. [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685).
- Qwen Team. [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115).
- Cho et al. [Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation](https://arxiv.org/abs/1406.1078).
- Tian et al. [Risk-guided Estimation-aware Acceptance for Learning with Synthetic Data](https://neurips.cc/virtual/2026/loc/sydney/poster/151392) (REAL-Syn). NeurIPS 2026.
