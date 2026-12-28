# BudgetedTabular: Feedback-Guided Synthetic Data Generation

## Overview

How should a generator choose its next batch given the rows it has already produced? For product reviews, we limit either the number of requests or the generation time. For weighted session tables, we fix the number of draws.

[REAL-Syn](https://github.com/ztstat/REAL-Syn) studies which synthetic observations to accept for downstream estimation. BudgetedTabular extends this idea to the generation process, using feedback from previously generated samples to guide what to generate next under a fixed budget.

## Research Contributions

We generalize the research question in REAL-Syn by extending **marginal data valuation** from observed candidates to online generation decisions under uncertainty. An acceptance rule can inspect a candidate. A generation policy must choose a condition before it sees the random outcome.

Marginal value is state-dependent. A request that fills a group deficit or corrects a model mismatch may add little once that gap closes. We use feedback from each batch to allocate a finite budget sequentially.

## Method

### Experiment 1 — Feedback-guided review generation

We fine-tune [four instruction models](budgeted/reviews/portfolio/sources.py) with rank-8 LoRA in BF16 on the same 2,048 reviews. For three-star reviews, the [decoder](budgeted/reviews/portfolio/native.py) constrains category and age, then samples a title and body. A [screen](budgeted/reviews/screen.py) checks repetition, overlap, duplicates and agreement with the recommendation label.

The [allocator](budgeted/allocation.py) uses pilot and online screening results to update pass rates for four groups defined by department and recommendation. To balance accepted counts, it assigns each of the next 32 requests to the group with the fewest projected passes.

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

Use Python 3.11 or later. The fixed-budget review runs used Python 3.12.4 and the time-limited runs used Python 3.13.7. Run these commands from the repository root in a fresh virtual environment.

```bash
python -m pip install .
python -m budgeted verify
python -m unittest discover -s tests -v
```

Verification uses the [recorded counts and scores](budgeted/data) offline. Model tests skip until the corresponding dependencies are installed.

## Data preparation

For the four-model comparison, follow the [data and model setup instructions](EXPERIMENTS.md#run-one-model). For the original experiments, `tables` downloads the [UCI Online Shoppers dataset](https://doi.org/10.24432/C5F88Q) and `reviews` downloads [Women's E-Commerce Clothing Reviews](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews) and Qwen2.5 0.5B. Omit `--download` to check local files against the pinned SHA-256 digests.

```bash
python -m budgeted.inputs tables --download
python -m budgeted.inputs reviews --download
```

## Experiments

For review generation on a BF16-capable CUDA device, follow the [fixed-budget](EXPERIMENTS.md#fixed-budget-reviews) or [time-limited](EXPERIMENTS.md#review-generation) protocol. For the GRU, train on CPU and compare all eight blocks with the recorded trials.

```bash
python -m pip install ".[tables]"
python -m budgeted.tables.run --uci inputs/shoppers.zip --out runs/uci
python -m budgeted.tables.compare runs/uci
```

For a small CPU test without external data, run `python -m budgeted.tables.run --out runs/toy`. Run the test command again after installing model dependencies.

<a name="rebuild-the-review-results"></a>

The following commands reproduce the fixed-budget review results on CPU from the [recorded batch counts](results/batches). Use a new output directory.

```bash
python -m pip install matplotlib==3.11.0
python -B -m budgeted.reviews.portfolio.report --batches results/batches --out ../replay
```

## Results

| Experiment | Budget | Control | Feedback | Relative change |
|---|---|---:|---:|---:|
| Reviews (Qwen2.5 7B) | 160 requests | 77.3 | 82.7 | +6.9% |
| Reviews (Mistral 7B v0.3) | 160 requests | 77.3 | 86.7 | +12.1% |
| Reviews (OLMo 2 7B) | 160 requests | 76.0 | 88.0 | +15.8% |
| Reviews (Qwen2.5 0.5B) | 160 requests | 54.7 | 80.0 | +46.3% |
| Reviews (Qwen2.5 0.5B) | 17.5 s after calibration | 97.3 | 122.7 | +26.0% |
| Log-duration MSE | 40 candidate rows | 0.90382 | 0.82530 | −8.69% |

**Reviews.** Yield is four times the smallest accepted count across the four department and recommendation groups. We compare feedback (DF) with calibrated static allocation (DS) using unrounded mean yields.

Across the three 7B models, feedback increased mean balanced yield after 160 online requests (Q@160) by 6.9%–15.8%. We used one fit and [three paired decoding seeds](results/trajectories.csv) per model. DS and DF shared 128 additional calibration requests per model. On Qwen2.5 0.5B, DS underperformed [uniform allocation](results/summary.md) (54.7 vs. 69.3).

In the [17.5 s experiment](EXPERIMENTS.md#allocation-and-evaluation), only complete batches count. We averaged nine paired runs across three fits. Charging the full pilot time to one job reverses the advantage over uniform allocation (58.2 vs. 99.1 rows). Higher yield did not improve held-out recommendation macro F1.

**Sessions.** The control uses swapped requests. MSE measures prediction error on real held-out log durations, averaged over 100 trials within each of eight blocks. A simpler linear policy reached 0.82721. In a [separate timing experiment](EXPERIMENTS.md#weighted-session-tables), a larger batch of fixed requests ran faster and achieved lower error.

## References

- Hu et al. [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685).
- Qwen Team. [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115).
- Cho et al. [Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation](https://arxiv.org/abs/1406.1078).
- Tian et al. [Risk-guided Estimation-aware Acceptance for Learning with Synthetic Data](https://neurips.cc/virtual/2026/loc/sydney/poster/151392) (REAL-Syn). NeurIPS 2026.
