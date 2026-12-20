# BudgetedTabular: Feedback-Guided Synthetic Data Generation

## Overview

How should a generator choose its next batch given the rows it has already produced? We study product reviews under a time limit and weighted session tables under a fixed number of draws.

[REAL-Syn](https://github.com/ztstat/REAL-Syn) studies which synthetic observations to accept for downstream estimation. BudgetedTabular extends this idea to the generation process, using feedback from previously generated samples to guide what to generate next under a fixed budget.

## Method

**Product reviews.** We fine-tune [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) with rank-8 LoRA on 2,048 reviews. For three-star reviews, the decoder constrains category and age, then samples a title and body. A [screen](budgeted/reviews/screen.py) checks repetition, overlap, duplicates and agreement with the recommendation label. The [allocator](budgeted/allocation.py) uses the counts that passed to choose the next 32 requests.

**Shopping sessions.** A [conditional GRU](budgeted/tables/model.py) samples 13 fields given a five-part request. After every four draws, [feedback](budgeted/tables/policy.py) favors requests expected to improve a weighted approximation to a ridge regression fit. The swapped control exchanges request sequences between paired runs. Each run retains its own sampling noise and uses the same [final weighting rule](budgeted/tables/geometry.py).

## Installation

Use Python 3.11 or later. The model dependencies were tested with Python 3.13.7. Run these commands from the repository root in a fresh virtual environment.

```bash
python -m pip install .
python -m budgeted verify
python -m unittest discover -s tests -v
```

Verification uses the [recorded counts and scores](budgeted/data) offline. Model tests skip until the corresponding dependencies are installed.

## Data preparation

Fresh runs use the [UCI Online Shoppers dataset](https://doi.org/10.24432/C5F88Q) or [Women's E-Commerce Clothing Reviews](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews) and Qwen. Download only the inputs for the experiment of interest. Omit `--download` to check local files against the pinned SHA-256 digests.

```bash
python -m budgeted.inputs tables --download
python -m budgeted.inputs reviews --download
```

## Experiments

For Qwen, follow the [LoRA training and generation protocol](EXPERIMENTS.md#review-generation) on a BF16-capable CUDA device. For the GRU, train on CPU and compare all eight blocks with the recorded trials.

```bash
python -m pip install ".[tables]"
python -m budgeted.tables.run --uci inputs/shoppers.zip --out runs/uci
python -m budgeted.tables.compare runs/uci
```

For a small CPU test without external data, run `python -m budgeted.tables.run --out runs/toy`. Run the test command again after installing model dependencies.

## Results

| Experiment | Budget | Control | Feedback | Relative change |
|---|---|---:|---:|---:|
| Balanced reviews | 17.5 s after calibration | 97.3 | 122.7 | +26.0% |
| Log-duration MSE | 40 candidate rows | 0.90382 | 0.82530 | −8.69% |

**Reviews.** Yield is four times the smallest accepted count across the four department and recommendation groups. Only complete batches finishing by the deadline count. We average yield over nine paired runs before computing the change relative to calibrated static allocation. Charging the full pilot time to one job reverses the advantage over uniform allocation (58.2 vs. 99.1 rows). Higher yield did not improve held-out recommendation macro F1.

**Sessions.** The control uses swapped requests. MSE measures prediction error on real held-out log durations, averaged over 100 trials within each of eight blocks. A simpler linear policy reached 0.82721. In a [separate timing experiment](EXPERIMENTS.md#weighted-session-tables), a larger batch of fixed requests ran faster and achieved lower error.

## References

- Hu et al. [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685).
- Qwen Team. [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115).
- Cho et al. [Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation](https://arxiv.org/abs/1406.1078).
- Tian et al. [Risk-guided Estimation-aware Acceptance for Learning with Synthetic Data](https://neurips.cc/virtual/2026/loc/sydney/poster/151392) (REAL-Syn). NeurIPS 2026.
