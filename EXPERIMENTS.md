# Experiment protocols

Run commands from the repository root. Choose a new output directory for each independent run. The [data preparation guide](README.md#data-preparation) lists inputs for the archived experiments.

## Fixed-budget reviews

The four instruction-tuned checkpoints are pinned in [sources.py](budgeted/reviews/portfolio/sources.py). OLMo 2 was the prespecified alternative when Llama 3.1 8B weights were unavailable. The substitution preceded scoring. Models use native tokenizers and a common segmented prompt without a chat wrapper. The recommendation is supervised in training and supplied at generation. Legal classes and ages (18–99) are decoded over the model's token sequences. Twelve title slots and 48 body slots do not imply equal word counts or compute across tokenizers.

One BF16 LoRA fit per model uses seed 3911, the same ordered sample of 2,048 rows (675 three-star), rank 8, alpha 16, no dropout, and the query, key, value and output projections. A separate one-step save/reload check precedes fresh initialization. The fit uses 256 AdamW updates of eight rows with the original learning-rate schedule. Training time covers updates and synchronization, excluding setup, checkpoint I/O and warm-up. Peak memory is PyTorch's maximum allocated memory during fitting. In the [timing table](results/summary.md), pilot time covers four calibration batches and online time sums the 45 evaluation batches per model, including allocation, generation and screening. Evaluation reloads and checks the saved adapter before merging.

All policies use Direct requests and the same [screen](budgeted/reviews/screen.py). A frozen Qwen2.5 0.5B tokenizer truncates the real screening texts. Each trajectory starts with empty inventory and its own duplicate set. DS and DF share a single 128-request uniform pilot per model. DU uses no pilot. The pilot and warm-up supply no delivered rows. For each decoding seed (41101, 41111, 41121), the three policies use the same batch random streams, keyed by 100 times the seed plus the zero-based batch index. The allocator sees outcomes only after the entire batch of 32 has been screened. Five batches give one Q@160. Relative change divides the difference of the mean yields by mean DS yield, with NA for a zero denominator. One fit cannot measure variation across training seeds.

### Run one model

The fixed-budget runs used Python 3.12.4, PyTorch 2.8.0+cu128, CUDA 12.8 and a single NVIDIA L40S. Use a BF16-capable GPU with a compatible CUDA build of PyTorch.

Review the applicable model and dataset terms before fetching inputs. The input command also downloads the archived 0.5B base. Skip that command if the verified Parquet file is already at `../inputs/reviews.parquet`. The `--metadata` step supplies the shared screening tokenizer. The next command checks the pinned revision, metadata, shard index and weight digests for Qwen2.5 7B. Training uses local files only.

```bash
python -m pip install ".[reviews]"
python -B -m budgeted.inputs reviews --dir ../inputs --download
python -B -m budgeted.reviews.portfolio.sources q05 --root ../models --metadata
python -B -m budgeted.reviews.portfolio.sources q7 --root ../models
python -B -m budgeted.reviews.portfolio.run q7 --models ../models --data ../inputs/reviews.parquet --out ../runs/q7
```

For another model, replace `q7` in the last two commands with `q05`, `m7` or `olmo`. Keep each fit in a fresh output directory outside the repository. Repeat the same run command after interruption to resume from the most recent saved update or complete trajectory. Resume only from your own trusted checkpoints. For memory-constrained fits, select `--micro 4 --checkpointing` before starting. Gradient accumulation weights each microbatch by supervised token count.

Keep raw output private. After verification, only the aggregate `batches.csv` is needed for replay. Name it after the model key, for example `q7.csv`, in a separate batch folder. Use the [CPU reconstruction command](README.md#rebuild-the-review-results) with that folder as the `--batches` argument and a new directory such as `../replay` for `--out`. The historical experiments below use a different time budget and training replication scheme.

## Review generation

### Inputs and training

The [model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) specifies Apache 2.0. The [original dataset](https://www.kaggle.com/nicapotato/womens-ecommerce-clothing-reviews) and [Parquet mirror](https://huggingface.co/datasets/chibifire/kaggle-womens-ecom-clothing-reviews) list CC0. See [model and dataset revisions](budgeted/data/reviews.json) and [file digests](budgeted/data/sources.json).

The archived 17.5 s review experiment used Python 3.13.7 on an RTX 4060 Laptop GPU. The commands below select the CUDA 12.6 build of PyTorch 2.8.0. Training requires BF16 on CUDA.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install ".[reviews]"
python -m budgeted.reviews.train --data inputs/reviews.parquet --base inputs/qwen --out runs/fit
python -m budgeted.reviews.generate --data inputs/reviews.parquet --base inputs/qwen --fit runs/fit --mode full --deadline 17.5 --out runs/reviews
python -m budgeted.reviews.assess runs/reviews
```

For one fit and two batches, add `--one` to training and replace `--mode full --deadline 17.5` with `--mode sample`. For matched transfer evaluation, add `--save-text` to full generation and supply `--data inputs/reviews.parquet --base inputs/qwen` to assessment. Keep all outputs local. Generated records can reproduce source material.

The [split](budgeted/reviews/records.py) removes duplicate review bodies and separates products. Training, screening, reserved diagnostics, holdout and quarantine contain 6,604, 2,696, 1,617, 2,165 and 3,109 rows. Three-star reviews have six times the sampling weight and account for 675 of 2,048 examples. Each fit updates four attention projections with LoRA (rank 8, alpha 16) for one epoch of 256 steps, batch size eight. The loss starts at the recommendation label. Validation NLL uses 64 three-star rows from the screening pool.

### Allocation and evaluation

Direct (D) requests specify three stars, department (Dresses or Tops) and recommendation (yes or no). [Decoding](budgeted/reviews/decode.py) restricts class and age, then uses top-50 sampling at temperature 0.9 for 12 title and 48 body slots. Hybrid (H) instead draws class and age jointly from matching training records. Broad (BP) samples recommendation and pools by the decoded group.

The screen requires at least 15 words, no repeated four-word sequence, no 12-word match to training text and no duplicate of an earlier accepted body. A TF-IDF logistic classifier must assign a positive signed margin to the decoded label. This measures agreement with the screen. Human judgments remain unmeasured.

Each calibrated policy uses 32 pilot draws per group. Let $A_g,T_g$ count earlier online passes and attempts, and $y_g,n_g$ their pilot counterparts. Full feedback (F) uses

$$
p_g = \frac{1+y_g+A_g}{2+n_g+T_g}, \qquad
g^* = \arg\min_g (A_g + b_g p_g).
$$

Starting from zero, increment the selected request count $b_g$ until the batch contains 32 requests. Ties favor larger $p_g$, then group order. Inventory (I) freezes the rate at the pilot estimate. Static (S) also replaces $A_g$ by $T_g p_g$. Uniform (U) allocates eight per group without calibration.

The 17.5 s clock covers allocation, decoding and screening. It excludes training, setup and warm-up. Pilots never contribute rows. Paid yield subtracts each method's calibration time from the deadline. Q@160 scores the first five batches without a time cutoff when all five are available.

| Measurement | Static | Inventory | Feedback | Uniform | Feedback with pilot charged |
|---|---:|---:|---:|---:|---:|
| Original | 97.3 | 117.8 | 122.7 | 99.1 | 58.2 |
| Repeat | 107.6 | 136.0 | 135.6 | 111.6 | 76.4 |

Each measurement has three fits and three decoding seeds per fit. Both use the same samples and seeds. Updating pass rates adds no consistent gain over inventory alone. On real held-out three-star products, the baseline trained on 675 real three-star reviews (R3) reached macro F1 0.55448. Adding balanced feedback samples yielded 0.55226 and 0.55029. Within each decoding block all policies contributed the same number per group.

### Numerical reproducibility

[Training traces](budgeted/data/training.csv) align the two fits at each step. Learning rates matched. The first differences in pre-clipping gradient norm occurred at steps 23 and 1 for seeds 3911 and 3917, followed by loss differences at steps 24 and 2. Seed 3923 matched through all 256 steps and had the same adapter digest. The logs do not isolate the numerical cause. Seeded training and wall-clock results can vary with hardware and software.

[Original checkpoints](budgeted/data/review_training.json) and [repeat records](budgeted/data/repeat.json) give validation losses at steps 0, 64, 128, 192 and 256. Digests identify the saved fits. Historical generation logs lack a separate record of the adapter digests. New runs record one digest per seed. After a new full run, `python -m budgeted.repeat --run runs/reviews --fit runs/fit --out runs/repeat.json` checks that association before exporting aggregate counts.

## Weighted session tables

Sakar and Kastro (2018), [Online Shoppers Purchasing Intention Dataset](https://doi.org/10.24432/C5F88Q), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The input is `inputs/shoppers.zip`. Remove PageValues and group identical predictors before splitting. Reserve 1,800 of 12,205 groups and partition the rest into eight blocks. Fit on the first three quarters of the shuffled groups in each block and evaluate on the remainder.

A 56-unit GRU trains for 16 epochs per block. A request fixes purchase, month, visitor type and weekend, and constrains the product-page count to 0–9, 10–39 or 40 and above. Each prediction head samples a category or bin. Numeric values are drawn empirically within bins, so exact matches remain possible.

### Ridge target and gradient matching

We standardize features using the real training set $R$, clip them to $[-4,4]$ and add an unpenalized intercept to form $X_R$. With $n=|R|$ and $P=\mathrm{diag}(0,0.12,\ldots,0.12)$, the [ridge fit](budgeted/tables/geometry.py) satisfies

$$
H_R = X_R^\top X_R/n + P,\qquad
\hat{\theta}_R = H_R^{-1}X_R^\top y_R/n.
$$

For a row $z=(x,y)$ in the same coordinates, $g(z)=x(x^\top\hat{\theta}_R-y)+P\hat{\theta}_R$. Since the weights sum to one, the penalty enters the weighted gradient exactly once. With $H_R^{-1}=LL^\top$, Problem A projects the origin onto the convex hull of the transformed gradients $L^\top g(z_i)$. The squared length of the residual $v$ is $D(S)$. All policies use this same final projection, with at most 20 positive weights (19 observed).

### Conditional value and sampling

The gain policy draws its first four requests with equal probability for each purchase label and empirical frequencies within labels. After each batch, [the sampler](budgeted/tables/run.py) recomputes $v$ using all generated rows. For a request $c$, the ideal one-draw value is the conditional expectation of $\Delta(Z;S)$ under the generator $Q(\cdot\mid c)$. Replacing full reweighting by the segment update gives

$$
G(c;S)=\mathbb{E}_{Z\sim Q(\cdot\mid c)}
\left[\mathrm{Gain}(L^\top g(Z);v)\right].
$$

The [policy](budgeted/tables/policy.py) estimates $G(c;S)$ by averaging the gains of the 32 nearest real training rows. Distance sums mismatch penalties of 16, 1, 2, 1 and 4 for purchase, month, visitor type, weekend and product count bin, respectively. This mean $\widehat G_c$ is a proxy because the real and generated conditional distributions can differ.

Let $p_c$ be the empirical training frequency of request $c$. The next four requests are sampled independently from

$$
\pi_c = 0.90 \frac{p_c \widehat G_c^4}{\sum_d p_d \widehat G_d^4} + 0.10 p_c.
$$

The fourth power emphasizes larger gains. The 10% exploration component follows the empirical distribution. For numerical stability, the policy divides the estimates by their maximum before taking powers. If the maximum is at most $10^{-11}$, it uses $\pi=p$. All four requests are chosen before the generator reveals their remaining fields.

### Evaluation

The swapped control (called `open` in the records) exchanges request sequences between paired runs of the gain policy. This preserves each pair's request counts at every position. Each run retains its own sampling noise.

The 24-draw budget uses the prefix of the 40-draw trajectory. The targets are `log(1 + ProductRelated_Duration)` and `Revenue`. Each of the [eight blocks](budgeted/data/tables.json) contributes the mean of 100 trials. For duration at 40 draws, the mean paired MSE difference was −0.07852 versus swapping (95% t interval across blocks [−0.11340, −0.04365]) and −0.00192 versus linear feedback [−0.00890, 0.00507]. All blocks come from one dataset. The purchase MSE reduction versus swapping was 0.75%.

A separate timing study uses different draws and measures generation and weighting for 100 tables at once.

```bash
python -m budgeted.tables.timing --uci inputs/shoppers.zip --out runs/timing
```

Fixed RMS sampling with 56 draws took 0.0773 s and reached MSE 0.81479, versus 0.1890 s and 0.83144 for 40 feedback draws. Times depend on hardware. A weighted subset of real rows reached 0.81319 in the main experiment.
