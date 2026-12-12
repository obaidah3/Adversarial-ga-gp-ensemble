# Adversarial Attacks and Robustness Evaluation of Image Classifiers

**Genetic Algorithms, Genetic Programming, and Ensemble Learning in Practice**  
Machine Learning Course · Individual Project (Project A)  
**Author:** AbdulRahman (Obadiah) Essam  
**Report date:** December 12, 2026

---

## Overview

This project investigates the adversarial robustness of image classifiers under **black-box, score-based attacks**. It implements two evolutionary attack methods—**Genetic Algorithms (GA)** and **Genetic Programming (GP)**—and evaluates whether classifier ensembles improve resistance to adversarial examples. A hybrid **GA+GP** method is also tested by using evolved GP programs to initialise the GA search.

The experiments use MNIST and a fixed, class-balanced set of 200 test images. Every attack is constrained by an $L_\infty$ perturbation budget of $\epsilon = 0.3$, with input pixels kept in $[0,1]$.

### Main findings

- Against the baseline CNN, **GA achieved 98.7% attack success**, compared with **65.0% for GP**.
- The **GA+GP hybrid reached 99.8% ASR** against the baseline, at a higher query cost.
- Adaptive GA+GP attacks achieved **73.5%–82.8% ASR** against the three ensembles.
- Only **2.5%–6.0%** of images survived every evaluated attack against the ensembles.
- Hard voting appeared substantially more resistant when the attacker received only final labels than when it could use the member models' probability scores. This illustrates the effect of **score masking**, not proof of inherent robustness.

> All figures in this README refer to the final Version 4 experiment unless stated otherwise. Results are specific to this MNIST setup and threat model; see [Limitations](#limitations).

## Project pipeline

The pipeline trains the classifiers and ensembles, chooses one fixed attack set that all six classifiers classify correctly, runs the attacks, and evaluates every generated adversarial set across all six classifiers.

```mermaid
flowchart TD
    A[MNIST: train / validation / test] --> B[Train CNN, ResNet and MLP]
    B --> C[Build hard, soft and stacking ensembles]
    C --> D[Choose 200 jointly-correct test images\n20 images per class]
    D --> E[Run black-box attacks\nGA, GP, GA+GP and GA-long]
    E --> F[Replay adversarial sets on all six classifiers]
    F --> G[Measure ASR, perturbation norms, queries\nand worst-case robustness]
    G --> H[Run validity checks and save outputs]
```

The same fixed attack set is used for every method, so all reported attack success rates share the same denominator. The GP programs are evolved on validation data and evaluated on the held-out test attack set.

## Dataset and experimental split

The experiments use **MNIST**: 28×28 grayscale handwritten-digit images across 10 classes. The official training set is divided to keep model training, stacking, and GP evolution separate.

| Split | Images | Purpose |
|---|---:|---|
| Training | 55,000 | Train the three neural networks |
| Validation A | 2,500 | Fit the stacking meta-learner |
| Validation B | 2,500 | Evolve GP programs; 200 images are used per program evaluation |
| Official test | 10,000 | Report clean accuracy and select the fixed attack set |

### Fixed attack set

- 200 images selected from the official test set.
- 20 images per digit class.
- Every selected image is correctly classified by all six classifiers before an attack.
- Clean accuracy on this set is therefore 100% for every evaluated target.
- The set is selected once with a fixed seed. Its fingerprint is recorded in `outputs/config.json` (`c20706b24b21`).

The attack set is intentionally different from the full test set used to report clean accuracy.

## Classifiers and ensembles

All three networks are trained using the same recipe: **4 epochs**, Adam, learning rate **1e-3**, and batch size **128**. Input normalisation is implemented inside each network, so the perturbation budget is expressed in original pixel space.

The networks receive light random-noise augmentation during training (clean input, uniform noise, sparse sign noise, or a constant brightness offset, with amplitude up to $\epsilon$). This is **not adversarial training**. It was introduced after an earlier ResNet run exhibited prediction collapse under broad perturbations.

### Base classifiers

| Model | Architecture | Test accuracy | Role |
|---|---|---:|---|
| `cnn` / baseline | 3 convolution layers (32, 64, 64 filters), max-pooling, adaptive average pooling, dense 128, dropout 0.3 | **98.92%** | Baseline classifier and attack target |
| `resnet` | Convolution stem (32), residual blocks (32, 64, 64) with batch normalisation, global average pooling | **99.10%** | Ensemble member and attack target |
| `mlp` | Dense layers 512 and 256, dropout 0.2; no spatial structure | **97.70%** | Ensemble member and attack target |

### Ensemble methods

| Ensemble | Combination rule | Test accuracy |
|---|---|---:|
| `ens_hard` | Each member votes for one class; majority vote wins. A tie-breaking term of weight 0.001 resolves ties. | **99.19%** |
| `ens_soft` | Average the three members' probability vectors. | **99.19%** |
| `ens_stack` | Logistic-regression meta-learner fitted on the members' concatenated probabilities using Validation A. | **99.24%** |

The validation accuracies were 98.90% for the baseline, 99.18% for ResNet, 98.02% for MLP, 99.30% for hard voting, and 99.36% for soft voting. A validation accuracy for stacking was not reported because part of the validation data was used to fit its meta-learner.

The members disagree on relatively few test images: CNN/ResNet 1.24%, CNN/MLP 2.35%, and ResNet/MLP 2.43%.

## Threat model and evaluation protocol

The attack setting is deliberately fixed across methods:

| Property | Definition |
|---|---|
| Access | Black-box, score-based. The attacker submits an image and receives a class-probability vector. Model weights and gradients are not exposed. |
| Perturbation budget | $\|x_{adv}-x\|_\infty \leq 0.3$, with $x_{adv}\in[0,1]$. |
| Query | One image submitted to the target counts as one query. An ensemble query evaluates its three members internally but is counted once. |
| Attack success | The target predicts a label different from the true label. For an ensemble, success is determined by the actual ensemble decision. |
| Evaluation set | The same 200 jointly-correct test images for every attack. |
| Independence | Networks are trained on the training split; stacking uses Validation A; GP evolution uses Validation B; final reported attacks are evaluated on the test set. |
| Repetitions | GA and GA+GP: 3 seeds; GP: 6 seeds; GA-long: 2 seeds. The perturbation-budget sweep uses 1 seed. |

Reported ASR values are means over seeds, with standard deviations and Wilson 95% confidence intervals over the 200-image evaluation set. Results are described as:

- **Direct:** the attack was crafted against the single model being evaluated.
- **Adaptive:** the attack was crafted against the ensemble being evaluated.
- **Transfer:** an attack crafted against another model was replayed on the evaluated model; this replay does not require new attack queries.

### Metrics

- **Attack success rate (ASR):** fraction of the attack set misclassified after perturbation.
- **Adversarial accuracy:** $1-\mathrm{ASR}$ on the attack set.
- **$L_\infty$ and $L_2$:** norms of the actual perturbation. Mean $L_2$ is reported over successful images; mean $L_\infty$ is reported over all images.
- **Queries per image:** total attack queries divided by 200, including failures. GP evolution cost is amortised over the attack set. GA+GP includes the GP evolution cost.
- **Worst-case robust accuracy:** fraction of images that survive every attack included in the study.
- **Transfer matrix:** ASR obtained when an adversarial set generated against one target is evaluated on each classifier.

## Attack methods

### 1. Genetic Algorithm (GA)

GA evolves an independent population of perturbations for each input image. A chromosome is a perturbation tensor with the same shape as the image, and every gene is constrained to $[-\epsilon,+\epsilon]$. The candidate image is:

\[
 x_{adv}=\operatorname{clip}(x+\delta,0,1)
\]

The fitness function combines the log-probability margin with a normalised $L_2$ penalty:

\[
 f(\delta)= -\left(\log p_y-\log\max_{k\ne y}p_k\right)
 -\lambda\frac{\|x_{adv}-x\|_2}{\epsilon\sqrt{D}}
\]

Here, $p$ is the target probability vector, $y$ is the true class, $D$ is the number of pixels, and $\lambda$ is the penalty weight. Successful candidates receive priority, and successful perturbations are ranked by their size.

**GA configuration**

| Component | Setting |
|---|---|
| Population | 50 individuals per image |
| Generations | Up to 100 (up to 5,000 queries per image) |
| Initialisation | Sparse sign noise; each individual perturbs a random 5%–60% of pixels by $\pm\epsilon$ |
| Selection | Tournament selection, size 3 |
| Elitism | Best 2 candidates retained |
| Crossover | Uniform crossover, probability 0.5 per gene from either parent |
| Mutation | Probability 0.05, decayed by 0.99 each generation; step amplitude $\alpha=0.5$ |
| $L_2$ penalty | $\lambda=2.0$ |
| Refinement | 15 generations after first success, with amplitude-shrinking mutation |
| Parallelism | 100 images attacked in parallel |

The standard GA query count for an image is the number of evaluated generations multiplied by the population size. The `GA-long` variant uses four times the generation budget and is evaluated against ensembles.

### 2. Genetic Programming (GP)

Unlike GA, GP evolves an **image-to-image program**, not an independent perturbation tensor for every image. A single evolved program is applied to multiple images. Its output is projected onto the allowed perturbation range:

\[
 x_{adv}=\operatorname{clip}\left(x+
 \operatorname{clip}(P(x)-x,-\epsilon,+\epsilon),0,1\right)
\]

Programs are evolved using 200 Validation B images and then tested on the unseen test attack set. Test images are never used during evolution.

**Terminals**

- `X`: input image; sampled three times as often as the other terminals.
- `N1`, `N2`: fixed seeded noise fields.
- `CHK`: checkerboard pattern.
- `STR`: vertical stripes.
- `RX`, `RY`: horizontal and vertical ramps.

The seeded patterns are fixed, making each program deterministic.

**Function set (14 operations)**

| Function | Operation |
|---|---|
| `add`, `sub`, `mul` | Pixel-wise addition, subtraction, and multiplication |
| `max`, `min` | Pixel-wise maximum and minimum |
| `scale(c)` | Multiply an image by a constant |
| `abs`, `sign` | Absolute value; per-pixel sign in {-1, 0, +1} |
| `blur(k)` | Local averaging with kernel size 3 or 5 |
| `highpass`, `sharpen` | Subtract the blurred image; add fine image detail |
| `sobel` | Compute edge strength using Sobel filters |
| `shift(dx, dy)` | Shift an image with wrap-around |
| `thresh(t)` | Apply a threshold to produce a black-and-white image |

**GP configuration**

| Component | Setting |
|---|---|
| Population | 80 programs |
| Generations | 50 |
| Selection | Tournament selection, size 3 |
| Elitism | Best 2 programs survive |
| Subtree crossover | 0.5 |
| Subtree mutation | 0.3 |
| Constant mutation | 0.2 |
| Diversity | 15% random immigrants per generation; half the population replaced after 8 generations without improvement |
| Program limits | Maximum depth 6 and 40 nodes |
| Evolution set | 200 Validation B images; no test images |
| Duplicate programs | Evaluated once using a cache |

GP fitness is minimised and combines mean clamped log-margin, `0.3 ×` mean normalised $L_2$ perturbation, and `0.002 ×` program node count. The query cost includes the distinct programs evaluated across the 200 evolution images, plus one query per attacked image to verify the final program's result.

### 3. Hybrid GA+GP

The hybrid uses the output of a GP program to initialise part of the per-image GA population. One quarter of the GA population is seeded with the GP output, including one exact copy and weaker copies. GA then continues optimising a separate perturbation for each image.

The reported GA+GP query cost includes the GP evolution cost. This makes the hybrid more expensive than standard GA, but it produced the strongest attacks in several experiments.

### 4. Hard-voting evaluation: score-guided vs label-only

Hard voting exposes only the final majority decision, producing a much flatter fitness landscape than probability scores. Two attacker settings are therefore evaluated:

- **Score-guided (`ens_hard`):** fitness uses the mean probability information from the three member networks, but attack success is judged using the actual hard-voting decision.
- **Label-only (`ens_hard (label-only)`):** the attacker receives only the hard-voting output.

This distinction is important when interpreting the apparently low success rate of the label-only attack.

## Experimental setup

The final Version 4 run:

- Executed all 16 notebook code cells in **68.1 minutes** on a CUDA GPU.
- Produced **516 result rows** and 86 adversarial sets per target.
- Used master seed `42`, with per-run offsets of 101 per repetition.
- Attacked images in chunks of 100.
- Enabled fixed seeds, cuDNN deterministic mode, and requested deterministic algorithms. PyTorch reported that a few CUDA operations do not have deterministic implementations.
- Stored the run parameters, seeds, library versions, runtime, and attack-set fingerprint in `outputs/config.json`.

The documented final run used Python 3.13. The notebook's reproduction instructions specify Python 3.9 or later.

## Results

All results below use the Version 4 run, $\epsilon=0.3$, and the same fixed 200-image test attack set. ASR is reported against the target the attack was built for. Query values are average queries per image; GA+GP includes the GP evolution cost.

### Attack success, perturbation size, and query cost

| Target | Attack | ASR (mean ± std) | 95% Wilson CI | Mean $L_2$ | Mean $L_\infty$ | Queries / image | Seeds |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline CNN | GA | **98.7% ± 0.6** | [0.96, 1.00] | 3.73 | 0.291 | 1,969 | 3 |
| Baseline CNN | GA+GP | **99.8% ± 0.3** | [0.98, 1.00] | 4.62 | 0.294 | 4,336 | 3 |
| Baseline CNN | GP | **65.0% ± 5.6** | [0.58, 0.71] | 6.23 | 0.300 | 2,967 | 6 |
| ResNet | GA | **99.5% ± 0.0** | [0.97, 1.00] | 3.56 | 0.288 | 1,491 | 3 |
| ResNet | GP | **80.0% ± 0.0** | [0.74, 0.85] | 6.27 | 0.300 | 2,801 | 6 |
| MLP | GA | **100.0% ± 0.0** | [0.98, 1.00] | 3.01 | 0.277 | 1,437 | 3 |
| MLP | GP | **73.3% ± 6.8** | [0.67, 0.79] | 5.58 | 0.300 | 2,856 | 6 |
| Soft voting | GA | **54.2% ± 1.3** | [0.47, 0.61] | 3.49 | 0.296 | 3,546 | 3 |
| Soft voting | GA-long | **64.5% ± 0.0** | [0.58, 0.71] | 3.51 | 0.295 | 9,297 | 2 |
| Soft voting | GP | **16.8% ± 5.7** | [0.12, 0.23] | 5.85 | 0.300 | 2,851 | 6 |
| Soft voting | GA+GP | **73.5% ± 2.6** | [0.67, 0.79] | 4.91 | 0.297 | 5,731 | 3 |
| Stacking | GA | **27.8% ± 0.3** | [0.22, 0.34] | 2.99 | 0.212 | 4,148 | 3 |
| Stacking | GA-long | **33.8% ± 1.1** | [0.28, 0.41] | 2.95 | 0.148 | 14,493 | 2 |
| Stacking | GP | **32.8% ± 3.4** | [0.27, 0.40] | 5.66 | 0.300 | 2,923 | 6 |
| Stacking | GA+GP | **82.8% ± 1.0** | [0.77, 0.87] | 4.93 | 0.281 | 5,321 | 3 |
| Hard voting (score-guided) | GA | **46.8% ± 2.8** | [0.40, 0.54] | 3.26 | 0.294 | 3,682 | 3 |
| Hard voting (score-guided) | GA-long | **52.5% ± 2.1** | [0.46, 0.59] | 3.27 | 0.292 | 11,015 | 2 |
| Hard voting (score-guided) | GP | **19.0% ± 7.3** | [0.14, 0.25] | 6.05 | 0.300 | 2,913 | 6 |
| Hard voting (score-guided) | GA+GP | **74.7% ± 12.6** | [0.68, 0.80] | 4.79 | 0.295 | 5,679 | 3 |
| Hard voting (label-only) | GA | **10.8% ± 1.3** | [0.07, 0.16] | 2.64 | 0.294 | 4,577 | 3 |
| Hard voting (label-only) | GA-long | **10.5% ± 0.0** | [0.07, 0.16] | 2.61 | 0.280 | 18,010 | 2 |
| Hard voting (label-only) | GP | **18.5% ± 8.6** | [0.14, 0.24] | 6.02 | 0.300 | 2,997 | 6 |
| Hard voting (label-only) | GA+GP | **30.8% ± 9.7** | [0.25, 0.38] | 4.48 | 0.297 | 6,813 | 3 |

### Worst-case robustness

An image is counted as robust only if it survives every attack in the study (86 adversarial sets per target).

| Target | Images surviving every attack | Strongest single-attack ASR |
|---|---:|---:|
| Baseline CNN | 0.0% | 99.8% |
| ResNet | 0.0% | 99.5% |
| MLP | 0.0% | 100.0% |
| Soft voting | **6.0%** | 73.5% |
| Stacking | **2.5%** | 82.8% |
| Hard voting | **3.0%** | 74.7% |

### Extended GA budget

Increasing the GA generation budget by a factor of four improved score-guided adaptive attacks against the ensembles, but did not improve the label-only hard-voting attack.

| Target | GA standard budget | GA-long (4× generations) | Change |
|---|---:|---:|---:|
| Soft voting | 54.2% | 64.5% | +10.3 points |
| Stacking | 27.8% | 33.8% | +5.9 points |
| Hard voting (score-guided) | 46.8% | 52.5% | +5.7 points |
| Hard voting (label-only) | 10.8% | 10.5% | −0.3 points |

For hard voting, score guidance increased GA ASR from 10.8% to 46.8%. With the GP warm start, the corresponding results were 30.8% and 74.7%. The largest reported hard-voting attack broke 97.0% of images in the worst case.

### Perturbation-budget sweep

GA and GP were rerun at each budget; GP was re-evolved for each $\epsilon$. This experiment used one seed.

| $\epsilon$ | Baseline GA | Baseline GP | Soft-voting GA | Soft-voting GP |
|---:|---:|---:|---:|---:|
| 0.1 | 7.0% | 0.0% | 4.0% | 0.0% |
| 0.2 | 39.5% | 0.0% | 21.0% | 0.5% |
| 0.3 | 99.0% | 54.5% | 56.5% | 17.0% |

### Per-class ASR against the baseline

| Attack | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GA | 97% | 100% | 98% | 100% | 100% | 100% | 100% | 92% | 100% | 100% |
| GP | 91% | 59% | 9% | 13% | 81% | 48% | 95% | 85% | 72% | 98% |

One of the 200 test images was never broken by GA across any of its three seeds. GP success varied considerably by class: digits 2 and 3 were notably more resistant, while digit 9 was highly vulnerable.

### What the GP programs learned

The evolved GP programs were generally closer to **universal, class-attracting perturbation patterns** than to fully image-specific attacks:

- The input terminal `X` appeared in only 17% of GP programs against the baseline, and in none of the programs against ResNet or MLP.
- Mean perturbation similarity was 0.79 against the baseline, where 1 indicates identical perturbation patterns across images.
- GP perturbations concentrated predictions in one class for 60.7% of baseline predictions and 78.4% of MLP predictions.
- Input usage was higher for some ensemble targets: 50% for stacking and 67% for score-guided hard voting.

The best baseline GP program (seed 0) was:

```text
((STR * CHK) - ((((STR * CHK) * blur5(RX)) - RY) * |(0.66 * STR)|))
```

This program does not reference `X`; it combines the fixed stripe, checkerboard, and ramp patterns. The evolved programs for all targets and seeds are saved in `best_programs.txt`.

### Transfer between models

Perturbations crafted against one target were replayed on the other classifiers to produce transfer matrices. For example:

- GA perturbations crafted against the baseline transferred to the ensembles with ASR between 2% and 9%.
- GA perturbations crafted against soft voting achieved approximately 67% ASR against ResNet, 52% against MLP, and 32% against the baseline.
- The strongest transferred attack reached 85.7% ASR against ResNet; it was a GA+GP perturbation crafted against soft voting.

Transfer results reinforce why robustness should not be judged only with attacks crafted against a different model. Adaptive attacks are also necessary.

## Validity checks

The final notebook includes automated checks intended to catch invalid perturbations, misleading success flags, implementation errors, and misleading robustness comparisons.

| Check | What it verifies | Version 4 outcome |
|---|---|---|
| Sanity assertions | Perturbation budget and pixel range; repeatability for a repeated seed; truthful success flags; correct hard-vote majority; balanced attack set correctly classified by each model | **All passed** |
| Prediction-collapse check | Whether a single network predicts one class under non-adversarial perturbations of size $\epsilon$ | No model-level collapse; ResNet accuracy was 0.695 under checkerboard perturbation |
| Fitness-signal diagnostic | Whether the classification-margin signal or the $L_2$ penalty dominates GA selection | Margin dominated for five classifiers; stacking warning detected |
| Adaptive vs transfer | Whether the strongest direct/adaptive result is at least as strong as the strongest transferred result | No warning for any model |

The fitness-signal diagnostic is the ratio of the spread of the margin to the spread of the penalty; values below 1 indicate that the penalty dominates.

| Classifier | Signal-to-penalty ratio |
|---|---:|
| Baseline | 5.55 |
| ResNet | 4.81 |
| MLP | 5.01 |
| Hard voting | 4.50 |
| Soft voting | 4.51 |
| Stacking | **0.27** |

The unusually weak GA signal for stacking helps explain its low standard-GA ASR and reduced mean $L_\infty$ perturbation. Its 27.8% GA result should be treated as a lower-bound indication of vulnerability rather than evidence that stacking is robust; GA+GP achieved 82.8% against it.

The run also identified cases where GP or GA+GP predictions concentrated heavily in one class. Because the separate model-level collapse check passed, these were interpreted as class-attracting universal perturbations rather than a general model failure.

## Development history

The project was refined through four versions. Each revision addressed problems observed in the previous run.

| Version | Main changes and findings |
|---|---|
| **V1 – Initial notebook** | Implemented the baseline CNN, additional classifiers, hard/soft voting, GA, and GP. Early review identified weak GA optimisation, misleading hard-voting robustness, non-comparable query costs, and GP patterns with much larger $L_2$ perturbations. |
| **V2 – First rebuild** | Added log-probability-margin fitness, sparse-sign initialisation, perturbation refinement, score-guided and label-only hard-voting attackers, stacking, a jointly-correct attack set, multiple seeds, confidence intervals, transfer matrices, and sanity checks. The ResNet still exhibited prediction collapse. |
| **V3 – Validity fixes** | Added noise augmentation and a prediction-collapse check, GA-long, the GA+GP hybrid, six GP seeds, and adaptive-versus-transfer checks. The adaptive-versus-transfer check no longer raised warnings. ResNet remained sensitive to checkerboards, and GP results varied across seeds. |
| **V4 – Diagnostics and GP diversity** | Added fitness-signal diagnostics, class-attractor analysis, GP diversity mechanisms, a second GA-long seed, and a smoke-test fix. Baseline GP standard deviation fell from 16.5 to 5.6 percentage points. |

Development changes were tested first with CPU-only, reduced-size stand-in models to exercise code paths and perform small A/B comparisons. Those tests checked implementation behaviour; all headline results in this README come from the full GPU run.

## Discussion and conclusions

### GA vs GP

GA was the more effective standalone attack against the baseline: it achieved 98.7% ASR with 1,969 queries per image and mean $L_2=3.73$, while GP achieved 65.0% ASR with 2,967 queries per image and mean $L_2=6.23$. Their mean $L_\infty$ values were 0.291 and 0.300, respectively, so GP used almost the full allowed budget but still had lower success. The difference is consistent with GA optimising a separate perturbation for each image while GP often reuses similar patterns. GA+GP achieved the highest baseline ASR (99.8%) but at a higher query cost.

### Do ensembles help?

Ensembles reduced success for several attacks, especially when the attack was not crafted specifically for the ensemble. However, adaptive GA+GP still reached 73.5%–82.8% ASR against them, and only 2.5%–6.0% of their attack images survived every attack. Ensemble voting improved resistance in this experiment, but did not provide reliable adversarial robustness against adaptive attacks.

### Score masking in hard voting

The 36-point gap between score-guided GA (46.8%) and label-only GA (10.8%) shows how hiding confidence scores removes useful optimisation feedback. The low label-only ASR therefore reflects the weaker information available to the attacker; it should not be interpreted as proof that hard voting is inherently robust.

### Stacking and the fitness signal

Standard GA achieved only 27.8% ASR against stacking and used a mean $L_\infty$ perturbation of 0.212. The signal-to-penalty ratio was 0.27, compared with values above 4 for the other classifiers. The GA's current fitness configuration therefore provided a weak optimisation signal. GA+GP reached 82.8% ASR, showing that a useful GP initialisation can help the search overcome part of this difficulty.

## Limitations

The results should be interpreted within the following boundaries:

1. **Dataset and models:** the experiments use briefly trained, undefended networks on MNIST, with one primary perturbation budget ($\epsilon=0.3$). Noise augmentation is not adversarial training.
2. **Attack-set size:** the fixed evaluation set contains 200 images. The reported 95% intervals are approximately ±7 percentage points wide.
3. **Limited repetitions:** GA-long uses two seeds and the perturbation-budget sweep uses one seed; small differences in those experiments may be within run-to-run noise.
4. **Stacking fitness:** standard GA's signal-to-penalty ratio is weak (0.27). A smaller penalty weight was not tested on the real models, so the GA ASR for stacking is a lower-bound estimate.
5. **ResNet sensitivity:** ResNet retains sensitivity to structured checkerboard perturbations (0.695 accuracy under the evaluated checkerboard condition); GP found the same 80% attack result in every seed.
6. **GP search space:** GP programs are mostly universal, class-attracting patterns. The function set and tree depth are limited, and hyperparameters were not exhaustively tuned.
7. **Hybrid accounting:** GA+GP queries per image include GP evolution cost, while the queries-to-first-success measure excludes that GP cost.
8. **Threat model:** the primary attacker has black-box score access. The label-only hard-voting experiment is a separate, more restricted access setting.
9. **Hardware determinism:** a few CUDA operations lack deterministic implementations, so results may vary slightly across GPU and library versions.

## Future work

- Tune the GA $L_2$ penalty weight against stacking and re-evaluate the fitness-signal balance.
- Increase the number of attack images and random seeds, particularly for GA-long and the perturbation-budget sweep.
- Extend the experiments beyond MNIST to more complex image datasets and additional model architectures.
- Explore GP representations that condition more strongly on the input image rather than relying mainly on fixed patterns.
- Evaluate adversarial training and more diverse ensemble designs with both adaptive and transfer attacks, focusing on worst-case robustness rather than clean accuracy alone.

## Reproducing the experiments

### Requirements

- Python **3.9 or later** (the documented final run used Python 3.13).
- PyTorch and torchvision.
- NumPy, pandas, and Matplotlib.
- A CUDA-capable GPU is recommended for the full experiment.

Install the project dependencies:

```bash
pip install -r requirements.txt
```

### Run the notebook

1. Open `adversarial-ga-gp-ensemble-v4.ipynb` in Jupyter.
2. In the first code cell, set `SMOKE_TEST = True` and run the notebook to exercise the pipeline with the reduced smoke-test profile.
3. Set `SMOKE_TEST = False`.
4. Restart the kernel and run all cells to reproduce the full experiment. The final documented GPU run took 68.1 minutes; runtime depends on hardware and software versions.

MNIST downloads automatically. If automatic downloading is unavailable, provide `data/mnist_local.npz` containing the arrays `xtr`, `ytr`, `xte`, and `yte`.

Main configuration options are defined in the first notebook cell:

- `DATASET`
- `N_SEEDS`, `N_GP_SEEDS`, `N_LONG_SEEDS`
- `GA_LONG_FACTOR`
- `NOISE_AUG`, `RETRAIN`
- `GA_PARAMS` and `GP_PARAMS`

The run writes its configuration, metrics, tables, figures, adversarial examples, and readable GP programs to `outputs/`.

## Repository contents

The project deliverables documented by this report are:

```text
.
├── adversarial-ga-gp-ensemble-v4.ipynb
├── README.md
├── requirements.txt
├── data/
│   └── mnist_local.npz              # Optional local MNIST arrays
└── outputs/
    ├── config.json                 # Seeds, parameters, versions, runtime, attack-set fingerprint
    ├── clean_accuracy.csv
    ├── results_long.csv             # 516 result rows
    ├── table_own_target.csv
    ├── table_worst_case.csv
    ├── collapse_check.csv
    ├── fitness_signal.csv
    ├── table_adaptive_vs_transfer.csv
    ├── transfer_matrix_GA.csv
    ├── transfer_matrix_GP.csv
    ├── eps_sweep.csv
    ├── per_class_asr_baseline.csv
    ├── gp_programs_summary.csv
    ├── best_programs.txt
    └── figures/                     # Generated result figures
```

The notebook also writes cached model weights under `outputs/`. CSV files and `config.json` should be retained with the notebook run so the reported results can be traced to their experiment settings.

## References

1. Alzantot, M. et al. *GenAttack: Practical Black-box Attacks with Gradient-Free Optimization.* GECCO, 2019.
2. Chen, J. et al. *POBA-GA: Perturbation Optimized Black-Box Adversarial Attacks via Genetic Algorithm.* Computers & Security, 2019.
3. Pang, T. et al. *Improving Adversarial Robustness via Promoting Ensemble Diversity.* ICML, 2019.
4. Yang, H. et al. *DVERGE: Diversifying Vulnerabilities for Enhanced Robust Generation of Ensembles.* NeurIPS, 2020.
5. Tramèr, F. et al. *On Adaptive Attacks to Adversarial Example Defenses.* NeurIPS, 2020.
6. Croce, F. et al. *RobustBench: a standardized adversarial robustness benchmark.* NeurIPS, 2021.
7. Koza, J. R. *Genetic Programming: On the Programming of Computers by Means of Natural Selection.* MIT Press, 1992.
8. LeCun, Y., Cortes, C., and Burges, C. *The MNIST database of handwritten digits.*
9. Paszke, A. et al. *PyTorch: An Imperative Style, High-Performance Deep Learning Library.* NeurIPS, 2019.

---

## Glossary

| Term | Meaning |
|---|---|
| ASR | Attack success rate: fraction of correctly classified attack images that become misclassified. |
| $\epsilon$ | The $L_\infty$ perturbation budget (0.3 in the main MNIST experiment). |
| Query | One image submitted to the target model. |
| Adaptive attack | An attack crafted against the same model or ensemble on which it is evaluated. |
| Transfer attack | An attack crafted against one model and replayed on another. |
| Score masking | Hiding confidence information that would otherwise guide the attacker's optimisation. |
| Universal perturbation | A perturbation pattern that affects multiple different images. |
| Attractor class | The class that receives the most predictions after perturbation. |
| Worst-case robust accuracy | Fraction of attack images that survive every attack in the study. |
