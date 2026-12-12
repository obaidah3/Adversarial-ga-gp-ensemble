# Adversarial Attacks and Robustness Evaluation with Genetic Algorithms, Genetic Programming and Ensembles

Machine Learning course — individual project, **Project A (Adversarial Machine Learning)**.

This repository contains one reproducible Jupyter notebook that

1. trains an image classifier (the **baseline**) and two further networks that form an ensemble,
2. attacks them with a **Genetic Algorithm (GA)** that evolves one perturbation per image and a **Genetic Programming (GP)** method that evolves one image-transformation program applied to every image,
3. evaluates whether **ensemble learning** (hard voting, soft voting, stacking) improves robustness, including against attackers that adapt to the ensemble.

All attacks are **black-box and score-based** (the attacker sees class probabilities and counts queries, never gradients or weights) and respect an L∞ budget ε = 0.3 on MNIST (pixel range [0, 1]).

## Repository contents

| File | Purpose |
|---|---|
| `adversarial-ga-gp-ensemble-v4.ipynb` | the complete pipeline (data, models, GA, GP, ensembles, experiments, tables, figures, checks) |
| `requirements.txt` | Python dependencies |
| `README.md` | this file |
| `outputs/` (created by the notebook) | all tables (CSV), figures (PNG), evolved programs, validity checks and `config.json` |

## How to run

```bash
pip install -r requirements.txt     # Python >= 3.9; torch, torchvision, numpy, pandas, matplotlib
jupyter notebook adversarial-ga-gp-ensemble-v4.ipynb
```

1. Set `SMOKE_TEST = True` in the first code cell and run all cells once (minutes, checks that the pipeline works end to end).
2. Set `SMOKE_TEST = False` and *Restart and run all* on a **GPU**. The full run took **68 minutes** in our experiment; keep the session alive until the last cell prints `saved: [...]`.
3. MNIST is downloaded automatically (`torchvision`). If downloading is impossible, place `data/mnist_local.npz` (arrays `xtr, ytr, xte, yte`) next to the notebook.

Main settings (first code cell): `DATASET` (`mnist` or `cifar10`), `N_SEEDS` (GA repetitions, default 3), `N_GP_SEEDS` (GP repetitions, default 6), `N_LONG_SEEDS`, `GA_LONG_FACTOR`, `NOISE_AUG`, `RETRAIN`; attack budgets in `GA_PARAMS` and `GP_PARAMS`. Trained weights are cached in `outputs/`, so re-running is cheap. If the GPU runs out of memory, lower `GA_CHUNK`.

## Method in brief

**Data and splits.** MNIST: 55 000 training, 5 000 validation (half used to fit the stacking meta-learner, half used to *evolve GP programs*), 10 000 official test images. All attack results are measured on a fixed, class-balanced set of 200 **test** images that **every** classifier classifies correctly, so all attack success rates share one denominator.

**Classifiers.** `cnn` (the baseline, kept fixed), `resnet`, `mlp`; ensembles `ens_hard` (majority vote), `ens_soft` (mean probabilities), `ens_stack` (logistic-regression meta-learner). All members are trained with light random-noise augmentation (not adversarial training) to avoid a batch-norm collapse found in an earlier run.

**GA (per-image).** Chromosome = a perturbation tensor with genes in [−ε, ε]; fitness = log-probability margin minus an L2 penalty, with successful candidates ranked by smallest perturbation; tournament selection, elitism, uniform crossover, decaying uniform mutation plus an amplitude-shrinking mutation; a refinement phase after the first success. Every evaluated candidate is one counted query.

**GP (one program for all images).** Terminals: the input `X` and seeded patterns (noise, checkerboard, stripes, ramps). 14 image functions (`add, sub, mul, max, min, scale, abs, sign, blur, sharpen, highpass, sobel, shift, thresh`). Output is projected onto the ε-ball. Fitness rewards attack success on the evolution images and penalises L2 and program size; depth and size are bounded; random immigrants and a stagnation restart keep the population diverse. Programs are evolved on validation images and tested on the test attack set.

**Attacks compared.** `GA`, `GA-long` (4× generations, ensembles only), `GP`, and `GA+GP` (GA warm-started from a GP program; its query cost includes the GP evolution).

**Metrics.** Clean accuracy (full test set), adversarial accuracy, attack success rate (ASR) with Wilson 95 % intervals and standard deviation over seeds, L∞ and L2 of the real perturbation, queries per image, worst-case robustness (an image counts as robust only if it survives every attack), transfer matrices.

## Main results (MNIST, ε = 0.3, 200 test images, 3 GA seeds, 6 GP seeds)

| Target | Clean test acc. | GA | GP | GA+GP | Survives every attack |
|---|---|---|---|---|---|
| baseline CNN | 98.9 % | 98.7 % | 65.0 % | 99.8 % | 0.0 % |
| ens_soft | 99.2 % | 54.2 % | 16.8 % | 73.5 % | 6.0 % |
| ens_stack | 99.2 % | 27.8 % | 32.8 % | 82.8 % | 2.5 % |
| ens_hard (score-guided) | 99.2 % | 46.8 % | 19.0 % | 74.7 % | 3.0 % |
| ens_hard (label-only) | 99.2 % | 10.8 % | 18.5 % | 30.8 % | 3.0 % |

(Entries from GA to GA+GP are attack success rates against the model each attack was built for. Full tables are in `outputs/`.)

## Validity checks included in the notebook

* sanity assertions: ε bound, pixel range, bit-identical reproducibility with a fixed seed, truthful success flags, hard-vote majority rule;
* prediction-collapse check of every single model under non-adversarial perturbations (`collapse_check.csv`);
* fitness-signal diagnostic: does the margin or the L2 penalty drive GA selection? (`fitness_signal.csv`; it flags the stacking ensemble, so GA success there is a lower bound);
* adaptive-versus-transfer table: an adaptive attack must be at least as strong as a transferred one (`table_adaptive_vs_transfer.csv`).

## Outputs

`clean_accuracy.csv`, `collapse_check.csv`, `fitness_signal.csv`, `results_long.csv` (every run × evaluated model), `table_own_target.csv`, `table_adaptive_vs_transfer.csv`, `table_worst_case.csv`, `transfer_matrix_GA.csv`, `transfer_matrix_GP.csv`, `eps_sweep.csv`, `per_class_asr_baseline.csv`, `gp_programs_summary.csv`, `best_programs.txt` (every evolved program in readable form with an explanation), `config.json` (all parameters, seeds, library versions, runtime), and `figures/fig1 … fig10`.

## Reproducibility

Seeds are fixed (`SEED = 42`, per-run offsets documented in the code); cuDNN is set to deterministic mode and deterministic algorithms are requested (PyTorch warns for a few CUDA operations that have no deterministic implementation, so tiny differences across GPUs or library versions are possible). The attack set is identified by an MD5 fingerprint stored in `config.json`.

## Known limitations

Undefended, briefly trained networks on one dataset; one main ε; 200 attack images; the extended-budget GA has two seeds and the ε sweep one; GA success against the stacking ensemble is a lower bound (weak fitness signal); the ResNet remains sensitive to structured patterns; GP programs are mostly universal, class-attracting patterns rather than image-specific attacks. The header of Table 1 in the notebook still says `GA-long (1 seed)`; it now uses 2 seeds (the numbers are unaffected).

## References

* Alzantot, M. et al. *GenAttack: Practical Black-box Attacks with Gradient-Free Optimization.* GECCO 2019.
* Chen, J. et al. *POBA-GA: Perturbation Optimized Black-Box Adversarial Attacks via Genetic Algorithm.* Computers & Security, 2019.
* Pang, T. et al. *Improving Adversarial Robustness via Promoting Ensemble Diversity.* ICML 2019.
* Yang, H. et al. *DVERGE: Diversifying Vulnerabilities for Enhanced Robust Generation of Ensembles.* NeurIPS 2020.
* Tramèr, F. et al. *On Adaptive Attacks to Adversarial Example Defenses.* NeurIPS 2020.
* Croce, F. et al. *RobustBench: a standardized adversarial robustness benchmark.* NeurIPS 2021.
* Koza, J. R. *Genetic Programming: On the Programming of Computers by Means of Natural Selection.* MIT Press, 1992.
* LeCun, Y., Cortes, C., Burges, C. *The MNIST database of handwritten digits.*
* Paszke, A. et al. *PyTorch: An Imperative Style, High-Performance Deep Learning Library.* NeurIPS 2019.
