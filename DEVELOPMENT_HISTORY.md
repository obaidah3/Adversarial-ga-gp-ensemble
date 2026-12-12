# Development history (v1 to v4)

The pipeline went through four versions. After every full run, the stored outputs were read against the course brief and against the pipeline's own validity checks; each change below answers one specific observation. Version 1 is the starting notebook, versions 2 to 4 are successive rebuilds. Figures for versions 1 to 3 are the values read from those runs' outputs when each was reviewed; the corresponding notebooks hold the full output.

## Problems found, evidence, changes, status after v4

| # | Problem found | Evidence | Change | Status after v4 |
|---|---|---|---|---|
| 1 | GA broke only 69% of the baseline's images | 31% of images used the whole 5,000-query budget; a replica of the original GA reached 75% on a stand-in model against 98% with the new fitness | log-probability margin fitness, sparse sign initialisation, refinement phase | solved: 98.7% to 100% |
| 2 | Hard voting looked far more robust than it is | GA reached 7.5% against it while a GP program evolved on the baseline broke it 74.5% of the time | score-guided and label-only attackers reported side by side | confirmed: label-only 10.8% against score-guided 46.8% |
| 3 | An adaptive attack was weaker than a transferred one | seen in v1 and again in v2 | extended-budget GA, GA+GP hybrid, adaptive-versus-transfer table | solved: no warning in v3 or v4 |
| 4 | The ResNet predicted one class for almost any broad perturbation | every attack reached about 90% against it; GP evolution-set success was exactly 90.0% in all runs | noise augmentation for all members, prediction-collapse check | model-level collapse gone; still 0.695 accuracy under a checkerboard |
| 5 | GP seeds converged to identical programs and varied widely | six identical ResNet programs; ±16.5 points on the baseline | random immigrants, stagnation restart, retuned operator rates, 6 seeds | improved: ±5.6 on the baseline; 6 distinct programs for six of seven targets |
| 6 | GP programs were not image-specific | few or no references to the input; similar perturbation across images | perturbation-similarity and class-attractor analysis | documented as a result |
| 7 | Query counts were not comparable | GA averaged only successful images; GA and GP used different units | queries per image including failures; GP cost amortised | solved |
| 8 | Ensemble evaluation was incomplete | ensembles scored only on a baseline-selected set; no stacking | full-test accuracy for all classifiers; stacking added; jointly-correct attack set | solved |
| 9 | GA was weak against the stacking ensemble | mean L∞ of 0.21 against about 0.29 elsewhere; success 27.8% | fitness-signal diagnostic | cause confirmed (signal to penalty 0.27); GA result is a lower bound; a smaller penalty was not tested on the real models |
| 10 | The smoke profile would have crashed | the diagnostic assumed 40 attack images, the smoke profile has 30 | cap the diagnostic at the available images | solved |

## Version 1: starting notebook
All five parts of the brief were covered: a baseline CNN, two further members, hard and soft voting, a GA and a GP. Review of its outputs found problems 1, 2, 3, 6 and 7, plus: the GP evolved a fixed checkerboard-like pattern with 2.5 times the GA's L2 (7.3 against 2.9), so its 74% against the GA's 69% was not a like-for-like comparison.

## Version 2: first rebuild (run time 18.4 min)
- Log-probability margin fitness plus an L2 penalty; sparse sign initialisation; a refinement phase after the first success.
- Hard voting evaluated with a score-guided and a label-only attacker; stacking added; a fixed attack set that every classifier classifies correctly; full-test clean accuracy for ensembles.
- Several seeds, Wilson intervals, a transfer matrix, worst-case robustness, automated sanity checks, cached model weights.
- Run: GA broke 100% of the baseline's images (mean L2 3.56, about 1,540 queries per image); GP 76%. GA against ensembles: `ens_soft` 27.7%, `ens_stack` 40.7%, `ens_hard` 20.0%, label-only 7.7%. Worst case: 95.5% of images broken for `ens_soft` and `ens_hard`, 87% for `ens_stack`; the strongest single attack on the ensembles was a GP program evolved on the baseline (57% to 67%). The ResNet collapsed to one class.

## Version 3: validity fixes
- Noise augmentation for all members and a prediction-collapse check; GA with four times the generations on the ensembles; the GA+GP hybrid; six GP seeds; the adaptive-versus-transfer table.
- Run: GA broke 99.0% ± 0.5 of the baseline's images (L2 3.73); GP 56.5% ± 16.5. GA against ensembles: `ens_soft` 55.8%, `ens_stack` 28.2%, `ens_hard` 47.5%, label-only 9.5%; with four times the generations 68.0%, 33.5% and 56.5% for the first three; GA+GP 75.0%, 81.0%, 64.5% and 23.2% for label-only. Images surviving every attack: 9.5% (`ens_soft`), 9.0% (`ens_stack`), 6.5% (`ens_hard`). No adaptive-versus-transfer warning.
- Open points: the ResNet stayed sensitive to checkerboards and GP found the same program for it in every seed; GP varied by 13 to 16 points on the ensembles; the stacking ensemble showed small perturbations and low GA success.

## Version 4: diagnostics and GP diversity (final run, 68.1 min)
- Fitness-signal diagnostic, class-attractor analysis and figure, GP diversity mechanisms, a second seed for the extended-budget GA, the smoke-profile fix.
- On four stand-in seeds the diversity changes raised mean GP evolution-set success from 0.31 to 0.45 (a small, noisy test); in the final run the GP standard deviation on the baseline fell from 16.5 to 5.6 points.
- Final results: GA 98.7% on the baseline, GP 65.0%; strongest attack (GA+GP) 73.5% to 82.8% on the ensembles; 2.5% to 6.0% of ensemble images survive every attack.

## How the changes were verified
Changes were first tested in a CPU-only environment with reduced-size stand-in models, which exercised every code path and allowed small A/B comparisons (the fitness change, the GP diversity change). Those runs verify that the code works; they do not produce the reported numbers. All reported results come from full runs on a GPU of the unmodified notebook.
