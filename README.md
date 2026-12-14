# Gated Oscillatory Activations in Implicit Neural Representations

This repository contains the code, protocols, and result summaries for an independent research project on **how hard gating affects the approximation properties of oscillatory neural networks**, studied through function-value fitting (image reconstruction) and derivative fitting (1D analytical signals). A manuscript is in preparation; this repository is the supporting record of the experiments.

## Background

The project started from **Ripple**, an activation that applies ReLU to the sum of a linear and a sinusoidal term:

$$\mathrm{Ripple}(x) = \mathrm{ReLU}\big(x + a\sin(bx)\big),\qquad a=0.25,\ b=40.$$

Initial experiments looked promising, but after the experiments were expanded and the baselines tuned more carefully, Ripple performed worse than existing oscillatory activations (SIREN, FINER). Rather than searching for favourable configurations, the project was redirected toward understanding *why*, using two controlled variants that differ from Ripple only in the gate:

| Model | Activation | Role |
|---|---|---|
| Ripple | $\mathrm{ReLU}(x + a\sin bx)$ | hard gate (object of study) |
| Ungated | $x + a\sin bx$ | effect of gating |
| Softplus-gated | $\mathrm{softplus}_\beta(x + a\sin bx)$, $\beta=20$ | effect of gate smoothness |
| SIREN, FINER | original definitions and initializations | external references |

Each controlled variant uses an activation-specific *balanced* initialization that balances the second-moment propagation of forward signals and backward gradients (`ripple_variant_init` in [`modules_mlp.py`](modules_mlp.py)).

## Repository map

| Path | Contents | Supports |
|---|---|---|
| [`modules_mlp.py`](modules_mlp.py) | Activations, balanced initialization, MLP | all |
| [`tools.py`](tools.py) | Image-fitting training framework | Section 4 |
| [`test_ripple_variants.py`](test_ripple_variants.py), [`test_experiments.py`](test_experiments.py) | Unit tests (moments, initialization, training loop) | all |
| [`spectral_analysis/`](spectral_analysis/) | DIV2K cropping and spectrum-stratified image selection | Section 4 data |
| [`sine_learning_rate/`](sine_learning_rate/), [`learning_rate/`](learning_rate/), [`sine_tuning/`](sine_tuning/), [`beta_tuning/`](beta_tuning/) | Learning-rate, ω₀ and β selection on the held-out *camera* image | Section 4 hyperparameters |
| [`image_fitting/`](image_fitting/) | Main image experiment (`image_fitting.ipynb`) and analyses `4_1`–`4_3` | Section 4 |
| [`derivative_fitting/`](derivative_fitting/) | Pre-registered protocol, batched training utilities, pilot rounds | Section 5 |
| [`compares_GPU/`](compares_GPU/), [`validate_reconstruct/`](validate_reconstruct/) | Earlier Ripple vs. SIREN comparisons with tuned baselines | Motivation for the redirection |

## Section 4 — Function-value fitting in image reconstruction

**Setup.** 18 grayscale 512×512 center crops from DIV2K (12 spectrum-stratified, 6 random), coordinates in $[-1,1]^2$. MLP with four hidden layers of width 256 (198,401 parameters), full-batch Adam, 8,000 updates, learning rate $10^{-4}$ (selected on the held-out *camera* image). 5 models × 18 images × 3 seeds = **270 runs, all completed** ([`run_metrics.csv`](image_fitting/results/run_metrics.csv)).

**Result.** Mean PSNR across images (seeds averaged first), from [`overall_summary.csv`](image_fitting/results/overall_summary.csv):

| Model | Mean PSNR (dB) |
|---|---:|
| SIREN | 45.77 |
| FINER | 44.60 |
| Softplus-gated | 41.89 |
| Ungated | 41.33 |
| Ripple | 39.73 |

Ripple is below Softplus-gated on 18/18 images and below Ungated on 14/18. Paired contrasts with hierarchical-bootstrap intervals and Holm-corrected Wilcoxon tests are in [`section4/4_2/controlled_contrasts.csv`](image_fitting/results/section4/4_2/controlled_contrasts.csv); the gradient-stratified spatial error analysis is in [`section4/4_3/`](image_fitting/results/section4/4_3/).

## Section 5 — Function and derivative fitting on 1D analytical signals (in progress)

Each model is trained under supervision at a single derivative order $m\in\{0,1,2\}$ and evaluated at all orders $k\in\{0,1,2\}$ with the normalized squared error

$$e_{mk}=\frac{\overline{|P_{m,k}(D^k f_\theta - D^k u)|^2}}{\overline{|D^k u|^2}},$$

where $P_{m,k}$ removes the least-squares optimal polynomial of degree $m-k-1$ (e.g. the affine ambiguity when training on second derivatives and evaluating function values). See [`protocol.md`](derivative_fitting/protocol.md) and `cross_order_errors` in [`sec5_utils.py`](derivative_fitting/sec5_utils.py).

**Status.** Two pilot rounds on validation signals are complete ([`results/pilot_r2/`](derivative_fitting/results/pilot_r2/), decisions in [`pilot_decisions.json`](derivative_fitting/results/pilot_r2/pilot_decisions.json)); the protocol is not yet frozen and the test signals have not been run. The round-1 protocol snapshot is kept in [`results/pilot/round1_snapshot/`](derivative_fitting/results/pilot/round1_snapshot/) to document how the protocol changed.

**Preliminary observation** (pilot P4, signal $\sin(23x+0.7)$, 2 activation layers × 16, 16,000 steps, best checkpoint, medians over three seeds; [`P4.csv`](derivative_fitting/results/pilot_r2/P4.csv)):

| Ripple trained on | $e_{\cdot 0}$ (function) | $e_{\cdot 2}$ (2nd derivative) |
|---|---:|---:|
| function values ($m=0$) | 4.6 × 10⁻⁵ | 5.81 |
| second derivatives ($m=2$) | 0.634 (after removing affine part) | 1.4 × 10⁻³ |

In the same setting, the Ungated and Softplus-gated variants have lower error than Ripple in every cross-order cell.

## Earlier comparisons

[`compares_GPU/REPORT.md`](compares_GPU/REPORT.md): Ripple vs. SIREN on 11 tasks from the SIREN paper (audio, video, Poisson, SDF, Helmholtz, wave, hypernetwork), 5 seeds each with independent learning-rate selection. SIREN has lower mean error on 11/11 tasks; on the derivative-supervised tasks Ripple stays near the trivial zero-output error. [`validate_reconstruct/`](validate_reconstruct/) is an independent paired image comparison against SIREN.

## Reproducing

```bash
conda env create -f environment.yml
conda activate act_func
python -m unittest test_ripple_variants test_experiments
```

- **Data.** DIV2K is not redistributed. Download `DIV2K_train_HR` from the [official site](https://data.vision.ee.ethz.ch/cvl/DIV2K/), set `image_dir` in [`spectral_analysis/crop.ipynb`](spectral_analysis/crop.ipynb) to its location, and run it to create `spectral_analysis/DIV2K_train_crop512/`. The selected image IDs are listed in [`selected_images.csv`](image_fitting/results/selected_images.csv).
- **SIREN tasks.** `compares_GPU` reads audio files from the official [SIREN repository](https://github.com/vsitzmann/siren); clone it as `siren_master/` in the repository root.
- **Order.** Hyperparameter notebooks → `image_fitting/image_fitting.ipynb` → `4_1`, `4_2`, `4_3`. For Section 5, run `derivative_fitting/5_1_pilot_round2.ipynb`.
- Model checkpoints and per-run predictions (several GB) are not included; all reported numbers can be regenerated from the code, and the CSV files here record the per-run metrics. Some CSV files contain absolute paths from the original machine in their `run_dir` / `prediction_path` columns; these are informational only.
- Experiments were run on two NVIDIA RTX 3090 Ti GPUs.

## References

- V. Sitzmann et al. *Implicit Neural Representations with Periodic Activation Functions* (SIREN). NeurIPS 2020.
- Z. Liu et al. *FINER: Flexible Spectral-Bias Tuning in Implicit Neural Representation by Variable-Periodic Activation Functions*. CVPR 2024.
- E. Agustsson and R. Timofte. *NTIRE 2017 Challenge on Single Image Super-Resolution: Dataset and Study* (DIV2K). CVPRW 2017.
