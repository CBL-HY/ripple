# Section 5 Protocol: Function-Value and Derivative Fitting on 1D Analytic Signals (RQ2)

This document was finalized before looking at any test-signal results. The pilot (`5_0_pilot.ipynb`) uses only validation signals and automatically makes decisions according to the rules written in advance in Section 6 of this document; the results are written to `results/pilot/pilot_decisions.json` and then frozen into `protocol.json`. After freezing, nothing else changes except the modifications recorded in Section 9 "Change log".

Machine-readable version: `protocol.json`. Shared code: `sec5_utils.py`.

---

## 1. Models

Same as Section 4: a=0.25, b=40, beta=20 for Softplus-gated; the controlled variants use their respective balanced initializations (`init_mode="balanced"` in `MLPNet`; the first layer is also initialized with q=1, consistent with Section 4). SIREN omega_0=70, FINER omega_0=80, both with their original initializations; pilot P5 checks whether these two values are clearly unsuitable in 1D.

| Model | Role |
|---|---|
| SIREN, FINER | External baselines; appear only in 5.2 |
| Ripple | Main object of study |
| Ungated | Control: whether gating is introduced |
| Softplus-gated | Control: whether the gating is smooth |

**FINER derivatives.** By default FINER detaches the scale $|z|+1$, so the x-derivative obtained by autodiff is not the true derivative of the network function. Therefore:
- m=0 training keeps the original detach (consistent with Section 4);
- m>=1 training and all evaluations use exact derivatives (no detach).

## 2. Target Signals

Domain $x\in[-1,1]$. $u=e(x)\,c(x)$, where the carrier is $c=\sin(\omega x+\varphi)$ or $\cos(\omega x+\varphi)$ and the envelope is $e\in\{1,\ (x-x_0),\ |x-x_0|\}$.

### 2.1 Test signals (run only after freezing)

**Frequency axis:** $\sin(\omega x)$, with omega taken from the candidate set {4, 8, 16, 32, 64, 128}, determined by P2.

**Regularity axis:** $\omega=16$, $x_0=0.137$, two pairs of targets. Each pair differs only by a sign flip on the $x<x_0$ side, so the envelopes and spectra are nearly identical:

| Name | Target | Regularity |
|---|---|---|
| `lin_sin` | $(x-x_0)\sin(16x)$ | Smooth (C1 control) |
| `abs_sin` | $\lvert x-x_0\rvert\sin(16x)$ | $C^1$, $u''$ jumps at $x_0$ |
| `lin_cos` | $(x-x_0)\cos(16x)$ | Smooth (C0 control) |
| `abs_cos` | $\lvert x-x_0\rvert\cos(16x)$ | $C^0$, $u'$ jumps at $x_0$ (kink) |

If P2 excludes omega=16, the regularity axis instead uses the omega in the retained set closest to 16.

**The m=2 cell for $C^0$ targets.** The analytic $u''$ keeps only the almost-everywhere part and drops the $2\cos(\omega x_0)\,\delta(x-x_0)$ term, so this cell is not identifiable: $u$ cannot be recovered even with an affine projection. Results are computed and reported as usual, but are marked as "non-identifiable control" in all tables and do not enter the main conclusions of 5.2/5.3.

### 2.2 Validation signals (used for the pilot and learning-rate selection; no overlap with the test signals)

| Name | Target | Use |
|---|---|---|
| `VAL_A` | $\sin(23x+0.7)$ | P1, P3, P4, P5, learning-rate selection |
| `VAL_B` | $\lvert x+0.29\rvert\cos(16x+0.4)$ ($C^0$) | P1, P3, P4, P5, learning-rate selection |
| `VAL_omega` | $\sin(\omega x+0.7)$, omega  in  candidate set | P2 |

P2 uses the test frequencies plus a phase, so its difficulty is close to that of the test signals. This is intentional: the frequency range is determined without looking at test results.

## 3. Training

- **Grid:** The training grid consists of the midpoints of $N_\text{train}$ cells on $[-1,1]$, plus a fixed jitter of +/-h/4 (rng seed 0), shared by all runs. Full-batch training. $N_\text{train}$ is determined by P3.
- **Loss:** $\mathcal L_m=\overline{|D^mf_\theta-D^mu|^2}\big/\overline{|D^mu|^2}$ (averaged over training points). Since Adam is essentially invariant to constant rescaling of the loss, this normalization only affects the logged values and the comparability of learning rates across signals.
- **Derivatives:** Network derivatives use autodiff; true derivatives use analytic formulas. Ripple's m=2 derivative is the classical derivative in the almost-everywhere sense. No anchor term is added to the training objective.
- **Optimizer:** Adam (beta=(0.9, 0.999), eps=1e-8), constant learning rate, no schedule.
- **Architecture and budget:** The network architecture is determined by P1 and the number of steps by P4.
- **Parallelization:** Multiple runs with the same (model, architecture, supervision order) are packed into a batched MLP and trained in parallel, which is equivalent to training them one by one (see the `sec5_utils.py` documentation). Precision is float32.

## 4. Learning Rate (done after freezing, before the test runs)

- Symmetric with Section 4: on `VAL_A` and `VAL_B`, learning rates are selected for SIREN, FINER and Ripple separately for each supervision order, grid {1e-4, 3e-4, 1e-3, 3e-3}, 2 seeds each.
- Selection criterion: the $\log_{10}$ same-order evaluation error is first median-aggregated over seeds, then averaged over the two validation signals; the lowest is selected. Diverged runs are counted as worst.
- Ungated and Softplus-gated inherit Ripple's learning rate for that order (main protocol). In addition, their individually optimal learning rates are given as a sensitivity analysis in Appendix B.
- If the best learning rate lies on the grid boundary, extend the grid outward by one step, select again, and record this.

## 5. Evaluation

- **Evaluation grid:** 16384 equispaced points on $[-1,1]$, not coinciding with the training points. The interior error (only $|x|<0.95$) is also reported separately.
- **Cross-order matrix:** Row m is the training order, column k is the evaluation order.

$$e_{mk}=\frac{\overline{|P_{m,k}(D^kf_\theta-D^ku)|^2}}{\overline{|D^ku|^2}}$$

  $P_{m,k}$ is the null-space projection: for k<m, subtract the least-squares-optimal polynomial of degree (m-k-1); for k>=m, no projection is applied. This is an oracle projection and thus an optimistic form of evaluation.
- Report $\log_{10}e_{mk}$.
- **Seeds:** Test runs use seeds 101-105. The pilot uses 1001, 1002.
- **Statistical unit:** Each (model, target, row, column) is first median-aggregated over seeds, with the IQR reported. Contrasts are defined as:

$$G_{mk}=\log_{10}e^{R}_{mk}-\log_{10}e^{U}_{mk}\ (\text{gating}),\qquad S_{mk}=\log_{10}e^{R}_{mk}-\log_{10}e^{S}_{mk}\ (\text{smoothness})$$

  A positive value means Ripple is worse. The secondary contrast is Softplus - Ungated.
  - Confidence intervals: seed bootstrap (seeds resampled independently for each of the two models), 10000 resamples, 95% CI, with the difference of medians as the statistic.
  - Differences within a single condition are judged with the 2*SE rule of Section 4 (SE computed on $\log_{10}e$).
  - Across conditions, only directional consistency is reported, e.g. "for how many omega $G_{22}>G_{11}>G_{00}$ holds"; no cross-condition significance test is performed.
- **Test of Prediction 1 in 5.3:**
  - For Ripple's m=2 runs, decompose $f_\theta=\iint f''_{\theta,\text{a.e.}}+J_\theta$. The first term is obtained by numerically double-integrating, on a dense grid, the $f''$ given by autodiff.
  - Report the magnitudes of $\|P(\iint f''_\text{a.e.}-u)\|$ and $\|PJ_\theta\|$ (with the same denominator as $e_{20}$).
  - Switching points are located with two methods that cross-validate each other: discontinuity detection of $f'$ on a $2^{20}$-point grid, and per-neuron pre-activation zero crossings.
  - The smooth variants have $J\equiv 0$ and serve as controls.
- **Reserved for 6.3:** m=0 errors are stratified by quintiles of $|u'(x)|$, as the 1D counterpart of the image-gradient stratification; for regularity targets, errors inside and outside the kink window $|x-x_0|<0.05$ are additionally reported.

## 6. Pilot Rules (`5_0_pilot.ipynb`, validation signals only)

Common settings for all pilot experiments:
- Learning-rate grid {1e-4, 3e-4, 1e-3, 3e-3}, seeds 1001, 1002.
- The cell metric is "the seed-median same-order evaluation error e at the optimal learning rate". The optimal learning rate is selected per (model, architecture, order), as in Section 4.
- The saturation threshold is 1e-6.

**P1 Network size.**
- Grid: MLPNet `num_hidden_layers`  in  {1, 2, 3} (i.e. 2/3/4 activation layers) * width {16, 32, 64, 128}; signals are `VAL_A`, `VAL_B`; $N_\text{train}=1024$, 8000 steps.
- An architecture qualifies if it satisfies both:
  - (a) no (model, order, signal) cell has e<1e-6 (no excess capacity);
  - (b) the best model at m=0 has e<=1e-2 on both signals (capacity not too small).
- Among qualifying architectures, take the one with the most parameters; on ties, the deeper one. If no architecture qualifies, among those satisfying (b) take the one with the fewest saturated cells; if still tied, the one with more parameters.

**P5 omega_0 of the external baselines (on the P1 architecture).**
- SIREN omega_0  in  {10, 30, 70}, FINER omega_0  in  {10, 30, 80}; signals are `VAL_A`, `VAL_B`.
- By default the Section 4 values are kept. Another value is adopted only if it beats the default by more than one order of magnitude (the $\log_{10}e$ averaged over the two signals is lower by more than 1) on at least 2 of the 3 orders; if several candidates qualify, the one with the best average over the three orders is taken.

**P2 Frequency range (P1 architecture, P5 omega_0, P1 optimal learning rates).**
- Signals are `VAL_omega`, omega  in  {4, 8, 16, 32, 64, 128}.
- An omega is retained if it satisfies both:
  - (a) not all 5 models * 3 orders have e <1e-6;
  - (b) at least one model has e<0.1 at m=0.
- Test frequency set = the retained omega values.

**P3 Number of training points (P1 architecture; the largest omega retained in P2 is denoted omega_max).**
- Signals are $\sin(\omega_\text{max}x+0.7)$ and `VAL_B`; $N_\text{train}$  in  {256, 512, 1024, 2048, 4096}.
- Choose the smallest N that satisfies both:
  - (a) $\log_{10}e_N-\log_{10}e_{4096}\le0.2$ on >=90% of the (model, order, signal) cells, and no cell exceeds 0.5;
  - (b) at least 20 points per period at omega_max.
- If no N qualifies, take 4096.

**P4 Number of training steps (P1 architecture, N from P3).**
- Signals are `VAL_A`, `VAL_B`; train for 16000 steps, evaluating at {1000, 2000, 4000, 8000, 16000} steps.
- If $\log_{10}e_{8000}-\log_{10}e_{16000}\le0.2$ on >=80% of cells, the budget is set to 8000 steps ("near plateau"); otherwise it is set to 16000 steps, and the main text notes that it is a "fixed budget".

## 7. Run Order

1. Pilot P1 -> P5 -> P2 -> P3 -> P4; rules in Section 6.
2. Freeze `protocol.json`.
3. Learning-rate selection (Section 4).
4. Test runs.
5. Analysis: 5.2 diagonal; 5.3 off-diagonal and Prediction 1.

The beta sweep in 6.2 reuses the same protocol, only replacing the models with Softplus-gated at beta  in  {1, 5, 10, 20, 50, 100}.

## 8. Outputs

- `results/pilot/`: raw pilot records (`P*.csv`, `P*_loss.csv`) and `pilot_decisions.json`.
- `results/lr/`: learning-rate selection results.
- `results/main/`: test-run results.

## 9. Change Log

- 2026-11-29 Round-1 pilot completed (`5_0_pilot.ipynb`, results in `results/pilot/`). The decisions given by the rules (4 activation layers * 128, omega_0=10/10, N=4096, 16000 steps) are **not frozen for now**, for three reasons:
  1. Adam with a constant learning rate frequently shows loss spikes near the error floor (single jumps of 1-7 orders of magnitude); looking only at the last step, the median over 2 seeds mainly reflects noise. The P3 and P4 decisions were therefore determined by noise.
  2. P1 rule (b) only checks m=0. On the architecture selected by the rules, Ripple at m=1 and all three controlled variants at m=2 fail to learn (e~=1), so the controlled comparison loses its information content. The P1 data show that this failure worsens with depth; with 2 activation layers, all three orders can be learned.
  3. The rules therefore need to be modified (endpoint definition, P1 learnability condition), after which P1-P4 will be rerun. The modifications are to be determined.
