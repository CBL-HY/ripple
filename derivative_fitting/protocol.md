# Section 5 Protocol: Function-Value and Derivative Fitting on 1D Analytic Signals (RQ2)

**Status: round-2 pilot rules (not yet frozen).** The pilot uses only validation signals and makes decisions according to the rules written in advance in Section 6. Freezing requires the author's confirmation; after freezing, nothing else changes except the modifications recorded in Section 9 "Change log".

- Round-1 pilot: `5_0_pilot.ipynb`, results in `results/pilot/`; the protocol and code snapshot from that time are in `results/pilot/round1_snapshot/`.
- Round-2 pilot: `5_1_pilot_round2.ipynb`, results in `results/pilot_r2/`.
- Machine-readable version: `protocol.json`. Shared code: `sec5_utils.py`.

**Describing network depth.** Throughout this document, depth is described by the "number of activation layers" L. Its correspondence with `MLPNet(num_hidden_layers=k)` is **L = k + 1**: the network consists of a 1->w linear layer + k w->w linear layers (each linear layer followed by an activation) + a w->1 linear output layer. For example, "2L*32" means `num_hidden_layers=1, hidden_features=32`. The image network in Section 4 is 4L*256.

---

## 1. Models

Same as Section 4: a=0.25, b=40, beta=20 for Softplus-gated; the controlled variants use their respective balanced initializations (`init_mode="balanced"` in `MLPNet`; the first layer is also initialized with q=1, consistent with Section 4). SIREN omega_0=70 and FINER omega_0=80 are the defaults, each with its original initialization; P5 checks whether these two values are clearly unsuitable for the selected network.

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
| `VAL_A` | $\sin(23x+0.7)$ | P1, P5, learning-rate selection, P3, P4 |
| `VAL_B` | $\lvert x+0.29\rvert\cos(16x+0.4)$ ($C^0$) | P1, P5, learning-rate selection, P3, P4 |
| `VAL_omega` | $\sin(\omega x+0.7)$, omega  in  candidate set | P2 |

P2 uses the test frequencies plus a phase, so its difficulty is close to that of the test signals. This is intentional: the frequency range is determined without looking at test results.

## 3. Training

- **Grid:** The training grid consists of the midpoints of $N_\text{train}$ cells on $[-1,1]$, plus a fixed jitter of +/-h/4 (rng seed 0), shared by all runs. Full-batch training. $N_\text{train}$ is determined by P3.
- **Loss:** $\mathcal L_m=\overline{|D^mf_\theta-D^mu|^2}\big/\overline{|D^mu|^2}$ (averaged over training points). Since Adam is essentially invariant to constant rescaling of the loss, this normalization only affects the logged values and the comparability of learning rates across signals.
- **Derivatives:** Network derivatives use autodiff; true derivatives use analytic formulas. Ripple's m=2 derivative is the classical derivative in the almost-everywhere sense. No anchor term is added to the training objective.
- **Optimizer:** Adam (beta=(0.9, 0.999), eps=1e-8), **constant learning rate**, no schedule.
- **Evaluation endpoint (robust endpoint, from round 2 on):**
  - During training, the parameters at the lowest full-batch training loss are saved per member, called the **best checkpoint**. This is the primary evaluation target.
  - The parameters at the last step are also evaluated, called the **final checkpoint**, and reported as a secondary result.
  - The best checkpoint is selected solely by the training loss $\mathcal L_m$, **without using any error on the evaluation grid**.
  - The loss computed at iteration t corresponds to the parameters after t-1 completed updates. The update count at the best checkpoint and the corresponding training loss are recorded.
  - The difference between best and final, $\Delta_\text{bf}=\log_{10}e_\text{final}-\log_{10}e_\text{best}$, and the training-loss curves are reported as measures of training stability. This way, differences in stability between models are not masked by the best checkpoint.
- **Architecture and budget:** The network architecture is determined by P1 and the number of steps by P4.
- **Parallelization:** Multiple runs with the same (model, architecture, supervision order) are packed into a batched MLP and trained in parallel, which is equivalent to training them one by one (see the `sec5_utils.py` documentation). Precision is float32.

## 4. Learning Rate

- Grid {1e-4, 3e-4, 1e-3, 3e-3}, signals `VAL_A`, `VAL_B`, seeds 1001-1003, 8000 steps, best checkpoint.
- **Data source:** Ripple's learning rates are taken directly from the P1 runs on the selected architecture. The learning rates of SIREN and FINER are taken from the P5 runs at the selected omega_0 (when omega_0 is the default, they likewise come from P1). These runs use exactly the signals, grid, seeds and number of steps specified in this section; no separate training is done.
- **Selection criterion:** The $\log_{10}$ same-order evaluation error is first median-aggregated over seeds, then averaged over the two validation signals; the lowest is selected. Diverged runs are counted as worst.
- **Boundary rule:** If the best learning rate lies on the grid boundary, extend the grid outward by one step (3e-5 or 1e-2), run that extra value, and select again. If it is still on the boundary, record this and do not extend further.
- **Inheritance rule (main protocol):** Symmetric with Section 4: SIREN, FINER and Ripple are selected separately for each order; Ungated and Softplus-gated inherit Ripple's learning rate for that order. The individually optimal learning rates of the two controlled baselines are given as a sensitivity analysis in Appendix B.
- P2-P4 use the learning rates selected in this section, including the inheritance rule. The round-1 pilot used each model's own optimal learning rate.

## 5. Evaluation

- **Evaluation grid:** 16384 equispaced points on $[-1,1]$, not coinciding with the training points. The interior error (only $|x|<0.95$) is also reported separately.
- **Cross-order matrix:** Row m is the training order, column k is the evaluation order.

$$e_{mk}=\frac{\overline{|P_{m,k}(D^kf_\theta-D^ku)|^2}}{\overline{|D^ku|^2}}$$

  $P_{m,k}$ is the null-space projection: for k<m, subtract the least-squares-optimal polynomial of degree (m-k-1); for k>=m, no projection is applied. This is an oracle projection and thus an optimistic form of evaluation.
- Report $\log_{10}e_{mk}$; the main results use the best checkpoint, with the final checkpoint reported alongside.
- **Seeds:** Test runs use seeds 101-105. The pilot uses 1001-1003.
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

## 6. Pilot Rules (round 2, `5_1_pilot_round2.ipynb`, validation signals only)

Common settings for all pilot experiments:
- Learning-rate grid {1e-4, 3e-4, 1e-3, 3e-3}, seeds 1001-1003.
- The evaluation target is the best checkpoint; the final checkpoint and $\Delta_\text{bf}$ are reported alongside.
- The cell metric e is the seed-median same-order evaluation error.

**P1 Network size (re-check).**
- Purpose: establish an experimental setting suited to studying how gating affects fitting at different orders, rather than maximizing the performance gap between models. Very high fitting accuracy of an individual model neither indicates excess capacity nor constitutes a reason to eliminate that architecture.
- Candidates: only re-check **2L*16, 2L*32, 2L*64** (`num_hidden_layers=1`). Rationale in Section 10: round-1 data show that only at 2L are all three controlled variants in an effective learning regime at all three orders. No full architecture search is done again.
- Setup: signals `VAL_A`, `VAL_B`, $N_\text{train}=1024$, 8000 steps, all five models run. External baselines use the default omega_0, serve only as context, and do not take part in the selection.
- Metric: each (model, architecture, order) uses its own optimal learning rate, to assess "whether it can learn"; selection as in Section 4.
- **Learnability** score $L$: among the 3 controlled variants * 3 orders = 9 combinations, the number of combinations satisfying $\log_{10}e\le-1$ on both signals.
- **Common failure** count $C$: among the 3 orders * 2 signals = 6 combinations, the number of combinations in which all three controlled variants have $\log_{10}e>-1$.
- The -1 here is a scoring threshold, not an elimination criterion. Learning failures caused by gating may themselves be research findings, so architectures with $L<9$ can still be selected.
- **Selection order:** largest $L$ -> smallest $C$ -> smallest width (Simplicity). The size of the gap between models is not used as a criterion.
- **Also reported (not used for selection):** best and final errors for all candidates and all models; the worst value across seeds; $\Delta_\text{bf}$; whether the optimal learning rate lies on the grid boundary.

**P5 omega_0 of the external baselines (on the P1 architecture).**
- SIREN omega_0  in  {10, 30, 70}, FINER omega_0  in  {10, 30, 80}; signals `VAL_A`, `VAL_B`. The default values are taken directly from the P1 runs without retraining.
- By default the Section 4 values are kept. Another value is adopted only if it beats the default by more than one order of magnitude (the $\log_{10}e$ averaged over the two signals is lower by more than 1) on at least 2 of the 3 orders; if several candidates qualify, the one with the best average over the three orders is taken.

**Learning-rate selection (Section 4).** Done after P5 and before P2.

**P2 Frequency range (P1 architecture, omega_0 from P5, learning rates from Section 4).**
- Signals are `VAL_omega`, omega  in  {4, 8, 16, 32, 64, 128}.
- An omega is retained if it satisfies both:
  - (a) not all 5 models * 3 orders have e <1e-6;
  - (b) at least one model has e<0.1 at m=0.
- Test frequency set = the retained omega values.

**P3 Number of training points (the largest omega retained in P2 is denoted omega_max).**
- Signals are $\sin(\omega_\text{max}x+0.7)$ and `VAL_B`; $N_\text{train}$  in  {256, 512, 1024, 2048, 4096}.
- Choose the smallest N that satisfies both:
  - (a) $\log_{10}e_N-\log_{10}e_{4096}\le0.2$ on >=90% of the (model, order, signal) cells, and no cell exceeds 0.5;
  - (b) at least 20 points per period at omega_max.
- If no N qualifies, take 4096.

**P4 Number of training steps (N from P3).**
- Signals are `VAL_A`, `VAL_B`; train for 16000 steps, evaluating at {1000, 2000, 4000, 8000, 16000} steps.
- If $\log_{10}e_{8000}-\log_{10}e_{16000}\le0.2$ on >=80% of cells, the budget is set to 8000 steps ("near plateau"); otherwise it is set to 16000 steps, and the main text notes that it is a "fixed budget".

If new problems are found during the pilot, first report the problem and a recommendation; do not unilaterally expand the candidate range, add research tasks, or change key experimental conditions.

## 7. Run Order

1. Round-2 pilot: P1 -> P5 -> learning-rate selection -> P2 -> P3 -> P4; rules in Section 6.
2. Freeze `protocol.json` after the author's confirmation.
3. Test runs.
4. Analysis: 5.2 diagonal; 5.3 off-diagonal and Prediction 1.

The beta sweep in 6.2 reuses the same protocol, only replacing the models with Softplus-gated at beta  in  {1, 5, 10, 20, 50, 100}.

## 8. Outputs

- `results/pilot/`: round-1 pilot, preserved in full, not overwritten.
- `results/pilot_r2/`: raw records of the round-2 pilot (`P*.csv`, `P*_loss.csv`, per-job cache) and `pilot_decisions.json`.
- `results/main/`: test-run results.

## 9. Change Log

- **2026-11-29 Round-1 pilot completed** (`5_0_pilot.ipynb`, results in `results/pilot/`). The decisions given by the rules (4L*128, omega_0=10/10, N=4096, 16000 steps) were **not frozen**, for three reasons:
  1. Adam with a constant learning rate frequently shows loss spikes near the error floor (single jumps of 1-7 orders of magnitude); looking only at the last step, the median over 2 seeds mainly reflects noise. The P3 and P4 decisions were therefore determined by noise.
  2. P1 rule (b) only checks m=0. On the architecture selected by the rules, Ripple at m=1 and all three controlled variants at m=2 fail to learn (e~=1), so the controlled comparison loses its information content.
  3. Candidate depths: the design in the original conversation said "depth {2, 3}" without specifying whether this meant activation layers or `num_hidden_layers`. When the protocol was written, it was expanded to `num_hidden_layers`  in  {1, 2, 3}, i.e. 2/3/4L, so as to include the Section 4 depth. This expansion was not stated in advance.
- **2026-11-29 Round-2 rules** (modified per the author's instructions):
  1. **P1 design principles changed to Learnability / Discriminability / Simplicity** (Section 6). Two old rules are dropped: "any cell with e<1e-6 eliminates the architecture" and "among qualifying architectures, take the one with the most parameters". Reason: old condition (a) penalized only high accuracy, not failure, and in round 1 it effectively rewarded training failure.
  2. **P1 candidates narrowed** to 2L*{16, 32, 64}; re-check only, no full search. Reason in Section 10.
  3. **Evaluation endpoint changed to the best checkpoint** (selected by full-batch training loss); the final checkpoint and $\Delta_\text{bf}$ are reported alongside. The learning rate remains constant. Reason: in round 1, the last-step errors were dominated by Adam's loss spikes.
  4. **Pilot seeds increased from 2 to 3** (1001-1003).
  5. **Depth uniformly described by the number of activation layers L**, with L = `num_hidden_layers` + 1 stated explicitly.
  6. **How learning-rate selection is carried out**: directly use the P1/P5 runs on the selected architecture (conditions exactly as in Section 4), and place it before P2, so that P2-P4 use the official learning rates and inheritance rule. The selection criterion of Section 4 is unchanged.
  - The research questions, target signals, activation-function parameters, initialization schemes and evaluation metrics are all unchanged.

## 10. Preliminary Observations (round 1; candidates for appendix analysis)

**Data and limitations.** Source: `results/pilot/P1.csv`. Conditions: 8000 steps, last step (not the best checkpoint), 2 seeds per cell, each model with its own optimal learning rate, external baselines at omega_0=70/80. Because of Adam's loss spikes, individual cell values are noticeably noisy. The following are only **empirical observations**; they have neither been re-checked with the robust endpoint nor tested with dedicated depth experiments.

| Observation | 2L | 3L | 4L |
|---|---|---|---|
| Ripple, m=1 | -2.0 to -3.4 | -0.9 to -3.1 | ~=0 (all widths) |
| Ripple, m=2 | -1.9 to -2.6 | -0.8 to -1.5 | about -0.7 to 0.1 |
| Ungated, m=2 | -3.6 to -6.2 | -1.6 to -5.4 | -2.6 to 0.1 (~=0 for w>=64) |
| Softplus-gated, m=2 | -1.4 to -5.2 | 0.0 to -2.0 | 0.2 to 1.4 |
| Three controlled variants, m=0 | -3.8 to -6.8 | -3.3 to -6.7 | -2.3 to -5.2 |

Values in the table are the ranges of $\log_{10}e$ over the two validation signals.

- **O1 (observation):** Ripple's first-derivative fitting degrades severely in deeper networks. At 4L, e~=1 at all widths. In the round-1 P4 run (4L*128), the training loss drops to and stays at $\mathcal L_1\approx1$ within roughly the first 100 steps.
- **O2 (observation):** Second-derivative fitting of all three controlled variants worsens with depth, most notably for Softplus-gated and Ripple.
- **O3 (observation):** Function-value fitting (m=0) is relatively less affected by depth, mostly degrading by 1-2 orders of magnitude, but remaining in the effective learning regime.
- **Mechanistic hypotheses (unverified, not conclusions):**
  - H1: Each layer amplifies the input derivative by about $1+ab\cos(bz)$ (up to about 11*), and the second derivative additionally carries terms of order $ab^2$ (about 400). The balanced initialization only balances the second moments of the function value and the first derivative; it does not control the scale of higher-order derivatives.
  - H2: Ripple exhibits the trivial solution $f'\equiv0$ at m=1. This solution may correspond to a large fraction of inactive ReLU units, an absorbing state specific to gating.
  - Both require dedicated experiments to test, e.g. the fraction of dead units and how per-layer derivative scales change with depth. These experiments are not being carried out at present.
