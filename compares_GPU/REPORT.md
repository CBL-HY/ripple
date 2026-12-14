# GPU Experiment Summary: Ripple(a=1/4,b=40) vs. SIREN

Date: 2026-11-23. All training was actually run on two NVIDIA GeForce RTX 3090 Ti GPUs, using the project-local `conda/envs/act_func/bin/python`. This report covers all 11 tasks of the original `compares`.

**This round completed 110 main training runs (11 tasks * 2 models * 5 seeds), plus 176 independent learning-rate trials and 10 Helmholtz learning-rate sensitivity runs; each main training run is 12000 steps.** The tasks remain explicitly labeled reduced-scale benchmarks and cannot serve as a reproduction of the SIREN paper's real data, full network scale, or full budget. The GPUs make more training feasible; the improvement in reliability comes from the budget, sampling, independent tuning, and verification, not from the GPUs themselves.

## 1. Main Results

On the fixed, independent test set, SIREN has the lower mean relative L2 on 11/11 tasks and Ripple on 0/11. This count describes only the current data, initialization, and training procedure; whether each task was learned well must also be judged from the absolute error values, seed-to-seed variation, convergence curves, and PDE residuals.

relative L2 = ||prediction-ground truth||_2/||ground truth||_2; lower is better. A zero output has relative L2 of 1. The table shows the mean +/- sample standard deviation over 5 seeds. Paired difference Delta=Ripple-SIREN; a positive value means SIREN is lower. The 95% interval is a paired t-interval with n=5, without multiple-comparison correction across the 11 tasks, and is not to be taken as a significance claim of general superiority.

|Task|SIREN relative L2 v|Ripple relative L2 v|Mean paired Delta [95% interval]|
|---|---:|---:|---:|
|Music audio|0.0079263 +/- 0.00685|0.41757 +/- 0.0169|0.4096 [0.3872, 0.4321]|
|Speech audio|0.077547 +/- 0.00864|0.078403 +/- 0.00381|0.0008559 [-0.01376, 0.01548]|
|Video representation|0.0013115 +/- 0.000577|0.033854 +/- 0.0107|0.03254 [0.01958, 0.04551]|
|Gradient-supervised reconstruction|0.00069373 +/- 0.000231|0.99997 +/- 7.01e-06|0.9993 [0.999, 0.9996]|
|Laplacian-supervised reconstruction|0.0014264 +/- 0.000604|1 +/- 1.18e-05|0.9986 [0.9978, 0.9993]|
|Gradient-field blending edit|0.00083173 +/- 0.000252|0.99993 +/- 3e-05|0.9991 [0.9988, 0.9994]|
|SDF / Eikonal|0.0059494 +/- 0.00115|0.98675 +/- 0.0756|0.9808 [0.8874, 1.074]|
|Helmholtz forward problem|0.20092 +/- 0.447|1 +/- 2.65e-06|0.7991 [0.2444, 1.354]|
|Wave equation|0.0010549 +/- 0.000291|0.99998 +/- 1.44e-05|0.9989 [0.9986, 0.9993]|
|Helmholtz coefficient inversion|0.0020714 +/- 0.000573|0.99999 +/- 1.46e-05|0.9979 [0.9972, 0.9986]|
|Function prior / hypernetwork|0.19874 +/- 0.00296|0.92193 +/- 0.0443|0.7232 [0.6694, 0.777]|

Interpretation of key numbers:

- Music clip: SIREN mean SNR 45.965 dB, Ripple 7.591 dB. The music ranking from the short-budget CPU round should be reconsidered in light of this round's longer-budget results.
- Speech clip: the paired error-difference interval is [-0.01376, 0.01548]; it contains 0, so this round cannot reliably distinguish which is better.
- Inversion: true m=2, SIREN mean m=1.9722, Ripple mean m=1.0643; the coefficient error must be considered, not just the wavefield fit.
- Function prior: mean MSE with correct/shuffled context is SIREN 0.010252/0.51346 and Ripple 0.22098/0.29329; shuffled context is used to check whether predictions depend on the given observations.
- For PDE/SDF tasks, a relative L2 close to 1 cannot be called a successful solve, even if some constraint loss or surface-value error is small; this reflects the outcome of the current optimization procedure and does not prove that the activation lacks expressive power.

![Main results](figures/comparison.png)

Large diamonds are means and small dots are results of individual training seeds; the vertical axis is log-scale. Numerical means and standard deviations are given in the table.

## 2. Data, Models, and Fairness

This round directly imports `modules_mlp.MLPNet` from the parent directory. Ripple uses `relu(x+.25 sin(40x))` with its native `ripple_init(a=.25,b=40)`; SIREN uses `sin(30x)`, `sine_init`, and the first-layer initialization. Ripple was not smoothed or modified. Architectures are identical within each task pair; what is compared is "activation + its matching initialization". Source-file SHA256 hashes, Python/PyTorch/CUDA versions, and GPU models are in `environment_sine.json` and `environment_ripple.json`.

Plain INR: 3 hidden layers of width 64 and a linear output. Hypernetwork task: a 3-layer width-32 INR, a 3->64->64->32 set encoder, and a linear hypernetwork that generates increments for all INR parameters. Both models have the same parameter count and the same optimization opportunity.

Each of the two GPUs runs one model; independent seeds are batched via vmap with no parameter sharing, and losses are summed so that each network receives its own gradients. Agreement of losses and parameter gradients between batched and single-model execution has been verified. Training uses float32, no AMP, TF32 disabled, and deterministic algorithms enabled; second-order derivative diagnostics are switched to float64.

|Item|Previous CPU round|This GPU round|
|---|---|---|
|Main random seeds|3|5 (0-4)|
|Main steps|600|12000; all runs reach the cap, then checkpoints are selected on the validation set|
|Plain INR width|32|64|
|Learning rate|Fixed 1e-4|Selected independently per task and model from 3e-5 / 1e-4 / 3e-4 / 1e-3|
|Tuning seeds and budget|None|100, 101; 3000 steps per candidate|
|Optimizer/schedule|Adam, fixed learning rate|Adam, cosine decay to 10% of initial value|
|In-domain training points/step|128|512 (video 2048)|
|Boundary/surface points/step|64|256|
|Audio samples/step|256|1024, with replacement|
|Plain test points|4096|16384; all models share the same test set|
|Hypernetwork training functions / functions per step|64 / 1|256 / 4|
|Hypernetwork context points|32|64|
|Hypernetwork test functions|16|64, 512 query points per field|
|Second-order diagnostics|AD and FD at slightly different coordinates|float64 AD/FD at identical coordinates, step sizes .01/.003/.001|

Validation is run every 500 steps. Tuning selects the initial learning rate by the mean, over the two tuning seeds, of the "best fixed-validation constraint loss"; in main training each seed independently selects the checkpoint with the lowest validation loss. PDE validation uses only the derivative, boundary, initial-condition, and receiver constraints from the training definition, never the full-domain true solution or the true inversion coefficient, to select models. Audio is a fit to training samples and is validated on all fitted samples; it is not described as generalization to unseen audio. The main test random stream is independent of training and validation and is not used for tuning or checkpoint selection.

Gradient-type losses are gradient MSE + the squared value at the origin. The squared Laplacian residual is divided by (2pi^2)^2; for Helmholtz it is divided by (2pi^2-m_true)^2, plus 10*boundary MSE. Inversion additionally adds 10*receiver MSE; m_true appears only in the known source scale and is not used as coefficient supervision. The squared wave residual is divided by pi^4, plus 10*initial-value MSE, initial-velocity MSE, and 10*boundary MSE. SDF: 10*surface-value MSE + normal MSE + Eikonal MSE + .1 mean(exp(-50|u|)). These constraints and weights are the same as in the previous CPU round.

## 3. Per-Task Results

All errors are evaluated directly on the network output, with no post hoc constant shift, SDF sign flip, or pixel clipping. Examples always use seed 0; video shows t=0, SDF shows z=0, and the function prior shows the first test function; examples were not cherry-picked by performance. For audio SNR, video PSNR, and sign_accuracy, higher is better; for all other error metrics, lower is better. Wave gradients use the normalized time t.

### Music audio

The first 2048 samples of the official gt_bach.wav (resampled to 8 kHz, about 0.256 s), peak-normalized. SNR measures the fit to training samples; the full piece and unseen audio are not evaluated.

Parameter count per model: 8513. Selected initial learning rate: SIREN=0.001, Ripple=0.001.

|Metric|SIREN (mean +/- SD)|Ripple (mean +/- SD)|
|---|---:|---:|
|mse|7.1926e-06 +/- 1.09e-05|0.012512 +/- 0.00102|
|relative_l2|0.0079263 +/- 0.00685|0.41757 +/- 0.0169|
|max_abs_error|0.016534 +/- 0.0155|0.60334 +/- 0.1|
|snr_db|45.965 +/- 11.2|7.5909 +/- 0.348|

|Seed|SIREN relative L2|Ripple relative L2|SIREN selected step|Ripple selected step|
|---|---:|---:|---:|---:|
|0|0.00559081|0.406026|7000|12000|
|1|0.00712959|0.440827|7000|12000|
|2|0.0192043|0.408643|7000|12000|
|3|0.00711435|0.430022|7500|12000|
|4|0.000592346|0.402352|7500|12000|

sine: the mean best validation constraint loss went from 0.039822 at step 6000 to 7.1925e-06 at the end, a 100.0% decrease over the second half; ripple: the mean best validation constraint loss went from 0.034512 at step 6000 to 0.012512 at the end, a 63.7% decrease over the second half. These changes are used to judge whether training was still improving; they do not prove that a global optimum was reached.

![Music audio example](figures/audio_bach.png)

### Speech audio

A speech clip of the same length from the official gt_counting.wav; uses the same preprocessing and evaluation definitions as the music task.

Parameter count per model: 8513. Selected initial learning rate: SIREN=0.001, Ripple=0.001.

|Metric|SIREN (mean +/- SD)|Ripple (mean +/- SD)|
|---|---:|---:|
|mse|0.00029879 +/- 6.4e-05|0.00030299 +/- 2.97e-05|
|relative_l2|0.077547 +/- 0.00864|0.078403 +/- 0.00381|
|max_abs_error|0.080568 +/- 0.0164|0.087048 +/- 0.00633|
|snr_db|22.254 +/- 1.01|22.122 +/- 0.418|

|Seed|SIREN relative L2|Ripple relative L2|SIREN selected step|Ripple selected step|
|---|---:|---:|---:|---:|
|0|0.087002|0.0743879|12000|12000|
|1|0.0642891|0.0839534|12000|12000|
|2|0.0809613|0.0802005|12000|12000|
|3|0.0810346|0.0778166|12000|12000|
|4|0.074446|0.0756542|12000|12000|

sine: the mean best validation constraint loss went from 0.00091757 at step 6000 to 0.00029879 at the end, a 67.4% decrease over the second half; ripple: the mean best validation constraint loss went from 0.00066952 at step 6000 to 0.00030299 at the end, a 54.7% decrease over the second half. These changes are used to judge whether training was still improving; they do not prove that a global optimum was reached.

![Speech audio example](figures/audio_counting.png)

### Video representation

A continuous grayscale synthetic video u=.5+.25 sin(3pi(x-.3t))cos(2piy)+.25 exp(-12[(x-.5t)^2+(y+.3t)^2]). Testing uses space-time coordinates not used in training, with a PSNR range of 1; this is not the cat/bikes video from the original paper.

Parameter count per model: 8641. Selected initial learning rate: SIREN=0.001, Ripple=0.001.

|Metric|SIREN (mean +/- SD)|Ripple (mean +/- SD)|
|---|---:|---:|
|mse|5.612e-07 +/- 4.18e-07|0.00034992 +/- 0.000238|
|relative_l2|0.0013115 +/- 0.000577|0.033854 +/- 0.0107|
|max_abs_error|0.0039325 +/- 0.00122|0.093615 +/- 0.0222|
|psnr_db|63.919 +/- 4.28|35.204 +/- 2.5|

|Seed|SIREN relative L2|Ripple relative L2|SIREN selected step|Ripple selected step|
|---|---:|---:|---:|---:|
|0|0.000735881|0.0240374|12000|12000|
|1|0.00156144|0.0317909|12000|12000|
|2|0.00159839|0.0519974|12000|12000|
|3|0.00198429|0.0331914|11500|12000|
|4|0.000677486|0.0282525|11500|12000|

sine: the mean best validation constraint loss went from 6.0435e-06 at step 6000 to 5.4666e-07 at the end, a 91.0% decrease over the second half; ripple: the mean best validation constraint loss went from 0.00087562 at step 6000 to 0.0003584 at the end, a 59.1% decrease over the second half. These changes are used to judge whether training was still improving; they do not prove that a global optimum was reached.

![Video representation example](figures/video.png)

### Gradient-supervised reconstruction

u=sin(pix)sin(piy); training supervises the gradient and the origin value u(0,0)=0, which removes the constant degree of freedom; testing applies no post hoc offset alignment.

Parameter count per model: 8577. Selected initial learning rate: SIREN=0.001, Ripple=0.0003.

|Metric|SIREN (mean +/- SD)|Ripple (mean +/- SD)|
|---|---:|---:|
|mse|1.311e-07 +/- 8.37e-08|0.25019 +/- 3.51e-06|
|relative_l2|0.00069373 +/- 0.000231|0.99997 +/- 7.01e-06|
|max_abs_error|0.0011103 +/- 0.000227|1.0006 +/- 0.000568|
|gradient_rmse|0.0026683 +/- 0.000506|1.5702 +/- 0.000171|

|Seed|SIREN relative L2|Ripple relative L2|SIREN selected step|Ripple selected step|
|---|---:|---:|---:|---:|
|0|0.000628369|0.99997|11500|11500|
|1|0.000984976|0.999962|10500|8500|
|2|0.000449877|0.999967|12000|2500|
|3|0.000882721|0.999965|11500|7500|
|4|0.000522712|0.99998|11000|7000|

sine: the mean best validation constraint loss went from 0.00031217 at step 6000 to 7.257e-06 at the end, a 97.7% decrease over the second half; ripple: the mean best validation constraint loss went from 2.4586 at step 6000 to 2.4571 at the end, a 0.1% decrease over the second half. These changes are used to judge whether training was still improving; they do not prove that a global optimum was reached.

![Gradient-supervised reconstruction example](figures/poisson_gradient.png)

### Laplacian-supervised reconstruction

Same analytic field as above; training supervises Deltau=-2pi^2u and an exact zero Dirichlet boundary; full-domain function values are used only for the final test.

Parameter count per model: 8577. Selected initial learning rate: SIREN=0.001, Ripple=0.001.

|Metric|SIREN (mean +/- SD)|Ripple (mean +/- SD)|
|---|---:|---:|
|mse|5.8207e-07 +/- 4.7e-07|0.25021 +/- 5.89e-06|
|relative_l2|0.0014264 +/- 0.000604|1 +/- 1.18e-05|
|max_abs_error|0.0020126 +/- 0.000729|0.99992 +/- 0.000137|
|gradient_rmse|0.003305 +/- 0.0011|1.5696 +/- 3.09e-05|
|ad_residual_rmse|0.050433 +/- 0.018|10.317 +/- 0.214|
|fd_residual_rmse_h0.01|0.050327 +/- 0.018|10.442 +/- 0.114|
|fd_ad_hessian_rmse_h0.01|0.00044359 +/- 1.05e-05|1.144 +/- 0.463|
|fd_residual_rmse_h0.003|0.050422 +/- 0.018|10.829 +/- 0.434|
|fd_ad_hessian_rmse_h0.003|3.9949e-05 +/- 9.61e-07|1.6315 +/- 0.691|
|fd_residual_rmse_h0.001|0.050431 +/- 0.018|11.666 +/- 1.07|
|fd_ad_hessian_rmse_h0.001|4.439e-06 +/- 1.07e-07|2.8636 +/- 1.15|

|Seed|SIREN relative L2|Ripple relative L2|SIREN selected step|Ripple selected step|
|---|---:|---:|---:|---:|
|0|0.00230278|0.999994|11500|2500|
|1|0.000732787|1|10000|3500|
|2|0.00128781|0.999993|10500|12000|
|3|0.00109689|0.999996|11500|2000|
|4|0.00171182|1.00002|11000|12000|

sine: the mean best validation constraint loss went from 0.00030032 at step 6000 to 9.0903e-06 at the end, a 97.0% decrease over the second half; ripple: the mean best validation constraint loss went from 0.24572 at step 6000 to 0.24219 at the end, a 1.4% decrease over the second half. These changes are used to judge whether training was still improving; they do not prove that a global optimum was reached.

Second-order residuals are computed on the same set of 4096 interior coordinates. If the FD error is much larger than the AD error, or grows markedly as the step size shrinks, this indicates that behavior across piecewise boundaries is not adequately described by the AD residual; this is not a rigorous proof of a weak or classical solution.

![Laplacian-supervised reconstruction example](figures/poisson_laplacian.png)

### Gradient-field blending edit

u=.6 sin(pix)sin(piy)+.4 cos(2pix)sin(piy); training supervises the blended gradient and the origin value. This is an integrable global gradient blend, not equivalent to the local natural-image editing in the original paper.

Parameter count per model: 8577. Selected initial learning rate: SIREN=0.001, Ripple=0.0003.

|Metric|SIREN (mean +/- SD)|Ripple (mean +/- SD)|
|---|---:|---:|
|mse|9.7802e-08 +/- 5.45e-08|0.13171 +/- 7.91e-06|
|relative_l2|0.00083173 +/- 0.000252|0.99993 +/- 3e-05|
|max_abs_error|0.0010628 +/- 0.000372|1 +/- 0.00053|
|gradient_rmse|0.0025964 +/- 0.00064|1.38 +/- 0.000186|

|Seed|SIREN relative L2|Ripple relative L2|SIREN selected step|Ripple selected step|
|---|---:|---:|---:|---:|
|0|0.00108124|0.99996|11000|1500|
|1|0.000566695|0.999904|10500|2500|
|2|0.000579449|0.999937|11500|4000|
|3|0.000862407|0.999903|10000|11000|
|4|0.00106887|0.999967|10000|9500|

sine: the mean best validation constraint loss went from 0.00015634 at step 6000 to 7.1286e-06 at the end, a 95.4% decrease over the second half; ripple: the mean best validation constraint loss went from 1.8784 at step 6000 to 1.8776 at the end, a 0.0% decrease over the second half. These changes are used to judge whether training was still improving; they do not prove that a global optimum was reached.

![Gradient-field blending edit example](figures/poisson_edit.png)

### SDF / Eikonal

A sphere of radius .6; training uses only surface points, outward normals, the Eikonal constraint, and off-surface constraints; testing uses the true signed distance. The statue/indoor scenes of the original paper are not used, and no mesh reconstruction is performed.

Parameter count per model: 8641. Selected initial learning rate: SIREN=0.001, Ripple=0.001.

|Metric|SIREN (mean +/- SD)|Ripple (mean +/- SD)|
|---|---:|---:|
|mse|7.5594e-06 +/- 3.1e-06|0.20287 +/- 0.0314|
|relative_l2|0.0059494 +/- 0.00115|0.98675 +/- 0.0756|
|max_abs_error|0.012414 +/- 0.00243|1.0787 +/- 0.0436|
|gradient_rmse|0.011246 +/- 0.00262|0.74808 +/- 0.00183|
|eikonal_mae|0.0089592 +/- 0.000535|0.38258 +/- 0.00571|
|surface_abs_error|0.0016526 +/- 0.000293|0.0381 +/- 0.000657|
|sign_accuracy|0.99928 +/- 0.000185|0.57761 +/- 0.425|

|Seed|SIREN relative L2|Ripple relative L2|SIREN selected step|Ripple selected step|
|---|---:|---:|---:|---:|
|0|0.00585264|0.932077|12000|12000|
|1|0.00788023|1.06957|11500|12000|
|2|0.0048684|1.06961|11000|11000|
|3|0.00535206|0.931465|12000|12000|
|4|0.00579358|0.931034|12000|12000|

sine: the mean best validation constraint loss went from 0.0035659 at step 6000 to 0.0023535 at the end, a 34.0% decrease over the second half; ripple: the mean best validation constraint loss went from 0.52496 at step 6000 to 0.41257 at the end, a 21.4% decrease over the second half. These changes are used to judge whether training was still improving; they do not prove that a global optimum was reached.

![SDF / Eikonal example](figures/sdf.png)

### Helmholtz forward problem

2D real-valued Deltau+u=f, u=sin(pix)sin(piy), f=(1-2pi^2)u, zero Dirichlet boundary; complex wavefields, PML, and point sources are not included.

Parameter count per model: 8577. Selected initial learning rate: SIREN=0.001, Ripple=0.001.

|Metric|SIREN (mean +/- SD)|Ripple (mean +/- SD)|
|---|---:|---:|
|mse|0.050042 +/- 0.112|0.25021 +/- 1.32e-06|
|relative_l2|0.20092 +/- 0.447|1 +/- 2.65e-06|
|max_abs_error|0.20114 +/- 0.446|0.9999 +/- 4.68e-05|
|gradient_rmse|0.3161 +/- 0.701|1.5696 +/- 3.19e-05|
|ad_residual_rmse|2.2434 +/- 4.92|9.92 +/- 0.206|
|fd_residual_rmse_h0.01|2.0009 +/- 4.38|9.9021 +/- 0.12|
|fd_ad_hessian_rmse_h0.01|0.57409 +/- 1.28|1.0365 +/- 0.565|
|fd_residual_rmse_h0.003|2.0832 +/- 4.56|10.665 +/- 1.23|
|fd_ad_hessian_rmse_h0.003|0.37152 +/- 0.831|1.9734 +/- 1.66|
|fd_residual_rmse_h0.001|2.2023 +/- 4.83|11.75 +/- 2.38|
|fd_ad_hessian_rmse_h0.001|0.091039 +/- 0.204|3.2705 +/- 2.5|

|Seed|SIREN relative L2|Ripple relative L2|SIREN selected step|Ripple selected step|
|---|---:|---:|---:|---:|
|0|0.00129069|0.999991|11000|2000|
|1|0.000503154|0.999997|10000|1000|
|2|0.00167466|0.999997|10500|2000|
|3|0.00113266|0.999997|12000|1000|
|4|0.999999|0.999994|1000|1000|

sine: the mean best validation constraint loss went from 0.070333 at step 6000 to 0.070285 at the end, a 0.1% decrease over the second half; ripple: the mean best validation constraint loss went from 0.24255 at step 6000 to 0.24255 at the end, a 0.0% decrease over the second half. These changes are used to judge whether training was still improving; they do not prove that a global optimum was reached.

Second-order residuals are computed on the same set of 4096 interior coordinates. If the FD error is much larger than the AD error, or grows markedly as the step size shrinks, this indicates that behavior across piecewise boundaries is not adequately described by the AD residual; this is not a rigorous proof of a weak or classical solution.

![Helmholtz forward problem example](figures/helmholtz.png)

### Wave equation

1D space + time: 4u_tt-u_xx=0, u=sin(pix)cos(pi(t+1)/2), x,t in [-1,1]. Physical time tau=(t+1)/2; training includes the initial value, zero initial velocity, and zero spatial boundary.

Parameter count per model: 8577. Selected initial learning rate: SIREN=0.001, Ripple=0.001.

|Metric|SIREN (mean +/- SD)|Ripple (mean +/- SD)|
|---|---:|---:|
|mse|2.9227e-07 +/- 1.62e-07|0.2475 +/- 7.16e-06|
|relative_l2|0.0010549 +/- 0.000291|0.99998 +/- 1.44e-05|
|max_abs_error|0.0014876 +/- 0.000336|1.0018 +/- 0.00141|
|gradient_rmse|0.0034574 +/- 0.000771|1.2431 +/- 1.31e-07|
|ad_residual_rmse|0.034635 +/- 0.0175|0.014984 +/- 0.00179|
|fd_residual_rmse_h0.01|0.03455 +/- 0.0175|0.0091182 +/- 0.0016|
|fd_ad_hessian_rmse_h0.01|0.00055088 +/- 9.9e-05|0.0035704 +/- 0.000746|
|fd_residual_rmse_h0.003|0.034626 +/- 0.0175|0.021754 +/- 0.00258|
|fd_ad_hessian_rmse_h0.003|4.9709e-05 +/- 8.95e-06|0.0054293 +/- 0.00109|
|fd_residual_rmse_h0.001|0.034634 +/- 0.0175|0.036916 +/- 0.00458|
|fd_ad_hessian_rmse_h0.001|5.5245e-06 +/- 9.95e-07|0.0099091 +/- 0.00197|

|Seed|SIREN relative L2|Ripple relative L2|SIREN selected step|Ripple selected step|
|---|---:|---:|---:|---:|
|0|0.000812833|0.999974|9500|7500|
|1|0.00093333|1.00001|9500|6500|
|2|0.00145639|0.999973|10500|2000|
|3|0.00126443|0.999976|10000|1500|
|4|0.000807715|0.999993|11500|4500|

sine: the mean best validation constraint loss went from 0.0012746 at step 6000 to 2.096e-05 at the end, a 98.4% decrease over the second half; ripple: the mean best validation constraint loss went from 4.9288 at step 6000 to 4.9288 at the end, a 0.0% decrease over the second half. These changes are used to judge whether training was still improving; they do not prove that a global optimum was reached.

Second-order residuals are computed on the same set of 4096 interior coordinates. If the FD error is much larger than the AD error, or grows markedly as the step size shrinks, this indicates that behavior across piecewise boundaries is not adequately described by the AD residual; this is not a rigorous proof of a weak or classical solution.

![Wave equation example](figures/wave.png)

### Helmholtz coefficient inversion

Deltau+m u=f, with true constant squared slowness m=2 and source f=(2-2pi^2)sin(pix)sin(piy). The wavefield and a single m are learned jointly, with m initialized to 1 and no additional range constraint; 24 receivers are located at y=.35, x in [-.9,.9]. This is not the spatially varying-coefficient, multi-source FWI of the original paper.

Parameter count per model: 8578. Selected initial learning rate: SIREN=0.001, Ripple=0.001.

|Metric|SIREN (mean +/- SD)|Ripple (mean +/- SD)|
|---|---:|---:|
|mse|1.1393e-06 +/- 6.07e-07|0.2502 +/- 7.28e-06|
|relative_l2|0.0020714 +/- 0.000573|0.99999 +/- 1.46e-05|
|max_abs_error|0.0028632 +/- 0.000818|0.99987 +/- 3.1e-05|
|squared_slowness|1.9722 +/- 0.00733|1.0643 +/- 0.00269|
|coefficient_abs_error|0.027776 +/- 0.00733|0.93572 +/- 0.00269|
|gradient_rmse|0.0043517 +/- 0.00146|1.5696 +/- 2.52e-05|
|ad_residual_rmse|0.065717 +/- 0.0235|9.3033 +/- 0.059|
|fd_residual_rmse_h0.01|0.065539 +/- 0.0235|9.3388 +/- 0.0404|
|fd_ad_hessian_rmse_h0.01|0.00045464 +/- 1.41e-05|0.83846 +/- 0.334|
|fd_residual_rmse_h0.003|0.065701 +/- 0.0235|9.6899 +/- 0.358|
|fd_ad_hessian_rmse_h0.003|4.0951e-05 +/- 1.28e-06|1.4074 +/- 0.758|
|fd_residual_rmse_h0.001|0.065715 +/- 0.0235|10.902 +/- 2|
|fd_ad_hessian_rmse_h0.001|4.5505e-06 +/- 1.43e-07|2.7881 +/- 1.8|

|Seed|SIREN relative L2|Ripple relative L2|SIREN selected step|Ripple selected step|
|---|---:|---:|---:|---:|
|0|0.00195932|1|11000|2000|
|1|0.00150355|0.999998|10500|9000|
|2|0.00264882|0.999996|10500|3000|
|3|0.00155663|0.999994|11000|1000|
|4|0.00268863|0.999965|10500|11500|

sine: the mean best validation constraint loss went from 0.0011957 at step 6000 to 2.1268e-05 at the end, a 98.2% decrease over the second half; ripple: the mean best validation constraint loss went from 4.4676 at step 6000 to 4.466 at the end, a 0.0% decrease over the second half. These changes are used to judge whether training was still improving; they do not prove that a global optimum was reached.

Second-order residuals are computed on the same set of 4096 interior coordinates. If the FD error is much larger than the AD error, or grows markedly as the step size shrinks, this indicates that behavior across piecewise boundaries is not adequately described by the AD residual; this is not a rigorous proof of a weak or classical solution.

![Helmholtz coefficient inversion example](figures/inverse_helmholtz.png)

### Function prior / hypernetwork

Each field is a random linear combination of sin(pix)sin(piy), cos(pix)sin(piy), and sin(2pix)cos(piy), with coefficients uniformly distributed in [-1,1]^3. A sparse set of coordinates/values is encoded, and the hypernetwork generates increments for all INR parameters. 256 training functions, 64 unseen test functions, no test-time fine-tuning; the latent/weight regularization of the original paper is not used, and this is not a reproduction of CelebA inpainting.

Parameter count per model: 82690. Selected initial learning rate: SIREN=0.0003, Ripple=0.001.

|Metric|SIREN (mean +/- SD)|Ripple (mean +/- SD)|
|---|---:|---:|
|mse|0.010252 +/- 0.000306|0.22098 +/- 0.0218|
|relative_l2|0.19874 +/- 0.00296|0.92193 +/- 0.0443|
|max_abs_error|0.44795 +/- 0.0483|1.5264 +/- 0.0602|
|field_relative_l2_median|0.18158 +/- 0.00416|0.93415 +/- 0.0387|
|shuffled_context_mse|0.51346 +/- 0.00409|0.29329 +/- 0.0198|

|Seed|SIREN relative L2|Ripple relative L2|SIREN selected step|Ripple selected step|
|---|---:|---:|---:|---:|
|0|0.196896|0.910219|12000|11000|
|1|0.20319|0.908383|11000|10500|
|2|0.197419|0.891484|10000|11000|
|3|0.200255|1|11000|3500|
|4|0.195955|0.899542|12000|12000|

sine: the mean best validation constraint loss went from 0.013393 at step 6000 to 0.0087341 at the end, a 34.8% decrease over the second half; ripple: the mean best validation constraint loss went from 0.20421 at step 6000 to 0.19607 at the end, a 4.0% decrease over the second half. These changes are used to judge whether training was still improving; they do not prove that a global optimum was reached.

shuffled_context_mse replaces the context with observations from another test function. If the MSE with the correct context is clearly lower, the network does make use of the context; if they are similar, one should not claim that a useful prior was learned on the basis of the numerical ranking alone.

![Function prior / hypernetwork example](figures/function_prior.png)

## 4. Supplementary Helmholtz Learning-Rate Sensitivity

In the main experiment, SIREN's 1e-3 learning rate produced unstable validation curves for some seeds, so a 3e-4 check with the same budget for both models was added during the run. The motivation for this addition came from observed training/validation behavior, so it is a supplementary analysis; it does not replace the main table, and the final model was not re-selected based on test results. Both models use 5 seeds, 12000 steps, and the same sampling and validation rules.

|Model|Main experiment lr=1e-3 relative L2|Supplementary lr=3e-4 relative L2|Supplementary errors for the 5 seeds|
|---|---:|---:|---|
|sine|0.20092 +/- 0.447|0.00060335 +/- 0.000146|0.00064411, 0.00036031, 0.00073906, 0.0006808, 0.0005925|
|ripple|1 +/- 2.65e-06|1 +/- 3.73e-06|1, 1, 1, 1, 0.99999|

Supplementary data, predictions, weights, and replay checks are saved in `sensitivity/`. The hashes of the main-experiment prediction files were verified and were not overwritten by the additional analysis. Two learning-rate settings are still only a limited stability check; one cannot infer that the globally optimal setting for either model has been found.

## 5. Convergence, Derivatives, and Limits of Inference

![Validation curves](figures/validation_curves.png)

Thin lines are individual seeds; thick lines are the mean validation constraint loss over 5 seeds. Both models use the same task definitions and corresponding validation sampling, but each model's learning rate was selected by independent tuning; the curves cannot be interpreted as an activation ablation at a common learning rate.

Ripple's ReLU truncation is generally non-differentiable where x+.25sin(40x)=0. Its second derivative in the active region is nonzero, but automatic differentiation does not include the singular terms in the distributional sense. Therefore, a low AD residual does not mean the physical solution is correct over the whole domain. Finite differences are still affected by step size, truncation error, and high-frequency structure; the reported multi-step-size diagnostics only provide additional evidence and cannot replace a more complete weak-form/convergence analysis.

Most tasks use analytic targets, and only one architecture depth, one frequency configuration, and four learning-rate settings are compared; several tasks selected the upper bound of the search, 1e-3, and the search range has not been shown to contain the globally optimal learning rate. No search over network depth, Ripple initialization, or the a/b parameters was performed. Five training seeds and a single shared test set are also insufficient to cover all data distributions. Even if some error drops markedly, this cannot be directly extrapolated to natural images, real video, complex shapes, or spatially varying-coefficient FWI.

## 6. Comparison with the Previous CPU Round

A snapshot of the previous round's data is saved in `baseline_CPU/`. The following compares only the means of the two rounds to illustrate the changes across the full workflow. Training steps, architecture, optimization, sampling, and evaluation sets all changed, so the improvement cannot be attributed to the GPU, and paired significance inference must not be applied to the between-round differences here.

|Task|CPU SIREN|GPU SIREN|CPU Ripple|GPU Ripple|
|---|---:|---:|---:|---:|
|Music audio|0.97467|0.0079263|0.94125|0.41757|
|Speech audio|0.22645|0.077547|0.38791|0.078403|
|Video representation|0.098836|0.0013115|0.4119|0.033854|
|Gradient-supervised reconstruction|0.18905|0.00069373|1.0019|0.99997|
|Laplacian-supervised reconstruction|0.97831|0.0014264|1.0031|1|
|Gradient-field blending edit|0.23877|0.00083173|1.0038|0.99993|
|SDF / Eikonal|0.92937|0.0059494|0.99084|0.98675|
|Helmholtz forward problem|0.98278|0.20092|1.0031|1|
|Wave equation|0.83734|0.0010549|1.0021|0.99998|
|Helmholtz coefficient inversion|0.51379|0.0020714|1.0024|0.99999|
|Function prior / hypernetwork|1.0059|0.19874|1.002|0.92193|

## 7. Checks, Timing, and Reproduction

Pre-run checks: passed, covering losses and parameter gradients for 14 batched/independent-network groups, analytic derivatives, and cross-GPU paired sampling. Post-run checks: passed; verified the 110 main predictions and metrics, weight replay (including hypernetwork context), paired parameter counts and test coordinates, learning-rate selection, and training configuration. See `setup_validation.json`, `verification.json`, and the corresponding logs for details.

|Model|Total tuning-group seconds|Total main-group seconds|Notes|
|---|---:|---:|---|
|sine|559.9|570.3|Each group trains 2 tuning / 5 main networks simultaneously, including validation|
|ripple|652.3|663.3|Each group trains 2 tuning / 5 main networks simultaneously, including validation|

The two GPUs work in parallel, so the sum of the two rows is not the overall wall-clock duration, and group time is not the serial time of a single model; do not use these numbers to claim a precise throughput ratio between the models.

Run the full pipeline from the activation directory (two GPUs in parallel, followed by supplementary checks, verification, and the report):

```bash
bash compares_GPU/run_all.sh
```

To regenerate only the report, run `PYTHONDONTWRITEBYTECODE=1 conda/envs/act_func/bin/python compares_GPU/report.py`.

Complete training groups with a matching configuration are skipped automatically; if the configuration or source-code hash does not match, reuse is refused to avoid mixing in stale results. An interrupted group is rerun from the group's starting point; resuming from an intermediate optimizer state is not claimed to be supported.

File index: `REPORT.md` is the single-file summary of all tasks; `PROTOCOL.md` is the pre-run protocol; `metrics.csv` / `results.jsonl` are the main per-seed metrics; `selection/` holds the learning-rate candidates and selection for each task; `runs/` stores training/validation histories and checkpoints; `predictions/` stores test coordinates, predictions, ground truth, and hypernetwork context; `figures/` stores figures; `environment_*.json`, `sine.log`, and `ripple.log` store the environment and execution records. `runs/pilot_*` are engineering checks and are not counted in the main results.

Sources: [SIREN paper](https://arxiv.org/abs/2006.09661), [authors' project page](https://www.vincentsitzmann.com/siren/), and the local official `siren_master` code. Differences between the tasks and the paper's settings are listed item by item in each task description.
