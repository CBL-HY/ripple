# Pre-Registered GPU Comparison Protocol

2026-11-23. Scope: rerun the 11 reduced-scale tasks of `compares`, improving the credibility of the results through more training, independent learning-rate selection, more random seeds, and derivative diagnostics. This round is not a reproduction with the original paper's real data at full scale. The GPU itself does not change the statistical reliability of the conclusions; the added budget and checks are the improvements of this round.

## Data and Models

- The same two audio clips: the official gt_bach / gt_counting, each resampled to 8 kHz, truncated to the first 2048 samples, and peak-normalized separately. The metrics measure the fit to discrete samples and do not represent generalization to new audio.
- The same synthetic video, Poisson gradient and Laplacian fields, integrable gradient blending, sphere SDF, 2D real-valued Helmholtz, 1D space + time wave equation, constant squared-slowness inversion, and three-basis-function-family hypernetwork prior.
- Plain networks: 3 hidden layers of width 64, linear output. modules_mlp.MLPNet is imported directly from the parent directory, using SIREN's sine initialization and Ripple(a=.25,b=40)'s native ripple_init, respectively. The activations are not smoothed, rescaled, or rewritten.
- Function prior: an INR with 3 hidden layers of width 32, a 3->64->64->32 set encoder, and a linear hypernetwork that generates increments for all INR parameters; each step uses 4 fields, 64 context points per field, and 128 query points; the training set of field coefficients has 256 entries.
- What is compared is the activation together with its matching initialization; the two sides have identical architectures/parameter counts.

## Optimization, Selection, and Evaluation

- All training must run on CUDA. Two RTX 3090 Ti GPUs run SIREN and Ripple respectively; the independent networks for each seed are executed in batch via torch.func.vmap, and losses are summed so that each network receives its own gradients.
- float32, TF32/AMP disabled, deterministic algorithms. Second-order residual diagnostics use float64.
- Adam with default betas and eps; the learning rate follows a cosine decay to 10% of its initial value.
- For each task and each model, using independent seeds 100 and 101, try initial learning rates 3e-5 / 1e-4 / 3e-4 / 1e-3, 3000 steps each, and select the learning rate by the mean over the two seeds of the best fixed-validation constraint loss.
- Main runs use seeds 0, 1, 2, 3, 4, with 12000 steps each. A fixed validation batch is evaluated every 500 steps, and the best-validation checkpoint is selected separately for each seed. Learning rates/checkpoints are not selected on the test set.
- Plain tasks use 512 in-domain coordinates per step, plus 256 extra boundary/surface points; audio uses 1024 samples per step with replacement; video uses 2048 coordinates per step. Validation batches use double sampling for plain tasks, 2048 for video, 16 new functions for the prior, and all 2048 fitted samples for audio.
- PDE validation uses only the constraints in the training definition (derivatives, boundaries, initial values, receivers); full-domain true-solution values and the true inversion coefficient are not used for tuning. A checkpoint selected by constraint loss is not guaranteed to minimize Ripple's full-domain function error; the report gives both AD and FD checks.
- For the same seed and task, both models share the same sampling sequence; different optimization candidates also use the same data sequence. The main test data are generated deterministically from an independent seed 90000, and all models/training seeds share the test data.
- Continuous-domain tests use 16384 points; the prior uses 64 unseen fields with 512 query points per field, saving the context for replay; audio is evaluated on all fitted samples.
- Second-order diagnostics take the first 4096 test points, shrunk to 95% of the domain, and compute AD and FD at exactly the same float64 coordinates; FD step sizes are .01, .003, .001.
- All results report the mean and sample standard deviation; for the main metric, paired per-seed differences with 95% t-intervals are given (n=5; significance statements are not corrected for multiple comparisons).

## Verification and Records

Before running, verify agreement of losses/parameter gradients between vmap and individually run independent networks (including second-order losses and the hypernetwork), analytic field-derivative identities, and agreement of random coordinates across the two GPUs. After running, verify that all 110 main results are complete, metrics are finite, parameter counts are paired, weights and predictions replay correctly, and configuration/source-file hashes match.

Each training group separately saves its log, validation history, best checkpoint for each seed, and timing. Timing is the wall-clock time of the batched training group, including validation, and is not to be passed off as the serial training time of a single model. `runs/pilot_*` are engineering checks and are excluded from the main results. When the script configuration or source files change, mismatched results are refused for reuse.

## Known Limitations

600->12000 steps, 32->64 width, changes in data sampling, optimization strategy, and validation-based selection all changed; differences from the old CPU results cannot be attributed to the GPU hardware. The SDF is simplified to a sphere, FWI to a constant coefficient, and the function family to a three-basis combination; conclusions apply only to the current benchmark. The same numerical budget does not mean that both models reach optimal convergence; validation curves and late-stage changes are retained to judge this. Ripple's ReLU truncation produces boundaries that are generally non-differentiable, and the strong-form AD residual does not include distributional derivative terms; it must be read together with finite differences and the error against the true solution.

Sources: [paper](https://arxiv.org/abs/2006.09661), [authors' project page](https://www.vincentsitzmann.com/siren/), local `siren_master/experiment_scripts`.

## Sensitivity Check Added During the Run

In the main experiment, SIREN on Helmholtz showed unstable validation curves at the selected 1e-3 learning rate, and seed 4's constraint error failed to drop to the level of the other seeds. Therefore an additional check was run for both models with the same initial learning rate of 3e-4, 5 seeds, and 12000 steps. It reuses the main experiment's tasks and sampling, is recorded separately in `sensitivity/`, and does not replace the main table or re-select models based on test error. This check was proposed during the run and cannot be regarded as a pre-registered primary test.
