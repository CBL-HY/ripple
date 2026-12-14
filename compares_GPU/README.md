# Ripple / SIREN GPU Comparison

See **[REPORT.md](REPORT.md)** for the full summary and [PROTOCOL.md](PROTOCOL.md) for the run setup. Uses `activation/conda/envs/act_func` and requires two available CUDA GPUs. Ripple is imported directly from `activation/modules_mlp.py` with parameters a=1/4, b=40; `modules_mlp_snapshot.py` is kept only as version evidence.

Run from the activation directory:

```bash
bash compares_GPU/run_all.sh
```

The pipeline consists of independent learning-rate selection, 110 main training runs, 10 Helmholtz learning-rate sensitivity runs, weight-replay verification, and report generation. Completed training groups whose configuration/source files match are reused; incomplete groups are rerun from the start. Resuming from an intermediate optimizer state within a group is not supported.

- `metrics.csv` / `results.jsonl`: all metrics for every seed of the main experiment.
- `selection/`: independent tuning records; tuning seeds do not overlap with the main seeds.
- `runs/`: curves for each learning rate/stage and the best-validation checkpoint for each seed; `pilot_*` are excluded from the main results.
- `predictions/`: test coordinates, targets, and outputs; for the function prior, the context and field coefficients are also saved.
- `sensitivity/`: metrics, weights, predictions, and verification for the supplementary experiment; the main results remain intact.
- `figures/`: results overview, validation curves, and task examples for the fixed seed=0.
- `baseline_CPU/`: metrics and environment snapshot from the previous CPU round.
- `environment_*.json` / `inputs_and_system.json`: versions, input hashes, and GPU information.
- `setup_validation.json` / `verification.json`: batching-independence checks and final result verification.

Both rounds keep the same reduced-scale task definitions, but width, budget, sampling, and optimization changed, so improvements cannot be attributed to the GPU alone. The report explicitly retains results that did not converge, degenerated, or are sensitive to the learning rate. It is not equivalent to a full reproduction of the original paper.
