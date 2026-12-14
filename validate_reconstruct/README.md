# Independent Reconstruction Comparison: Ripple(1/4, 40) vs. SIREN

Run from the activation directory (no changes to existing code required):

```bash
conda/envs/act_func/bin/python validate_reconstruct/run.py --devices cuda:0 cuda:1
```

If the act_func environment is already activated, you can also use `python` directly. Dependencies: torch, numpy, scikit-image. The data come from `skimage.data`; some installations may need to download an image over the network the first time it is used.

## Pre-Specified Design

- Images: camera, grass, gravel, brick, astronaut, coins. These include images that had already been examined as well as additional images; they are not a random sample representative of all images.
- All images are converted to grayscale, float32, [0,1], using skimage's integer-to-float conversion, without dividing by 255 a second time. By default all are resized to 512*512 with anti-aliasing enabled; `--size 0` keeps the original size. The two settings should use different output directories and should not be mixed in statistics.
- Coordinates are (x,y) in [-1,1]. The network is 2->256->256->256->256->1, i.e. one first hidden layer plus three additional hidden layers, consistent with the layer-count semantics of the project's MLPNet.
- Ripple: ReLU(x+0.25 sin(40x)); initialization uses the project's A/B balance formula with q=1, including the linear output layer, bias=0.
- SIREN: sin(30x); first layer U(-1/in,1/in), all other layers (including the output layer) U(-sqrt(6/in)/30,sqrt(6/in)/30); the default nn.Linear bias is kept. This matches the project's current SIREN setup.
- Both models are implemented independently in run.py, without importing modules_mlp or tools, and without reading old caches. Initialization is part of the compared method, so the results cannot be attributed to the activation function alone.
- Adam, lr=1e-4, other parameters at PyTorch defaults; 4000 full-image updates; no tuning, scheduler, early stopping, gradient clipping, or prediction clipping. Fixed seeds 101-105.
- Each step processes chunks in a fixed order, scales the loss by the total number of image pixels, and accumulates gradients before a single update. Mathematically this is the full-image MSE gradient; the floating-point accumulation order may differ slightly from a single full-image computation.
- float32, TF32 disabled, deterministic algorithms enabled. Different GPU/library versions may still produce numerical differences. Within each pair, the two models run sequentially on the same GPU, in alternating order; pairs for different images/seeds can run in parallel across GPUs.

## Outputs and Interpretation

`results/metrics.csv` stores all completed experiments; `paired_summary.csv` reports, per image, the final PSNR difference Ripple minus SIREN (a positive value means Ripple is better), together with the win count, standard deviation, and a bootstrap 95% interval for the mean paired difference.

**The primary metric is the raw-output MSE/PSNR after the fixed step 4000**, not the loss before the last update, and not a cherry-picked best seed. An additional evaluation is done every 100 steps; best_sampled is used only to observe training fluctuations and is not the basis of the main conclusion. PSNR uses data_range=1. An exact zero error is marked as 999 and is excluded from the interpretation of normal finite PSNR.

The bootstrap interval over 5 seeds describes only initialization variability and is a coarse estimate; it is not a confidence interval over the population of images. No threshold for "comparable" is pre-specified here; the analysis should present the dB difference, MSE ratio, and per-seed distribution together. This experiment is image fitting on training coordinates; it does not test generalization to unseen coordinates, nor can it verify the mechanism behind any edge advantage.

Each `image/seed_*/method/` directory stores:

- config.json: input/source SHA256, configuration, and device information.
- curve.csv: MSE before each update, and MSE/PSNR after updates at fixed intervals.
- target.npy, prediction.npy: normalized target and unclipped prediction.
- final.pt: final model weights and configuration.
- metrics.json: final results and timing; written last, serving as the completion marker.

Rerunning with the same configuration skips completed items; interrupted items are rerun from scratch, without restoring the optimizer. If a completed item has a different configuration, an error is raised; please specify a new `--output`. Do not launch multiple commands that write to the same output directory at the same time. Timing includes evaluation and some saving overhead and is for reference only.

## Common Commands

Quick self-test (separate output, not included in the main results):

```bash
conda/envs/act_func/bin/python validate_reconstruct/run.py --devices cpu --images camera grass --seeds 101 --size 16 --width 8 --steps 2 --evaluate-every 1 --chunk 64 --output /tmp/ripple_reconstruct_smoke
```

Use a single GPU only:

```bash
conda/envs/act_func/bin/python validate_reconstruct/run.py --devices cuda:0
```

Rebuild the summary and independently replay the weights:

```bash
conda/envs/act_func/bin/python validate_reconstruct/run.py --summary-only
conda/envs/act_func/bin/python validate_reconstruct/verify.py
```

The replay checks whether the completed weights reproduce the saved predictions and independently recomputes the MSE in float64. When finished, keep the entire results folder; analyze the two CSVs first, then the curves and error maps as needed. Formal training does not automatically generate figures or claim an advantage.
