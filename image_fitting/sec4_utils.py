"""Section 4 shared utilities: paths, data loading, controlled-comparison statistics, gradient stratification.

Only reads existing training results in image_fitting/results/; does not train models.
The statistical unit is the image: average over seeds first, then compute statistics across images.
"""
from pathlib import Path
import json
import math

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage, stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = HERE / "results"
SEC4_OUT = RESULTS / "section4"
PROTOCOL_PATH = SEC4_OUT / "protocol.json"
DESCRIPTORS_PATH = SEC4_OUT / "image_descriptors.csv"

MODELS = ["SIREN", "FINER", "Ripple", "Ripple_ungated", "Ripple_softplus"]
CONTROLLED = ["Ripple_ungated", "Ripple", "Ripple_softplus"]
EXTERNAL = ["SIREN", "FINER"]
DISPLAY = {"SIREN": "SIREN", "FINER": "FINER", "Ripple": "Ripple",
           "Ripple_ungated": "Ungated", "Ripple_softplus": "Softplus-gated"}
COLORS = {"SIREN": "#7f7f7f", "FINER": "#bcbd22", "Ripple": "#d62728",
          "Ripple_ungated": "#1f77b4", "Ripple_softplus": "#2ca02c"}

# Primary endpoints: Delta = left - right
PRIMARY_CONTRASTS = {
    "gating": ("Ripple", "Ripple_ungated"),       # effect of introducing hard gating
    "smoothness": ("Ripple", "Ripple_softplus"),  # effect of hard vs soft gating
}
# Secondary observation; not part of the primary-endpoint multiple-comparison family
SECONDARY_CONTRASTS = {"soft_vs_ungated": ("Ripple_softplus", "Ripple_ungated")}
ALL_CONTRASTS = {**PRIMARY_CONTRASTS, **SECONDARY_CONTRASTS}


def ensure_out(name):
    path = SEC4_OUT / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_protocol():
    if not PROTOCOL_PATH.is_file():
        raise FileNotFoundError("Run 4_1_setup.ipynb first to generate protocol.json")
    return json.loads(PROTOCOL_PATH.read_text())


# ---------------------------------------------------------------- data loading

def load_images_table():
    images = pd.read_csv(RESULTS / "selected_images.csv")
    return images.sort_values("high_ratio").reset_index(drop=True)


def load_runs():
    runs = pd.read_csv(RESULTS / "run_metrics.csv")
    return runs[runs.model.isin(MODELS)].copy()


def load_target(image_path):
    """Same as in training: uint8 grayscale -> float32 / 255 (skimage.img_as_float32)."""
    with Image.open(image_path) as im:
        arr = np.array(im.convert("L"))
    return arr.astype(np.float64) / 255.0


def load_prediction(path):
    return np.load(path).astype(np.float64)


def psnr_from_mse(mse):
    return -10.0 * np.log10(np.asarray(mse, dtype=np.float64))


# ---------------------------------------------------------------- statistics tools

def seed_matrix(table, metric, model, images):
    """Return an (n_images, n_seeds) matrix; row order matches images."""
    sub = table[table.model == model].pivot(index="image", columns="seed", values=metric)
    return sub.reindex(images).to_numpy(dtype=np.float64)


def per_image(table, metric, model, images):
    m = seed_matrix(table, metric, model, images)
    # If any seed is missing (e.g. censored by a convergence threshold), the image is recorded as NaN
    return pd.DataFrame({"mean": np.mean(m, 1), "sd": np.std(m, 1, ddof=1),
                         "n": np.sum(np.isfinite(m), 1)}, index=images)


def contrast(table, metric, left, right, images, noise_k=2.0):
    L, R = per_image(table, metric, left, images), per_image(table, metric, right, images)
    d = L["mean"] - R["mean"]
    se = np.sqrt(L.sd ** 2 / L.n + R.sd ** 2 / R.n)
    verdict = np.where(d > noise_k * se, "left_higher",
                       np.where(d < -noise_k * se, "right_higher", "within_noise"))
    return pd.DataFrame({"delta": d, "se": se, "verdict": verdict,
                         "left_mean": L["mean"], "right_mean": R["mean"]})


def hierarchical_bootstrap(L, R, n_boot=10_000, rng=0, stat=np.mean):
    """L, R: (n_images, n_seeds). Resample images first, then within each image resample the seeds of the two models separately.

    Return the [2.5, 50, 97.5] percentiles of the statistic (default: mean over images). Images containing NaN are dropped first.
    """
    keep = np.isfinite(L).all(1) & np.isfinite(R).all(1)
    L, R = L[keep], R[keep]
    rng = np.random.default_rng(rng)
    n_img, n_s = L.shape
    img_idx = rng.integers(0, n_img, size=(n_boot, n_img))
    sl = rng.integers(0, n_s, size=(n_boot, n_img, n_s))
    sr = rng.integers(0, R.shape[1], size=(n_boot, n_img, R.shape[1]))
    Lb = np.take_along_axis(L[img_idx], sl, axis=2).mean(2)
    Rb = np.take_along_axis(R[img_idx], sr, axis=2).mean(2)
    stats_ = stat(Lb - Rb, axis=1)
    return np.percentile(stats_, [2.5, 50, 97.5])


def holm(pvalues):
    """Holm correction; input is a dict or Series, returns corrected p-values with the same keys."""
    s = pd.Series(pvalues, dtype=float)
    order = s.sort_values().index
    m = len(s)
    adjusted, running = {}, 0.0
    for i, key in enumerate(order):
        running = max(running, min(1.0, (m - i) * s[key]))
        adjusted[key] = running
    return pd.Series(adjusted).reindex(s.index)


def test_contrasts(table, metric, images, contrasts, noise_k=2.0, n_boot=10_000):
    """Summarize a family of contrasts; Wilcoxon p-values are Holm-corrected within this family."""
    rows, per = [], {}
    for name, (left, right) in contrasts.items():
        c = contrast(table, metric, left, right, images, noise_k)
        valid = c.delta.dropna()
        ci = hierarchical_bootstrap(seed_matrix(table, metric, left, images),
                                    seed_matrix(table, metric, right, images), n_boot=n_boot)
        p = stats.wilcoxon(valid).pvalue if len(valid) >= 6 and (valid != 0).any() else np.nan
        rows.append(dict(contrast=name, left=left, right=right, n_images=len(valid),
                         mean=valid.mean(), median=valid.median(),
                         ci95_low=ci[0], ci95_high=ci[2],
                         n_left_higher=int((c.verdict == "left_higher").sum()),
                         n_right_higher=int((c.verdict == "right_higher").sum()),
                         n_within_noise=int((c.verdict == "within_noise").sum()),
                         n_negative=int((valid < 0).sum()), wilcoxon_p=p))
        per[name] = c
    out = pd.DataFrame(rows).set_index("contrast")
    out["wilcoxon_p_holm"] = holm(out.wilcoxon_p.fillna(1.0))
    return out, per


# ---------------------------------------------------------------- gradients and stratification

def grad_magnitude(u, sigma=1.0):
    """Gaussian-derivative gradient magnitude, in gray levels / pixel (u  in  [0,1])."""
    return ndimage.gaussian_gradient_magnitude(u, sigma=sigma, mode="reflect")


def assign_bins(g, thresholds):
    """thresholds: 4 thresholds in ascending order -> 5 absolute gradient levels 0..4."""
    return np.digitize(g, thresholds, right=False)


def radial_frequency(shape):
    """Radial frequency in cycles/pixel, range [0, ~0.707]."""
    fy = np.fft.fftfreq(shape[0])
    fx = np.fft.fftfreq(shape[1])
    return np.hypot(*np.meshgrid(fy, fx, indexing="ij"))


def hann2d(shape):
    return np.outer(np.hanning(shape[0]), np.hanning(shape[1]))


def fmt_p(p):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "n/a"
    return f"{p:.2g}"
