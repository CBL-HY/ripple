"""Section 5 shared functions: 1D analytic signals, batched training, cross-order evaluation.

Design notes (details in protocol.md):
- Multiple members (seeds * signals * learning rates) with the same (model, architecture, supervision order) are packed into one
  batched MLP and trained in parallel. Each member's initialization is identical to ``MLPNet`` under the same seed;
  losses are summed over members and Adam updates element-wise, so members do not affect each other; this is equivalent to training them separately.
- Network derivatives use autodiff. Ripple's second derivative is the classical derivative in the almost-everywhere sense.
- By default FINER detaches ``|z|+1``, which makes the autodiff x-derivative differ from the true derivative.
  Therefore: m=0 training keeps the original detach (consistent with Section 4); m>=1 training and all evaluations
  use exact derivatives (scale not detached).
- Evaluation error: row m (training order), column k (evaluation order). For k<m, first subtract the least-squares-optimal
  polynomial of degree (m-k-1) (null-space projection), then divide by ||D^k u||^2.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import json
import math
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from modules_mlp import MLPNet  # noqa: E402

RESULTS = HERE / "results"
PROTOCOL_JSON = HERE / "protocol.json"

MODELS = ["SIREN", "FINER", "Ripple", "Ripple_ungated", "Ripple_softplus"]
CONTROLLED = ["Ripple_ungated", "Ripple", "Ripple_softplus"]
EXTERNAL = ["SIREN", "FINER"]
DISPLAY = {"SIREN": "SIREN", "FINER": "FINER", "Ripple": "Ripple",
           "Ripple_ungated": "Ungated", "Ripple_softplus": "Softplus-gated"}
COLORS = {"SIREN": "#7f7f7f", "FINER": "#bcbd22", "Ripple": "#d62728",
          "Ripple_ungated": "#1f77b4", "Ripple_softplus": "#2ca02c"}
ORDERS = (0, 1, 2)


def model_specs(omega_siren=70.0, omega_finer=80.0, a=0.25, b=40.0, beta=20.0):
    """Same model settings as Section 4; the omega_0 of SIREN/FINER can be checked in the pilot."""
    return {
        "Ripple": ("ripple", dict(a=a, b=b, init_mode="balanced")),
        "Ripple_ungated": ("ripple_ungated", dict(a=a, b=b, init_mode="balanced")),
        "Ripple_softplus": ("ripple_softplus", dict(a=a, b=b, beta=beta, init_mode="balanced")),
        "SIREN": ("sine", dict(omega_0=omega_siren)),
        "FINER": ("finer", dict(omega_0=omega_finer, first_bias_scale=None, scale_req_grad=False)),
    }


# ---------------------------------------------------------------- target signals

@dataclass(frozen=True)
class Target:
    """u(x) = e(x) * c(x). e is 1, (x-x0) or |x-x0|; c is sin/cos(omegax+phi).

    regularity: 'smooth', 'C1' (u'' jumps) or 'C0' (u' jumps, i.e. a kink).
    For C0 targets, u'' gives only the almost-everywhere part (the delta term is dropped).
    """
    name: str
    omega: float
    phase: float = 0.0
    carrier: str = "sin"          # 'sin' | 'cos'
    envelope: str = "one"         # 'one' | 'linear' | 'abs'
    x0: float = 0.0
    role: str = "test"            # 'test' | 'validation'

    @property
    def regularity(self):
        if self.envelope != "abs":
            return "smooth"
        return "C1" if self.carrier == "sin" else "C0"

    @property
    def kink(self):
        return self.x0 if self.envelope == "abs" else None

    def derivatives(self, x):
        """Return (u, u', u''); x can be numpy or torch."""
        lib = torch if isinstance(x, torch.Tensor) else np
        w, p = self.omega, self.phase
        s, c = lib.sin(w * x + p), lib.cos(w * x + p)
        if self.carrier == "sin":
            c0, c1, c2 = s, w * c, -w * w * s
        else:
            c0, c1, c2 = c, -w * s, -w * w * c
        if self.envelope == "one":
            return c0, c1, c2
        d = x - self.x0
        if self.envelope == "linear":
            e0, e1 = d, lib.ones_like(d)
        else:
            e0, e1 = lib.abs(d), lib.sign(d)
        # e'' = 0 (almost everywhere)
        return e0 * c0, e1 * c0 + e0 * c1, 2 * e1 * c1 + e0 * c2

    def to_dict(self):
        return dict(name=self.name, omega=self.omega, phase=self.phase, carrier=self.carrier,
                    envelope=self.envelope, x0=self.x0, role=self.role,
                    regularity=self.regularity)


def target_from_dict(d):
    keys = ("name", "omega", "phase", "carrier", "envelope", "x0", "role")
    return Target(**{k: d[k] for k in keys if k in d})


# ---------------------------------------------------------------- grid

def train_grid(n, seed=0):
    """Midpoints of n cells on [-1,1] plus a fixed jitter of +/-h/4 (h=2/n)."""
    rng = np.random.default_rng(seed)
    h = 2.0 / n
    x = -1 + (np.arange(n) + 0.5) * h + rng.uniform(-0.25, 0.25, n) * h
    return np.sort(x)


def eval_grid(n=16384):
    return np.linspace(-1.0, 1.0, n)


INTERIOR = 0.95  # interior error only considers |x| < 0.95
EVAL_CHUNK = 4096


# ---------------------------------------------------------------- batched MLP

class BatchedMLP:
    """Stack the weights of several MLPNets with identical architecture into (E, out, in); forward pass is independent per member."""

    def __init__(self, model_name, specs, num_hidden_layers, width, seeds, device,
                 dtype=torch.float32):
        nl, kwargs = specs[model_name]
        self.model_name = model_name
        Ws, bs = [], []
        act = None
        for seed in seeds:
            torch.manual_seed(int(seed))
            net = MLPNet(1, 1, num_hidden_layers, width, nl, **dict(kwargs))
            layers = [seq[0] for seq in net.net]
            Ws.append([l.weight.detach().clone() for l in layers])
            bs.append([l.bias.detach().clone() for l in layers])
            act = net.net[0][1]
        self.act = act
        self.params = []
        for li in range(len(Ws[0])):
            W = torch.stack([w[li] for w in Ws]).to(device=device, dtype=dtype)
            b = torch.stack([bb[li] for bb in bs]).to(device=device, dtype=dtype)
            self.params += [W.requires_grad_(), b.requires_grad_()]
        self.n_members = len(seeds)
        self.device, self.dtype = device, dtype

    def activation(self, z, exact):
        if self.model_name == "FINER":
            scale = z.abs() + 1
            if not exact:
                scale = scale.detach()
            return torch.sin(self.act.omega_0 * scale * z)
        return self.act(z)

    def forward(self, x, exact=True):
        """x: (E, N, 1) -> (E, N, 1)"""
        h = x
        n_layers = len(self.params) // 2
        for li in range(n_layers):
            W, b = self.params[2 * li], self.params[2 * li + 1]
            h = torch.baddbmm(b.unsqueeze(1), h, W.transpose(1, 2))
            if li < n_layers - 1:
                h = self.activation(h, exact)
        return h

    def derivatives(self, x, upto, exact=True, create_graph=False):
        """Return [f, f', f''][:upto+1], each of shape (E, N)."""
        x = x.detach().requires_grad_(True)
        f = self.forward(x, exact=exact)
        out = [f]
        for k in range(upto):
            g = torch.autograd.grad(out[-1].sum(), x,
                                    create_graph=create_graph or k < upto - 1)[0]
            out.append(g)
        return [o.squeeze(-1) for o in out]


class BatchedAdam:
    """Element-wise Adam (same default hyperparameters as torch.optim.Adam), with a per-member learning rate."""

    def __init__(self, params, lrs, betas=(0.9, 0.999), eps=1e-8):
        self.params = params
        self.lrs = lrs  # (E,)
        self.b1, self.b2 = betas
        self.eps = eps
        self.m = [torch.zeros_like(p) for p in params]
        self.v = [torch.zeros_like(p) for p in params]
        self.t = 0

    @torch.no_grad()
    def step(self, grads):
        self.t += 1
        bc1 = 1 - self.b1 ** self.t
        bc2 = 1 - self.b2 ** self.t
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            g = torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
            m.mul_(self.b1).add_(g, alpha=1 - self.b1)
            v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            lr = self.lrs.view(-1, *([1] * (p.dim() - 1)))
            denom = (v / bc2).sqrt_().add_(self.eps)
            p.sub_(lr * (m / bc1) / denom)


# ---------------------------------------------------------------- evaluation

def _poly_residual(x, r, degree):
    """Subtract from r (E, N) the least-squares-optimal polynomial of the given degree; return r unchanged if degree<0."""
    if degree < 0:
        return r
    V = torch.stack([x ** d for d in range(degree + 1)], dim=1)  # (N, d+1)
    coef = torch.linalg.lstsq(V.double(), r.double().T).solution  # (d+1, E)
    return (r.double() - (V.double() @ coef).T)


def cross_order_errors(f_derivs, u_derivs, x, m):
    """For row m, compute the normalized squared errors for columns k=0,1,2; return (E, 3)."""
    errs = []
    for k in ORDERS:
        r = (f_derivs[k] - u_derivs[k]).double()
        r = _poly_residual(x, r, m - k - 1)
        num = (r ** 2).mean(dim=1)
        den = (u_derivs[k].double() ** 2).mean(dim=1)
        errs.append(num / den)
    return torch.stack(errs, dim=1)


# ---------------------------------------------------------------- training jobs

@dataclass
class Job:
    """A batched training job: same model, same architecture, same supervision order."""
    model: str
    order: int
    num_hidden_layers: int
    width: int
    members: list            # [{'target': dict, 'seed': int, 'lr': float}, ...]
    steps: int
    checkpoints: list
    n_train: int = 1024
    n_eval: int = 16384
    specs_kwargs: dict = field(default_factory=dict)
    tag: str = ""
    device: str = "cuda:0"


def run_job(job: Job):
    """Train one Job; return (evaluation-record DataFrame, loss-curve DataFrame)."""
    device = torch.device(job.device if torch.cuda.is_available() else "cpu")
    dtype = torch.float32
    specs = model_specs(**job.specs_kwargs)
    E = len(job.members)
    targets = [target_from_dict(mb["target"]) for mb in job.members]
    seeds = [mb["seed"] for mb in job.members]
    lrs = torch.tensor([mb["lr"] for mb in job.members], device=device, dtype=dtype)

    net = BatchedMLP(job.model, specs, job.num_hidden_layers, job.width, seeds, device, dtype)
    opt = BatchedAdam(net.params, lrs)

    xtr = torch.tensor(train_grid(job.n_train), device=device, dtype=dtype)
    xev = torch.tensor(eval_grid(job.n_eval), device=device, dtype=dtype)
    Xtr = xtr.view(1, -1, 1).expand(E, -1, -1).contiguous()
    Xev = xev.view(1, -1, 1).expand(E, -1, -1).contiguous()
    m = job.order
    utr = torch.stack([t.derivatives(xtr.double())[m] for t in targets]).to(dtype)  # (E, N)
    den = (utr ** 2).mean(dim=1)
    uev = [torch.stack([t.derivatives(xev.double())[k] for t in targets]) for k in ORDERS]
    interior = xev.abs() < INTERIOR
    exact_train = not (job.model == "FINER" and m == 0)

    records, losses = [], []
    alive = torch.ones(E, dtype=torch.bool, device=device)
    ckpts = set(job.checkpoints)
    log_every = max(1, job.steps // 200)
    t0 = time.time()

    # robust endpoint: save the parameters at the lowest full-batch training loss (based only on the training loss, not on the evaluation grid).
    # The loss computed at iteration t corresponds to the parameters "after t-1 completed updates".
    best_loss = torch.full((E,), float("inf"), device=device)
    best_update = torch.zeros(E, dtype=torch.long, device=device)
    best_params = [p.detach().clone() for p in net.params]

    def evaluate(step):
        for endpoint in ("final", "best"):
            if endpoint == "best":
                saved = [p.detach().clone() for p in net.params]
                with torch.no_grad():
                    for p, bp in zip(net.params, best_params):
                        p.copy_(bp)
            _evaluate(step, endpoint)
            if endpoint == "best":
                with torch.no_grad():
                    for p, sp in zip(net.params, saved):
                        p.copy_(sp)

    def _evaluate(step, endpoint):
        # compute in chunks to limit GPU memory
        chunks = [[fi.detach() for fi in net.derivatives(Xev[:, i:i + EVAL_CHUNK], upto=2, exact=True)]
                  for i in range(0, Xev.shape[1], EVAL_CHUNK)]
        f = [torch.cat([c[k] for c in chunks], dim=1) for k in ORDERS]
        full = cross_order_errors(f, uev, xev, m)
        inner = cross_order_errors([fi[:, interior] for fi in f],
                                   [ui[:, interior] for ui in uev], xev[interior], m)
        # same-order error on the training points (for P3: interpolation between training points)
        ftr = net.derivatives(Xtr, upto=m, exact=True)[m].detach()
        tr = ((ftr - utr) ** 2).mean(dim=1) / den
        for e in range(E):
            rec = dict(tag=job.tag, model=job.model, order=m,
                       num_hidden_layers=job.num_hidden_layers, width=job.width,
                       n_train=job.n_train, step=step, seed=seeds[e], lr=float(job.members[e]["lr"]),
                       target=targets[e].name, endpoint=endpoint,
                       alive=bool(alive[e]) if endpoint == "final" else bool(torch.isfinite(best_loss[e])),
                       train_err=float(tr[e]),
                       best_update=int(best_update[e]), best_train_loss=float(best_loss[e]))
            for k in ORDERS:
                rec[f"err{k}"] = float(full[e, k])
                rec[f"err{k}_int"] = float(inner[e, k])
            records.append(rec)

    for step in range(1, job.steps + 1):
        f = net.derivatives(Xtr, upto=m, exact=exact_train, create_graph=True)[m]
        per = ((f - utr) ** 2).mean(dim=1) / den
        finite = torch.isfinite(per)
        alive &= finite
        with torch.no_grad():
            imp = finite & (per.detach() < best_loss)
            if bool(imp.any()):
                for p, bp in zip(net.params, best_params):
                    bp[imp] = p.detach()[imp]
                best_loss = torch.where(imp, per.detach(), best_loss)
                best_update = torch.where(imp, torch.full_like(best_update, step - 1), best_update)
        loss = torch.where(finite, per, torch.zeros_like(per)).sum()
        # for m>=1 the output-layer bias does not enter D^m f, so its gradient is None
        grads = torch.autograd.grad(loss, net.params, allow_unused=True)
        grads = [torch.zeros_like(p) if g is None else g for p, g in zip(net.params, grads)]
        opt.step(grads)
        if step % log_every == 0 or step == 1:
            pv = per.detach().cpu().numpy()
            for e in range(E):
                losses.append((job.tag, job.model, m, job.num_hidden_layers, job.width,
                               job.n_train, seeds[e], float(job.members[e]["lr"]), targets[e].name,
                               step, float(pv[e])))
        if step in ckpts:
            evaluate(step)
    rec = pd.DataFrame(records)
    rec["seconds"] = time.time() - t0
    del net, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    loss_df = pd.DataFrame(losses, columns=["tag", "model", "order", "num_hidden_layers",
                                            "width", "n_train", "seed", "lr", "target",
                                            "step", "loss"])
    return rec, loss_df


def _run_job_dict(d):
    return run_job(Job(**d))


def job_key(d):
    """Content hash of a Job (excluding device), used for the per-job cache."""
    import hashlib
    payload = {k: v for k, v in d.items() if k != "device"}
    return hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


def run_jobs(jobs, out_path, workers_per_gpu=3, verbose=True):
    """Run a set of Jobs with multiprocessing; results are written to out_path (.csv) and a same-named _loss.csv.

    - If the summary file already exists, read it directly;
    - After each Job finishes, immediately write <stem>_jobs/<hash>.pkl, so a rerun after an interruption only fills in missing Jobs;
    - One process pool per GPU; each process uses only its own GPU.
    """
    import os
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    out_path = Path(out_path)
    loss_path = out_path.with_name(out_path.stem + "_loss.csv")
    if out_path.is_file() and loss_path.is_file():
        if verbose:
            print(f"Loading cache {out_path.name}")
        return pd.read_csv(out_path), pd.read_csv(loss_path)
    cache = out_path.with_name(out_path.stem + "_jobs")
    cache.mkdir(parents=True, exist_ok=True)
    n_gpu = max(1, torch.cuda.device_count())
    todo, results = [], {}
    for j in jobs:
        d = dict(j.__dict__)
        key = job_key(d)
        f = cache / f"{key}.pkl"
        if f.is_file():
            results[key] = pd.read_pickle(f)
        else:
            todo.append((key, d))
    if verbose:
        print(f"{len(jobs)} jobs, {len(results)} cached, {len(todo)} to run")
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    t0 = time.time()
    if todo:
        ctx = mp.get_context("spawn")
        pools = [ProcessPoolExecutor(max_workers=workers_per_gpu, mp_context=ctx)
                 for _ in range(n_gpu)]
        try:
            futs = {}
            for i, (key, d) in enumerate(todo):
                g = i % n_gpu
                d["device"] = f"cuda:{g}"
                futs[pools[g].submit(_run_job_dict, d)] = key
            for i, fut in enumerate(as_completed(futs), 1):
                key = futs[fut]
                r, l = fut.result()
                pd.to_pickle((r, l), cache / f"{key}.pkl")
                results[key] = (r, l)
                if verbose and (i % max(1, len(todo) // 10) == 0 or i == len(todo)):
                    print(f"  {i}/{len(todo)} jobs, {time.time() - t0:.0f}s")
        finally:
            for p in pools:
                p.shutdown(wait=True, cancel_futures=True)
    keys = [job_key(dict(j.__dict__)) for j in jobs]
    rec = pd.concat([results[k][0] for k in keys], ignore_index=True)
    loss = pd.concat([results[k][1] for k in keys], ignore_index=True)
    rec.to_csv(out_path, index=False)
    loss.to_csv(loss_path, index=False)
    return rec, loss


def load_protocol():
    return json.loads(PROTOCOL_JSON.read_text())


# ---------------------------------------------------------------- signal list (consistent with protocol)

VAL_A = Target("VAL_A", 23.0, phase=0.7, role="validation")
VAL_B = Target("VAL_B", 16.0, phase=0.4, carrier="cos", envelope="abs", x0=-0.29,
               role="validation")


def val_omega(omega):
    return Target(f"VAL_w{int(omega)}", float(omega), phase=0.7, role="validation")


def test_targets(omegas, omega_reg=16.0, x0=0.137):
    ts = [Target(f"sin_w{int(w)}", float(w)) for w in omegas]
    for carrier in ("sin", "cos"):
        for env, tag in (("linear", "lin"), ("abs", "abs")):
            ts.append(Target(f"{tag}_{carrier}", float(omega_reg), carrier=carrier,
                             envelope=env, x0=x0))
    return ts


# ---------------------------------------------------------------- pilot summary

SATURATION = 1e-6


def same_order_log_err(rec, interior=False):
    """Add a logerr column to each record: log10 of the same-order evaluation error; divergence is recorded as +inf."""
    rec = rec.copy()
    suffix = "_int" if interior else ""
    vals = np.array([row[f"err{int(row['order'])}{suffix}"] for _, row in rec.iterrows()])
    ok = rec["alive"].to_numpy(bool) & np.isfinite(vals) & (vals > 0)
    rec["logerr"] = np.where(ok, np.log10(np.where(ok, vals, 1.0)), np.inf)
    return rec


def cell_table(rec, keys, step=None, endpoint="best"):
    """Seed median (endpoint takes effect only if the records contain that column; round-1 data do not have it): return the logerr median grouped by keys+['lr','target']."""
    if step is not None:
        rec = rec[rec["step"] == step]
    if endpoint is not None and "endpoint" in rec.columns:
        rec = rec[rec["endpoint"] == endpoint]
    rec = same_order_log_err(rec)
    return (rec.groupby(keys + ["lr", "target"], dropna=False)["logerr"]
            .median().reset_index())


def best_lr(cells, keys):
    """Select the learning rate per keys: average the seed-median logerr over signals and take the lowest."""
    avg = cells.groupby(keys + ["lr"], dropna=False)["logerr"].mean().reset_index()
    idx = avg.groupby(keys, dropna=False)["logerr"].idxmin()
    best = avg.loc[idx, keys + ["lr"]].rename(columns={"lr": "best_lr"})
    out = cells.merge(best, on=keys)
    return out[out["lr"] == out["best_lr"]].drop(columns="lr").reset_index(drop=True), best


def n_params(num_hidden_layers, width):
    return (2 * width) + num_hidden_layers * (width * width + width) + width + 1
