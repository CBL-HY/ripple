"""Image reconstruction helpers. Thread workers receive all experiment state explicitly."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Event, Lock
from pathlib import Path
import copy
import hashlib
import inspect
import json
import math
import os
import numpy as np
import torch
from modules_mlp import MLPNet

SUPPORTED_ACTIVATIONS = ('sine', 'relu', 'snake', 'linear', 'relu_sine', 'relu_sine_scale',
                         'ripple', 'ripple_ungated', 'ripple_softplus', 'gauss', 'finer')
_MODEL_INIT_LOCK = Lock()

def image_tensors(img):
    """Convert uint8 or normalized float grayscale images to CPU tensors."""
    from skimage.util import img_as_float32

    img = img_as_float32(img)
    if img.ndim != 2:
        raise ValueError('Expected a 2D grayscale image')
    if not np.isfinite(img).all() or img.min() < 0 or img.max() > 1:
        raise ValueError('Expected image values in [0, 1] after conversion')
    h, w = img.shape
    target = torch.from_numpy(img.copy()).reshape(-1, 1)
    y, x = torch.linspace(-1, 1, h), torch.linspace(-1, 1, w)
    gy, gx = torch.meshgrid(y, x, indexing='ij')
    return torch.stack([gx, gy], dim=-1).reshape(-1, 2), target

def train_model(model, img, num_steps=1000, learning_rate=1e-4, *,
                device=None, print_every=0, verbose=False):
    """Fit a supplied coordinate-to-intensity model without any cache/file I/O.

    ``img`` is a 2D uint8 or normalized float grayscale NumPy array (the same
    input as image_tensors). The model must map (N, 2) coordinates to (N, 1).
    Uses full-batch MSE and a fresh Adam optimizer, retaining the model's
    existing weights. Mutates and returns ``(model, loss_history)``; losses
    are measured before each update and the returned model is in eval mode.
    Device defaults to the model's current device; its dtype is preserved.
    Set verbose=True to print MSE every 400 full-batch epochs (steps).
    Otherwise, print_every retains its existing behavior (0 means silent).
    """
    if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps <= 0:
        raise ValueError('num_steps must be a positive integer')
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError('learning_rate must be finite and positive')
    if isinstance(print_every, bool) or not isinstance(print_every, int) or print_every < 0:
        raise ValueError('print_every must be a nonnegative integer')
    if verbose:
        print_every = 400
    coords, target = image_tensors(img)
    parameter = next(model.parameters())
    local_device = parameter.device if device is None else torch.device(device)
    model.to(local_device)
    coords = coords.to(device=local_device, dtype=parameter.dtype)
    target = target.to(device=local_device, dtype=parameter.dtype)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    losses = []
    model.train()
    for step in range(num_steps):
        optimizer.zero_grad(set_to_none=True)
        pred = model(coords)
        if pred.shape != target.shape:
            raise ValueError('Model output must have shape (number of pixels, 1)')
        loss = ((pred - target) ** 2).mean()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if print_every and (step + 1) % print_every == 0:
            print(f'Step {step + 1:4d} | MSE: {losses[-1]:.8f}')
    model.eval()
    return model, losses


def reconstruct(model, image_shape):
    """Reconstruct a grayscale image as an (H, W) NumPy array, without file I/O.

    Pass image_shape=(height, width), e.g. the original image's shape. Models
    do not store image dimensions. Coordinates use the same [-1, 1] grid and
    (x, y) order as image_tensors, then match the model's device and dtype.
    Runs in eval mode without gradients and restores all module training
    flags afterwards. Raw predictions are returned without clipping.
    """
    if len(image_shape) != 2 or any(
            isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n <= 0
            for n in image_shape):
        raise ValueError('image_shape must contain two positive integers (height, width)')
    h, w = image_shape
    parameter = next(model.parameters())
    # Build on CPU first, just like the training grid, before converting dtype.
    y, x = torch.linspace(-1, 1, h), torch.linspace(-1, 1, w)
    gy, gx = torch.meshgrid(y, x, indexing='ij')
    coords = torch.stack([gx, gy], dim=-1).reshape(-1, 2)
    coords = coords.to(device=parameter.device, dtype=parameter.dtype)
    training_modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.no_grad():
            pred = model(coords)
            if pred.shape != (h * w, 1):
                raise ValueError('Model output must have shape (number of pixels, 1)')
            # NumPy cannot represent bfloat16 directly.
            if pred.dtype == torch.bfloat16:
                pred = pred.float()
            return pred.detach().cpu().numpy().reshape(h, w)
    finally:
        for module, training in training_modes:
            module.training = training


def compute_mse(prediction, target):
    """Return scalar MSE for equal-shaped arrays/tensors, without normalization.

    Inputs are detached and evaluated in float64 on the prediction's device;
    integer images therefore do not overflow. No model, plotting or cache is
    involved. This evaluation helper does not retain an autograd graph.
    """
    prediction = torch.as_tensor(prediction).detach().to(dtype=torch.float64)
    target = torch.as_tensor(target).detach().to(device=prediction.device, dtype=torch.float64)
    if prediction.shape != target.shape or prediction.numel() == 0:
        raise ValueError('Inputs must have the same nonempty shape')
    return ((prediction - target) ** 2).mean().item()


def compute_psnr(prediction, target, data_range=1.0, *, eps=1e-12):
    """Return PSNR in dB; use data_range=255 for unnormalized uint8 images.

    Defaults match the existing plots' MSE floor (identical normalized images
    give 120 dB). Set eps=0 for infinite PSNR when MSE is exactly zero.
    Inputs are not normalized or clipped.
    """
    if not math.isfinite(data_range) or data_range <= 0:
        raise ValueError('data_range must be finite and positive')
    if not math.isfinite(eps) or eps < 0:
        raise ValueError('eps must be finite and nonnegative')
    mse = max(compute_mse(prediction, target), eps)
    return float('inf') if mse == 0 else 20 * math.log10(data_range) - 10 * math.log10(mse)


def tensor_fingerprint(tensor):
    array = tensor.detach().cpu().contiguous().numpy()
    return {'shape': list(array.shape), 'dtype': str(array.dtype),
            'sha256': hashlib.sha256(array.tobytes()).hexdigest()}


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(v) for v in value)
    return value

def atomic_save(payload, path):
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, temporary)
    os.replace(temporary, path)

def save_checkpoint(model, optimizer, losses, run_config, run_dir):
    step = len(losses)
    payload = dict(config=run_config, completed_steps=step,
                   model_state_dict=cpu_tree(model.state_dict()),
                   optimizer_state_dict=cpu_tree(optimizer.state_dict()),
                   loss_history=list(losses))
    # Keep one copy per checkpoint; latest is used for resuming, final for skipping completed training.
    atomic_save(payload, run_dir / f'step_{step:06d}.pt')
    atomic_save(payload, run_dir / 'latest.pt')
    if step == run_config['num_steps']:
        atomic_save(payload, run_dir / 'final.pt')
def make_config(model, num_steps, learning_rate, coords, target, *, activation, seed=None):
    """Build an experiment config with an optional CPU model-initialization seed.

    None omits the seed field entirely, preserving legacy cache identities.
    A seed fixes initialization, not GPU determinism or future stochastic layers.
    """
    if activation not in SUPPORTED_ACTIVATIONS:
        raise ValueError(f"Unsupported activation: {activation}")
    model = copy.deepcopy(model)
    if activation == 'ripple_softplus':
        model.setdefault('beta', 1.0)
    inspect.signature(MLPNet).bind(**model, nl=activation)
    if num_steps <= 0:
        raise ValueError('num_steps must be positive')
    if seed is not None:
        if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
            raise ValueError('seed must be an integer or None')
        seed = int(seed)
        if not 0 <= seed < 2 ** 64:
            raise ValueError('seed must be in [0, 2**64)')
    config = {
        'model': copy.deepcopy(model), 'activation': activation, 'num_steps': num_steps,
        'adam': dict(lr=learning_rate, betas=[0.9, 0.999], eps=1e-8, weight_decay=0.0),
        'loss': 'MSE', 'training': 'full_batch', 'implementation_version': 3,
        'torch_version': str(torch.__version__), 'model_class': 'modules_mlp.MLPNet',
        'weight_init': 'module_default',
        'modules_mlp_sha256': hashlib.sha256(Path(inspect.getfile(MLPNet)).read_bytes()).hexdigest(),
        'coords': tensor_fingerprint(coords), 'target': tensor_fingerprint(target),
    }
    if seed is not None:
        config['seed'] = seed
    return config

def check_cache(experiments, cache_root='./records/model_cache'):
    """Check independent configs keyed by unique display/run IDs before training.

    IDs label logs/results; configuration hashes determine cache identity.
    Identical configs under different IDs are rejected to prevent concurrent writes.
    """
    experiments = copy.deepcopy(experiments)
    cache_root = Path(cache_root)
    cache_plan = {}
    seen_dirs = set()
    for name, run_config in experiments.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError('Experiment IDs must be nonempty strings')
        activation = run_config['activation']
        if activation not in SUPPORTED_ACTIVATIONS:
            raise ValueError(f'Unsupported activation: {activation}')
        key = hashlib.sha256(json.dumps(run_config, sort_keys=True).encode()).hexdigest()[:20]
        run_dir = cache_root / f'{activation}_{key}'
        if run_dir in seen_dirs:
            raise ValueError(f'Duplicate experiment configuration: {name}')
        seen_dirs.add(run_dir)
        checkpoint = None
        candidates = [run_dir / 'final.pt', run_dir / 'latest.pt']
        # If latest is corrupted or missing, try the earlier independently saved checkpoints.
        candidates += sorted(run_dir.glob('step_*.pt'), reverse=True)
        for path in candidates:
            if not path.is_file():
                continue
            try:
                saved = torch.load(path, map_location='cpu', weights_only=True)
                step = saved['completed_steps']
                if saved['config'] != run_config:
                    raise ValueError('config mismatch')
                if not 0 <= step <= run_config['num_steps'] or len(saved['loss_history']) != step:
                    raise ValueError('invalid step/loss history')
                saved['model_state_dict']
                saved['optimizer_state_dict']
                checkpoint = saved
                break
            except Exception as error:
                print(f'Skipping unreadable checkpoint {path}: {error}')
        step = checkpoint['completed_steps'] if checkpoint is not None else 0
        status = 'new' if checkpoint is None else (
            'complete' if step == run_config['num_steps'] else 'resume')
        cache_plan[name] = dict(status=status, checkpoint=checkpoint,
                                config=run_config, run_dir=run_dir)
        print(f'{name:10s} | {status:8s} | {step}/{run_config["num_steps"]}')
    return cache_plan
def _train_model(run_id, device_name, plan, coords, target, save_every, print_every, stop_event):
    local_device = torch.device(device_name)
    run_config = plan['config']
    with _MODEL_INIT_LOCK:
        if run_config.get('seed') is None:
            model = MLPNet(**run_config['model'], nl=run_config['activation'])
        else:
            with torch.random.fork_rng(devices=[]):
                # Seed CPU only: torch.manual_seed also changes CUDA RNGs,
                # which may already be in use by another training worker.
                torch.random.default_generator.manual_seed(run_config['seed'])
                model = MLPNet(**run_config['model'], nl=run_config['activation'])
    checkpoint = plan['checkpoint']
    if checkpoint is not None:
        model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(local_device)
    losses = list(checkpoint['loss_history']) if checkpoint is not None else []

    # Only read the pre-check results here; do not check the cache files.
    if plan['status'] == 'complete':
        print(f'{device_name} | {run_id} | loaded completed model')
        model.eval()
        return run_id, model, losses

    adam_config = dict(run_config['adam'])
    adam_config['betas'] = tuple(adam_config['betas'])
    optimizer = torch.optim.Adam(model.parameters(), **adam_config)
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    run_dir = plan['run_dir']
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'config.json').write_text(
        json.dumps(run_config, indent=2, ensure_ascii=False), encoding='utf-8')
    local_coords = coords.to(local_device)
    local_target = target.to(local_device)
    model.train()
    for step in range(len(losses), run_config['num_steps']):
        if stop_event.is_set():
            if losses:
                save_checkpoint(model, optimizer, losses, run_config, run_dir)
            return run_id, model, losses
        optimizer.zero_grad(set_to_none=True)
        pred = model(local_coords)
        loss = torch.mean((pred - local_target) ** 2)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        completed = step + 1
        if completed % print_every == 0:
            print(f'{device_name} | {run_id} | Step {completed:4d} | MSE: {losses[-1]:.8f}')
        if completed % save_every == 0 or completed == run_config['num_steps']:
            save_checkpoint(model, optimizer, losses, run_config, run_dir)
    model.eval()
    return run_id, model, losses


def _train_device(device_name, names, plan, coords, target, save_every, print_every, stop_event):
    output = {}
    try:
        # Explicit per-thread CUDA context; no process spawning or notebook pickling.
        if torch.device(device_name).type == 'cuda':
            torch.cuda.set_device(torch.device(device_name))
        for name in names:
            if stop_event.is_set():
                break
            key, model, losses = _train_model(name, device_name, plan[name], coords, target,
                                              save_every, print_every, stop_event)
            output[key] = (model, losses)
        return output
    except BaseException:
        stop_event.set()
        raise

def run_models(cache_plan, coords, target, save_every=400, print_every=400, devices=None):
    """One worker per GPU; CPU defaults to one worker. No notebook globals used.

    Interrupts request cooperative shutdown; current steps and saves finish before
    returning. Do not launch concurrent calls writing to the same cache directories.
    """
    if save_every <= 0 or print_every <= 0:
        raise ValueError('save_every and print_every must be positive')
    devices = list(devices) if devices is not None else (
        [f'cuda:{i}' for i in range(min(2, torch.cuda.device_count()))]
        if torch.cuda.is_available() else ['cpu'])
    if not devices:
        raise ValueError('devices cannot be empty')
    cuda_devices = [str(torch.device(d)) for d in devices if torch.device(d).type == 'cuda']
    if len(cuda_devices) != len(set(cuda_devices)):
        raise ValueError('Assign only one worker to each CUDA device')
    # Snapshot plans so notebook edits cannot mutate an active worker configuration.
    plans = {name: {**p, 'config': copy.deepcopy(p['config'])} for name, p in cache_plan.items()}
    names = list(plans)
    stop_event = Event()
    results = {}
    executor = ThreadPoolExecutor(max_workers=len(devices))
    futures = []
    try:
        for i, device in enumerate(devices):
            futures.append(executor.submit(_train_device, device, names[i::len(devices)],
                plans, coords, target, save_every, print_every, stop_event))
        for future in as_completed(futures):
            results.update(future.result())
    finally:
        stop_event.set()
        for future in futures:
            future.cancel()
        executor.shutdown(wait=True)
    return ({name: results[name][0] for name in names},
            {name: results[name][1] for name in names})

def plot_reconstructions(dict_models, coords, target, image_shape):
    import matplotlib.pyplot as plt
    H, W = image_shape
    reconstructions = {}
    final_metrics = {}
    ground_truth = target.detach().cpu().numpy().reshape(H, W)
    plot_names = list(dict_models)
    for name in plot_names:
        model = dict_models[name]
        model.eval()
        model_device = next(model.parameters()).device
        with torch.no_grad():
            pred = model(coords.to(model_device))
            mse = torch.mean((pred - target.to(model_device)) ** 2).item()
        reconstructions[name] = pred.detach().cpu().numpy().reshape(H, W)
        final_metrics[name] = {'mse': mse, 'psnr': -10 * np.log10(max(mse, 1e-12))}

    num_cols = 4
    num_rows = math.ceil((1 + len(plot_names)) / num_cols)
    fig, axes = plt.subplots(num_rows, num_cols,
                             figsize=(4 * num_cols, 4 * num_rows), squeeze=False)
    axes = axes.ravel()
    for ax in axes:
        ax.axis('off')
    axes[0].imshow(ground_truth, cmap='gray', vmin=0, vmax=1)
    axes[0].set_title('Ground Truth')
    for i, name in enumerate(plot_names, start=1):
        axes[i].imshow(reconstructions[name], cmap='gray', vmin=0, vmax=1)
        axes[i].set_title(f"{name}\nPSNR: {final_metrics[name]['psnr']:.2f} dB")
    plt.tight_layout()
    plt.show()
    return reconstructions, final_metrics

def plot_losses(dict_losses):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    for name in dict_losses:
        mse = np.asarray(dict_losses[name])

        psnr = -10 * np.log10(np.maximum(mse, 1e-12))

        steps = np.arange(1, len(mse) + 1)

        axes[0].plot(steps, mse, label=name)
        axes[1].plot(steps, psnr, label=name)

    axes[0].set_title('Training MSE')
    axes[0].set_xlabel('Training Step')
    axes[0].set_ylabel('MSE')
    axes[0].set_yscale('log')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_title('Training PSNR')
    axes[1].set_xlabel('Training Step')
    axes[1].set_ylabel('PSNR (dB)')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.show()

def metrics_table(final_metrics):
    import pandas as pd
    return pd.DataFrame([
        {'Activation': name, 'Final MSE': m['mse'], 'Final PSNR (dB)': m['psnr']}
        for name, m in final_metrics.items()
    ], columns=['Activation', 'Final MSE', 'Final PSNR (dB)']).sort_values('Final PSNR (dB)', ascending=False)


def _load_cached_model(checkpoint, device):
    config = checkpoint['config']
    # Loading a model should not change the caller's CPU initialization sequence.
    with _MODEL_INIT_LOCK, torch.random.fork_rng(devices=[]):
        model = MLPNet(**config['model'], nl=config['activation'])
    model.load_state_dict(checkpoint['model_state_dict'])
    return model.to(device).eval()


def cache_summary(cache_root='./records/model_cache', *, coords=None, target=None,
                  device='cpu'):
    """Summarize every latest.pt recursively as a DataFrame, without writing files.

    loss_mse/ loss_psnr describe the last recorded training loss (before the
    last optimizer update). Pass coords and target to additionally compute
    eval_mse/eval_psnr from the saved weights; their fingerprints must match.
    Unreadable checkpoints remain visible in the error column. Legacy caches
    without a recorded seed have a missing seed value (never inferred).
    """
    import pandas as pd
    if (coords is None) != (target is None):
        raise ValueError('Provide both coords and target')
    root = Path(cache_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'Cache directory does not exist: {root}')
    fingerprints = None if coords is None else (tensor_fingerprint(coords), tensor_fingerprint(target))
    columns = ['activation', 'a', 'b', 'beta', 'scale', 'omega_0', 'first_bias_scale',
               'scale_req_grad', 'seed', 'completed_steps', 'num_steps', 'complete',
               'loss_mse', 'loss_psnr', 'eval_mse', 'eval_psnr', 'run_dir',
               'checkpoint_path', 'error']
    rows = []
    for path in sorted(root.rglob('latest.pt')):
        row = dict.fromkeys(columns)
        row.update(run_dir=str(path.parent), checkpoint_path=str(path), error=None)
        try:
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
            config = checkpoint['config']
            losses = checkpoint['loss_history']
            step = checkpoint['completed_steps']
            if len(losses) != step or not 0 <= step <= config['num_steps']:
                raise ValueError('Invalid step/loss history')
            mse = float(losses[-1]) if losses else float('nan')
            row.update(activation=config['activation'], a=config['model'].get('a'),
                       b=config['model'].get('b'), beta=config['model'].get('beta'), scale=config['model'].get('scale'),
                       omega_0=config['model'].get('omega_0'),
                       first_bias_scale=config['model'].get('first_bias_scale'),
                       scale_req_grad=config['model'].get('scale_req_grad'),
                       seed=config.get('seed'), completed_steps=step,
                       num_steps=config['num_steps'], complete=step == config['num_steps'],
                       loss_mse=mse, loss_psnr=-10 * np.log10(max(mse, 1e-12)))
            if fingerprints is not None:
                if fingerprints != (config['coords'], config['target']):
                    raise ValueError('Evaluation data does not match cached training data')
                model = _load_cached_model(checkpoint, device)
                with torch.inference_mode():
                    mse = ((model(coords.to(device)) - target.to(device)) ** 2).mean().item()
                row.update(eval_mse=mse, eval_psnr=-10 * np.log10(max(mse, 1e-12)))
        except Exception as error:
            row['error'] = f'{type(error).__name__}: {error}'
        rows.append(row)
    frame = pd.DataFrame(rows, columns=columns)
    # Preserve large integer seeds exactly, including alongside missing values.
    frame['seed'] = pd.array([row.get('seed') for row in rows], dtype='UInt64')
    return frame


def load_model_by_ab(a, b, cache_root='./records/model_cache', *, device='cpu',
                     completed_only=True, run_dir=None):
    """Return an eval-mode Ripple model matching a,b (float tolerance 1e-9).

    Defaults to completed training runs. Set completed_only=False to load an
    in-progress latest.pt. Multiple matches raise with candidate directories;
    pass one of those as run_dir to select it explicitly.
    """
    root = Path(run_dir if run_dir is not None else cache_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'Cache directory does not exist: {root}')
    paths = [root / 'latest.pt'] if run_dir is not None else sorted(root.rglob('latest.pt'))
    matches = []
    for path in paths:
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        config = checkpoint['config']
        params = config['model']
        if config['activation'] != 'ripple':
            continue
        if not all(math.isclose(float(params[k]), float(v), rel_tol=1e-9, abs_tol=1e-12)
                   for k, v in [('a', a), ('b', b)]):
            continue
        if completed_only and checkpoint['completed_steps'] != config['num_steps']:
            continue
        matches.append(path)
    if not matches:
        raise LookupError(f'No matching Ripple cache for a={a}, b={b}, completed_only={completed_only}')
    if len(matches) > 1:
        raise ValueError('Multiple matching caches; specify run_dir:\n' +
                         '\n'.join(str(path.parent) for path in matches))
    checkpoint = torch.load(matches[0], map_location='cpu', weights_only=True)
    return _load_cached_model(checkpoint, device)
