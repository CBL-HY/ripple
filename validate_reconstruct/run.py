"""Standalone, fixed-budget image fitting comparison; no project model imports."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import csv
import hashlib
import json
import math
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from skimage import data, color, transform, util

HERE = Path(__file__).resolve().parent

class Network(nn.Module):
    def __init__(self, kind, width=256, hidden_layers=3):
        super().__init__()
        self.kind = kind
        self.layers = nn.ModuleList([nn.Linear(2, width)] +
            [nn.Linear(width, width) for _ in range(hidden_layers)] + [nn.Linear(width, 1)])
        with torch.no_grad():
            for i, layer in enumerate(self.layers):
                n = layer.in_features
                if kind == 'siren':
                    bound = math.sqrt(6 / n) / 30
                    # Keep nn.Linear default biases, matching SIREN and project implementation.
                else:
                    a, b, q = .25, 40., 1.
                    u = b*b*q
                    A = .5 + a*b*math.exp(-u/2) + a*a/(4*q)*(-math.expm1(-2*u))
                    B = .5 + a*b*math.exp(-u/2) + (a*b)**2/4*(1+math.exp(-2*u))
                    bound = math.sqrt(3 / (n * math.sqrt(A*B)))
                    layer.bias.zero_()
                layer.weight.uniform_(-bound, bound)
            if kind == 'siren':
                self.layers[0].weight.uniform_(-1 / 2, 1 / 2)

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = layer(x)
            x = torch.sin(30*x) if self.kind == 'siren' else torch.relu(x + .25*torch.sin(40*x))
        return self.layers[-1](x)


def load_image(name, size):
    image = util.img_as_float32(getattr(data, name)())
    if image.ndim == 3:
        image = color.rgb2gray(image)
    if size:
        image = transform.resize(image, (size, size), anti_aliasing=True, preserve_range=True)
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 2 or not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
        raise ValueError('Expected finite grayscale image in [0,1]')
    return image


def save_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def train(args, name, seed, kind, device):
    torch.set_num_threads(args.cpu_threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    image = load_image(name, args.size)
    config = dict(image=name, shape=list(image.shape), image_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                  seed=seed, kind=kind, width=args.width, hidden_layers=args.hidden_layers,
                  steps=args.steps, lr=args.lr, chunk=args.chunk, evaluate_every=args.evaluate_every,
                  implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  torch=str(torch.__version__), numpy=np.__version__, device=device,
                  device_name=torch.cuda.get_device_name(device) if device.startswith('cuda') else platform.processor())
    folder = args.output / name / f'seed_{seed}' / kind
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/'metrics.json').exists():
        old = json.loads((folder/'config.json').read_text())
        if old != config:
            raise ValueError(f'Existing output has different configuration: {folder}; choose --output')
        print(f'Skip complete: {name} {seed} {kind}', flush=True)
        return
    save_json(folder/'config.json', config)
    np.save(folder/'target.npy', image)
    h, w = image.shape
    yy, xx = torch.meshgrid(torch.linspace(-1,1,h), torch.linspace(-1,1,w), indexing='ij')
    coords = torch.stack((xx, yy), -1).reshape(-1,2).to(device)
    target = torch.from_numpy(image).reshape(-1,1).to(device)
    model = Network(kind, args.width, args.hidden_layers).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    n = len(coords)
    chunks = [(start, min(start+args.chunk, n)) for start in range(0,n,args.chunk)]

    @torch.no_grad()
    def evaluate():
        pred = torch.cat([model(coords[s:e]) for s,e in chunks]).cpu().numpy().reshape(h,w)
        mse = float(np.mean((pred.astype(np.float64)-image.astype(np.float64))**2))
        return pred, mse

    history = []
    best = math.inf
    started = time.perf_counter()
    with (folder/'curve.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['step','pre_update_mse','post_update_mse','psnr'])
        writer.writeheader()
        for step in range(1,args.steps+1):
            opt.zero_grad(set_to_none=True)
            loss_total = 0.
            for s,e in chunks:
                loss = ((model(coords[s:e])-target[s:e])**2).sum()/n
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Nonfinite loss: {folder} step {step}')
                loss.backward()
                loss_total += loss.detach().item()
            opt.step()  # One full-image gradient update, irrespective of chunk size.
            row = dict(step=step, pre_update_mse=loss_total, post_update_mse='', psnr='')
            if step % args.evaluate_every == 0 or step == args.steps:
                prediction, mse = evaluate()
                if not math.isfinite(mse):
                    raise FloatingPointError(f'Nonfinite evaluation: {folder}')
                psnr = -10*math.log10(mse) if mse else 999.
                row.update(post_update_mse=mse, psnr=psnr)
                history.append((step,mse))
                best = min(best,mse)
                print(f'{device} {name} seed={seed} {kind} step={step} PSNR={psnr:.3f}', flush=True)
            writer.writerow(row)
            if step % args.evaluate_every == 0:
                handle.flush()
    np.save(folder/'prediction.npy', prediction)
    torch.save({'model':model.cpu().state_dict(), 'config':config}, folder/'final.pt')
    save_json(folder/'metrics.json', dict(final_mse=mse, final_psnr=psnr,
        best_sampled_mse=best, best_sampled_psnr=-10*math.log10(best) if best else 999.,
        seconds=time.perf_counter()-started, parameters=sum(p.numel() for p in model.parameters())))


def summarize(args):
    rows, paired = [], []
    for name in args.images:
        differences = []
        for seed in args.seeds:
            pair = {}
            for kind in ['siren','ripple']:
                path = args.output/name/f'seed_{seed}'/kind/'metrics.json'
                if path.exists():
                    metrics = json.loads(path.read_text())
                    rows.append(dict(image=name,seed=seed,kind=kind,**metrics))
                    pair[kind] = metrics
            if len(pair) == 2:
                differences.append(pair['ripple']['final_psnr']-pair['siren']['final_psnr'])
        if differences:
            d = np.array(differences)
            rng = np.random.default_rng(20261123)
            means = rng.choice(d, (10000,len(d)), replace=True).mean(1)
            low,high = np.quantile(means,[.025,.975])
            paired.append(dict(image=name,n_pairs=len(d),mean_delta_db=d.mean(),median_delta_db=np.median(d),
                std_delta_db=d.std(ddof=1) if len(d)>1 else '',ripple_wins=int((d>0).sum()),
                bootstrap_low_db=low,bootstrap_high_db=high))
    for filename, records in [('metrics.csv',rows),('paired_summary.csv',paired)]:
        if records:
            with (args.output/filename).open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    print('Summary:', args.output/'paired_summary.csv', flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images',nargs='+',default=['camera','grass','gravel','brick','astronaut','coins'])
    p.add_argument('--seeds',nargs='+',type=int,default=[101,102,103,104,105])
    p.add_argument('--devices',nargs='+',default=['cuda:0'])
    p.add_argument('--size',type=int,default=512,help='Square resize; 0 preserves native shape')
    p.add_argument('--steps',type=int,default=4000)
    p.add_argument('--width',type=int,default=256)
    p.add_argument('--hidden-layers',type=int,default=3)
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--chunk',type=int,default=16384)
    p.add_argument('--evaluate-every',type=int,default=100)
    p.add_argument('--cpu-threads',type=int,default=4)
    p.add_argument('--output',type=Path,default=HERE/'results')
    p.add_argument('--summary-only',action='store_true')
    p.add_argument('--worker',type=int,default=None,help=argparse.SUPPRESS)
    args=p.parse_args()
    for key in ['steps','width','chunk','evaluate_every','cpu_threads']:
        if getattr(args,key)<=0: p.error(f'{key} must be positive')
    if args.size<0 or args.hidden_layers<0 or not math.isfinite(args.lr) or args.lr<=0:
        p.error('Invalid size, hidden-layers, or lr')
    if len(set(args.devices))!=len(args.devices) or len(set(args.seeds))!=len(args.seeds) or len(set(args.images))!=len(args.images):
        p.error('Devices, seeds and images must be unique')
    args.output=args.output.resolve(); args.output.mkdir(parents=True,exist_ok=True)
    if args.summary_only:
        summarize(args); return
    if args.worker is None:
        # Separate processes avoid shared RNG state. Both methods in a pair use the same GPU.
        children=[subprocess.Popen([sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],'--worker',str(i)])
                  for i in range(len(args.devices))]
        try:
            codes=[child.wait() for child in children]
        except BaseException:
            for child in children: child.terminate()
            for child in children: child.wait()
            raise
        summarize(args)
        if any(codes): raise SystemExit('A worker failed; inspect terminal output. Completed runs are retained.')
        return
    device=args.devices[args.worker]
    pairs=[(name,seed) for name in args.images for seed in args.seeds]
    for i,(name,seed) in enumerate(pairs):
        if i%len(args.devices)!=args.worker: continue
        order=['siren','ripple'] if i%2==0 else ['ripple','siren']
        for kind in order: train(args,name,seed,kind,device)

if __name__=='__main__': main()
