"""Build a single English report from completed, validated GPU runs."""
import os
from pathlib import Path
R=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(R/'.mpl'))
import sys
sys.dont_write_bytecode=True
import json
import csv
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from benchmark import TASKS, CONFIG, make_model, truth, family

NAMES=dict(zip(TASKS,['Music audio','Speech audio','Video representation','Gradient-supervised reconstruction','Laplacian-supervised reconstruction','Gradient-field blending edit','SDF / Eikonal','Helmholtz forward problem','Wave equation','Helmholtz coefficient inversion','Function prior / hypernetwork']))
DESCRIPTIONS={
'audio_bach':'The first 2048 samples of the official gt_bach.wav (resampled to 8 kHz, about 0.256 s), peak-normalized. SNR measures the fit to the training samples; the full music piece and unseen audio are not evaluated.',
'audio_counting':'A speech clip of the same length from the official gt_counting.wav; uses the same preprocessing and evaluation definitions as the music task.',
'video':'Continuous grayscale synthetic video u=.5+.25 sin(3pi(x-.3t))cos(2piy)+.25 exp(-12[(x-.5t)^2+(y+.3t)^2]). Testing uses spatiotemporal coordinates not seen in training, with a PSNR range of 1; this is not the cat/bikes video of the original paper.',
'poisson_gradient':'u=sin(pix)sin(piy); training supervises the gradient and the origin value u(0,0)=0, which removes the constant degree of freedom; no post-hoc offset alignment at test time.',
'poisson_laplacian':'Same analytic field as above; training supervises Deltau=-2pi^2u and the exact zero Dirichlet boundary; function values over the whole domain are used only for the final test.',
'poisson_edit':'u=.6 sin(pix)sin(piy)+.4 cos(2pix)sin(piy); training supervises the blended gradient and the origin value. This is an integrable global gradient blend, not equivalent to the local natural-image editing of the original paper.',
'sdf':'Sphere of radius .6; training uses only surface points, outward normals, Eikonal and off-surface constraints; testing uses the true signed distance. The statues/indoor scenes of the original paper are not used, and no mesh reconstruction is done.',
'helmholtz':'2D real-valued Deltau+u=f, u=sin(pix)sin(piy), f=(1-2pi^2)u, zero Dirichlet boundary; no complex wave field, PML or point source.',
'wave':'1D space + time: 4u_tt-u_xx=0, u=sin(pix)cos(pi(t+1)/2), x,t in [-1,1]. Physical time tau=(t+1)/2; training includes the initial value, zero initial velocity and zero spatial boundary.',
'inverse_helmholtz':'Deltau+m u=f with true constant squared slowness m=2 and source f=(2-2pi^2)sin(pix)sin(piy). The wave field and a single m are learned jointly, m initialized to 1, with no additional range constraint; 24 receivers at y=.35, x in [-.9,.9]. This is not the spatially varying, multi-source FWI of the original paper.',
'function_prior':'Each field is a random linear combination of sin(pix)sin(piy), cos(pix)sin(piy) and sin(2pix)cos(piy), with coefficients uniformly distributed in [-1,1]^3. A sparse set of coordinates/values is encoded and a hypernetwork generates increments for all INR parameters. 256 training functions, 64 unseen test functions, no test-time fine-tuning; the latent/weight regularization of the original paper is not used, and this is not a reproduction of CelebA inpainting.'}

def read(path): return json.loads(Path(path).read_text())
rows=[]
for task in TASKS:
    for kind in ['sine','ripple']:
        rows.extend(read(R/'results'/f'{task}_{kind}.json'))
assert len(rows)==110 and len({(r['task'],r['model'],r['seed']) for r in rows})==110
assert all(np.isfinite(list(r['metrics'].values())).all() for r in rows)
lookup={(r['task'],r['model'],r['seed']):r for r in rows}

def vals(task,kind,key): return np.array([lookup[task,kind,s]['metrics'][key] for s in CONFIG['final_seeds']])
def fmt(a): return f'{np.mean(a):.5g} +/- {np.std(a,ddof=1):.3g}'
def ci(a):
    mean=float(np.mean(a)); half=2.7764451051977987*float(np.std(a,ddof=1))/math.sqrt(5)
    return mean,mean-half,mean+half

def group(task,kind):
    row=lookup[task,kind,0]
    return read(R/Path(row['checkpoint']).parent/'summary.json')

def histories(task,kind):
    return read(R/Path(lookup[task,kind,0]['checkpoint']).parent/'history.json')

fields=['task','model','seed','lr','parameters','max_steps','selected_step','group_seconds','device']+sorted({k for r in rows for k in r['metrics']})
with (R/'metrics.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
    for row in rows: w.writerow({**{k:row[k] for k in fields[:9]},**row['metrics']})
(R/'results.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
figdir=R/'figures'; figdir.mkdir(exist_ok=True)

# Main comparison: log scale preserves readable differences across tasks.
fig,ax=plt.subplots(figsize=(13,5.6)); xx=np.arange(len(TASKS))
for off,kind,color in [(-.17,'sine','tab:blue'),(.17,'ripple','tab:orange')]:
    values=[vals(t,kind,'relative_l2') for t in TASKS]
    means=np.array([v.mean() for v in values]); std=np.array([v.std(ddof=1) for v in values])
    ax.scatter(xx+off,means,marker='D',s=35,label=kind,color=color)
    for i,v in enumerate(values): ax.scatter(np.full(5,i+off),v,s=11,alpha=.35,color=color)
ax.axhline(1,color='gray',linestyle='--',linewidth=1,label='zero prediction baseline')
ax.set_yscale('log'); ax.set_xticks(xx,TASKS,rotation=32,ha='right'); ax.set_ylabel('Relative L2 (lower is better)'); ax.legend(); ax.grid(axis='y',alpha=.2)
fig.tight_layout(); fig.savefig(figdir/'comparison.png',dpi=160); plt.close(fig)

fig,axes=plt.subplots(3,4,figsize=(16,10)); axes=axes.ravel()
for ax,task in zip(axes,TASKS):
    for kind,color in [('sine','tab:blue'),('ripple','tab:orange')]:
        hs=histories(task,kind); steps=[r['step'] for r in hs]; values=np.array([r['val_loss'] for r in hs])
        for i in range(5): ax.semilogy(steps,values[:,i],alpha=.22,color=color,linewidth=.8)
        ax.semilogy(steps,values.mean(1),label=kind,color=color)
    ax.set_title(task); ax.set_xlabel('optimizer step'); ax.set_ylabel('validation constraint loss'); ax.legend(fontsize=7); ax.grid(alpha=.2)
axes[-1].axis('off'); fig.tight_layout(); fig.savefig(figdir/'validation_curves.png',dpi=160); plt.close(fig)

# Gridded visualizations are direct checkpoint inference, never interpolation of random samples.
torch.set_num_threads(1)
axis=torch.linspace(-1,1,80)
xx,yy=torch.meshgrid(axis,axis,indexing='ij')
coords=torch.stack([xx.flatten(),yy.flatten()],-1)
for task in TASKS:
    models={}
    for kind in ['sine','ripple']:
        saved=torch.load(R/lookup[task,kind,0]['checkpoint'],map_location='cpu',weights_only=True)
        m=make_model(task,kind); m.load_state_dict(saved['model']); m.eval(); models[kind]=m
    if task.startswith('audio'):
        fig,ax=plt.subplots(figsize=(11,3))
        data=np.load(R/lookup[task,'sine',0]['prediction'])
        tt=np.arange(len(data['target']))/8000
        ax.plot(tt,data['target'][:,0],label='target',color='black',linewidth=.7,alpha=.7)
        for kind in ['sine','ripple']:
            a=np.load(R/lookup[task,kind,0]['prediction']); ax.plot(tt,a['prediction'][:,0],label=kind,linewidth=.6,alpha=.8)
        ax.set_xlabel('seconds'); ax.set_ylabel('normalized amplitude'); ax.set_title(task+' | seed 0'); ax.legend(); fig.tight_layout()
    else:
        if task in ('video','sdf'): inputs=torch.cat([coords,torch.zeros(len(coords),1)],-1)
        else: inputs=coords
        with torch.no_grad():
            if task=='function_prior':
                data=np.load(R/lookup[task,'sine',0]['prediction']); c=torch.tensor(data['coefficients'][:1]); context=torch.tensor(data['context'][:1])
                target=family(inputs[None],c).flatten().numpy()
                pred={k:m(inputs[None],context).flatten().numpy() for k,m in models.items()}
            else:
                target=truth(task,inputs).flatten().numpy()
                pred={k:m(inputs).flatten().numpy() for k,m in models.items()}
        fig,axes=plt.subplots(1,5,figsize=(15,3.1))
        data=[target,pred['sine'],pred['ripple'],abs(pred['sine']-target),abs(pred['ripple']-target)]
        maxerr=max(float(data[3].max()),float(data[4].max()),1e-10)
        titles=['Ground truth','SIREN','Ripple','SIREN abs error','Ripple abs error']
        for i,(ax,z,title) in enumerate(zip(axes,data,titles)):
            image=ax.imshow(z.reshape(80,80).T,origin='lower',extent=(-1,1,-1,1),cmap='viridis' if i<3 else 'magma',vmin=float(target.min()) if i<3 else 0,vmax=float(target.max()) if i<3 else maxerr)
            ax.set_title(title,fontsize=9); fig.colorbar(image,ax=ax,shrink=.65)
        fig.suptitle(task+' | seed 0'+(' | third coordinate = 0' if task in ('video','sdf') else ''),fontsize=11); fig.tight_layout()
    fig.savefig(figdir/f'{task}.png',dpi=150); plt.close(fig)

oldrows=[json.loads(line) for line in (R/'baseline_CPU/results.jsonl').read_text().splitlines()]
wins=sum(vals(t,'sine','relative_l2').mean()<vals(t,'ripple','relative_l2').mean() for t in TASKS)
setup=read(R/'setup_validation.json')
verification=read(R/'verification.json')
assert verification['status']=='passed'
text=f'''# GPU Experiment Summary: Ripple(a=1/4,b=40) vs. SIREN

Date: 2026-11-23. All training actually ran on two NVIDIA GeForce RTX 3090 Ti cards, using the project's `conda/envs/act_func/bin/python`. This report covers all 11 tasks of the original `compares`.

**This round completed 110 main training runs (11 tasks * 2 models * 5 seeds), plus 176 independent learning-rate trials and 10 Helmholtz learning-rate sensitivity runs; each main run is 12000 steps.** The tasks are still explicitly labeled reduced-scale benchmarks and cannot serve as a reproduction of the SIREN paper with its real data, full network size and full budget. The GPUs make more training feasible; the improved reliability comes from the budget, sampling, independent tuning and verification, not from the GPUs themselves.

## 1. Main Results

On the fixed independent test set, SIREN has the lower mean relative L2 on {wins}/11 tasks and Ripple on {11-wins}/11. This count only describes the current data, initialization and training pipeline; whether each task is learned well must also be judged from the absolute error, seed-to-seed variation, convergence curves and PDE residuals.

relative L2 = ||prediction-truth||_2/||truth||_2, lower is better. A zero output has relative L2 of 1. The table shows the mean +/- sample standard deviation over 5 seeds. The paired difference is Delta=Ripple-SIREN; a positive value means SIREN is lower. The 95% interval is a paired t interval with n=5, without multiple-comparison correction across the 11 tasks, and is not a significance claim about overall superiority.

|Task|SIREN relative L2 v|Ripple relative L2 v|Paired Delta mean [95% interval]|
|---|---:|---:|---:|
'''
for t in TASKS:
    a,b=vals(t,'sine','relative_l2'),vals(t,'ripple','relative_l2'); delta,lo,hi=ci(b-a)
    text+=f'|{NAMES[t]}|{fmt(a)}|{fmt(b)}|{delta:.4g} [{lo:.4g}, {hi:.4g}]|\n'
text+='\nKey numerical interpretation:\n\n'
text+=f'- Music clip: SIREN mean SNR {vals("audio_bach","sine","snr_db").mean():.3f} dB, Ripple {vals("audio_bach","ripple","snr_db").mean():.3f} dB. The music ranking from the short-budget CPU round should be re-examined in light of this longer-budget round.\n'
d,lo,hi=ci(vals('audio_counting','ripple','relative_l2')-vals('audio_counting','sine','relative_l2'))
text+=f'- Speech clip: the paired error-difference interval is [{lo:.4g}, {hi:.4g}]; '+('it contains 0, so this round cannot reliably distinguish which is better.' if lo<=0<=hi else 'it does not cross 0, but this applies only to the current clip and training protocol.')+'\n'
text+=f'- Inversion: true m=2, SIREN mean m={vals("inverse_helmholtz","sine","squared_slowness").mean():.5g}, Ripple mean m={vals("inverse_helmholtz","ripple","squared_slowness").mean():.5g}; the coefficient error must be considered, not just the wave-field fit.\n'
text+=f'- Function prior: mean MSE with correct/shuffled context is SIREN {vals("function_prior","sine","mse").mean():.5g}/{vals("function_prior","sine","shuffled_context_mse").mean():.5g}, Ripple {vals("function_prior","ripple","mse").mean():.5g}/{vals("function_prior","ripple","shuffled_context_mse").mean():.5g}; the shuffled context checks whether predictions depend on the given observations.\n'
text+='- For PDE/SDF tasks, if relative L2 is close to 1, the task cannot be called successfully solved even when some constraint loss or surface-value error is very small; this reflects the outcome of the current optimization pipeline and does not prove that the activation lacks expressive power.\n'
text+='\n![Main results](figures/comparison.png)\n\nLarge diamonds are means and small dots are individual training seeds; the vertical axis is log-scaled. See the table for the numerical means and standard deviations.\n\n'
text+='''## 2. Data, Models and Fairness

This round imports `modules_mlp.MLPNet` directly from the parent directory. Ripple uses `relu(x+.25 sin(40x))` and the native `ripple_init(a=.25,b=40)`; SIREN uses `sin(30x)`, `sine_init` and the first-layer initialization. Ripple is not smoothed or otherwise modified. Architectures are identical within each task pair, so the comparison is of "activation + matching initialization". Source-file SHA256 hashes, Python/PyTorch/CUDA versions and GPU model are in `environment_sine.json` and `environment_ripple.json`.

Plain INR: 3 hidden layers of width 64 and a linear output. Hypernetwork task: an INR with 3 layers of width 32, a 3->64->64->32 set encoder, and a linear hypernetwork that generates increments for all INR parameters. Both models have the same parameter count and the same optimization opportunities.

Each of the two cards runs one model; independent seeds are batched via vmap with no parameter sharing, and the losses are summed so that each network receives its own gradient. Losses and parameter gradients were verified to agree between the batched and single-model versions. Training uses float32, no AMP, TF32 disabled and deterministic algorithms enabled; second-derivative diagnostics are converted to float64.

|Item|Original CPU round|This GPU round|
|---|---|---|
|Main random seeds|3|5 (0-4)|
|Main steps|600|12000; all runs reach the limit, then the checkpoint is selected on the validation set|
|Plain INR width|32|64|
|Learning rate|Fixed 1e-4|Selected independently per task and model from 3e-5 / 1e-4 / 3e-4 / 1e-3|
|Tuning seeds and budget|None|100, 101; 3000 steps per candidate|
|Optimizer/schedule|Adam, fixed learning rate|Adam, cosine decay to 10% of the initial value|
|In-domain training points/step|128|512 (video 2048)|
|Boundary/surface points/step|64|256|
|Audio samples/step|256|1024, with replacement|
|Plain test points|4096|16384; all models share the same test set|
|Hypernetwork training functions / functions per step|64 / 1|256 / 4|
|Hypernetwork context points|32|64|
|Hypernetwork test functions|16|64, 512 query points per field|
|Second-order diagnostics|AD and FD coordinates slightly differ|float64 AD/FD on the same coordinates, step sizes .01/.003/.001|

Validation is run every 500 steps. Tuning selects the initial learning rate by the average over the two tuning seeds of the "best fixed validation constraint loss"; in main training, each seed independently selects the checkpoint with the lowest validation loss. PDE validation uses only the derivative, boundary, initial-value and receiver constraints from the training definition, never the full-domain true solution or the true inverted coefficient, to select models. Audio is a fit to the training samples, validated on all fitted samples, and is not described as generalization to unseen audio. The main test random stream is independent of training and validation and is not used for tuning or checkpoint selection.

Gradient-type losses are gradient MSE + squared origin value. The squared Laplacian residual is divided by (2pi^2)^2; Helmholtz by (2pi^2-m_true)^2, plus 10*boundary MSE. Inversion additionally adds 10*receiver MSE; m_true appears only in the known source scaling and is not used as coefficient supervision. The squared wave residual is divided by pi^4, plus 10*initial-value MSE, initial-velocity MSE and 10*boundary MSE. SDF: 10*surface-value MSE + normal MSE + Eikonal MSE + .1 mean(exp(-50|u|)). These constraints and weights are the same as in the original CPU round.

## 3. Per-Task Results

All errors are evaluated directly on the network output, with no post-hoc constant shift, SDF sign flipping or pixel clipping. Examples always use seed 0; video uses t=0, SDF uses z=0, and the function prior uses the first test function; examples were not cherry-picked by performance. For audio SNR, video PSNR and sign_accuracy, higher is better; for all other error metrics, lower is better. The wave gradient uses the normalized time t.

'''
for task in TASKS:
    text+=f'### {NAMES[task]}\n\n{DESCRIPTIONS[task]}\n\n'
    gs,gr=group(task,'sine'),group(task,'ripple')
    text+=f'Parameters per model: {gs["parameters"]}. Selected initial learning rate: SIREN={gs["lr"]:g}, Ripple={gr["lr"]:g}.\n\n'
    text+='|Metric|SIREN (mean +/- SD)|Ripple (mean +/- SD)|\n|---|---:|---:|\n'
    for key in lookup[task,'sine',0]['metrics']:
        text+=f'|{key}|{fmt(vals(task,"sine",key))}|{fmt(vals(task,"ripple",key))}|\n'
    text+='\n|Seed|SIREN relative L2|Ripple relative L2|SIREN selected step|Ripple selected step|\n|---|---:|---:|---:|---:|\n'
    for seed in range(5):
        s,r=lookup[task,'sine',seed],lookup[task,'ripple',seed]
        text+=f'|{seed}|{s["metrics"]["relative_l2"]:.6g}|{r["metrics"]["relative_l2"]:.6g}|{s["selected_step"]}|{r["selected_step"]}|\n'
    text+='\n'
    for kind in ['sine','ripple']:
        hs=histories(task,kind); mid=np.mean(next(h['best_val'] for h in hs if h['step']==6000)); end=np.mean(hs[-1]['best_val'])
        improvement=(mid-end)/max(abs(mid),1e-30)
        text+=f'{kind}: mean best validation constraint loss went from {mid:.5g} at step 6000 to {end:.5g} at the end, a {improvement:.1%} decrease over the second half; '
    text+='These changes indicate whether training was still improving; they do not prove that a global optimum was reached.\n\n'
    if task in ('poisson_laplacian','helmholtz','wave','inverse_helmholtz'):
        text+='Second-order residuals are computed on the same set of 4096 interior coordinates. If the FD error is much larger than the AD error, or grows markedly as the step size shrinks, the behavior across piecewise boundaries is not adequately described by the AD residual; this is not a rigorous proof of a weak or classical solution.\n\n'
    if task=='function_prior':
        text+='shuffled_context_mse replaces the context with observations from another test function. If the MSE with the correct context is clearly lower, the network does use the context; if they are similar, one should not claim an effective prior was learned based on the numerical ranking alone.\n\n'
    text+=f'![{NAMES[task]} example](figures/{task}.png)\n\n'
text+='## 4. Supplementary Helmholtz Learning-Rate Sensitivity\n\nIn the main experiment, SIREN with learning rate 1e-3 showed unstable validation curves on some seeds, so a 3e-4 check with the same budget for both models was added during the run. The addition was motivated by observed training/validation behavior and is a supplementary analysis; it does not replace the main table, and the final models were not reselected based on test results. Both models use 5 seeds, 12000 steps, and the same sampling and validation rules.\n\n'
text+='|Model|Main lr=1e-3 relative L2|Supplementary lr=3e-4 relative L2|Supplementary errors for 5 seeds|\n|---|---:|---:|---|\n'
for kind in ['sine','ripple']:
    supplementary=read(R/'sensitivity'/'results'/f'helmholtz_{kind}.json')
    assert read(R/'sensitivity'/f'verification_{kind}.json')['status']=='passed'
    errors=np.array([r['metrics']['relative_l2'] for r in supplementary])
    text+=f'|{kind}|{fmt(vals("helmholtz",kind,"relative_l2"))}|{fmt(errors)}|'+', '.join(f'{v:.5g}' for v in errors)+'|\n'
text+='\nSupplementary data, predictions, weights and replay checks are saved in `sensitivity/`. Hashes of the main-experiment prediction files were checked and were not overwritten by the additional analysis. Two learning-rate levels are still only a limited stability check, and one cannot infer that the globally optimal model settings have been found.\n\n'
text+='''## 5. Convergence, Derivatives and Limits of Inference

![Validation curves](figures/validation_curves.png)

Thin lines are individual seeds; thick lines are the mean validation constraint loss over 5 seeds. Both models use the same task definitions and corresponding validation sampling, but each learning rate was chosen by independent tuning; the curves cannot be interpreted as an activation ablation at the same learning rate.

Ripple's ReLU truncation is generally non-differentiable at x+.25sin(40x)=0. Its second derivative in the active region is non-zero, but autodiff does not include singular terms in the distributional sense. Hence a low AD residual does not mean the physical solution is correct over the whole domain. Finite differences are still affected by step size, truncation error and high-frequency structure; the reported multi-step-size diagnostics only provide additional evidence and cannot replace a more complete weak-form/convergence analysis.

Most tasks use analytic targets, and only one network depth, one frequency configuration and four learning-rate levels are compared; several tasks selected the upper bound of the search, 1e-3, so the search range is not shown to contain the globally optimal learning rate. No search over network depth, Ripple initialization or the a/b parameters was performed. Five training seeds and a single shared test set are also insufficient to cover all data distributions. Even if an error drops markedly on some task, this cannot be directly extrapolated to natural images, real videos, complex shapes or spatially varying-coefficient FWI.

## 6. Comparison with the Previous CPU Round

A snapshot of the previous round's data is saved in `baseline_CPU/`. Below, only the means of the two rounds are compared, to show the effect of changing the whole workflow. Training steps, architecture, optimization, sampling and evaluation sets all changed, so improvements cannot be attributed to the GPU, and paired significance inference cannot be applied to the differences between the two rounds here.

|Task|CPU SIREN|GPU SIREN|CPU Ripple|GPU Ripple|
|---|---:|---:|---:|---:|
'''
for task in TASKS:
    old={k:np.mean([r['metrics']['relative_l2'] for r in oldrows if r['task']==task and r['model']==k]) for k in ['sine','ripple']}
    text+=f'|{NAMES[task]}|{old["sine"]:.5g}|{vals(task,"sine","relative_l2").mean():.5g}|{old["ripple"]:.5g}|{vals(task,"ripple","relative_l2").mean():.5g}|\n'
text+='\n## 7. Checks, Timing and Reproduction\n\n'
text+=f'Pre-run checks: {setup["status"]}, covering losses and parameter gradients of 14 batched/independent network groups, analytic derivatives, and paired sampling across GPUs. Post-run checks: {verification["status"]}; verified the 110 main predictions and metrics, weight replay (including hypernetwork contexts), paired parameter counts and test coordinates, learning-rate selection and training configuration. See `setup_validation.json`, `verification.json` and the corresponding logs for details.\n\n'
text+='|Model|Total tuning-group seconds|Total main-group seconds|Notes|\n|---|---:|---:|---|\n'
for kind in ['sine','ripple']:
    tuned=[read(p) for p in (R/'runs').glob(f'tune_*_{kind}_lr*/summary.json')]
    finals=[group(t,kind) for t in TASKS]
    text+=f'|{kind}|{sum(r["group_seconds"] for r in tuned):.1f}|{sum(r["group_seconds"] for r in finals):.1f}|Each group trains 2 tuning / 5 main networks simultaneously, including validation|\n'
text+='''
The two cards work in parallel, so the sum of the two rows is not the overall wall-clock time, and group time is not the serial time of a single model; do not use these numbers to claim precise throughput ratios between the models.

Run the full pipeline from the activation directory (both GPUs in parallel, followed by supplementary checks, verification and the report):

```bash
bash compares_GPU/run_all.sh
```

To regenerate only the report, run `PYTHONDONTWRITEBYTECODE=1 conda/envs/act_func/bin/python compares_GPU/report.py`.

Complete training groups with a matching configuration are skipped automatically; if the configuration or source-code hash does not match, reuse is refused to avoid mixing in stale results. An interrupted group is rerun from the start of that group; resuming optimizer state mid-run is not claimed to be supported.

File index: `REPORT.md` is the single-file summary of all tasks; `PROTOCOL.md` is the pre-run protocol; `metrics.csv` / `results.jsonl` contain the main per-seed metrics; `selection/` holds the learning-rate candidates and selection for each task; `runs/` stores training/validation histories and checkpoints; `predictions/` stores test coordinates, predictions, ground truth and hypernetwork contexts; `figures/` stores the plots; `environment_*.json`, `sine.log` and `ripple.log` store the environment and execution records. `runs/pilot_*` are engineering checks and are not counted in the main results.

Sources: [SIREN paper](https://arxiv.org/abs/2006.09661), [authors' project page](https://www.vincentsitzmann.com/siren/), and the local official `siren_master` code. Differences between the tasks and the paper's settings are listed item by item in each task description.
'''
(R/'REPORT.md').write_text(text,encoding='utf8')
print(f'Report generated: {len(rows)} final runs; SIREN lower mean relative L2 in {wins}/11 tasks.')

# Mark the artifact set complete only after every required result and verification exists.
from benchmark import dump, sha
for kind in ['sine','ripple']:
    progress=read(R/f'progress_{kind}.json')
    progress.update(status='complete',primary_tasks=11,sensitivity_runs=5)
    dump(R/f'progress_{kind}.json',progress)
dump(R/'status.json',dict(status='complete',primary_runs=110,tuning_runs=176,sensitivity_runs=10,report='REPORT.md',verification='passed'))
manifest={str(p.relative_to(R)):sha(p) for p in sorted(R.rglob('*')) if p.is_file() and '.mpl' not in p.parts and p.suffix not in ('.log','.tmp') and p.name!='artifact_manifest.json'}
dump(R/'artifact_manifest.json',manifest)
