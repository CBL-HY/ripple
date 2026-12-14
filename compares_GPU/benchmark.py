"""GPU multi-task benchmark. All learned activations come from modules_mlp.
Independent replicas are batched with torch.func.vmap, never averaged in parameter space.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('MPLCONFIGDIR', os.path.join(os.path.dirname(__file__), '.mpl'))
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import argparse
import copy
import hashlib
import json
import math
import platform
import time
import numpy as np
import torch
from torch import nn
from torch.func import functional_call, stack_module_state, vmap
from scipy.io import wavfile
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from modules_mlp import MLPNet, Ripple

P = math.pi
TASKS = ['audio_bach', 'audio_counting', 'video', 'poisson_gradient',
         'poisson_laplacian', 'poisson_edit', 'sdf', 'helmholtz', 'wave',
         'inverse_helmholtz', 'function_prior']
CONFIG = dict(width=64, hidden_layers=3, prior_width=32, lr_candidates=[3e-5, 1e-4, 3e-4, 1e-3],
              tuning_seeds=[100, 101], final_seeds=[0, 1, 2, 3, 4], tuning_steps=3000,
              final_steps=12000, validation_interval=500, batch=512, boundary_batch=256,
              prior_fields=4, prior_queries=128, prior_context=64, prior_train_fields=256,
              test_points=16384, test_prior_fields=64, test_prior_queries=512,
              adam_betas=[0.9, 0.999], adam_eps=1e-8, schedule='cosine to 0.1 initial lr',
              precision='float32, no AMP, TF32 off; float64 derivative diagnostics',
              selection='lowest held-out constraint loss; no solution values for PDE tuning')

def dump(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf8')
    temp.replace(path)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def configure(device):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required: CPU fallback is forbidden in this experiment.')
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)

def dimension(task):
    return 1 if task.startswith('audio') else 3 if task in ('sdf', 'video') else 2

def mlp(kind, d=2, width=None):
    return MLPNet(d, 1, CONFIG['hidden_layers']-1, width or CONFIG['width'], kind,
                  **({'a': .25, 'b': 40} if kind in ('ripple', 'ripple_ungated', 'ripple_softplus') else {}))

class Prior(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.base = mlp(kind, 2, CONFIG['prior_width'])
        self.enc = nn.Sequential(nn.Linear(3,64), nn.ReLU(), nn.Linear(64,64),
                                 nn.ReLU(), nn.Linear(64,32))
        self.hyper = nn.Linear(32, sum(p.numel() for p in self.base.parameters()))
        nn.init.normal_(self.hyper.weight, std=1e-5)
        nn.init.zeros_(self.hyper.bias)

    def forward(self, x, context):
        # x: [fields, queries, 2], context: [fields, observations, 3]
        z = self.enc(context).mean(-2)
        delta = self.hyper(z)
        params = {}; offset = 0
        for name, p in self.base.named_parameters():
            params[name] = p.unsqueeze(0) + delta[:,offset:offset+p.numel()].reshape(-1,*p.shape)
            offset += p.numel()
        return vmap(lambda pp, xx: functional_call(self.base, pp, (xx,)))(params, x)

class Inverse(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.field = mlp(kind)
        self.coefficient = nn.Parameter(torch.tensor(1.0))
    def forward(self, x):
        return self.field(x)

def make_model(task, kind):
    return Prior(kind) if task == 'function_prior' else Inverse(kind) if task == 'inverse_helmholtz' else mlp(kind, dimension(task))

def truth(task, x):
    if task == 'video':
        a,b,t = x.split(1,-1)
        return .5 + .25*torch.sin(3*P*(a-.3*t))*torch.cos(2*P*b) + .25*torch.exp(-12*((a-.5*t)**2+(b+.3*t)**2))
    if task == 'sdf':
        return x.norm(dim=-1,keepdim=True)-.6
    a,b = x.split(1,-1)
    if task == 'wave':
        return torch.sin(P*a)*torch.cos(P*(b+1)/2)
    u = torch.sin(P*a)*torch.sin(P*b)
    return .6*u+.4*torch.cos(2*P*a)*torch.sin(P*b) if task == 'poisson_edit' else u

def exact_gradient(task, x):
    a,b = x.split(1,-1)
    if task == 'wave':
        return torch.cat([P*torch.cos(P*a)*torch.cos(P*(b+1)/2),
                          -P/2*torch.sin(P*a)*torch.sin(P*(b+1)/2)],-1)
    gx = P*torch.cos(P*a)*torch.sin(P*b)
    gy = P*torch.sin(P*a)*torch.cos(P*b)
    if task == 'poisson_edit':
        gx = .6*gx-.8*P*torch.sin(2*P*a)*torch.sin(P*b)
        gy = .6*gy+.4*P*torch.cos(2*P*a)*torch.cos(P*b)
    return torch.cat([gx,gy],-1)

def family(x, c):
    a,b = x.split(1,-1)
    return c[...,None,0:1]*torch.sin(P*a)*torch.sin(P*b) + c[...,None,1:2]*torch.cos(P*a)*torch.sin(P*b) + c[...,None,2:3]*torch.sin(2*P*a)*torch.cos(P*b)

def grad(y, x):
    return torch.autograd.grad(y.sum(), x, create_graph=True)[0]

def derivatives(y, x):
    g = grad(y,x)
    h = torch.cat([grad(g[...,j:j+1],x)[...,j:j+1] for j in range(x.shape[-1])],-1)
    return g,h

def mean_rep(x):
    return x.reshape(x.shape[0],-1).mean(-1)

def mse_rep(x,y):
    return mean_rep((x-y).square())

class Samples:
    def __init__(self, task, seeds, device, offset):
        self.task,self.device = task,device
        self.generators = [torch.Generator(device=device).manual_seed(offset+s) for s in seeds]
        self.B = len(seeds)
        if task.startswith('audio'):
            source = ROOT.parent/'siren_master'/'data'/('gt_'+task.split('_')[1]+'.wav')
            rate,a = wavfile.read(source)
            a = a.astype(np.float64)
            if a.ndim==2: a=a.mean(1)
            a=resample_poly(a,8000,rate)[:2048]
            a=a/max(abs(a).max(),1e-12)
            self.audio_x=torch.linspace(-1,1,len(a),device=device)[:,None]
            self.audio_y=torch.tensor(a,dtype=torch.float32,device=device)[:,None]
        self.train_coefficients = self.uniform((CONFIG['prior_train_fields'],3)) if task=='function_prior' else None

    def random(self,shape,normal=False):
        fun = torch.randn if normal else torch.rand
        return torch.stack([fun(shape,generator=g,device=self.device) for g in self.generators])
    def uniform(self,shape):
        return 2*self.random(shape)-1
    def randint(self,n,shape):
        return torch.stack([torch.randint(n,shape,generator=g,device=self.device) for g in self.generators])
    def boundary(self,n):
        x=self.uniform((n,2)); j=self.randint(2,(n,1)); side=2*self.randint(2,(n,1))-1
        x.scatter_(-1,j,side.to(x.dtype)); return x

    def batch(self, validation=False):
        n=CONFIG['batch']*(2 if validation else 1)
        nb=CONFIG['boundary_batch']*(2 if validation else 1)
        t=self.task
        if t.startswith('audio'):
            ids=torch.arange(len(self.audio_x),device=self.device).expand(self.B,-1) if validation else self.randint(len(self.audio_x),(1024,))
            return {'x':self.audio_x[ids], 'y':self.audio_y[ids]}
        if t=='function_prior':
            m=16 if validation else CONFIG['prior_fields']
            if validation:
                c=self.uniform((m,3))
            else:
                idx=self.randint(CONFIG['prior_train_fields'],(m,))
                c=self.train_coefficients[torch.arange(self.B,device=self.device)[:,None],idx]
            x=self.uniform((m,CONFIG['prior_queries'],2))
            cx=self.uniform((m,CONFIG['prior_context'],2))
            return {'x':x,'y':family(x,c),'context':torch.cat([cx,family(cx,c)],-1)}
        x=self.uniform((n if t!='video' else 2048,dimension(t)))
        out={'x':x}
        if t=='video': out['y']=truth(t,x)
        elif t=='sdf':
            s=self.random((nb,3),normal=True); normal=s/s.norm(dim=-1,keepdim=True)
            out.update(surface=.6*normal,normal=normal)
        elif t in ('poisson_gradient','poisson_edit'):
            out['origin']=torch.zeros(self.B,1,2,device=self.device)
        elif t=='wave':
            ic=self.uniform((nb,2)); ic[...,1]=-1
            bc=self.uniform((nb,2)); bc[...,0]=(2*self.randint(2,(nb,))-1).float()
            out.update(ic=ic,bc=bc)
        else:
            out['bc']=self.boundary(nb)
            if t=='inverse_helmholtz':
                rx=torch.linspace(-.9,.9,24,device=self.device)
                out['rec']=torch.stack([rx,torch.full_like(rx,.35)],-1).expand(self.B,-1,-1).clone()
        return out

class Ensemble:
    def __init__(self,task,kind,seeds,device):
        self.task,self.kind,self.seeds,self.device=task,kind,seeds,device
        models=[]
        for seed in seeds:
            torch.manual_seed(seed)
            models.append(make_model(task,kind).to(device))
        self.params,self.buffers=stack_module_state(models)
        self.template=copy.deepcopy(models[0]).to('meta')
        self.count=sum(p.numel() for p in models[0].parameters())
        del models
    def __call__(self,x,context=None):
        if context is None:
            return vmap(lambda pp,bb,xx:functional_call(self.template,(pp,bb),(xx,)))(self.params,self.buffers,x)
        return vmap(lambda pp,bb,xx,cc:functional_call(self.template,(pp,bb),(xx,cc)))(self.params,self.buffers,x,context)
    def state(self):
        return {k:v.detach().clone() for k,v in self.params.items()}


def objective(ensemble,batch):
    t=ensemble.task
    # Fresh leaves prevent fixed validation batches retaining graphs between evaluations.
    b={k:v.detach().requires_grad_(k in ('x','surface','ic')) for k,v in batch.items()}
    x=b['x']; y=ensemble(x,b.get('context'))
    if t.startswith('audio') or t in ('video','function_prior'):
        return mse_rep(y,b['y'])
    if t=='sdf':
        ys=ensemble(b['surface']); gs=grad(ys,b['surface']); g=grad(y,x)
        return 10*mean_rep(ys.square())+mse_rep(gs,b['normal'])+mean_rep((g.norm(dim=-1)-1).square())+.1*mean_rep(torch.exp(-50*y.abs()))
    if t in ('poisson_gradient','poisson_edit'):
        return mse_rep(grad(y,x),exact_gradient(t,x))+mean_rep(ensemble(b['origin']).square())
    g,h=derivatives(y,x)
    if t=='wave':
        iy=ensemble(b['ic']); ig=grad(iy,b['ic'])
        return mean_rep((4*h[...,1]-h[...,0]).square())/P**4+10*mse_rep(iy,truth(t,b['ic']))+mean_rep(ig[...,1].square())+10*mean_rep(ensemble(b['bc']).square())
    u=truth(t,x)
    if t=='poisson_laplacian':
        loss=mean_rep((h.sum(-1,keepdim=True)+2*P**2*u).square())/(2*P**2)**2
    else:
        k=ensemble.params['coefficient'][:,None,None] if t=='inverse_helmholtz' else 1.
        kt=2. if t=='inverse_helmholtz' else 1.
        loss=mean_rep((h.sum(-1,keepdim=True)+k*y+(2*P**2-kt)*u).square())/(2*P**2-kt)**2
        if t=='inverse_helmholtz': loss=loss+10*mse_rep(ensemble(b['rec']),truth(t,b['rec']))
    return loss+10*mse_rep(ensemble(b['bc']),truth(t,b['bc']))


def train_group(task,kind,seeds,device,lr,steps,phase,interval=None):
    interval=interval or CONFIG['validation_interval']
    tag=f'{phase}_{task}_{kind}_lr{lr:g}'
    dest=ROOT/'runs'/tag
    signature=dict(config=CONFIG,task=task,kind=kind,seeds=seeds,lr=lr,steps=steps,
                   module_sha256=sha(ROOT.parent/'modules_mlp.py'),benchmark_sha256=sha(__file__))
    digest=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    if (dest/'summary.json').exists():
        old=json.loads((dest/'summary.json').read_text())
        if old['signature']!=digest: raise RuntimeError(f'Configuration changed: refuse stale reuse: {dest}')
        return old
    dest.mkdir(parents=True,exist_ok=True)
    ensemble=Ensemble(task,kind,seeds,device)
    samples=Samples(task,seeds,device,10000)
    validation=Samples(task,seeds,device,50000).batch(validation=True)
    validation_hash=hashlib.sha256(validation['x'].cpu().numpy().tobytes()).hexdigest()
    optimizer=torch.optim.Adam(list(ensemble.params.values()),lr=lr,betas=(.9,.999),eps=1e-8,foreach=False)
    best=torch.full((len(seeds),),float('inf'),device=device)
    best_steps=torch.zeros(len(seeds),dtype=torch.long,device=device)
    best_state=ensemble.state()
    history=[]
    def evaluate(step,training_loss):
        nonlocal best,best_state
        val=objective(ensemble,validation).detach()
        if not torch.isfinite(val).all(): raise RuntimeError(f'Nonfinite validation {tag} step {step}')
        improved=val<best
        with torch.no_grad():
            for k,p in ensemble.params.items(): best_state[k][improved]=p[improved]
            best_steps[improved]=step
            best=torch.minimum(best,val)
        row=dict(step=step,train_loss=training_loss,val_loss=val.cpu().tolist(),best_val=best.cpu().tolist())
        history.append(row)
        dump(dest/'history.json',history)
        dump(ROOT/f'progress_{kind}.json',dict(phase=phase,task=task,model=kind,lr=lr,step=step,max_steps=steps,val_loss=row['val_loss'],elapsed=time.perf_counter()-start))
        print(f'{tag}: {step}/{steps} val={np.mean(row["val_loss"]):.5g} seconds={time.perf_counter()-start:.1f}',flush=True)
    torch.cuda.synchronize(device)
    start=time.perf_counter()
    evaluate(0,None)
    for step in range(1,steps+1):
        optimizer.zero_grad(set_to_none=True)
        rate=lr*(.1+.9*.5*(1+math.cos(P*(step-1)/steps)))
        for group in optimizer.param_groups: group['lr']=rate
        losses=objective(ensemble,samples.batch())
        # Sum: each independent replica gets its own loss gradient, not / ensemble size.
        losses.sum().backward()
        optimizer.step()
        if step%interval==0 or step==steps:
            evaluate(step,losses.detach().cpu().tolist())
    torch.cuda.synchronize(device)
    seconds=time.perf_counter()-start
    for i,seed in enumerate(seeds):
        torch.save(dict(model={k:v[i].cpu() for k,v in best_state.items()},task=task,kind=kind,seed=seed,
                        selected_step=int(best_steps[i]),selected_validation=float(best[i]),config=CONFIG),dest/f'seed_{seed}.pt')
    summary=dict(signature=digest,task=task,model=kind,seeds=seeds,lr=lr,steps=steps,
                 selected_steps=best_steps.cpu().tolist(),validation=best.cpu().tolist(),
                 parameters=ensemble.count,group_seconds=seconds,device=str(device),
                 gpu_name=torch.cuda.get_device_name(device),validation_hash=validation_hash,
                 cuda_peak_allocated_mb=torch.cuda.max_memory_allocated(device)/2**20,
                 path=str(dest.relative_to(ROOT)))
    dump(dest/'summary.json',summary)
    return summary


def test_model(checkpoint,device):
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    task,kind,seed=saved['task'],saved['kind'],saved['seed']
    model=make_model(task,kind).to(device)
    model.load_state_dict(saved['model']); model.eval()
    # Fixed test samples are shared by all seeds and both activations.
    samples=Samples(task,[0],device,90000)
    metrics={}; extra={}
    if task=='function_prior':
        c=samples.uniform((CONFIG['test_prior_fields'],3))[0]
        x=samples.uniform((CONFIG['test_prior_fields'],CONFIG['test_prior_queries'],2))[0]
        cx=samples.uniform((CONFIG['test_prior_fields'],CONFIG['prior_context'],2))[0]
        context=torch.cat([cx,family(cx,c)],-1)
        with torch.no_grad(): y=torch.cat([model(x[i:i+8],context[i:i+8]) for i in range(0,len(c),8)])
        u=family(x,c)
        extra.update(context=context.cpu().numpy(),coefficients=c.cpu().numpy())
    else:
        if task.startswith('audio'):
            x=samples.audio_x; u=samples.audio_y
        else:
            x=samples.uniform((CONFIG['test_points'],dimension(task)))[0]; u=truth(task,x)
        with torch.no_grad(): y=torch.cat([model(v) for v in x.split(2048)])
    error=(y-u).square()
    metrics['mse']=float(error.mean())
    metrics['relative_l2']=float((error.sum()/u.square().sum()).sqrt())
    metrics['max_abs_error']=float((y-u).abs().max())
    if task.startswith('audio'): metrics['snr_db']=-20*math.log10(max(metrics['relative_l2'],1e-30))
    if task=='video': metrics['psnr_db']=-10*math.log10(max(metrics['mse'],1e-30))
    if task=='function_prior':
        field_l2=(error.sum((-1,-2))/u.square().sum((-1,-2))).sqrt()
        metrics['field_relative_l2_median']=float(field_l2.median())
        extra['field_relative_l2']=field_l2.cpu().numpy()
        # Does changing context help, rather than predicting an unconditional mean?
        with torch.no_grad():
            wrong_context=context.roll(1,0)
            yp=torch.cat([model(x[i:i+8],wrong_context[i:i+8]) for i in range(0,len(c),8)])
        metrics['shuffled_context_mse']=float((yp-u).square().mean())
    if task=='inverse_helmholtz':
        metrics['squared_slowness']=float(model.coefficient.detach())
        metrics['coefficient_abs_error']=abs(metrics['squared_slowness']-2.)
    if task not in ('video','function_prior','audio_bach','audio_counting'):
        gradient_errors=[]; eikonal=[]
        for xx in x.split(1024):
            xx=xx.detach().requires_grad_(); yy=model(xx); gg=grad(yy,xx)
            if task=='sdf':
                eikonal.append((gg.norm(dim=-1)-1).abs().detach())
                gt=xx/xx.norm(dim=-1,keepdim=True).clamp_min(1e-12)
            else: gt=exact_gradient(task,xx)
            gradient_errors.append((gg-gt).square().detach())
        metrics['gradient_rmse']=float(torch.cat(gradient_errors).mean().sqrt())
        if task=='sdf':
            metrics['eikonal_mae']=float(torch.cat(eikonal).mean())
            normal=samples.random((4096,3),normal=True)[0]; normal=normal/normal.norm(dim=-1,keepdim=True)
            with torch.no_grad(): sy=model(.6*normal)
            metrics['surface_abs_error']=float(sy.abs().mean())
            metrics['sign_accuracy']=float(((y>=0)==(u>=0)).float().mean())
        if task in ('poisson_laplacian','helmholtz','wave','inverse_helmholtz'):
            model.double()
            xx=(x[:4096].double()*.95).detach().requires_grad_()
            yy=model(xx); gg,hh=derivatives(yy,xx)
            def residual(values,hessian,coords):
                if task=='wave': return 4*hessian[...,1:2]-hessian[...,0:1]
                if task=='poisson_laplacian': return hessian.sum(-1,keepdim=True)+2*P**2*truth(task,coords)
                k=model.coefficient.detach() if task=='inverse_helmholtz' else 1.
                kt=2. if task=='inverse_helmholtz' else 1.
                return hessian.sum(-1,keepdim=True)+k*values+(2*P**2-kt)*truth(task,coords)
            metrics['ad_residual_rmse']=float(residual(yy,hh,xx).square().mean().sqrt().detach())
            extra['diagnostic_coords']=xx.detach().cpu().numpy()
            with torch.no_grad():
                for eps in (.01,.003,.001):
                    hh_fd=[]
                    for j in range(2):
                        shift=torch.zeros_like(xx); shift[...,j]=eps
                        hh_fd.append((model(xx+shift)-2*yy+model(xx-shift))/eps**2)
                    hh_fd=torch.cat(hh_fd,-1)
                    metrics[f'fd_residual_rmse_h{eps}']=float(residual(yy,hh_fd,xx).square().mean().sqrt())
                    metrics[f'fd_ad_hessian_rmse_h{eps}']=float((hh_fd-hh).square().mean().sqrt())
            model.float()
    path=ROOT/'predictions'/f'{task}_{kind}_{seed}.npz'; path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path,coordinates=x.detach().cpu().numpy(),prediction=y.detach().cpu().numpy(),target=u.detach().cpu().numpy(),**extra)
    if not all(math.isfinite(v) for v in metrics.values()): raise RuntimeError(f'Nonfinite test metric: {checkpoint}')
    return dict(task=task,model=kind,seed=seed,selected_step=saved['selected_step'],metrics=metrics,
                checkpoint=str(Path(checkpoint).relative_to(ROOT)),prediction=str(path.relative_to(ROOT)),device=str(device))


def worker(kind,device,tasks):
    configure(device)
    env=dict(python=sys.version,python_executable=sys.executable,torch=torch.__version__,cuda_build=torch.version.cuda,
             gpu=torch.cuda.get_device_name(device),device=str(device),platform=platform.platform(),
             modules_sha256=sha(ROOT.parent/'modules_mlp.py'),benchmark_sha256=sha(__file__),config=CONFIG)
    dump(ROOT/f'environment_{kind}.json',env)
    for task in tasks:
        candidates=[]
        for lr in CONFIG['lr_candidates']:
            candidates.append(train_group(task,kind,CONFIG['tuning_seeds'],device,lr,CONFIG['tuning_steps'],'tune'))
        choice=min(candidates,key=lambda r:np.mean(r['validation']))
        dump(ROOT/'selection'/f'{task}_{kind}.json',dict(selected_lr=choice['lr'],criterion='mean best validation constraint loss across tuning seeds',candidates=candidates))
        final=train_group(task,kind,CONFIG['final_seeds'],device,choice['lr'],CONFIG['final_steps'],'final')
        results=[]
        for seed in CONFIG['final_seeds']:
            row=test_model(ROOT/final['path']/f'seed_{seed}.pt',device)
            row.update(lr=choice['lr'],parameters=final['parameters'],max_steps=final['steps'],group_seconds=final['group_seconds'])
            results.append(row)
        dump(ROOT/'results'/f'{task}_{kind}.json',results)
        print(f'COMPLETED {task} {kind}: relative_l2={[r["metrics"]["relative_l2"] for r in results]}',flush=True)
    dump(ROOT/f'progress_{kind}.json',dict(status='complete',tasks=tasks))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',choices=['sine','ripple','ripple_ungated','ripple_softplus'],required=True)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--tasks',nargs='+',default=TASKS,choices=TASKS)
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    if args.pilot:
        configure(args.device)
        for task in args.tasks:
            train_group(task,args.model,[100,101],args.device,1e-4,100,'pilot',interval=100)
    else: worker(args.model,args.device,args.tasks)
