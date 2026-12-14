"""Numerical checks for ensemble independence, derivatives, sampling and GPU use."""
import sys
sys.dont_write_bytecode=True
import torch
from benchmark import configure, Ensemble, Samples, objective, truth, exact_gradient, derivatives, ROOT, dump
configure('cuda:0')
results=[]
for kind in ['sine','ripple']:
    for task in ['audio_bach','poisson_gradient','poisson_laplacian','sdf','wave','inverse_helmholtz','function_prior']:
        ensemble=Ensemble(task,kind,[7,8],'cuda:0')
        singleton=Ensemble(task,kind,[7],'cuda:0')
        batch=Samples(task,[7,8],'cuda:0',12345).batch()
        one={k:v[:1] for k,v in batch.items()}
        losses=objective(ensemble,batch); single_loss=objective(singleton,one)
        torch.testing.assert_close(losses[:1],single_loss,rtol=2e-4,atol=2e-5)
        losses.sum().backward(); single_loss.sum().backward()
        errors=[]
        for k,p in ensemble.params.items():
            g=p.grad[0]; sg=singleton.params[k].grad[0]
            rel=float((g-sg).norm()/(sg.norm()+1e-6)); errors.append(rel)
            assert rel < 3e-3, (kind,task,k,rel)
        results.append(dict(model=kind,task=task,max_relative_gradient_difference=max(errors)))
x=(torch.rand(256,2,device='cuda:0',dtype=torch.float64)*2-1).requires_grad_()
for task in ['poisson_gradient','poisson_edit','wave']:
    u=truth(task,x); g,h=derivatives(u,x)
    torch.testing.assert_close(g,exact_gradient(task,x),rtol=1e-10,atol=1e-10)
    if task=='wave': assert float((4*h[:,1]-h[:,0]).abs().max())<1e-10
    elif task=='poisson_gradient': assert float((h.sum(1,keepdim=True)+2*torch.pi**2*u).abs().max())<1e-10
# Equivalent GPU random streams are essential to the paired design.
a=Samples('poisson_laplacian',[0,1],'cuda:0',10000).batch()
b=Samples('poisson_laplacian',[0,1],'cuda:1',10000).batch()
assert all(torch.equal(a[k].cpu(),b[k].cpu()) for k in a)
dump(ROOT/'setup_validation.json',dict(status='passed',checks=results,analytic_derivatives='passed',paired_sampling_across_gpus='passed'))
print('PASS: 14 batched-versus-singleton loss/parameter-gradient checks, analytic derivatives, and paired GPU sampling.')
