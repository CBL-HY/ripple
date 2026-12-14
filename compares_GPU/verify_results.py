"""Replay final checkpoints, recompute metrics, and audit selection/sampling."""
import sys
sys.dont_write_bytecode=True
import json
import argparse
from pathlib import Path
import numpy as np
import torch
from benchmark import ROOT, CONFIG, TASKS, configure, make_model, dump, sha
parser=argparse.ArgumentParser()
parser.add_argument('--partial',action='store_true')
args=parser.parse_args()
configure('cuda:0')
rows=[]; checks=[]
tasks=[t for t in TASKS if all((ROOT/'results'/f'{t}_{k}.json').exists() for k in ['sine','ripple'])] if args.partial else TASKS
for task in tasks:
    task_rows={}
    for kind in ['sine','ripple']:
        values=json.loads((ROOT/'results'/f'{task}_{kind}.json').read_text())
        assert len(values)==5
        selection=json.loads((ROOT/'selection'/f'{task}_{kind}.json').read_text())
        best=min(selection['candidates'],key=lambda c:np.mean(c['validation']))
        assert best['lr']==selection['selected_lr']
        assert len(selection['candidates'])==4
        assert all(c['seeds']==[100,101] and c['steps']==3000 for c in selection['candidates'])
        for row in values:
            assert row['device'].startswith('cuda') and row['max_steps']==12000
            assert row['lr']==selection['selected_lr']
            a=np.load(ROOT/row['prediction'])
            pred,target=a['prediction'],a['target']
            assert np.isfinite(pred).all()
            err=(pred.astype('float64')-target.astype('float64'))**2
            np.testing.assert_allclose(err.mean(),row['metrics']['mse'],rtol=2e-5,atol=1e-10)
            np.testing.assert_allclose(np.sqrt(err.sum()/(target.astype('float64')**2).sum()),row['metrics']['relative_l2'],rtol=2e-5,atol=1e-8)
            saved=torch.load(ROOT/row['checkpoint'],map_location='cpu',weights_only=True)
            assert saved['config']==CONFIG and saved['selected_step']==row['selected_step']
            model=make_model(task,kind).to('cuda:0'); model.load_state_dict(saved['model']); model.eval()
            x=torch.tensor(a['coordinates'],device='cuda:0')
            with torch.no_grad():
                if task=='function_prior':
                    context=torch.tensor(a['context'],device='cuda:0')
                    replay=torch.cat([model(x[i:i+8],context[i:i+8]) for i in range(0,len(x),8)])
                else:
                    replay=torch.cat([model(v) for v in x.split(2048)])
            np.testing.assert_allclose(replay.cpu().numpy(),pred,rtol=2e-4,atol=2e-5)
            task_rows[kind,row['seed']]=row
            checks.append(dict(task=task,model=kind,seed=row['seed'],max_replay_difference=float(np.max(np.abs(replay.cpu().numpy()-pred)))))
            rows.append(row)
        summary=json.loads((ROOT/Path(values[0]['checkpoint']).parent/'summary.json').read_text())
        history=json.loads((ROOT/Path(values[0]['checkpoint']).parent/'history.json').read_text())
        assert history[-1]['step']==12000
        losses=np.array([h['val_loss'] for h in history]); idx=losses.argmin(0)
        assert [history[i]['step'] for i in idx]==summary['selected_steps']
    for seed in range(5):
        s,r=task_rows['sine',seed],task_rows['ripple',seed]
        assert s['parameters']==r['parameters']
        a,b=np.load(ROOT/s['prediction']),np.load(ROOT/r['prediction'])
        for key in ['coordinates','target']+(['context','coefficients'] if task=='function_prior' else []):
            np.testing.assert_array_equal(a[key],b[key])
    # Validation selection is also paired across activations.
    summaries=[json.loads((ROOT/Path(task_rows[k,0]['checkpoint']).parent/'summary.json').read_text()) for k in ['sine','ripple']]
    assert summaries[0]['validation_hash']==summaries[1]['validation_hash']
assert len(rows)==len(tasks)*10
if not args.partial: assert len(rows)==110
for kind in ['sine','ripple']:
    env=json.loads((ROOT/f'environment_{kind}.json').read_text())
    assert env['modules_sha256']==sha(ROOT.parent/'modules_mlp.py')
    assert env['benchmark_sha256']==sha(ROOT/'benchmark.py')
dump(ROOT/('partial_verification.json' if args.partial else 'verification.json'),dict(status='subset_passed' if args.partial else 'passed',final_runs=len(rows),checkpoint_replays=len(checks),checks=checks,
                                   selection='passed',paired_test_data='passed',source_hashes='passed'))
print(f'PASS: {len(rows)} final runs, checkpoint replays including hypernetwork contexts, recomputed metrics, paired data and selection audit.')
