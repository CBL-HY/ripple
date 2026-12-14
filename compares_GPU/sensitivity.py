"""Post-protocol Helmholtz LR stability check, kept separate from primary results."""
import sys
sys.dont_write_bytecode=True
import argparse
import json
import shutil
import time
import numpy as np
import torch
import benchmark as b

p=argparse.ArgumentParser()
p.add_argument('--model',choices=['sine','ripple'],required=True)
p.add_argument('--device',required=True)
p.add_argument('--wait-primary',action='store_true')
a=p.parse_args()
root=b.ROOT
if a.wait_primary:
    while True:
        path=root/f'progress_{a.model}.json'
        try:
            if json.loads(path.read_text()).get('status')=='complete': break
        except (FileNotFoundError,json.JSONDecodeError): pass
        time.sleep(2)
b.configure(a.device)
summary=b.train_group('helmholtz',a.model,b.CONFIG['final_seeds'],a.device,3e-4,b.CONFIG['final_steps'],'sensitivity')
dest=root/'sensitivity'; (dest/'checkpoints').mkdir(parents=True,exist_ok=True)
primary_hashes={s:b.sha(root/'predictions'/f'helmholtz_{a.model}_{s}.npz') for s in range(5)}
results=[]
for seed in b.CONFIG['final_seeds']:
    target=dest/'checkpoints'/f'helmholtz_{a.model}_{seed}.pt'
    shutil.copyfile(root/summary['path']/f'seed_{seed}.pt',target)
    b.ROOT=dest
    try:
        row=b.test_model(target,a.device)
    finally:
        b.ROOT=root
    row.update(lr=3e-4,parameters=summary['parameters'],max_steps=summary['steps'],group_seconds=summary['group_seconds'])
    data=np.load(dest/row['prediction'])
    np.testing.assert_allclose(np.mean((data['prediction']-data['target'])**2),row['metrics']['mse'],rtol=2e-5,atol=1e-10)
    saved=torch.load(target,map_location='cpu',weights_only=True)
    model=b.make_model('helmholtz',a.model).to(a.device); model.load_state_dict(saved['model'])
    x=torch.tensor(data['coordinates'],device=a.device)
    with torch.no_grad(): replay=torch.cat([model(v) for v in x.split(2048)]).cpu().numpy()
    np.testing.assert_allclose(replay,data['prediction'],rtol=2e-4,atol=2e-5)
    assert b.sha(root/'predictions'/f'helmholtz_{a.model}_{seed}.npz')==primary_hashes[seed]
    results.append(row)
b.dump(dest/'results'/f'helmholtz_{a.model}.json',results)
b.dump(dest/f'verification_{a.model}.json',dict(status='passed',runs=5,checkpoint_replays=5,primary_artifacts_preserved=True))
print('SENSITIVITY COMPLETE',a.model,[r['metrics']['relative_l2'] for r in results],flush=True)
