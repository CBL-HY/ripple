"""Replay all completed checkpoints on CPU and independently recompute MSE."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from run import Network


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',nargs='?',type=Path,default=Path(__file__).resolve().parent/'results')
    args=parser.parse_args()
    torch.set_num_threads(4)
    paths=sorted(args.output.glob('*/seed_*/*/metrics.json'))
    if not paths: raise SystemExit('No completed results found')
    for path in paths:
        folder=path.parent
        saved=torch.load(folder/'final.pt',map_location='cpu',weights_only=True)
        c=saved['config']
        model=Network(c['kind'],c['width'],c['hidden_layers'])
        model.load_state_dict(saved['model']); model.eval()
        target=np.load(folder/'target.npy')
        prediction=np.load(folder/'prediction.npy')
        yy,xx=torch.meshgrid(torch.linspace(-1,1,target.shape[0]),torch.linspace(-1,1,target.shape[1]),indexing='ij')
        coords=torch.stack((xx,yy),-1).reshape(-1,2)
        with torch.no_grad():
            replay=torch.cat([model(x) for x in coords.split(c['chunk'])]).numpy().reshape(target.shape)
        np.testing.assert_allclose(replay,prediction,atol=5e-5,rtol=5e-5)
        mse=float(np.mean((prediction.astype(np.float64)-target.astype(np.float64))**2))
        np.testing.assert_allclose(mse,json.loads(path.read_text())['final_mse'],rtol=1e-10)
        print('PASS',folder)
    print(f'Verified {len(paths)} completed runs. Replay tolerance allows CPU/GPU float32 differences.')

if __name__=='__main__': main()
