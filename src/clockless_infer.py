"""S510. Run after sealing the views. Only read waveform bags and S492 donor parameters."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from clockless_order import inference,encode
from epoch_reassembly import exact
from rotation_decomposition import save
from typing_packets import V,CALL,digest
from first_order import ROOT,tab
from interval_integral import predict
import pandas as pd


def native(x):
    path,start,t=exact(x)
    n=len(x)
    if path is None:return np.full(2*n+1,-1,np.int32)
    nxt=np.full(n,n,int)
    nxt[path[:-1]]=path[1:]
    return encode((path[0],path,nxt))


def solve(filename):
    bank={}
    with np.load(V/'signals'/filename)as z:
        parts=sorted({int(k.split('_')[0])for k in z})
        for j in parts:
            for tag in ['real','white','separate','mix']:
                bank[f'{j}_{tag}']=inference(z[f'{j}_{tag}'])
            for tag in ['native','scrambled']:
                bank[f'{j}_{tag}']=native(z[f'{j}_{tag}'])
            # External timing is available to the donor comparator only.
            with np.load(V/'baseline'/filename)as q:
                step=int(q['delta'].item())
                edges=q['edges']
            x=z[f'{j}_real'].astype(float)
            bank[f'{j}_prior']=encode(predict(x,edges,step,'integral'))
            bank[f'{j}_old']=encode(predict(x,edges,step,'previous'))
    save(CALL/'paths'/filename,**bank)
    return len(parts)


def run():
    check=pd.read_csv(ROOT/'results/S510/sealed_inputs.csv').set_index('group')
    for g,k in [('signals','waves'),('baseline','references')]:
        assert digest(list((V/g).glob('*.npz')))==check.loc[k].to_dict()
    files=sorted(x.name for x in (V/'signals').glob('*.npz'))
    total=0
    with ProcessPoolExecutor(3)as pool:
        for i,n in enumerate(pool.map(solve,files),1):
            total+=n
            if i%25==0:print(i,total,flush=True)
    assert total==2329
    seal=digest(list((CALL/'paths').glob('*.npz')))
    tab(510,'sealed_calls',[seal])
    print(total,seal)


if __name__=='__main__':run()
