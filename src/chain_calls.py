"""S511. Apply the locked chain solver to shuffled waveforms, never to scoring arrays."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from chain_phases import solve
from typing_packets import digest,V
from rotation_decomposition import save
from first_order import BASE,ROOT,tab

OUT=BASE/'s511out'
TYPES=('real','white','separate','mix')


def pack(out,key,a):
    out[key+'_path']=a.path
    out[key+'_edges']=a.edges
    out[key+'_status']=a.status
    out[key+'_meta']=np.array([a.p,a.q,a.possibilities,a.margin],float)


def file(f):
    bank={}
    with np.load(f)as z:
        for k in z.files:
            if k.split('_')[1]not in TYPES:continue
            pack(bank,k,solve(z[k]))
    save(OUT/'calls'/f.name,**bank)
    return len(bank)//4


def run():
    files=sorted((V/'signals').glob('*.npz'))
    assert digest(files)==pd.read_csv(ROOT/'results/S510/sealed_inputs.csv').set_index('group').loc['waves'].to_dict()
    done=0
    with ProcessPoolExecutor(3)as pool:
        for i,m in enumerate(pool.map(file,files),1):
            done+=m
            if i%25==0:print(i,done,flush=True)
    assert done==4*2329
    s=digest(list((OUT/'calls').glob('*.npz')))
    tab(511,'seal',[s])
    print(done,s)


if __name__=='__main__':run()
