"""S512. Apply the pre-locked solver. No new arm shares samples between white epochs."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from chain_phases import solve
from chain_calls import pack
from rotation_decomposition import save
from typing_packets import digest
from first_order import ROOT,tab
from chain_opportunity import V,OUT


def calls(f):
    out={}
    with np.load(f)as a:
        for key in a:
            x=a[key]
            pack(out,key+'_recorded',solve(x))
            rng=np.random.default_rng([512,1,int(f.stem),int(key)])
            w=rng.normal(size=x.shape)
            w=(w-w.mean(1,keepdims=True)).astype('float32')
            pack(out,key+'_white',solve(w))
    save(OUT/'calls'/f.name,**out)
    return len(out)//8


def run():
    paths=sorted(V.glob('*.npz'))
    seal=pd.read_csv(ROOT/'results/S512/inputs.csv').set_index('kind')
    assert digest(paths)==seal.loc['signals'].to_dict()
    assert digest([ROOT/'src/chain_phases.py',ROOT/'src/interval_integral.py'])==seal.loc['solver'].to_dict()
    n=0
    with ProcessPoolExecutor(3)as p:
        for i,a in enumerate(p.map(calls,paths,chunksize=4)):
            n+=a
            if i%300==299:print(i+1,n,flush=True)
    assert n==13494
    d=digest(sorted((OUT/'calls').glob('*.npz')))
    tab(512,'seal',[d]);print(n,d)


if __name__=='__main__':run()
