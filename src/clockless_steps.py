"""S510. Describe order skips at fixed solver output. No rerouting."""
import numpy as np
import pandas as pd
from typing_packets import KEY,CALL
from clockless_score import METHODS
from first_order import tab


def run():
    data=pd.read_csv(KEY/'packets.csv')
    r=[]
    for i,t in data.groupby('index'):
        f=f'{i:03d}.npz'
        with np.load(KEY/'timing'/f)as k,np.load(CALL/'paths'/f)as v:
            for a in t[t.kept>=2].itertuples():
                j=a.trial
                p=k[f'{j}_perm']
                n=len(p)
                for name in METHODS:
                    z=v[f'{j}_{name}'][n+1:]
                    ok=(z>=0)&(z<n)
                    lag=p[z[ok]]-p[ok]
                    r.append(dict(phase=a.phase,method=name,possible=n-1,assigned=ok.sum(),
                       adjacent=(lag==1).sum(),two=(lag==2).sum(),backward=(lag<0).sum(),other=(lag>2).sum()))
    out=pd.DataFrame(r).groupby(['phase','method']).sum().reset_index()
    tab(510,'steps',out)
    print(out[out.method.isin(['real','prior','old','white'])].to_string(index=False))


if __name__=='__main__':run()
