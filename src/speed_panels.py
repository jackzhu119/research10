"""S322. Apply S308 and S313 fixed schedules to the 40 complete native streams."""
from pathlib import Path
import numpy as np
import pandas as pd
import sys
from measure_source import ROOT,BASE
from measure_geometry import small,seed
from inverse_panels import eeg
from held_moments import panel,increasing
from panel_review import scores
def calibration(x,source,person,view,stage,d):
    x=x/np.sqrt(x.shape[-1])
    if stage=='swapped':x=np.roll(x,20,axis=0)
    u=10
    h=panel(x[2*u:3*u].mean(0),x[3*u:].mean(0))
    rg=np.random.default_rng(seed(source,person,'higher-'+view+'-'+stage))
    rows=[]
    for i in range(u):
        a,b=x[i],x[i+u]
        z=panel(a,b)
        order=np.array([increasing(a,b,rg.permutation(len(a)))for _ in range(32)])
        v=dict(scale=z['scale'])
        for name in ('power','area','third'):
            t=h[name]
            v[name+'_old']=(z[name]-t)**2
            v[name+'_new']=(z[name+'_adjusted']-t)**2
        v['one_old']=np.mean((order-h['third'])**2)
        v['many_old']=(order.mean()-h['third'])**2
        v['one_new']=v['many_new']=v['third_old']
        rows.append(v)
    z=pd.DataFrame(rows)
    z.to_csv(d/f'{view}-{stage}-higher.csv',index=False)
    m=z.mean()
    for k in ('power','area','third','one','many'):
        scales=m['scale']**(4 if k in ('power','area')else 6)
        yield dict(source=source,person=person,view=view,stage=stage,method=k,
             old=m[k+'_old']/scales,new=m[k+'_new']/scales)
def run():
    d=BASE/'s322out';d.mkdir(exist_ok=True)
    assert (ROOT.parent/'scratch/drive/jobs/Speed-Features-322.reassembled').exists()
    full=[];reported=[]
    for source in ('5Hz','20Hz'):
        for j in range(16):
            p=d/(source+f'-{j:02}');p.mkdir(exist_ok=True)
            for view,x in eeg(source,j).items():
                assert x.shape==(40,200,17)
                full.extend(small(x,source,j,view,p))
                for stage in ['first','swapped']:reported.extend(calibration(x,source,j,view,stage,p))
        print('computed',source,flush=True)
    z=pd.DataFrame(full);h=pd.DataFrame(reported)
    z.to_csv(d/'quartets.csv',index=False)
    z['unit']=z.number
    scores(322,z)
    h.to_csv(d/'higher.csv',index=False)
    h['positive']=h.new<h.old
    a=h.groupby(['source','view','stage','method']).agg(n=('person','size'),
            old=('old','mean'),new=('new','mean'),positive=('positive','sum')).reset_index()
    assert a.n.eq(16).all()
    a['relative']=1-a.new/a.old
    a.to_csv(ROOT/'results/S322/higher.csv',index=False)
    print(a.query('stage=="first" and view=="post"')[['source','method','relative','positive']].round(5).to_string(index=False))
if __name__=='__main__':run()

