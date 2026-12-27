"""S545. Paired intervention on observed complete Zheng test streams."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from zheng_source import verify,STORE
from zheng_forecast import check,load
from zheng_blind import project,CASES,OUT as PRE
from verify_zheng_blind import calls
from won_blind import OUT as WON,KEY
from waveform_overlap import compatible,partition
from varying_overlap import varying
from omission_path import retain,solve
from typing_packets import digest
from rotation_decomposition import save

OUT=BASE/'s545out'
ARMS=['pruned','random','sham']


def keys(j):
    d=load([j]);y=d['y']
    keep=np.stack([retain(z)for z in y])
    neg=np.random.default_rng([545,j,0])
    other=np.ones_like(y)
    for q,u in zip(other,y):q[neg.choice(np.flatnonzero(~u),24,replace=False)]=False
    assert np.all(keep[y])and np.all(other[y])
    sham=np.random.default_rng([545,j,1])
    z=np.zeros_like(y)
    for t in z:
        pos=10+np.sort(sham.choice(62,4,replace=False))+np.arange(4)*6
        t[pos]=True
    null=np.stack([retain(u)for u in z])
    info={'surrogate':z}
    for i,u in enumerate([keep,other,null]):
        assert np.all(u.sum(1)==76)
        p=np.random.default_rng([545,j,i+2]).permutation(u.sum())
        info[ARMS[i]]=np.flatnonzero(u)[p]
    save(OUT/'keys'/f'{j:03d}.npz',**info)


def signals(j):
    with np.load(STORE/f'{j:03d}.npz')as q:
        i,=np.flatnonzero(q['names']=='Pz')
        x=q['pz'].astype(float)*q['scale'][i]+q['base'][i]
        t=q['tick'][:,None]+np.arange(-200,600)
    rng=np.random.default_rng([539,j,2])
    return dict(recorded=project(x[t]),shared=project(rng.standard_normal(len(x))[t]),
                independent=project(rng.standard_normal(t.shape)))


def predict(a):
    e=varying(a[:,:,None],compatible(a))
    g,t=partition(len(a),e)
    s,u=solve(g,t,76,4)
    return dict(edges=e,time=t,group=g,score=s,used=u)


def record(j):
    name=f'{j:03d}.npz'
    sets=signals(j)
    result={}
    with np.load(OUT/'keys'/name)as m:
        for mode in CASES:
            g,t=calls(j,mode)
            s,u=solve(g,t,100,4)
            result['full_'+mode+'_score']=s
            result['full_'+mode+'_used']=u
            for a in ARMS:
                p=m[a]
                data=predict(sets[mode][p])
                for tag,v in data.items():result[a+'_'+mode+'_'+tag]=v
    save(OUT/'calls'/name,**result)


def won(k):
    name=f'{k:03d}.npz'
    res={}
    with np.load(WON/'blind'/name)as a:
        for m in ('recorded','shared','independent'):
            v,u=solve(a[m+'_group'],a[m+'_time'],15,1)
            res[m]=v;res[m+'_used']=u
    save(OUT/'won'/name,**res)


def run():
    verify();check()
    v=pd.read_csv(ROOT/'results/S539/inputs.csv').set_index('group')
    for h in ['graph','ordering']:assert v.loc[h].to_dict()==digest(list((PRE/h).glob('*.npz')))
    v=pd.read_csv(ROOT/'results/S531/inputs.csv').set_index('view')
    for tag,p in [('orders',KEY),('calls',WON/'blind')]:
        assert v.loc[tag].to_dict()==digest(list(p.glob('*.npz')))
    for j in range(84):keys(j)
    for k in range(1,56):won(k)
    with ProcessPoolExecutor(3)as pool:
        for j,_ in enumerate(pool.map(record,range(84)),1):
            if j%14==0:print('paired',j,flush=True)
    tab(545,'inputs',[digest(list((OUT/'keys').glob('*.npz')))])
    h=digest(list((OUT/'calls').glob('*.npz'))+list((OUT/'won').glob('*.npz')))
    tab(545,'seal',[h]);print(h)


if __name__=='__main__':run()
