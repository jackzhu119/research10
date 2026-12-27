"""S530. Hide all command boundaries before inferring a graph for each subject-task."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from first_order import BASE,tab
from appliance_eeg import collect
from rotation_decomposition import save
from typing_packets import digest
from waveform_overlap import compatible
from varying_overlap import varying
from chain_phases import bounds,feasible
from quota_auc import components,fit

DATA=BASE/'s493features'/'BNCI'
OUT=BASE/'s530out'
RULES=dict(DL=(40,10),EL=(40,10),TV=(40,10),BS=(60,10),als=(120,20),matrix=(96,16),geo=(96,16))


def rows():
    for tag in ('DL','EL','TV','BS'):
        u=collect(tag,['person','wave','cue','digits'],'s379features')
        for p in np.unique(u.person):
            ix=np.flatnonzero(u.person==p)
            yield tag,p,u.wave[ix],u.digits[ix]==u.cue[ix,None]
    d=pd.read_csv(DATA/'panel.csv')
    for (tag,p),r in d[d.tag.isin(['als','matrix','geo'])].groupby(['tag','person']):
        waves=[];labels=[]
        for name in r.file:
            with np.load(DATA/'signals'/name)as x,np.load(DATA/'keys'/name)as v:
                waves.append(x['recorded'])
                labels.append(v['mask'][v['permutation'],v['cue'].item()])
        yield tag,p,np.stack(waves),np.stack(labels)


def prep():
    panel=[]
    for j,(tag,p,x,y)in enumerate(rows()):
        n,k=RULES[tag]
        assert x.shape[:2]==y.shape and x.shape[1]==n and np.all(y.sum(1)==k)
        g=np.repeat(np.arange(len(x)),n)
        u=np.random.default_rng([530,j,0]).permutation(len(g))
        folder=f'{j:03d}.npz'
        save(OUT/'waves'/folder,x=x.reshape(-1,*x.shape[2:])[u],n=np.array(n),k=np.array(k))
        save(OUT/'roles'/folder,y=y.ravel()[u])
        save(OUT/'keys'/folder,g=g[u])
        panel.append(dict(tag=tag,index=j,person=p,windows=len(g),units=len(x),n=n,k=k))
    d=pd.DataFrame(panel)
    d.to_csv(OUT/'panel.csv',index=False)
    print('prepared',len(d),d.units.sum(),d.windows.sum(),flush=True)
    return d


def coarse(x,batch=96):
    """Blockwise S511 all-pair constraints, with no hard-coded cadence."""
    lo,hi=bounds(x)
    n,T,_=x.shape
    e=[]
    for lag in range(1,T//2+1):
        al=lo[:,lag:];au=hi[:,lag:]
        bl=lo[:,:-lag];bu=hi[:,:-lag]
        for left in range(0,n,batch):
            right=min(n,left+batch)
            low=np.zeros((right-left,n))
            high=np.full_like(low,np.inf)
            for t,s in [(1,0),(0,1),(2,0),(0,2)]:
                a=(al[left:right,t,0]-au[left:right,s,0])[:,None]
                b=(bu[:,t,0]-bl[:,s,0])[None,:]
                div=np.divide(b,a,out=np.zeros_like(low),where=a!=0)
                np.minimum(high,div,out=high,where=a>0)
                np.maximum(low,div,out=low,where=a<0)
                high[(a==0)&(b<0)]=-np.inf
            i,j=np.nonzero((low<=high)&(high>0))
            for a,b in zip(i+left,j):
                if a!=b and feasible(al[a],au[a],bl[b],bu[b]):e.append((a,b,lag))
    return np.array(e,np.int32).reshape(-1,3)


def blind(j):
    name=f'{j:03d}.npz'
    with np.load(OUT/'waves'/name)as z:x=z['x']
    if x.ndim==2:e=varying(x[:,:,None],compatible(x))
    else:e=coarse(x)
    g=components(len(x),e)
    save(OUT/'graphs'/name,e=e,c=g)


def score(j):
    name=f'{j:03d}.npz'
    with np.load(OUT/'waves'/name)as z:n,k=int(z['n']),int(z['k'])
    with np.load(OUT/'graphs'/name)as z:e,c=z['e'],z['c']
    with np.load(OUT/'roles'/name)as z:y=z['y']
    part=np.random.default_rng([530,j,1]).integers(5,size=len(y))
    block=np.random.default_rng([530,j,2]).integers(5,size=len(y))[c]
    a,b=fit(y,e,c,part,n,k)
    u,v=fit(y,e,c,block,n,k)
    assert np.all(u==k/n)and not v.any()
    save(OUT/'calls'/name,part=part,block=block,value=a,invalid=b,grouped=u)


def run():
    d=prep()
    order=d.sort_values('windows',ascending=False)['index'].tolist()
    with ProcessPoolExecutor(3)as pool:
        tasks=[pool.submit(blind,j)for j in order]
        for i,t in enumerate(tasks):
            t.result()
            if i%20==0:print('graphs',i+1,flush=True)
        list(pool.map(score,order))
    tab(530,'inputs',[dict(view=w,**digest(list((OUT/w).glob('*.npz'))))for w in ['waves','keys','roles','graphs']])
    s=digest(list((OUT/'calls').glob('*.npz')))
    tab(530,'seal',[s]);print(s)


if __name__=='__main__':run()
