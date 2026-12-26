"""S391. Test S390 on independent data sources, adapting units only."""
import hashlib
import io
import numpy as np
import pandas as pd
from scipy.io import loadmat

from first_order import BASE,tab
from noise_pretraining import D,directed,preprocess,whiten,smooth,filter_mean,weights,argprob
from appliance_eeg import idx,interval

OUT=BASE/'s391out'


def translated(sums):
    """Identity set size varies. The time map and synthetic weights stay fixed."""
    z,r=whiten(preprocess(sums))
    d=D[6]
    b=filter_mean(z,smooth(d))
    a=directed(b,2*d)
    a-=a.mean(0)
    first,last=weights(6)
    # S396 separately recorded projection of the frozen head.
    odd=a@(.5*(first-first[::-1]))
    even=a@(.5*(first+first[::-1]))
    return argprob(a@first),argprob(a@last),r,odd,even,a


def groups(a):
    k=a.shape[1]
    if k==6:
        assert (a.sum(1)==1).all()
        return a.argmax(1),np.eye(k,dtype=np.uint8)
    if k!=36:raise ValueError('requires a matrix grid')
    v=np.arange(36)
    table=np.stack([(v%6+1==j)|(v//6+7==j)for j in range(1,13)])
    hit=(a[:,None,:]==table[None,:,:]).all(2)
    assert (hit.sum(1)==1).all()
    return hit.argmax(1),table


def support(t,ids,k,step,n):
    # Eligibility independent of the cue and of the observer.
    eligible=t+step*399<n-1
    boundary=np.flatnonzero(~eligible)
    hi=boundary[0]if len(boundary)else len(ids)
    for j in range(hi//k,0,-1):
        if np.all(np.bincount(ids[:j*k],minlength=k)==j):return j*k
    return 0


def averages(x,t,ids,k,step):
    # Only physical schedule enters the averaging. No target or status input.
    grid=t[:,None]+np.arange(400)*step
    start=np.floor(grid).astype(int)
    f=(grid-start)[:,:,None]
    assert start.min()>=0 and start.max()+1<len(x)
    z=x[start]*(1-f)+x[start+1]*f
    return np.stack([z[ids==j].sum(0)for j in range(k)])


def score(g,b,obs,labels,person,group,i,archive=None,replay=None):
    hz=obs['rate']
    if g=='EP':
        raw=loadmat(io.BytesIO(b))['data']
        x=raw[:32,:np.flatnonzero(np.any(raw!=0,axis=0))[-1]+1].T
        interval_sec=.400
    elif g=='SP':
        from erp_extract import read_dat
        x=read_dat(b)[0]
        interval_sec=.125
    else:raise ValueError(g)
    assert x.shape[1]==32 and np.isfinite(x).all()
    step=hz*interval_sec/70
    seed=int(hashlib.sha256(b).hexdigest()[:8],16)+391
    rng=np.random.default_rng(seed)
    res=[]
    for j in range(len(labels['status'])):
        at=np.flatnonzero(obs['trial']==j)
        ticks=obs['tick'][at]
        ids,table=groups(obs['mask'][at])
        k=len(table)
        assert len(ticks)==len(ids) and (np.diff(ticks)>0).all()
        m=support(ticks,ids,k,step,len(x))
        meta=dict(g=g,person=person,source=group,index=i,trial=j,events=len(ids),used=m,
                  groups=k,valid_cue=labels['status'][j]=='usable')
        if not m:
            res.append({**meta,'view':'unsupported'})
            continue
        meta.update(first_pass_perm=int(len(set(ids[:k]))==k),all_perm=int(all(len(set(a))==k for a in ids[:m].reshape(-1,k))))
        t=ticks[:m];u=ids[:m]
        sums=averages(x,t,u,k,step)
        origin=np.stack([np.roll(a,rng.integers(400),axis=0)for a in sums])
        n=t-t[0]
        R=rng.standard_normal((int(np.ceil(n[-1]+step*399))+2,32))
        white=averages(R,n,u,k,step)
        if replay is not None:
            replay(j,n,u,step,sums,origin,white,R)
        for name,A in [('real',sums),('shift',origin),('noise',white)]:
            p,q,rank,odd,even,profile=translated(A)
            # The endpoint and cue are evaluators only.
            a,b0=u[0],u[-1]
            val=dict(**meta,view=name,rank=rank,first=p[a],last=q[b0],
                     first_chance=1/k,reverse_first=p[b0],reverse_last=q[a],
                     odd_first=argprob(odd)[a],odd_last=argprob(-odd)[b0],
                     even_first=argprob(even)[a],even_last=argprob(even)[b0],
                     same_endpoint=int(a==b0),odd_margin=odd[a]-odd[b0])
            if meta['valid_cue']:
                y=labels['cue'][j]
                row=table[:,y].astype(float)
                val.update(cue_covered=p@row,actual_contains=row[a],
                        command_chance=row.mean(),end_contains=row[b0],
                        odd_covered=argprob(odd)@row,even_covered=argprob(even)@row)
            if archive is not None:
                archive.append(dict(person=person,trial=j,view=name,X=profile,first=a,last=b0,
                      evaluation_mask=table[:,labels['cue'][j]] if meta['valid_cue']else np.full(k,-1)))
            res.append(val)
    return res


def save(g,b,obs,labels,group,i,path):
    import re
    if g=='EP':person=int(re.search(r'subject([0-9]+)/',path)[1])
    else:person=int(re.search(r'Subject_([0-9]+)_',path)[1])
    records=[]
    a=score(g,b,obs,labels,person,group,i,archive=records)
    home=BASE/'s412features'
    home.mkdir(exist_ok=True)
    path=home/(group+'-%03d.npz'%i)
    tmp=path.with_suffix('.part')
    with tmp.open('wb')as stream:
        np.savez_compressed(stream,**({k:np.stack([r[k]for r in records])for k in records[0]}if records else {}))
    tmp.replace(path)
    OUT.mkdir(parents=True,exist_ok=True)
    f=OUT/(group+'-%03d.csv'%i)
    temp=f.with_suffix('.tmp')
    pd.DataFrame(a).to_csv(temp,index=False)
    temp.replace(f)


def summary(groups):
    results=[];count=[]
    for g in groups:
        files=sorted(p for p in OUT.glob(g+'-*.csv') if not p.name.startswith(g+'-00'))
        d=pd.concat([pd.read_csv(p)for p in files],ignore_index=True)
        q=d[d.view.isin(['real','unsupported'])]
        count.append(dict(g=g,n_files=len(files),people=d.person.nunique(),trials=len(q),
                  unsupported=int((q.view=='unsupported').sum()),missing=int((~q.valid_cue).sum()),
                  all_perm=int(q.all_perm.sum()),events=int(q.events.sum()),used=int(q.used.sum())))
        for view,h in d[d.view!='unsupported'].groupby('view'):
            for name in ('first','last','cue_covered','actual_contains','end_contains','first_chance',
                         'command_chance','reverse_first','reverse_last'):
                a=h.groupby('person')[name].mean().dropna()
                results.append(dict(g=g,view=view,statistic=name,people=len(a),blocks=h[name].count(),
                                   **interval(a.to_numpy(),idx(g,[g]*len(a),seed=391))))
    tab(391,'readout',results);tab(391,'coverage',count)


if __name__=='__main__':
    import sys
    summary(sys.argv[1:])
