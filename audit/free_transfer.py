"""S773. Unchanged S761 readout, independent physical recordings in ds005028."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from first_order import ROOT,tab,BASE
from free_clock import HOME,ID,DATA,tasks,field,read_dat,state
from panel_clock import features,train,margin
from layout_hold import verify
from evidence_rotation import split_max
from stop_clock import clocks
from terminal_access import coefficients,METHODS
from typing_packets import digest
from rotation_decomposition import save

OUT=BASE/'s773prediction'


def source(f,fit=False):
    fit=bool(fit)
    assert ('ses-train'in f.name)==fit
    with np.load(DATA/'clock'/f.name)as x:t,j,ok=x['tick'],x['trial'],x['ok']
    assert np.all(j>=0)
    with np.load(DATA/'design'/f.name)as z:
        m=z['display'].astype(int)
        assert m.shape==(len(t),36)
        if fit:y=z['flags'].astype(int)
        else:assert set(z.files)=={'display'}
    with np.load(DATA/'wave'/f.name)as x:a=x['coarse']
    assert ok.sum()==len(a)
    d,_=features(a)
    v=np.full((len(t),d.shape[1]),np.nan)
    v[ok]=d
    if fit:
        _,s=read_dat(next((HOME/ID).rglob(f.stem+'.dat')).read_bytes())
        ends=np.flatnonzero(np.diff((s['PhaseInSequence']==2).astype(int),append=0)==-1)+1
        assert len(ends)==10 and np.array_equal(t[np.r_[np.diff(j)!=0,True]]+32,ends)
        sel=ok&(t+154<=ends[j])
        np.testing.assert_array_equal(s['StimulusType'][t],y)
        return dict(x=v,role=y,keep=sel)
    return t,j,ok,v,m


def one(job):
    person,files,beta=job
    trainset=sorted((DATA/'clock').glob(f'sub-{person:02}_ses-train_*npz'))
    assert len(trainset)==6
    model=train([source(f,True)for f in trainset])
    report=[]
    for i,f in files:
        t,idx,ok,x,m=source(f)
        assert np.isfinite(x[ok]).all()
        s=margin(model,x)
        plan=[];matched=[];positions=[];pr=[];trained=[];after=[]
        for j in np.unique(idx):
            r=idx==j
            t0=t[r];d=m[r];end=int(t0[-1]+32)
            if len(t0)<7:continue
            assert np.all(np.diff(t0)==32)
            k,v,p=clocks(d,t0,end,256)
            assert k==len(t0)-7
            use=t0+154<=end
            if not ok[r][use].all():continue
            assert t0[2]+154<end
            a=d[use];b=s[r][use]
            e=np.stack([b[:3]@a[:3],b@a])
            masks=np.stack([np.zeros_like(v[0]),v[3],v[2],v[0]])
            z=split_max(e[:,None,:]+beta*masks)
            matched.append(z);plan.append(j);pr.append(p[0]);trained.append(e)
            positions.append((end,k,len(t0)))
            after.append(t0[k]>t0[2]+154)
        assert plan
        save(OUT/f'{i:02}.npz',person=person,prob=matched,pure=pr,position=positions,
           methods=METHODS,indices=plan,undisplayed=after,evidence=trained)
        report.append(dict(files=1,plans=len(plan),undisplayed=sum(after),training=6,
                      forecasts=2*4*len(plan)))
    return report


def stamp():return digest([OUT/f'{i:02}.npz'for i in range(len(tasks()))])


def main():
    verify()
    q=defaultdict(list)
    for i,a in enumerate(tasks()):
        f=(DATA/'clock'/(a['file'].split('/')[-1].removesuffix('.dat')+'.npz'))
        q[int(f.name[4:6])].append((i,f))
    w,t=coefficients(['ds005028'])
    v=w['ds005028']
    assert abs(v-2.02424701677)<1.e-9
    with ProcessPoolExecutor(3)as p:
        b=pd.DataFrame([j for l in p.map(one,[(i,u,v)for i,u in q.items()])for j in l])
    assert b.files.sum()==39
    tab(773,'seal',[stamp()])
    tab(773,'plan',[dict(people=len(q),files=b.files.sum(),actions=b.plans.sum(),
                 forecasts=b.forecasts.sum(),undisplayed=b.undisplayed.sum(),coefficient=v)])
    print(b.sum().to_string())


if __name__=='__main__':main()
