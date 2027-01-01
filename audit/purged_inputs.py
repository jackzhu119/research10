"""S752. Rebuild a local-only physical view and role-matched validation plans."""
from concurrent.futures import ProcessPoolExecutor
import sys,json
from hashlib import file_digest
import numpy as np,pandas as pd
from forward_design import (BASE,ROOT,tab,ALL,ROSTER,GROUPS,SHAPE,NAMES,path,SCORES,verify,inputs,
                           native,digest,save,identity,WAVE,shape,verify_inputs)
from forward_command import design
from phase_transfer import check
from panel_native import catalog
from temporal_folds import contact
from keyboard_windows import EYE,K,Z,join,eeg8,digest as sha,SITES

OUT=BASE/'s752input'
KEY=BASE/'s752truth'
RULES=['event','command','adjacent','forward']
DRAWS=4


def local(job,n,k,R,y,group):
    g,i,v=job
    blocks=[];ticks=[];status=[];labels=[];sites=[]
    for s,b,x,ch,c,h,j,r in native.read_source(NAMES[g],i):
        with np.load(native.path(native.NATIVE,NAMES[g],i,s))as z:
            assert (z['n'],z['k'],z['R'])==(n,k,R) and r==R
            ix=z['run']==b
            t=z['tick'][ix].reshape(-1,n*R)
            np.testing.assert_array_equal(z['y'][ix],h[t.ravel()])
            np.testing.assert_array_equal(z['code'][ix]+1,c[t.ravel()])
        a=eeg8(x,t,256).reshape(t.size,12,len(ch)).transpose(0,2,1)
        blocks.append(a);ticks.append(t.ravel());status.append(np.full(t.size,len(status)))
        sites.append(ch);labels.append(h[t.ravel()])
    assert all(v==sites[0]for v in sites)
    np.testing.assert_array_equal(np.concatenate(labels),y)
    np.testing.assert_array_equal(np.concatenate(status)[:len(group)],group)
    return np.concatenate(blocks),np.concatenate(ticks),np.concatenate(status),256,sites[0]


def held_clock(job,size,nr):
    g,i,v=job
    if g=='Lee':
        ticks=[];runs=[]
        for j,phase in enumerate(('train','test')):
            key=f'open-{i:02d}-{v}-{phase}.npz'
            with np.load(WAVE/'onset'/key)as z:
                t=z['t'];assert z['rate']==1000
            ticks.append(t);runs.append(np.full(len(t),j))
        return np.concatenate(ticks),np.concatenate(runs),1000,['Cz','P3','Pz','P4']
    if g=='Eye':
        with (K/'meta'/(join('eye',i,1)+'.json')).open()as f:meta=json.load(f)
        p=next(EYE.glob(f'eye/sub-{i:02d}/ses-01/eeg/*_events.tsv'))
        assert sha(p)==meta['stamps']['events.tsv']
        d=pd.read_table(p,keep_default_na=False)
        t=d[d.trial_type.isin(['flash_target','flash_nontarget'])]['sample'].to_numpy(int)
        a=t.reshape(nr,size)
        assert (a[1:,0]-a[:-1,-1]).min()==meta['min_inter_command']
        return t,np.ones(len(t),int),1000,SITES
    assert g=='Won'
    runs=[];ticks=[]
    for j in range(6,12):
        # S624: exact intra-command offsets, insert the per-run lower bound
        # between commands. Suffices for exact overlap counts when disjoint.
        meta=json.loads((Z/'meta'/(join('won',i,j)+'.json')).read_text())
        gap=meta['min_inter_command']
        assert gap>=308
        t=96*np.arange(size)+np.arange(meta['n'])[:,None]*(96*(size-1)+gap)
        ticks.append(t.ravel());runs.append(np.full(t.size,j))
    return np.concatenate(ticks),np.concatenate(runs),512,SITES


def splits(job,y,r,size):
    g,i,v=job
    n=len(y)//size;K=min(5,n)
    assert n>=4 and len(y)==n*size
    out=[];run=r[::size]
    for j in range(DRAWS):
        rng=np.random.default_rng([752,GROUPS.index(g),i,v,j])
        q=np.arange(n)%K
        for u in np.unique(run):
            h=run==u;q[h]=rng.permutation(q[h])
        fixed=np.repeat(q,size);mixed=fixed.copy()
        for u in np.unique(r):
            for h in (0,1):
                k=(r==u)&(y==h)
                mixed[k]=rng.permutation(fixed[k])
                np.testing.assert_array_equal(np.bincount(mixed[k],minlength=K),np.bincount(fixed[k],minlength=K))
        assert set(mixed)==set(range(K))
        out.append([mixed,fixed])
    return np.asarray(out,dtype=np.int8)


def forward(n,size):
    m=(n+4)//5;j=np.repeat(np.arange(n),size)
    held=j>=n-m
    a=(j>=1)&~held;b=j<n-m-1
    assert a.sum()==b.sum()>0 and not ((a|b)&held).any()
    assert j[held].min()-j[b].max()==2 and j[held].min()-j[a].max()==1
    return np.stack([a,b]),held


def one(job):
    g,i,v=job
    source=inputs(job)
    n,k,R,x,y,r,future,t=source
    with np.load(path(job))as f:
        assert identity(source)==f['fingerprint'].item()
    size=n*R
    truth=np.concatenate([y,t]);m=len(truth)//size
    if g in NAMES:
        z,tick,run,hz,sites=local(job,n,k,R,truth,r)
    else:
        tick,run,hz,sites=held_clock(job,size,m)
        z=np.concatenate([x,future])
    assert len(z)==len(tick)==len(run)==len(truth)
    assert z.shape==(len(tick),len(sites),12) and np.isfinite(z).all()
    np.testing.assert_allclose(z.mean(2),0,rtol=0,atol=2e-8)
    np.testing.assert_allclose(z.mean(1),0,rtol=0,atol=2e-8)
    np.testing.assert_array_equal(run[:len(r)],r)
    assert ((run.reshape(m,-1))==run[::size,None]).all()
    assert (np.diff(run)>=0).all()
    width=(hz*12+19)//20
    same=run[1:]==run[:-1]
    assert (np.diff(tick)[same]>0).all()
    continuous=run[size::size]==run[size-1:-1:size]
    separation=(tick[size::size]-tick[size-1:-1:size])[continuous]-width
    assert separation.min()>=0
    by_command=np.arange(len(tick))//size
    assert not contact(run,tick,by_command,width)[1]
    start=len(y);p=start-size
    phase=(np.arange(len(tick))>=start).astype(int)
    phase[p:start]=2
    assert not contact(run,tick,phase,width)[1]
    assert p>0 and by_command[start]-by_command[p-1]==2
    f=splits(job,y[:p],r[:p],size);tr,vl=forward(p//size,size)
    assert not contact(r[:p],tick[:p],np.where(tr[1],1,np.where(vl,2,0)),width)[1]
    links=[];touch=[];cuts=[]
    for pair in f:
        c=[];h=[];u=[]
        for arm in pair:
            z0,z1=contact(r[:p],tick[:p],arm,width)
            c.append(z1);h.append(int((z0>0).sum()))
            u.append(sum(np.ptp(arm.astype(int).reshape(-1,size),axis=1)>0))
        assert c[1]==h[1]==u[1]==0
        links.append(c[0]);touch.append(h[0]);cuts.append(u[0])
    d,answer,_=design(job,n,k,R,t)
    assert len(d)==SHAPE[g][1]
    # Do not store the guard or any assessment keys in the learner view.
    save(path(job,OUT),x=z[:p],y=y[:p],future=z[start:],sites=sites,folds=f,earlier=tr,later=vl,
         n=n,k=k,R=R)
    save(path(job,KEY),design=d,answer=answer,truth=t)
    return dict(panel=g,records=1,prefix=p,protected=p//size,held=len(t),commands=len(d),guard=size,
          different_run=int(run[start-1]!=run[start]),within_gap_ms=1000*separation.min()/hz,
          mixed_links=sum(links),mixed_rows=sum(touch),mixed_commands=sum(cuts),grouped_links=0,
          forward_links=0,draws=DRAWS)


def files(folder):
    return digest([path(j,folder)for j in ALL])


def validate():
    for d,s in [(OUT,'blind'),(KEY,'truth')]:
        assert files(d)==pd.read_csv(ROOT/f'results/S752/{s}.csv').to_dict('records')[0]


def main():
    verify();verify_inputs();catalog(BASE)
    for folder,num in [(K,623),(Z,624)]:
        meta=digest(list((folder/'meta').glob('*.json')))
        a=pd.read_csv(ROOT/f'results/S{num}/seal.csv').set_index('view').loc['meta'].to_dict()
        assert meta==a
    with ProcessPoolExecutor(3)as pool:d=pd.DataFrame(pool.map(one,ALL))
    summary=[]
    for g,r in d.groupby('panel'):
        vals=r.drop(columns=['panel','within_gap_ms','draws']).sum().to_dict()
        summary.append(dict(panel=g,**vals,min_intercommand_ms=r.within_gap_ms.min(),draws=DRAWS,
                      mixed_fraction=vals['mixed_rows']/(DRAWS*vals['prefix'])))
    assert d.commands.sum()==6426 and d.held.sum()==550560
    tab(752,'isolation',summary);tab(752,'blind',[files(OUT)]);tab(752,'truth',[files(KEY)])
    validate()
    print(pd.DataFrame(summary).round(4).to_string(index=False))


if __name__=='__main__':main()
