"""S333. Same held-template test across independent acquisition designs.

A timeline is a list of intact streams, each assigned entirely to one
of two halves. Targets in THINGS remain in the timeline even though
the groups containing them do not contribute to its score.
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from stats_common import describe,holm
from measure_source import BASE,ROOT
from display_history import advance,center,cases
from order_records import N

@dataclass
class Timeline:
    x:np.ndarray
    y:np.ndarray
    s:np.ndarray
    first:np.ndarray
    n:int
    h:int
    sizes:tuple
    has_pre:bool=True
    def verify(self):
        x,y,s=self.x,self.y,self.s
        assert x.shape==y.shape and y.shape[:2]==s.shape
        assert np.isfinite(x).all()and np.isfinite(y).all()
        assert self.first.shape==(len(s),) and 0<self.first.sum()<len(s)
        assert s.min()>=0 and (s.max()<self.n or self.n==200 and s.max()==254)
        assert all(s.shape[1]%a==0 and a>self.h+1 for a in self.sizes)
        return self

def get(b,k,j,i,fields):
    f=b/f's331features/s330-{k}-{j:02}/record-{i}.npz'
    with np.load(f,allow_pickle=False) as v:
        return {key:v[key] for key in fields}
def load(b,k,j,record=0):
    common=['pre','post','index','stimulus','marker','soa_ms']
    def windows(d,i,h):
        m=d['marker'][i]
        assert (m[:,h+1:]-m[:,:-h-1]).min()>=240
        return d['pre'][i],d['post'][i],d['stimulus'][i]
    if k=='nm000232':
        parts=[]
        for a in range(4):
            d=get(b,k,j,a,common)
            i=d['index'];assert i.shape==(204,20)
            parts.append(windows(d,i,1))
        x,y,s=map(np.concatenate,zip(*parts))
        yield 'things',Timeline(x,y,s,np.arange(816)<408,200,1,(10,)).verify()
    elif k=='nm000263':
        d=get(b,k,j,record,['index','stimulus','post','sequence'])
        i=d['index'];seq=d['sequence'];s=d['stimulus'][i]
        if len(i)==0 or not np.any(seq<36)or not np.any(seq>=36):return
        assert (np.sort(s)==np.arange(72)).all()
        y=d['post'][i]
        yield 'kaneshiro',Timeline(np.zeros_like(y),y,s,seq<36,72,0,(9,72),False).verify()
    elif k=='on007964':
        d=get(b,k,j,0,common)
        x,y,s=windows(d,d['index'],0)
        assert (np.sort(s)==np.arange(190)).all() and len(s)in [29,30]
        yield 'concept',Timeline(x,y,s,np.arange(len(s))<15,190,0,(10,190)).verify()
    elif k=='on004252':
        d=get(b,k,j,0,common)
        i=d['index'].reshape(-1,120)
        for rate,h in [(5,1),(20,4)]:
            ix=i[d['soa_ms'][i[:,0]]==1000//rate]
            x,y,s=windows(d,ix,h)
            assert len(s)==60 and (np.sort(s.reshape(-1,60))==np.arange(60)).all()
            yield f'rotation{rate}',Timeline(x,y,s,np.arange(60)<30,60,h,(10,60)).verify()
    else:raise KeyError(k)

def mean_by_id(y,s,n):
    mask=s<n
    count=np.bincount(s[mask],minlength=n)
    if not count.min():raise ValueError('unavailable template')
    q=np.zeros((n,y.shape[-1]))
    np.add.at(q,s[mask],y[mask])
    return center(q/count[:,None]),int(count.min()),int(count.max())
def groups(s,n,size):
    assert s.shape[1]%size==0
    q=np.sort(s.reshape(-1,size))
    return (q[:,-1]<n)&(np.diff(q)>0).all(1)
def run_person(d):
    for stage,tr in [('first',d.first),('swapped',~d.first)]:
        T,lo,hi=mean_by_id(d.y[tr]-d.x[tr],d.s[tr],d.n)
        for rev in [False,True]:
            step=-1 if rev else 1
            x=d.x[~tr,::step];y=d.y[~tr,::step];s=d.s[~tr,::step]
            # A preceding target has no template in THINGS. Use 0 for that
            # synthetic component, keep its real voltage for the past control.
            U=np.zeros_like(y);U[s<d.n]=T[s[s<d.n]]
            past=advance(y-x,d.h+1);replay=advance(U,1)
            for size in d.sizes:
                good=groups(s,d.n,size)
                def reshape(q):return q.reshape(-1,size,q.shape[-1])[good]
                z=center(reshape(U));den=np.sum(z*z)
                assert den>0
                for label,method,v in cases(reshape(x),reshape(y),reshape(past),reshape(replay),d.h):
                    if not d.has_pre and label=='pre':continue
                    score=np.sum(v*z)/den
                    loss=np.sum((v-z)**2)/den;noise=np.sum(v*v)/den
                    np.testing.assert_allclose(loss,1-2*score+noise,rtol=1.e-10,atol=1.e-12)
                    yield dict(stage=stage,reverse=rev,size=size,primary=size==d.sizes[0],
                       response=label,method=method,alignment=score,risk=loss,energy=noise,den=den,
                       groups=int(good.sum()),omitted=int((~good).sum()),train_min=lo,train_max=hi)

def summarize(a):
    key=['study','stage','reverse','size','primary','response','method']
    return a.groupby(key).agg(n=('person','nunique'),mean=('alignment','mean'),
        median=('alignment','median'),sd=('alignment','std'),positive=('alignment',lambda x:(x>0).sum()),
        risk=('risk','mean'),energy=('energy','mean'),groups=('groups','sum'),omitted=('omitted','sum'),
        train_min=('train_min','min'),train_max=('train_max','max')).reset_index()
def main(t):
    return t[t.primary&~t.reverse&(t.stage=='first')]
def tests(a):
    rows=[]
    for study,r in main(a).groupby('study'):
        x=r.pivot(index='person',columns=['response','method'],values='alignment')
        m={'guarded_post':x['post','guarded']}
        if study!='kaneshiro':
            m.update(ordinary_pre=x['pre','ordinary'],change=x['pre','recent']-x['pre','ordinary'])
        rows.extend(dict(study=study,contrast=k,**describe(z))for k,z in m.items())
    assert len(rows)==13
    t=pd.DataFrame(rows);t['holm_sign_p']=holm(t.sign_p)
    return t

def run(k):
    assert (ROOT.parent/f'scratch/drive/jobs/Views-{k}-331.reassembled').is_file()
    dst=BASE/'s333out';dst.mkdir(exist_ok=True)
    out=ROOT/'results/S333';out.mkdir(exist_ok=True)
    rows=[]
    for j in range(1,N[k]+1):
        for r in range(2 if k=='nm000263'else 1):
            for study,d in load(BASE,k,j,r):
                rows.extend(dict(study=study,person=f'{j}-{r}',**u)for u in run_person(d))
    a=pd.DataFrame(rows)
    if a.empty:raise ValueError('no eligible records')
    a.to_csv(dst/(k+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
    summary=summarize(a)
    summary.to_csv(out/(k+'.csv'),index=False)
    print(main(summary)[['study','response','method','n','mean','median','positive','risk']].round(5).to_string(index=False))
    allfiles=[dst/(q+'.csv.gz')for q in N]
    if all(f.exists()for f in allfiles):
        t=tests(pd.concat([pd.read_csv(f)for f in allfiles],ignore_index=True))
        t.to_csv(out/'tests.csv',index=False)
        print(t[['study','contrast','n','estimate','positive','negative','holm_sign_p']].round(6).to_string(index=False))
if __name__=='__main__':
    import sys
    run(sys.argv[1])
