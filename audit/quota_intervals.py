"""S653. Aggregate-only bounds pass. No access to individual trials."""
import sys,itertools
from fractions import Fraction
import numpy as np,pandas as pd
from quota_source import DATASETS,QUOTA,COUNTS,BASE,ROOT,tab,save,group,seal,aggregate
from forecast_lock import load,exposure,SETS
from quota_check import bounds

EVID=BASE/'s653intervals'
FIELDS=('before_gap','after_gap','absolute_gap_reduction','ba_change')


def ranges(n,t):
    rep=bounds(*n,t)
    return np.array([[rep[k][s]for s in ('low','high')]for k in FIELDS])


def check(table,total,match):
    for k in ['left','right']:
        assert total[k]>0
    t=np.array(table)
    got=ranges([total['left'],total['right']],table)
    np.testing.assert_allclose(got,np.stack([np.min(match,0),np.max(match,0)],1),atol=1.e-13,rtol=0)
    return int((t[0,1]>0)and(t[1,0]>0))


def exhaustive():
    runs=[]
    for n in range(2,9):
        checked=mixed=total=cases=0
        p=list(itertools.product(range(2),repeat=2))
        arrays=np.array(list(itertools.product([0,1],repeat=n)),dtype='i8')[1:-1]
        count=arrays.sum(1)
        for cut in itertools.combinations_with_replacement(range(n+1),3):
            z=np.diff((0,*cut,n))
            t=z.reshape(2,2)
            pred=np.repeat(np.array(p),z,axis=0).T
            hit=arrays[:,None,:]==pred[None,:,:]
            left=(hit*(1-arrays[:,None,:])).sum(2)/(n-count[:,None])
            right=(hit*arrays[:,None,:]).sum(2)/count[:,None]
            signed=right-left;ba=.5*(left+right)
            values=np.c_[signed,abs(signed[:,0])-abs(signed[:,1]),ba[:,1]-ba[:,0]]
            for k in range(1,n):
                ok=count==k
                mixed+=check(t,dict(left=n-k,right=k),values[ok])
                checked+=1
            total+=len(arrays);cases+=1
        runs.append(dict(trials=n,tables=cases,quotas=checked,mixed_changes=mixed,
                         assignments=total,mismatches=0))
    tab(653,'small',runs)
    print(pd.DataFrame(runs).sum().to_dict())


def statuses(y):
    low,high=y.T
    assert np.all(high>=low)
    narrow=low>0;wide=high<0;same=(low==0)&(high==0)
    certain=narrow|wide|same
    return dict(tests=len(low),positive=narrow.sum(),negative=wide.sum(),zero=same.sum(),
                undetermined=(~certain).sum(),sign_known=certain.sum(),exact=(low==high).sum(),
                max_width=(high-low).max(),mean_width=(high-low).mean())


def credit(pred,ranges):
    a=(1+pred[...,None]*np.sign(ranges))*.5
    return np.stack([a.min(-1),a.max(-1)],axis=-1)


def means(v,w):
    # v = people x time x site x 2
    assert v.shape[:-2]==w.shape and v.shape[-2:]==(7,2)
    return np.array([s[k].mean((0,1))for s,k in zip(v,w)])


def forward(panel,entries):
    n,m=SETS[panel]
    info=load(panel)
    gaps=np.stack([[entries[k][:,0,:]for k in exposure(panel,i+2)[0]]for i in range(n)])
    assert gaps.shape==(n,m,7,2)
    out=[]
    for task in ('current','drift'):
        if task=='current':
            g=gaps[:,1:]
            ok=info['valid']
            pred=info['sign'][:,1:]
            old=info['sign'][:,:-1]
        else:
            g=(gaps[:,-1]-gaps[:,0,: ,::-1])[:,None]
            ok=np.ones((n,1),bool)
            pred=info['drift'][:,None]
        limits=credit(pred,g)
        mscore=means(limits,ok)
        before=means(credit(old,g),ok).mean(0)if task=='current'else [None,None]
        a=limits[ok].reshape(-1,2)
        out.append(dict(panel=panel,task=task,people=n,updates=int(ok.sum()),comparisons=len(a),
              determined=int((a[:,0]==a[:,1]).sum()),determined_people=int((mscore[:,0]==mscore[:,1]).sum()),
              hit_low=mscore[:,0].mean(),hit_high=mscore[:,1].mean(),previous_low=before[0],previous_high=before[1]))
    return out


def compute():
    seal();log=[];status=[];users=[];summary=[];entry={}
    for panel in DATASETS:
        ks=group(panel)
        cases=[];r=[]
        for k in ks:
            with np.load(QUOTA/(k+'.npz'))as z:n=z['totals']
            with np.load(COUNTS/(k+'.npz'))as z:t=z['counts']
            assert t.shape==(7,2,2)
            a=np.stack([ranges(n,q)for q in t])
            if n[0]==n[1]:
                for j,b in enumerate(t):
                    right=b[1].sum()
                    np.testing.assert_allclose(a[j,0],2*right/n.sum()-1,atol=1.e-13,rtol=0)
                assert np.array_equal(a[:,:3,0],a[:,:3,1])
            entry[k]=a;cases.append(a);r.append(n)
        a=np.stack(cases)
        fname=EVID/(panel+'.npz')
        save(fname,interval=a)
        log.append(dict(panel=panel,**aggregate([fname])))
        n=np.stack(r)
        head=dict(panel=panel,records=len(ks),balanced=int((n[:,0]==n[:,1]).sum()),trials=int(n.sum()))
        for index,key in enumerate(FIELDS):
            stat=statuses(a[:,:,index].reshape(-1,2))
            status.append(dict(**head,metric=key,**stat))
        # Recover exact integer endpoints on each left * right lattice
        # before summing across masks and visits. Tiny float errors cannot
        # make a net tie into an apparent decrease or increase.
        scale=np.prod(n,axis=1)
        numer=a[:,:,2]*scale[:,None,None]
        assert np.max(abs(numer-np.rint(numer)))<1.e-9 and scale.max()<100000
        numer=np.rint(numer).astype(int).sum(1)
        size=3 if panel=='WBCIC_2C'else 1
        person=[]
        for i in range(0,len(ks),size):
            if size==3:assert len({k[:6]for k in ks[i:i+3]})==1
            person.append([float(sum(Fraction(int(numer[j,b]),int(7*size*scale[j]))for j in range(i,i+size)))for b in [0,1]])
        person=np.array(person)
        users.append(dict(**head,**statuses(person),average_low=person[:,0].mean(),average_high=person[:,1].mean()))
        print(panel,head['balanced'],len(ks),flush=True)
    for ds in SETS:summary+=forward(ds,entry)
    tab(653,'estimates',log);tab(653,'limits',summary)
    tab(653,'classification',status);tab(653,'recipients',users)


def load_limits(panel):
    s=pd.read_csv(ROOT/'results/S653/estimates.csv').set_index('panel')
    fname=EVID/(panel+'.npz')
    assert aggregate([fname])==s.loc[panel,['files','size','sha256']].to_dict()
    with np.load(fname)as z:return z['interval']


if __name__=='__main__':dict(compute=compute,exhaustive=exhaustive)[sys.argv[1]]()
