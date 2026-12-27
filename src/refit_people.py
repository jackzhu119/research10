"""S467. Full pipeline deletion stability, keeping the outer folds fixed."""
from types import SimpleNamespace
from itertools import combinations_with_replacement
import sys
import numpy as np
import pandas as pd
from scipy.stats import t
from first_order import BASE,tab
from command_traces import load
from display_conventional import common,examples,fit_covariance,predict,DEVS
from display_augmentation import intervals,combine,OUT as FULL
from rotation_decomposition import save
OUT=BASE/'s467out'
HEADS=['svm','clock12','hidden','joint12','joint_hidden','joint_gaussian',
       'joint_disjoint','joint12_neutral','joint_hidden_neutral']

def remove(a,q):
    return SimpleNamespace(**{k:(v[q]if isinstance(v,np.ndarray)else v)for k,v in vars(a).items()})

def cache(dev,i,k):
    file=FULL/'base'/(dev+'_'+''.join(map(str,sorted({i,k})))+'.npz')
    with np.load(file)as z:return z['mask'],z['z']

def refit(dev,a,X,Y,D,end,kind,j):
    dest=OUT/dev/(kind+'_%02d.npz'%j)
    if dest.exists():return
    drop=a.fold==j if kind=='group'else a.people==sorted(set(a.people))[j]
    keep=~drop
    b=remove(a,keep)
    assert set(b.people).isdisjoint(a.people[drop])
    assert keep.sum()==(192 if kind=='group'else 228)
    h=b.fold;left=sorted(set(h))
    assert len(left)==(4 if kind=='group'else 5)
    E=np.full((5,len(h),12),np.nan)
    count=0;reuse=0;verify=0;maxdiff=0
    for i,k in combinations_with_replacement(left,2):
        block=np.isin(a.fold,[i,k])
        te=block&keep;tr=keep&~block
        assert not np.any((te|tr)&drop)and set(a.people[tr]).isdisjoint(a.people[te])
        valid=np.all(block[drop])
        if valid:
            mask,z=cache(dev,i,k)
            assert np.array_equal(mask,block)
            Z=z[keep[block]]
        confirm=valid and i==k and j==0
        if not valid or confirm:
            fit=np.flatnonzero(np.repeat(tr,12));test=np.flatnonzero(np.repeat(te,12))
            Z0,_,qc=fit_covariance(X,Y,fit,test)
            count+=1
            if confirm:
                maxdiff=max(maxdiff,float(abs(Z-Z0).max()))
                np.testing.assert_allclose(Z,Z0,atol=1.e-8,rtol=0)
                verify+=1
            Z=Z0
        else:reuse+=1
        for outer in {i,k}:
            hold=k if outer==i else i
            assert not np.any(tr&(a.fold==outer))and not np.any(tr&(a.fold==hold))
            E[outer,h==hold]=Z[a.fold[te]==hold]
    assert np.isfinite(E[left]).all()
    scores={name:np.empty((len(h),36))for name in HEADS}
    for outer in left:
        p,_=combine(b,outer,E[outer],D[keep],end[keep])
        for name in HEADS:scores[name][h==outer]=predict(p[name])
    assert all(np.allclose(x.sum(1),1)for x in scores.values())
    save(dest,**scores,y=b.y,person=b.people,fold=h,outer=E[left],nfit=count,reused=reuse,
         verified=verify,maximum=maxdiff)
    print(dev,kind,j,count,reuse,flush=True)

def run(dev):
    a=load(dev)
    b=common(dev)
    np.testing.assert_array_equal(a.fold,b.fold)
    np.testing.assert_array_equal(a.y,b.y)
    X,_,_=examples(b,['real'])
    y=b.label.astype(int).ravel()
    D,end=intervals(a,dev)
    for kind,n in [('user',20),('group',5)]:
        for j in range(n):refit(dev,a,X['real'],y,D,end,kind,j)

def assess(z,baseline=False):
    y=z['y'];who=z['person']
    q={k:(predict(z[k])if baseline else z[k])for k in HEADS}
    table=pd.DataFrame({k:x[np.arange(len(y)),y]for k,x in q.items()}).groupby(who).mean()
    assert len(table)*12==len(y)
    fields={k:table[k].mean()for k in HEADS}
    for k in ('joint12','joint_hidden','joint_gaussian','joint_disjoint'):
        fields[k+'_gain']=(table[k]-table.svm).mean()
    qc={}
    for left,right in [('joint12_neutral','svm'),('joint_hidden_neutral','svm'),
                       ('joint_disjoint','svm'),('joint_hidden','joint_gaussian')]:
        qc[left+'_vs_'+right]=(q[left]!=q[right]).any(1).sum()
    return fields,qc

def stat(x):
    n=len(x)
    if n!=20 or not np.isfinite(x).all():raise ValueError('need 20 deletions')
    return np.sqrt((n-1)/n*np.sum((x-np.mean(x))**2))

def report():
    per=[];summary=[];checks=[];start={}
    names=['joint12_gain','joint_hidden_gain','joint_gaussian_gain','joint_disjoint_gain','svm','clock12','hidden']
    for dev in DEVS:
        with np.load(FULL/(dev+'.npz'))as z:start[dev],_=assess(z,True)
        for kind,n in [('user',20),('group',5)]:
            for j in range(n):
                with np.load(OUT/dev/(kind+'_%02d.npz'%j))as z:
                    v,qc=assess(z)
                    checks.append(dict(device=dev,delete=kind,n=len(z['y']),refits=int(z['nfit']),
                        checked=int(z['verified']),max_diff=float(z['maximum']),reused=int(z['reused']),**qc))
                per.append(dict(device=dev,delete=kind,id=j,**v))
    p=pd.DataFrame(per)
    p.to_csv(OUT/'deletions.csv',index=False)
    both=p.drop(columns='device').groupby(['delete','id']).mean().reset_index()
    both['device']='paired_mean'
    start['paired_mean']={k:(start['PC'][k]+start['VR'][k])/2 for k in names}
    for (dev,kind),q in pd.concat([p,both]).groupby(['device','delete']):
        for name in names:
            x=q[name].to_numpy()
            f=start[dev][name]
            r=dict(device=dev,delete=kind,endpoint=name,n=len(x),full=f,average=np.mean(x),minimum=np.min(x),
                   maximum=np.max(x),max_abs_change=np.max(abs(x-f)),positive=np.sum(x>1.e-12),negative=np.sum(x< -1.e-12))
            if kind=='user':
                se=stat(x);delta=se*t.ppf(.975,len(x)-1)
                r.update(jack_se=se,jack_low=f-delta,jack_high=f+delta)
            summary.append(r)
    c=pd.DataFrame(checks)
    agg={k:'sum'for k in c if k not in ('device','delete')}
    agg['max_diff']='max'
    tab(467,'audit',c.groupby(['device','delete']).agg(agg).reset_index())
    tab(467,'stability',summary)
    print(pd.DataFrame(summary).query("endpoint in ('joint12_gain','joint_hidden_gain')").round(5).to_string(index=False))
    print('refits',c.refits.sum(),flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]:
        if name=='report':report()
        else:
            assert name in DEVS
            run(name)
