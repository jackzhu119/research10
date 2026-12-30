"""Person-level attribution of choosing one cue before the task.
A[,j] only changes the quiet donor. The recipient model and outcome pair stay fixed.
"""
import sys,json
import numpy as np,pandas as pd
from first_order import BASE,ROOT,tab
from rotation_decomposition import save
from typing_packets import digest
from impact_value import stats,finish
from digital_lock import REST,PANEL,NOM,HEADS,roster,seal_check,subject,target,Fitted
from digital_score import checked
from external_bits import verified,SOURCES,OUT,files,load_head,measured,subset,MOTOR,FULL,aggregate,CHECK
from cue_check import direction,audit

POOL=BASE/'s679assign'
OUTPUT=BASE/'s679read'
GROUPS=[(g,h)for g in PANEL for h in HEADS]+[(g,'mdm')for g in SOURCES]


def file(g,h):
    return POOL/f'{g}-{h}.npz'


def quiet(k):
    with np.load(REST/(k+'.npz'))as f:return f['native']


def assign(g,h):
    d=[];pred=[];keys=[];sub=[]
    if g in PANEL:
        people=roster(g)
        j=HEADS.index(h)
        windows=np.stack([quiet(k)for a,k in people])
        for i,(early,k)in enumerate(people):
            a=subject(early)
            m=Fitted(a['x'],target(early),a['quiet'],h)
            bits=(m.score(windows.reshape(-1,6,6))>0).reshape(len(people),10)
            d.append([direction(v)for v in bits])
            with np.load(NOM/(k+'.npz'))as f:
                np.testing.assert_array_equal(f['bits'][j],bits[i])
                assert d[-1][i]==f['nomination'][j]
                pred.append(f['task'][j]>0)
            keys.append(k);sub.append('all')
    else:
        r=pd.read_csv(ROOT/'results/S678/seal.csv').set_index('panel').loc[g]
        a=aggregate(files(OUT,g))
        assert a==r[list(a)].to_dict()
        p=subset(FULL,MOTOR)
        for k in SOURCES[g]:
            v=measured(verified(k)['rest'],p)
            bits=load_head(7).raw(v).mean(0)>0
            with np.load(OUT/(k+'.npz'))as t:
                np.testing.assert_array_equal(bits,t['bits'])
                d.append(direction(bits,1))
                assert d[-1]==t['chosen']
                pred.append(t['output'])
            keys.append(k)
            sub.append(json.loads((CHECK/(k+'.json')).read_text()).get('subcohort','all'))
        d=np.tile(d,(len(d),1))
    save(file(g,h),keys=keys,sub=sub,d=np.array(d,np.int8),p=np.concatenate(pred),
              edges=np.r_[0,np.cumsum(list(map(len,pred)))])


def prepare():
    for g in PANEL:seal_check(g);checked(g,675)
    for g,h in GROUPS:assign(g,h)
    tab(679,'seal',[dict(panel=g,model=h,**digest([file(g,h)]))for g,h in GROUPS])


def expectation(d,labels):
    blocks=[np.flatnonzero(labels==v)for v in np.unique(labels)]
    mu=np.zeros(len(d))
    for w in blocks:mu[w]=d[np.ix_(w,w)].mean(1)
    return blocks,mu


def permute(d,blocks,mu,values,seed=679,total=49999):
    n=len(d)
    idx=np.arange(n)
    delta=(np.diag(d)-mu)@values/n
    counts=np.zeros(len(delta),int)
    rng=np.random.default_rng(seed)
    for start in range(0,total,4096):
        size=min(4096,total-start)
        v=np.zeros((size,n),np.int64)
        for b in blocks:v[:,b]=rng.permuted(np.broadcast_to(b,(size,len(b))),axis=1)
        np.testing.assert_array_equal(np.sort(v[:1],axis=1)[0],idx)
        change=(d[idx,v]-mu)@values/n
        counts+=(abs(change)>=abs(delta)-1.e-12).sum(0)
    return (counts+1)/(total+1)


def assess(g,h):
    f=file(g,h)
    ref=pd.read_csv(ROOT/'results/S679/seal.csv')
    a=ref[(ref.panel==g)&(ref.model==h)].iloc[0]
    q=digest([f])
    assert q==a[list(q)].to_dict()
    with np.load(f)as z:
        keys=z['keys'];pred=z['p'];edges=z['edges'];sub=z['sub'];d=z['d'].astype(float)
    diag=np.diag(d)
    n=len(keys)
    assert d.shape==(n,n)and np.isin(d,[-1,0,1]).all()
    labels=[];gain=[];middle=[];first=[]
    for i,k in enumerate(keys):
        y=target(k)if g in PANEL else verified(k,True)['y'].astype(int)
        p=pred[edges[i]:edges[i+1]]
        b=audit(y,p,int(diag[i]))
        labels.append(f'{sub[i]}-{y[0]}')
        gain.append([.5*(b['left']-b['right']),.5*(b['first_left']-b['first_right'])])
        middle.append([b['random'],b['first_random']])
        first.append(int(y[0]!=p[0]))
    blocks,mu=expectation(d,np.array(labels))
    m=np.array(middle);u=np.array(gain)
    p=permute(d,blocks,mu,u)
    peer=(d.sum(1)-diag)/(n-1)
    major=np.sign(peer)
    rows=[];tests=[];checks=[]
    for j,k in enumerate(['error','first_error']):
        y=u[:,j];random=m[:,j]
        ours=diag*y
        value=ours.mean()
        bias=diag.mean()*y.mean()
        head_only=(d.mean(1)*y).mean()
        diff=value-head_only
        np.testing.assert_allclose(bias+(head_only-bias)+diff,value,atol=1.e-12)
        if g in SOURCES:np.testing.assert_allclose(head_only,bias,atol=1.e-12)
        z=stats(ours-y*mu,679)
        trial=dict(panel=g,model=h,metric=k,n=n,selected=(ours+random).mean(),
             assigned=(mu*y+random).mean(),mean=z['mean'],lo=z['lo'],hi=z['hi'],blocks=len(blocks),
             min_block=min(map(len,blocks)),singletons=sum(len(b)==1 for b in blocks),
             p_assignment=p[j])
        if g not in PANEL[2:]:tests.append(trial)
        rows.append(dict(**trial,random=random.mean(),advantage=value,fixed_bias=bias,
             recipient_model=head_only-bias,matched=diff,oracle_constant_gain=abs(y.mean()),
             above_best_constant=value-abs(y.mean()),majority_gain=(major*y).mean(),
             above_unseen_majority=(ours-major*y).mean(),nonmatching_gain=(peer*y).mean(),
             scheduled_error=np.mean(first)if j else np.nan))
        controls={'left':y,'right':-y,'donor_average':peer*y,'donor_majority':major*y}
        if j:controls['first_scheduled']=np.array(first)-random
        for name,a in controls.items():
            z=stats(ours-a,679)
            checks.append(dict(panel=g,model=h,metric=k,comparator=name,our_error=value+random.mean(),
                     control_error=a.mean()+random.mean(),**{m:w for m,w in z.items()if m!='p_sign'}))
    save(OUTPUT/f'{g}-{h}.npz',gain=u,random=m,matched=diag,exchange=mu,generic=peer,first=first,classes=labels)
    return rows,tests,checks


def report():
    from rest_compare import holm
    t=[assess(g,h)for g,h in GROUPS]
    o,a,b=[[v for r in field for v in r]for field in zip(*t)]
    assert len(a)==14
    p=holm([v['p_assignment']for v in a])
    tab(679,'primary',[dict(**v,holm=z)for v,z in zip(a,p)])
    tab(679,'pieces',o);tab(679,'controls',b)


if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='report':report()
    else:raise ValueError()
