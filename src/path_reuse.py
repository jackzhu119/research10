"""S185. Other-person order reuse, with full-person swap diagnostics."""
from pathlib import Path
from itertools import permutations,product
import sys
import pandas as pd
import numpy as np
from local_balance import segments
from multisite_source import sha
from stats_common import holm

def draws(n,rng,nmc=4999):
    if n<=12:return np.array(list(product([1.,-1.],repeat=n)))
    return np.vstack([np.ones(n),rng.choice([-1.,1.],(nmc,n))])

def fragments(a,b):
    """Greedy is optimal: any cover of an earlier cut also covers the suffix
    after a farther aligned cut by dropping/truncating its first parts.
    """
    if b.ndim!=2 or b.shape[1]!=len(a) or not len(b):raise ValueError
    eq=b==a;d=(~eq).sum(1)
    pos=0;parts=[];missing=0
    while pos<len(a):
        r=eq[:,pos:];idx=np.where(r.all(1),r.shape[1],r.argmin(1))
        j=idx.argmax();length=idx[j]
        if not length:missing+=1;v=-1;length=1
        else:v=j
        parts.append((pos,v,length))
        pos+=length
    out=np.concatenate([b[j,i:i+n] if j>=0 else a[i:i+1] for i,j,n in parts])
    np.testing.assert_array_equal(out,a)
    return dict(difference=d.min()/len(a),exact=(d.min()==0),signed=(d.min()==0 or d.max()==len(a)),
                pieces=len(parts),uncovered=missing),parts

def inputs(folder):
    bank={}
    for rec in pd.read_csv(folder/'receipts.csv').itertuples():
        f=folder/rec.file
        assert sha(f)==rec.sha256 and rec.bytes==f.stat().st_size
        with np.load(f) as z:
            v={k:z[k] for k in ['y','run','visit','phase']}
        for scope in ['run','day']:
            for i in segments(v,scope):
                key=(scope,rec.dataset,len(i))
                bank.setdefault(key,[]).append((rec.person,v['visit'][i[0]],v['run'][i[0]],
                    v['phase'][i[0]],v['y'][i].astype(int)*2-1))
    assert sum(n*len(v) for (mode,k,n),v in bank.items() if mode=='run')==73802
    return bank

def groups(bank,scope,study,train):
    def source(s):
        a={n:v for (m,d,n),v in bank.items() if m==scope and d==s and (study==train or n==40)}
        people=sorted({w[0] for v in a.values() for w in v})
        return a,{p:i for i,p in enumerate(people)}
    A,i=source(study);B,j=source(train)
    assert set(A)<=set(B)
    return A,i,B,j

def compare(bank,scope,study,train,rng):
    A,i,B,j=groups(bank,scope,study,train)
    same=study==train
    signs=draws(len(i) if same else len(i)+len(j),rng)
    target=signs[:,:len(i)]
    ref=target if same else signs[:,len(i):]
    nrows=np.bincount([i[v[0]] for g in A.values() for v in g])
    value=np.zeros(len(signs));rows=[];cover=[]
    for n,a in A.items():
        b=B[n]
        pos=np.array([z[0] for z in b])
        scores=np.stack([z[-1] for z in b])
        effect=np.zeros((len(i),n));schedule=np.zeros((len(j),n))
        np.add.at(effect,[i[w[0]] for w in a],[w[-1] for w in a])
        np.add.at(schedule,[j[p] for p in pos],scores)
        total=ref@schedule
        for h,row in enumerate(effect):
            if not row.any():continue
            col=total-ref[:,h,None]*row if same else total
            value+=target[:,h]*(np.sign(col)@row)/(n*nrows[h]*len(i))
        for p,d,r,phase,y in a:
            key=dict(scope=scope,study=study,donor=train,person=p,day=d,run=r,role=phase,length=n)
            donors=np.nonzero(pos!=p if same else np.ones(len(pos),bool))[0]
            if len(donors):
                stats,parts=fragments(y,scores[donors])
                for first,k,length in parts:
                    donor=-1 if k<0 else int(donors[k])
                    cover.append(dict(**key,first=first,index=donor,size=length))
                acc=.5+.5*(y@np.sign(scores[donors].sum(0)))/n
            else:
                stats=dict(difference=np.nan,exact=False,signed=False,pieces=n,uncovered=n)
                acc=.5
            rows.append(dict(**key,donors=len(donors),accuracy=acc,**stats))
    table=pd.DataFrame(rows);observed=table.groupby('person').accuracy.mean().mean()
    values=.5+.5*value
    np.testing.assert_allclose(observed,values[0],atol=1.e-12)
    return table,cover,dict(scope=scope,study=study,donor=train,runs=len(rows),subjects=len(i),
        accuracy=observed,swap_mean=values.mean(),p=(values>=values[0]-1.e-12).mean(),draws=len(values))

def run(folder,log,dest):
    for f in [log,dest]:f.mkdir(parents=True,exist_ok=True)
    bank=inputs(folder);rng=np.random.default_rng(18512)
    tasks=[(m,a,a) for m in ['run','day'] for a in sorted({d for _,d,n in bank})]
    tasks.extend(('run',a,b) for a,b in permutations(['Cho','Dreyer','Farabbi'],2))
    records=[];cover=[];tests=[]
    for a in tasks:
        t,u,v=compare(bank,*a,rng);records.append(t);cover.extend(u);tests.append(v)
    t=pd.concat(records,ignore_index=True);s=pd.DataFrame(tests)
    for key,v in [('records',t),('fragments',pd.DataFrame(cover))]:
        v.to_csv(log/(key+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
    m=['scope','study','donor']
    k=t.groupby(m).agg(exact=('exact','sum'),signed=('signed','sum'),distance=('difference','mean'),
           pieces=('pieces','mean'),uncovered=('uncovered','sum'),events=('length','sum'))
    u=s.join(k,on=m)
    test=s.scope.eq('run');assert test.sum()==17
    u.loc[test,'holm']=holm(u.p[test])
    u.to_csv(dest/'scores.csv',index=False)
    t[t.scope.eq('run')].groupby(m+['role']).agg(runs=('accuracy','size'),accuracy=('accuracy','mean'),
        exact=('exact','sum'),pieces=('pieces','mean')).to_csv(dest/'role.csv')
    print(u[test][['study','donor','runs','accuracy','exact','signed','distance','pieces','uncovered','holm']].round(5).to_string(index=False))
if __name__=='__main__':run(*map(Path,sys.argv[1:4]))
