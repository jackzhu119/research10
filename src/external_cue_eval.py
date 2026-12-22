"""S187. Participant aggregates only. Fixed directional parity and held cyclic permutations."""
from pathlib import Path
from itertools import permutations
from math import isfinite
import sys
import numpy as np
import pandas as pd
from stats_common import describe,holm
from transposition import controls
from external_cues import load,BINARY

def cyclic(a,people,k):
    """Estimate the maximum-agreement cyclic order from other people only."""
    n=a.shape[1]
    if n%k or a.ndim!=2 or not 2<=k<=4:raise ValueError
    patterns=np.array(list(permutations(range(k))))[:,np.arange(n)%k]
    counts=(a[:,None,:]==patterns[None]).sum(2)
    out=np.empty(len(a))
    for p in np.unique(people):
        test=people==p
        if test.all():out[test]=1/k;continue
        votes=counts[~test].sum(0)
        out[test]=counts[test][:,votes==votes.max()].mean(1)/n
    return out

def summarize(root,log,dest):
    for f in [log,dest]:f.mkdir(exist_ok=True,parents=True)
    rows=[]
    for study,p,role,key,k,y,marker in load(root):
        n=len(y);counts=np.bincount(y,minlength=k)
        assert len(counts)==k and n>1
        ok=np.ptp(counts)==0
        complete=n//k*k
        m=(np.sort(y[:complete].reshape(-1,k),axis=1)==np.arange(k)).all(1)
        rows.append(dict(study=study,person=p,role=role,source=key,classes=k,n=n,balanced=ok,
              checked=marker,repeat=len(y)-1-np.count_nonzero(np.diff(y)),cycles=len(m),perfect=m.sum(),
              sequence=''.join(map(str,y)),clean=(study!='LiuLv' or p not in [5,15,49])))
    t=pd.DataFrame(rows)
    assert not t.duplicated(['study','source']).any()
    def audit(fields):
        return t.groupby(fields).agg(people=('person','nunique'),records=('sequence','size'),
            unique=('sequence','nunique'),cues=('n','sum'),checked=('checked','sum'),
            repeated=('repeat','sum'),cycles=('cycles','sum'),perfect=('perfect','sum')).reset_index()
    columns=['study','classes','n','balanced']
    cov=audit(columns);cov.to_csv(dest/'coverage.csv',index=False)
    audit(columns+['role']).to_csv(dest/'roles.csv',index=False)
    descriptions=[];allruns=[];effects=[]
    for (study,n,k),a in t[t.balanced].groupby(['study','n','classes']):
        if study=='SitStand' and n!=30:continue
        analysis=[('valid',a[a.clean])]
        if study=='LiuLv':analysis.append(('sensitivity',a))
        for label,h in analysis:
            y=np.array([list(map(int,s)) for s in h.sequence],int)
            u=h.copy();u['selection']=label
            ideal=1/k+(1-1/k)*(1-2/n)**(n//k)
            if k==2:
                d=controls(int(n//2))
                j=y[:,::2].sum(1)
                u['hit']=j/(n//2)
                u['lr']=np.log(d['swap'][j]/d['uniform'][j])
            else:u['hit']=cyclic(y,u.person.to_numpy(),k)
            allruns.append(u)
            for role,g in [('all',u),*u.groupby('role')]:
                if role!='all' and len(u.role.unique())==1:continue
                desc=dict(study=study,n=n,classes=k,selection=label,people=g.person.nunique(),role=role,
                    records=len(g),distinct=g.sequence.nunique(),base=1/k,predicted=ideal,
                    hit=g.groupby('person').hit.mean().mean(),
                    lr=g.groupby('person').lr.mean().mean() if k==2 else np.nan)
                descriptions.append(desc)
            if study in BINARY and label=='valid' and n==40:
                for col in ['hit','lr']:
                    x=u.groupby('person')[col].mean()
                    if len(x)<2:continue
                    effects.append(dict(study=study,measure=col,**describe(x,null=.5 if col=='hit' else 0.)))
    e=pd.DataFrame(effects)
    for z in ['p','sign_p']:
        p=e[z].fillna(1).to_numpy()
        e['holm_'+z]=holm(np.r_[p,np.ones(8-len(p))])[:len(p)]
    e.to_csv(dest/'effects.csv',index=False)
    s=pd.DataFrame(descriptions);s.to_csv(dest/'scores.csv',index=False)
    for name,q in [('events',t),('balanced',pd.concat(allruns))]:
        q.to_csv(log/(name+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
    print(s[s.role=='all'].round(5).to_string(index=False))
    print(e[['study','measure','n','estimate','lo','hi','holm_p','holm_sign_p']].round(6).to_string(index=False))
if __name__=='__main__':summarize(*map(Path,sys.argv[1:4]))
