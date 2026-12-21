"""S150. Spatially odd evidence for a pending complementary instruction."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.linalg import helmert
from multisite_source import WIDE,sha
from pause_transfer import prior,models
from rank_terms import auc
from stats_common import describe,holm
from order_evidence import performance,decisions

def reflection():
    names=dict(zip('123456','214365'))
    flip=[WIDE.index(c[:-1]+names.get(c[-1],c[-1])) for c in WIDE]
    P=np.eye(14)[flip]
    np.testing.assert_array_equal(P@P,np.eye(14))
    H=helmert(14)
    M=H@P@H.T
    np.testing.assert_allclose(M@M,np.eye(13),atol=1.e-14)
    return M

def components(c,bank):
    M=reflection()
    direct=prior(c,bank);flip=prior(M@c@M.T,bank)
    twice=prior(M@M@c@M.T@M.T,bank)
    np.testing.assert_allclose(direct,twice,atol=1.e-9,rtol=1.e-10)
    odd=(direct-flip)*.5;even=(direct+flip)*.5
    np.testing.assert_allclose(odd+even,direct,atol=1.e-12)
    return direct,odd,even,np.max(np.abs(twice-direct))

def center(s,run):
    value=np.asarray(s,float).copy()
    for g in np.split(np.arange(len(s)),np.flatnonzero(np.diff(run)!=0)+1):
        for i in range(2,len(g),2):value[g[i:i+2]]-=np.mean(s[g[:i]])
    return value

def measures(value,y):
    e=performance(y,decisions(value))
    e['auc']=100*auc(value[y==1],value[y==0]) if set(y)=={0,1} else np.nan
    return e

def unit(p,v,bank,prev,folder):
    lr=np.char.startswith(v['task'],'LR')
    a,b,h,error=components(v['cov'][lr],bank)
    np.testing.assert_allclose(a,prev[:,lr],rtol=1.e-10,atol=1.e-10)
    offset=center(a.mean(0),v['run'][lr])
    strategies=dict(raw=a.mean(0),odd=b.mean(0),even=h.mean(0),center=offset,beta=v['contrast'][lr,-1,0])
    y=v['next'][lr];rows=[]
    for ds in ['LR_ME','LR_MI']:
        mask=v['task'][lr]==ds
        inside=v['position'][lr]%2==1
        for label,w in [('second',inside),('shifted',~inside)]:
            i=mask&w
            for name,z in strategies.items():
                rows.append(dict(person=p,task=ds,method=name,scope=label,**measures(z[i],y[i])))
    f=folder/f'S{p:03}.npz'
    np.savez_compressed(f,y=y,selection=np.flatnonzero(lr),**strategies,odd_source=b,even_source=h)
    rec=dict(person=p,file=f.name,bytes=f.stat().st_size,sha256=sha(f),error=error)
    return rows,rec

def summarize(t,dest):
    g=t.groupby(['task','scope','method'])
    s=g[['auc','ba','right_pct','accuracy']].mean()
    s['events']=g.events.sum();s['people']=g.person.size()
    s.to_csv(dest/'scores.csv')
    rows=[]
    for (ds,scope),q in t.groupby(['task','scope']):
        for k in ['auc','ba','accuracy']:
            z=q.pivot(index='person',columns='method',values=k)
            for name in ['raw','center','even','beta','chance']:
                primary=(k=='ba' and scope=='second' and name in ['raw','beta'])
                vals=z.odd-(50 if name=='chance' else z[name])
                rows.append(dict(task=ds,metric=k,scope=scope,control=name,primary=primary,**describe(vals.dropna())))
    r=pd.DataFrame(rows);sel=r.primary
    assert sel.sum()==4
    r.loc[sel,'holm']=holm(r[sel].p)
    r.to_csv(dest/'effects.csv',index=False)
    print(s.round(3).to_string())
    print(r[sel][['task','control','n','estimate','lo','hi','positive','negative','sign_p','holm']].round(6).to_string(index=False))

def run(base,source,folder,dest):
    bank=models(source);rec=[];data=[]
    folder.mkdir(parents=True,exist_ok=True);dest.mkdir(parents=True,exist_ok=True)
    refs=pd.read_csv(base/'models/receipts.csv').set_index('file')
    for row in pd.read_csv(base/'inputs/receipts.csv').itertuples():
        f=base/'inputs'/row.file;g=base/'models'/row.file
        if sha(f)!=row.sha256 or sha(g)!=refs.loc[g.name].sha256:raise ValueError
        with np.load(f) as z,np.load(g) as u:
            r,t=unit(row.person,{k:z[k] for k in z.files},bank,u['previous_left'],folder)
        data+=r;rec.append(t)
    receipts=pd.DataFrame(rec)
    receipts.to_csv(folder/'receipts.csv',index=False)
    pd.DataFrame([dict(people=len(rec),max_twice_error=receipts.error.max())]).to_csv(dest/'validation.csv',index=False)
    summarize(pd.DataFrame(data),dest)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
