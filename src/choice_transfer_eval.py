"""S179. No training or order inference from held labels."""
from pathlib import Path
import sys,re
import pandas as pd
import numpy as np
from scipy.special import logsumexp
from choice_transfer import normalize,terms,prior,match,exact_cases
from multisite_source import sha
from stats_common import describe,holm

def records(folder):
    for q in pd.read_csv(folder/'receipts.csv').itertuples():
        f=folder/q.file
        if f.stat().st_size!=q.bytes or sha(f)!=q.sha256:raise ValueError('Receipt mismatch')
        with np.load(f) as z:yield q,z

def sources(base):
    for a,v in records(base/'s155'):
        for key in v.files:
            m=re.fullmatch('run([0-9]+)_y',key)
            if not m:continue
            p=key[:-1]
            tag=dict(study=a.study,k=int(a.classes),signal='task',person=a.person,day=a.day,run=int(m[1]))
            yield tag,v[key],v[p+'score'],v['G'],float(v['scale']),v,p
    for a,v in records(base/'s165'):
        for k in [4,3]:
            for s in ['task','pre']:
                for day in [3,4]:
                    y=v[f'd{day}_y']
                    prefix=f'k{k}_{s}_';p=f'd{day}_'+prefix
                    tag=dict(study='Tava'+str(k),k=k,signal=s,person=a.person,day=day,run=day)
                    yield tag,y[y<k],v[p+'score'],v[prefix+'G'],float(v[prefix+'scale']),v,p

def forecasts(base):
    for tag,y,r,G,g,v,p in sources(base):
        n,k=r.shape
        for name in ['previous','cal']:
            x,b,h=prior(r,G,g,center=name=='previous')
            np.testing.assert_allclose(normalize(x-b),v[p+name],atol=1.e-10,rtol=1.e-10)
            np.testing.assert_allclose(normalize(x-b+h),v[p+name+'_prefix'],atol=1.e-10,rtol=1.e-10)
            z,ev=terms(y,x-b,h)
            for suff,by_pos in [('later',False),('same_slot',True)]:
                z[suff]=z['interaction']-match(y,x,b,h,by_pos)
            ix=np.arange(n)%k
            yield dict(**tag,method=name),ix,z,ev

def means(v):
    return logsumexp(v)-np.log(len(v))

def run(base,log,dest):
    log.mkdir(exist_ok=True,parents=True);dest.mkdir(exist_ok=True,parents=True)
    pd.DataFrame([row for k in [2,3,4] for row in exact_cases(k)]).to_csv(dest/'exact.csv',index=False)
    rows=[];runs=[]
    for tag,ix,z,ev in forecasts(base):
        runs.append(dict(**tag,n=len(ix),log_e=ev))
        rows.append(pd.DataFrame(dict(**tag,position=ix+1,middle=(ix>0)&(ix<tag['k']-1),**z)))
    t=pd.concat(rows,ignore_index=True);v=pd.DataFrame(runs)
    v.to_csv(log/'evidence.csv',index=False)
    t.to_csv(log/'choices.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    keys=['study','k','signal','method'];fields=list(z)
    ev=v.groupby(keys+['person']).log_e.apply(means).groupby(keys).apply(means).rename('log_e').to_frame()
    ev['p_bound']=np.minimum(1.,np.exp(-ev.log_e))
    ev.to_csv(dest/'uniform.csv')
    out=[]
    for name,a in [('all',t),('middle',t[t.middle])]:
        u=a.groupby(keys+['person'])[fields].mean()
        summary=u.groupby(keys).mean().join(a.groupby(keys).agg(people=('person','nunique'),rows=('choice','size'),
                                         later_rows=('later','count'),same_slot_rows=('same_slot','count')))
        summary.to_csv(dest/(name+'.csv'))
        if name=='all':
            ref=pd.read_csv(dest.parent/'S163/differences.csv',dtype={'slot':str})
            ref=ref[(ref.method=='previous_prefix')&ref.slot.eq('all')&ref.signal.eq('task')].set_index('study')
            for key,d in summary.iterrows():
                if key[0] in ref.index and key[3]=='previous':
                    np.testing.assert_allclose(d[['total','mass','choice']],ref.loc[key[0],['total','mass','choice']].astype(float),atol=1e-12)
        else:
            print(summary.reset_index().query('method=="previous" and signal=="task"')[[
                  'study','choice','alignment','penalty','interaction','later','same_slot','rows']].round(6).to_string(index=False))
            for k,g in u.groupby(keys):
                study,num,s,method=k
                if s!='task' or method!='previous' or study=='Tava3':continue
                for term in ['alignment','interaction','later']:
                    out.append(dict(study=study,term=term,**describe(g[term])))
    e=pd.DataFrame(out)
    assert len(e)==15
    e['holm']=holm(e.p);e['sign_holm']=holm(e.sign_p)
    e.to_csv(dest/'effects.csv',index=False)
    print(e[['study','term','estimate','lo','hi','positive','holm','sign_holm']].round(6).to_string(index=False))
    print(ev.reset_index().query('method=="previous" and signal=="task"').round(4).to_string(index=False))

if __name__=='__main__':run(*map(Path,sys.argv[1:4]))
