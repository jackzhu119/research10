"""S163. No fitting. Every input is from saved, checksum-verified forecasts."""
from pathlib import Path
import numpy as np
import pandas as pd
import re,sys
from choice_score import metrics,eligible,differences,exhaustive
from stats_common import describe,holm
from multisite_source import sha
from prospective_pairs import groups,left_edge

def entries(base):
    folder=base/'s155'
    for r in pd.read_csv(folder/'receipts.csv').itertuples():
        f=folder/r.file
        assert sha(f)==r.sha256
        with np.load(f) as v:
            for key in v.files:
                m=re.fullmatch('run([0-9]+)_y',key)
                if not m:continue
                h=key[:-1]
                z={tag:v[h+tag] for tag in ['previous','previous_prefix','cal','cal_prefix','cal_shifted','exact','past']}
                idx=dict(study=r.study,person=r.person,day=r.day,run=int(m[1]),signal='task',source=len(v[key]))
                yield idx,v[key],z,[('previous','previous_prefix'),('cal','cal_prefix'),('cal','cal_shifted'),
                     ('previous','exact'),('uniform','past')]
    for name,stage in [('Brandl','160'),('NET','159')]:
        folder=base/'new'/(name+stage)
        cohort=groups(base/'new',name)['main']
        for r in pd.read_csv(folder/'receipts.csv').itertuples():
            if r.person not in cohort:continue
            f=folder/r.file
            assert sha(f)==r.sha256
            with np.load(f) as v:
                for key in v.files:
                    m=re.fullmatch('d([0-9]+)r([0-9]+)_y',key)
                    if not m:continue
                    y=v[key];h=key[:-1]
                    if name=='Brandl':
                        if len(y)!=72:continue
                        keep=np.arange(72)
                    else:
                        j=np.flatnonzero(left_edge(v[h+'clock']))
                        keep=np.stack([j-1,j],axis=1).ravel()
                        assert len(np.unique(keep))==len(keep)
                    for signal in ['task','pre','early']:
                        idx=dict(study=name,person=r.person,day=int(m[1]),run=int(m[2]),signal=signal,source=len(y))
                        z={tag:v[h+signal+'_'+tag][keep] for tag in ['row','timed','unary','wrong','history']}
                        yield idx,y[keep],z,[('unary','timed'),('unary','row'),('unary','wrong'),('uniform','history')]

def emit(x,k):
    for tag,mask in [('all',np.ones(len(next(iter(x.values()))),bool))]+[
          (str(j+1),np.arange(len(next(iter(x.values()))))%k==j) for j in range(k)]:
        yield dict(slot=tag,n=int(mask.sum()),**{key:np.mean(val[mask]) for key,val in x.items()})

def run(base,folder,dest):
    folder.mkdir(exist_ok=True,parents=True);dest.mkdir(exist_ok=True,parents=True)
    pd.DataFrame([z for k in (2,3,4) for z in exhaustive(k)]).to_csv(dest/'finite.csv',index=False)
    a=[];d=[]
    for info,y,z,pairs in entries(base):
        n,k=next(iter(z.values())).shape
        A=eligible(y,k)
        z['uniform']=np.full((n,k),-np.log(k))
        for method,lp in z.items():
            score=metrics(y,lp,A)
            a.extend(dict(**info,method=method,**u) for u in emit(score,k))
        for before,after in pairs:
            x=differences(y,z[before],z[after],A)
            if k==2 and before=='unary' and after=={'Brandl':'row','NET':'timed'}[info['study']]:
                np.testing.assert_allclose(x['choice'],0.,atol=1.e-10)
                np.testing.assert_allclose(x['mass'],x['total'],atol=1.e-10)
            d.extend(dict(**info,method=after,**u) for u in emit(x,k))
    for name,t in [('levels',pd.DataFrame(a)),('differences',pd.DataFrame(d))]:
        t.to_csv(folder/(name+'.csv'),index=False)
        keys=['study','signal','method','slot']
        fields=t.columns[t.columns.get_loc('n')+1:].tolist()
        t[fields]=t[fields].mul(t.n,axis=0)
        u=t.groupby(keys+['person'])[['n',*fields]].sum()
        u[fields]=u[fields].div(u.n,axis=0)
        w=u.groupby(level=keys)[fields].mean()
        w['people']=u.groupby(level=keys).size();w['trials']=u.groupby(level=keys).n.sum()
        w.to_csv(dest/(name+'.csv'))
    checks=[];h=u.reset_index();b=h[h.slot=='all']
    for (study,signal,method),g in b.groupby(['study','signal','method']):
        if study=='NET':assert g.n.sum()==8040
        if study=='Brandl':assert g.n.sum()==6552
        for field in fields:
            main=method=='previous_prefix' and field in ['mass','choice']
            checks.append(dict(study=study,signal=signal,method=method,term=field,primary=main,**describe(g[field])))
    q=pd.DataFrame(checks);p=q.primary;assert p.sum()==8
    q.loc[p,'holm']=holm(q.p.fillna(q.sign_p)[p]);q.loc[p,'sign_holm']=holm(q.sign_p[p])
    q.to_csv(dest/'effects.csv',index=False)
    print(q[p][['study','term','estimate','lo','hi','positive','negative','holm','sign_holm']].round(6).to_string(index=False))
    t=w.reset_index()
    t=t[(t.signal=='task')&(t.slot=='all')&t.method.isin(['previous_prefix','row','timed','cal_prefix','past'])]
    print(t[['study','method','trials','total','mass','choice','choice_accuracy','restricted_kl','choice_residual']].round(6).to_string(index=False))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
