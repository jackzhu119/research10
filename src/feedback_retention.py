"""Future membership in BCI-FIT among currently unmarked flashes only."""
from itertools import product
import numpy as np
import pandas as pd
from first_order import ROOT,tab
from feedback_scores import BY,paired,load,OUT
from fit_forecasts import previous
from typing_packets import digest
from invariant_auc import evaluate
from appliance_eeg import interval,idx


def pairs(ids,groups,roles,ticks,valid):
    """Yields events with current score support. Future roles never enter endpoint."""
    begin=np.r_[0,1+np.flatnonzero(np.diff(groups)),len(groups)]
    for j,(a,b,c)in enumerate(zip(begin,begin[1:],begin[2:])):
        if (b-a,c-b)!=(14,14):continue
        assert valid[a:b].all() and valid[:b].all()
        delay=ticks[b]-ticks[b-1]
        if delay<=240:raise ValueError('adjacent wave windows can share support')
        u=np.arange(a,b)[~roles[a:b]]
        retained=np.isin(ids[u],ids[b:c])
        yield j,u,retained,delay


def auc(score,y):
    d=score[y,None]-score[None,~y]
    return float(np.mean((d>0)+.5*(d==0)))


def collect(d):
    out=[];packets={}
    for r in d.itertuples():
        f=r.file
        x=load('display',f)['code'].astype(int)
        g=load('clock',f)
        y=load('answers',f)['target']
        h=previous(x,g['group'])
        with np.load(OUT/'scores'/f'{f:03d}.npz')as q:
            first=q['first_test'].item();pred={s:q[s]for s in ['past','head']}
        for j,ix,b,gap in pairs(x,g['group'],y,g['t'],g['valid']):
            assert not y[ix].any()
            ok=(0<b.sum()<len(b))
            row=dict(**{s:getattr(r,s)for s in BY},phase=r.phase,file=f,inquiry=j,informative=int(ok),
                     current=len(ix),retained=b.sum(),delay=gap,held_half=int(j>=first),unmarked=int(len(ix)==14))
            now={s:pred[s][ix]for s in pred if s=='past'or j>=first}
            if ok:
                packets[len(out)]=b,x[ix]+28*h[ix],now
                for s,t in now.items():row[s]=auc(t,b)
            out.append(row)
    return pd.DataFrame(out),packets


def matched(data,kind,unmarked):
    x=data[data.informative.eq(1)&data[kind].notna()]
    if unmarked:x=x[x.unmarked==1]
    keep=x.groupby(BY).phase.transform('nunique')==2
    return x[keep]


def compare(person,model,subset,layout,method,visits,observations,mass=1.):
    t=person.unstack('phase').dropna()
    if not len(t):return None
    p=t.groupby('person').mean()
    delta=(p['copy']-p['cal']).to_numpy()
    choices=np.array(list(product((-1,1),repeat=len(delta))))
    sign=float(np.mean(np.abs(choices@delta)>=abs(delta.sum())-1.e-12))
    I=idx(layout,[0]*len(delta),seed=522)
    return dict(model=model,current=subset,mode=layout,metric=method,visits=visits,observations=observations,
        people=len(delta),layouts=len(t),mean_mass=mass,copy=p['copy'].mean(),cal=p.cal.mean(),**interval(delta,I),
        positive=(delta>1.e-12).sum(),negative=(delta< -1.e-12).sum(),p_signflip=sign)


def verify():
    assert digest(list((OUT/'scores').glob('*.npz')))==pd.read_csv(ROOT/'results/S522/seal.csv').iloc[0].to_dict()
    d,events=collect(paired())
    d.to_csv(OUT/'transitions.csv.gz',index=False)
    tab(522,'coverage',d.groupby(['phase','mode']).agg(files=('file','nunique'),full=('phase','size'),
         informative=('informative','sum'),empty=('unmarked','sum'),nontargets=('current','sum'),
         retained=('retained','sum'),min_delay=('delay','min')).reset_index())
    records=[];protected=[];matched_counts=[]
    for model,empty in product(['past','head'],[False,True]):
        t=matched(d,model,empty)
        domain='empty'if empty else 'all'
        for (task,mode),part in t.groupby(['phase','mode']):
            matched_counts.append(dict(model=model,current=domain,phase=task,mode=mode,
                people=part.person.nunique(),visits=part.groupby(BY).ngroups,pairs=len(part),flashes=part.current.sum()))
        for mode,u in [('both',t),*t.groupby('mode')]:
            x=u.groupby(BY+['phase'])[model].mean().groupby(['person','mode','phase']).mean()
            e=compare(x,model,domain,mode,'raw',u.groupby(BY).ngroups,len(u))
            if e is not None:records.append(e)
        if empty:continue
        p=[]
        for key,u in t.groupby(['person','mode','phase']):
            q=[]
            for i in u.index:
                b,x,z=events[i]
                q.append((b,x,dict(wave=z[model],static=(x*11)%59)))
            _,_,a=evaluate(q,{v:v//28 for v in range(56)})
            np.testing.assert_allclose(a['original']['auc']['wave'],u[model].mean(),atol=1.e-12,rtol=0)
            w=a['protected']
            if w['mass']>0:assert abs(w['auc']['static']-.5)<1.e-12
            p.append(dict(person=key[0],mode=key[1],phase=key[2],model=model,covered=w['covered'],
                         visits=u.groupby(BY).ngroups,mass=w['mass'],auc=w['auc']['wave'],pairs=w['pairs']))
        protected.extend(p);v=pd.DataFrame(p)
        for mode,u in [('both',v),*v.groupby('mode')]:
            x=u.set_index(['person','mode','phase']).auc
            e=compare(x,model,domain,mode,'protected',int(u.visits.sum()//2),u.covered.sum(),u.mass.mean())
            if e is not None:records.append(e)
    a=pd.DataFrame(protected)
    a.to_csv(OUT/'protected.csv',index=False)
    tab(522,'protected',a.groupby(['model','mode','phase']).agg(available=('auc','count'),layouts=('auc','size'),
                covered=('covered','sum'),pairs=('pairs','sum'),mass=('mass','mean')).reset_index())
    tab(522,'retention',records);tab(522,'matched',matched_counts)
    z=pd.DataFrame(records)
    print(z[z['mode']=='both'].round(6).to_string(index=False))


if __name__=='__main__':verify()
