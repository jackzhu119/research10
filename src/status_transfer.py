"""S211 validate later rounds, matched group effects and cross-group effects."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from terminal_status import partitions,masked_fit,project,sketch,score,table,stieger,forenzo
from stats_common import describe,holm

def all_runs(job):
    root,ds,p=job
    data=stieger(root/'Stieger-Direct/s119',p) if ds=='Stieger' else forenzo(root/'Forenzo-Direct/fer107',p)
    frames=[]
    for i,b in enumerate(data):
        a=b.active
        if a.dim!=2:continue
        assert np.isin(b.actual,[0,1,2,3,4]).all()
        odd=ds=='Forenzo' and (p,b.visit) in [(9,2),(20,3)]
        frames.append(pd.DataFrame(dict(series=ds+'-2D-'+b.task,person=p,visit=b.visit,run=i,unusual=odd,
               block=a.run,position=np.concatenate([np.arange((a.run==j).sum())+1 for j in [1,2,3]]),
               label=a.command,result=b.actual,ticks=a.n)))
    return pd.concat(frames,ignore_index=True)

def mass_info(m):
    a=np.asarray(m,float)
    z=a.sum(1)[:,None]*a.sum(0)
    v=a>0
    return (a[v]*np.log2(a[v]*a.sum()/z[v])).sum()

def decompose(T,g):
    """Equal request prior. All terms measured in bits per original attempt."""
    if T.shape!=(4,5) or (T.sum(1)==0).any():raise ValueError
    W=T/T.sum(1,keepdims=True)/4
    within=between=known=0.
    for j in (1,2):
        y=g[1:]==j
        q=W[:,g==j]
        between+=mass_info(np.stack([q[y].sum(0),q[~y].sum(0)]))
        within+=mass_info(q[~y])
        known+=mass_info(q[y])
    base=mass_info(W@np.eye(3)[g])
    h=project(*sketch(T,g),g)
    full=mass_info(W)
    np.testing.assert_allclose(h.bits,base+known,atol=1.e-11)
    np.testing.assert_allclose(h.bits+between+within,full,atol=1.e-11)
    return dict(terminal=full,bound=h.bits,group=base,matched=known,between=between,within_other=within,
                residual=full-h.bits)

def compare(s):
    d=[];e=[]
    for series,a in s.groupby('series'):
        train=a[a.block==1];test=a[a.block>1]
        if set(train.person)!=set(test.person):raise ValueError('Missing test')
        preferred='cross' if series=='Forenzo-2D-MIOSA2' else 'axis'
        for k,x in a.groupby('block'):
            for name in ('axis','sign','cross'):
                d.append(dict(series=series,run=k,partition=name,people=x.person.nunique(),attempts=len(x),
                         **decompose(table(x,4),partitions(4)[name])))
        T=table(train,4)
        for who,v in test.groupby('person'):
            C=T-table(train[train.person==who],4)
            R=table(v,4)
            out={name:score(R,masked_fit(*sketch(C,g),g)) for name,g in partitions(4).items()}
            e.append(dict(series=series,person=who,preferred=out[preferred],gain=out[preferred]-out['flag'],
                       cross_axis=out['cross']-out['axis'],**out))
    return pd.DataFrame(d),pd.DataFrame(e)

def summarize(s,log,dest):
    for tag,z in [('all',s),('standard',s[~s.unusual])]:
        d,e=compare(z)
        d.to_csv(dest/('decomposition_'+tag+'.csv'),index=False)
        e.to_csv(log/('held_'+tag+'.csv'),index=False)
        w=e.drop(columns='person').groupby('series').mean()
        w.to_csv(dest/('means_'+tag+'.csv'))
        if tag!='all':continue
        print(w.round(5).to_string())
        tests=[dict(series=k,contrast='preferred_vs_flag',**describe(g.gain)) for k,g in e.groupby('series')]
        ref='Forenzo-2D-MIOSA2'
        tests.append(dict(series=ref,contrast='cross_vs_axis',**describe(e[e.series==ref].cross_axis)))
        v=pd.DataFrame(tests)
        for col in ['p','sign_p']:v['holm_'+col]=holm(v[col])
        v.to_csv(dest/'effects.csv',index=False)
        print(v[['series','contrast','estimate','lo','hi','positive','holm_p','holm_sign_p']].round(6).to_string(index=False))
        print(d.groupby('run').attempts.sum()/3)

def main(root,prior,log,dest,workers):
    for f in [log,dest]:f.mkdir(exist_ok=True,parents=True)
    jobs=[(root,ds,p) for ds,n in [('Stieger',62),('Forenzo',25)] for p in range(1,n+1)]
    with ProcessPoolExecutor(max_workers=workers) as pool:s=pd.concat(pool.map(all_runs,jobs),ignore_index=True)
    f=pd.read_csv(prior/'four.csv.gz')
    cols=['series','person','run','position','label','result','ticks']
    pd.testing.assert_frame_equal(s[s.block==1][cols].reset_index(drop=True),f[cols],check_dtype=False)
    s.to_csv(log/'measured.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    summarize(s,log,dest)
if __name__=='__main__':main(*map(Path,sys.argv[1:5]),int(sys.argv[5]))
