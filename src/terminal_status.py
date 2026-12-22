"""S210. How much factual outcome information survives inexpensive telemetry?"""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from terminal_projection import project,channels,sketch
from direct_blocks import stieger,forenzo

def four(job):
    root,ds,p=job
    blocks=stieger(root/'Stieger-Direct/s119',p) if ds=='Stieger' else forenzo(root/'Forenzo-Direct/fer107',p)
    frames=[]
    for j,b in enumerate(blocks):
        if b.active.dim!=2:continue
        a=b.first()
        assert np.isin(a.prompt,[1,2,3,4]).all() and np.isin(a.edge,[0,1,2,3,4]).all()
        v=pd.DataFrame(dict(series=ds+'-2D-'+b.task,person=p,run=j,label=a.prompt,result=a.edge,
                            position=np.arange(1,len(a.prompt)+1),ticks=list(map(len,a.packets)),cap=b.active.cap))
        v['unresolved']=False
        frames.append(v)
    return pd.concat(frames,ignore_index=True)

def partitions(k):
    z=channels(k)
    if k==4:
        z.update(axis=np.array([0,1,1,2,2]),sign=np.array([0,1,2,1,2]),cross=np.array([0,1,2,2,1]))
    return z

def table(s,k):
    y=s.label.to_numpy(int);u=np.maximum(0,s.result.to_numpy(int))
    if not np.isin(y,np.arange(1,k+1)).all() or not np.isin(u,np.arange(k+1)).all():raise ValueError('Codes')
    return np.bincount((y-1)*(k+1)+u,minlength=k*(k+1)).reshape(k,k+1)

def masked_fit(total,hits,g):
    """Jeffreys half-state prior folded into the observable groups."""
    return project(total+.5*np.bincount(g),hits+.5,g)

def score(test,coef):
    a,h=sketch(test,coef.mask)
    z=np.zeros_like(coef.observed)
    z[:,:,0]=a
    i=np.arange(len(h));g=coef.mask[1:]
    z[i,g,0]-=h;z[i,g,1]=h
    count=test.sum(1)
    assert min(count)>0
    pos=z>0
    assert (coef.e[pos]>0).all()
    return (z[pos]*np.log2(coef.e[pos])/
            np.broadcast_to(count[:,None,None],z.shape)[pos]).sum()/len(count)

def compare(s,k):
    steps=[];out=[]
    for series,rows in s.groupby('series'):
        key=dict(series=series,classes=k,people=rows.person.nunique(),attempts=len(rows),
             cut=int(rows.unresolved.sum()),silent=int((rows.result<=0).sum()),mean_hit=(rows.result==rows.label).mean())
        T=table(rows,k)
        coefs={}
        for name,g in partitions(k).items():
            total,hits=sketch(T,g)
            model=project(total,hits,g)
            coefs[name]=model.bits
        assert coefs['target']<=coefs['flag']+1.e-10
        if k==2:assert abs(coefs['flag']-coefs['full'])<1.e-10
        else:
            for c in ['axis','sign','cross']:assert coefs['flag']-1.e-10<=coefs[c]<=coefs['full']+1.e-10
        out.append(dict(**key,**coefs))
        for person,w in rows.groupby('person'):
            test=table(w,k);train=T-test
            values={};criteria={}
            for name,g in partitions(k).items():
                total,hits=sketch(train,g)
                fitted=masked_fit(total,hits,g)
                values[name]=score(test,fitted)
                if name in ['axis','sign','cross']:criteria[name]=fitted.bits
            if k==2:
                np.testing.assert_allclose(values['full'],values['flag'],atol=1.e-10)
            else:
                best=max(criteria,key=criteria.get)
                values.update(selected=values[best],chosen=best)
            steps.append(dict(series=series,person=person,**values))
    return pd.DataFrame(out),pd.DataFrame(steps)

def evaluate(binrows,fourrows,log,dest):
    src=[]
    for data,k in [(binrows,2),(fourrows,4)]:
        src.append(compare(data,k))
    alt=compare(binrows[(~binrows.unresolved)&(binrows.series.str.startswith('Shin-'))].copy(),2)
    a=pd.concat([x for x,y in src],ignore_index=True)
    h=pd.concat([y for x,y in src],ignore_index=True)
    a.to_csv(dest/'pooled.csv',index=False)
    h.to_csv(log/'held.csv',index=False)
    cols=['target','flag','axis','sign','cross','selected','full']
    r=h.groupby('series')[cols].mean()
    r['after_flag']=r.full-r.flag
    r['after_axis']=r.full-r.axis
    r.to_csv(dest/'held.csv')
    d=h.dropna(subset=['chosen'])
    votes=pd.crosstab(d.series,d.chosen)
    votes['people']=d.groupby('series').size()
    for name in ['flag','axis','sign','cross','selected']:
        votes[name+'_over_target']=d[name].gt(d.target).groupby(d.series).sum()
    votes.to_csv(dest/'selection.csv')
    z=alt[0];z['held_full']=alt[1].full.mean()
    z.to_csv(dest/'omit_cut.csv',index=False)
    print(a[a.classes==4][['series','people','attempts','silent','target','flag','axis','sign','cross','full']].round(5).to_string(index=False))
    print(r.round(5).to_string())

def main(root,prior,log,dest,workers):
    for p in [log,dest]:p.mkdir(exist_ok=True,parents=True)
    s=pd.read_csv(prior/'terminal.csv.gz')
    jobs=[(root,ds,p) for ds,n in [('Stieger',62),('Forenzo',25)] for p in range(1,n+1)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        t=pd.concat(pool.map(four,jobs),ignore_index=True)
    assert not t.duplicated(['series','person','run','position']).any()
    t.to_csv(log/'four.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    evaluate(s,t,log,dest)
if __name__=='__main__':main(*map(Path,sys.argv[1:5]),int(sys.argv[5]))
