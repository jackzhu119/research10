"""S32. Reproduce the unavailable 120 ms and compare physical increments."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from identify import stieger,forenzo,ROOT
from external_eval import blocks,Stream,blind_fit,supervised,vote
from terminal_order import MODELS
from stats_common import describe

def trials(base,dataset):
    if dataset in ('Kim','Wang'):
        for tags,runs in blocks(base,dataset,ROOT/'results/S31/source'):
            if dataset=='Wang' and tags['axis']!='2D':continue
            z=None
            if dataset=='Wang':
                z=[]
                for r,run in enumerate(runs,1):
                    r+=3*(int(tags['period'])-1)
                    path=base/'wang'/('S%03d_sess%02d_run%02d.npz'%(tags['person'],tags['visit'],r))
                    with np.load(path) as q:
                        t=q['xy'];cmd=q['command']
                    t=t[-len(run):]
                    np.testing.assert_array_equal([w['y'] for w in run],cmd[-len(run):])
                    z.append([np.vstack([np.zeros(2),a[:w['n']-1]]) for w,a in zip(run,t)])
            yield tags,runs,z
    else:
        s=stieger(base,range(1,5),True) if dataset=='Stieger' else forenzo(base,ROOT/'results/S27/source.csv')
        for tag,x,y,e,start,ncal,maps in s:
            if tag['task']!='MI':continue
            p=tag['person'];v=tag['visit'];blk=tag['block']
            z=None
            if dataset=='Stieger':
                path=f'V{v:02d}/S{p:02d}.npz'
                with np.load(base/'knots'/path) as q:
                    k=q['keys']
                    ix=np.split(np.flatnonzero(k[:,1]==3),2)[blk-1]
                    pos=(q['points'][ix]-.5)*4095
                    np.testing.assert_array_equal(k[ix,4],y)
                z=[a[:len(t)] for a,t in zip(pos,x)]
                z=[z[:start],z[start:start+ncal],z[start+ncal:]]
            # The inputs are the projected 42-candidate design. Keep all six original mappings.
            t=[dict(raw=a,y=int(c),u=int(u),n=len(a),first=1) for a,c,u in zip(x,y,e)]
            tag.update(dataset=dataset,axis='2D')
            yield tag,[t[:start],t[start:start+ncal],t[start+ncal:]],z

def materialize(runs,axis,first):
    state=Stream(axis)
    steps=[]
    for j,r in enumerate(runs):
        now=[]
        for w in r:
            q=w['raw'] if 'raw' in w else state.raw(w['amp'])
            assert first>=w['first']
            q=q[first-w['first']:]
            if j:
                now.append(state.step(q))
            state.observe(w['y'],q)
        if j:steps.append(now)
    cal,held=steps
    d=np.stack([v.sum(0) for v in cal])
    ok=np.array(list(map(len,cal)))>0
    n=np.array([w['n'] for w in runs[1]])
    u=np.array([w['u'] for w in runs[1]])
    weights,scales,_=blind_fit(axis,d,n,ok)
    weights.update(supervised(d,n,ok,u))
    return cal,held,weights,scales

def labels(runs,axis,first):
    cal,held,weights,_=materialize(runs,axis,first)
    u=np.array([w['u'] for w in runs[-1]])
    votes=np.array([vote(a.sum(0)) if len(a) else np.full((a.shape[1],a.shape[2]*2),1/(a.shape[2]*2)) for a in held])
    chosen=votes[np.arange(len(votes)),:,u-1]
    scores={k:100*(chosen[u>0].sum(0)@w) for k,w in weights.items()}
    reference=0 if axis!='UD' else 4
    count=7 if axis=='2D' else 4
    scores['mi_map']=100*weights['hidden'][count*reference:count*(reference+1)].sum()*sum(u>0)
    return scores,sum(u>0),len(held)

def correlation(rows,tag,runs,z):
    p=tag['person'];dataset=tag['dataset']
    accum=np.zeros((2,2,3,5))
    for r,paths in zip(runs,z):
        for event,path in zip(r,paths):
            n=event['n']
            assert len(path)==n
            if n<6:continue
            comp=event['raw'][:,0] if 'raw' in event else Stream('2D').raw(event['amp'])[:,0]
            signal=comp[4-event['first']:-1]
            change=np.diff(path,axis=0)[3:]
            assert signal.shape==change.shape==(n-4,2)
            for j in range(2):
                valid=np.isfinite(change[:,j])
                for w,f in enumerate([valid,valid&(np.arange(4,n)<=25)]):
                    if np.sum(f)<2:continue
                    y=change[f,j];y=y-y.mean()
                    for a,x in enumerate([signal[f,j],signal[f,j][::-1],signal[f,1-j]]):
                        x=x-x.mean()
                        accum[j,w,a]+=[x@y,x@x,y@y,len(x),1]
    for (i,w,a),z0 in np.ndenumerate(accum[...,0]):
        num,xx,yy,updates,count=accum[i,w,a]
        rows.append(dict(dataset=dataset,person=p,axis='xy'[i],window=['all','first_second'][w],method=['aligned','reverse','other'][a],
                      numerator=num,x2=xx,y2=yy,updates=int(updates),count=int(count)))

def privileged(runs,z,tag):
    # Diagnostic only. Give the true first 120 ms displacement to a clipped
    # reconstruction. The run 2 median of observed preterminal radii supplies
    # the unit conversion, including no held-run radius or endpoint label.
    cal,held,weights,scales=materialize(runs,'2D',4)
    n=np.array([w['n'] for w in runs[1]])
    q=np.array([np.max(abs(a[-1])) for a in z[1]])
    r=np.nanmedian(q[(n<151)&(n>4)])
    assert r>0
    a=[]
    for w,path,v in zip(runs[2],z[2],held):
        if w['u']<=0 or w['n']<4 or not np.isfinite(path[3]).all():continue
        late=v.sum(0)/scales[:,None]
        known=late+path[3]/r
        for model in ['H','own','P','hidden','known']:
            b=weights[model]
            f=vote(known)[:,w['u']-1]@b
            g=vote(late)[:,w['u']-1]@b
            a.append(dict(dataset=tag['dataset'],person=tag['person'],model=model,clipped=g*100,
                         supplied=f*100,change=(f-g)*100))
    return a

def run(base,dest):
    logs=[];corr=[];diag=[]
    for dataset in ['Kim','Stieger','Forenzo','Wang']:
        for tag,runs,z in trials(base,dataset):
            axis=tag['axis']
            for first in ([4] if dataset=='Wang' else [1,4]):
                scores,n,total=labels(runs,axis,first)
                for k,value in scores.items():
                    logs.append(dict(dataset=dataset,axis=axis,person=tag['person'],start=first,model=k,score=value,n=n,total=total))
            if z is not None:
                correlation(corr,tag,runs,z)
                diag.extend(privileged(runs,z,tag))
        print(dataset,flush=True)
    dest.mkdir(exist_ok=True,parents=True)
    x=pd.DataFrame(logs).groupby(['dataset','axis','model','start','person'])[['score','n','total']].sum()
    x['accuracy']=x.score/x.n
    result=[]
    for (dataset,axis,model),z in x.reset_index().groupby(['dataset','axis','model']):
        u=z.pivot(index='person',columns='start',values='accuracy')
        row=dict(dataset=dataset,axis=axis,model=model,people=len(u),clipped=u[4].mean(),
                 reached=int(z[z.start==4].n.sum()),total=int(z[z.start==4].total.sum()))
        if 1 in u:row.update(full=u[1].mean(),**describe(u[4]-u[1]))
        result.append(row)
    a=pd.DataFrame(result)
    a.to_csv(dest/'deletion.csv',index=False)
    print(a[a.model.isin(['hidden','known','H','P','own','mi_map'])].pivot(index=['dataset','axis'],columns='model',values='clipped').round(3).to_string())
    b=pd.DataFrame(corr).groupby(['dataset','axis','method','window','person'])[['numerator','x2','y2','updates','count']].sum()
    b['r']=b.numerator/np.sqrt(b.x2*b.y2)
    values=[]
    for (dataset,axis,method,window),q in b.reset_index().groupby(['dataset','axis','method','window']):
        values.append(dict(dataset=dataset,axis=axis,method=method,window=window,updates=q.updates.sum(),trials=q['count'].sum(),**describe(q.r)))
    d=pd.DataFrame(values)
    d.to_csv(dest/'instantaneous.csv',index=False)
    print(d.pivot(index=['dataset','axis','window'],columns='method',values='estimate').round(3).to_string())
    d=pd.DataFrame(diag)
    q=[]
    for (dataset,model),u in d.groupby(['dataset','model']):
        z=u.groupby('person')[['clipped','supplied','change']].mean()
        q.append(dict(dataset=dataset,model=model,events=len(u),clipped=z.clipped.mean(),supplied=z.supplied.mean(),**describe(z.change)))
    a=pd.DataFrame(q)
    a.to_csv(dest/'privileged.csv',index=False)
    print(a[['dataset','model','events','clipped','supplied','estimate','lo','hi']].round(3).to_string(index=False))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
