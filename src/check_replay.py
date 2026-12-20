"""Independent vectorized reference clocks. No optimization or fitted parameters."""
import json,sys
from pathlib import Path
import pandas as pd
import numpy as np
from null_projection import split
from stieger_eeg import digest

def prefix_moments(raw,ends,assign,code,history):
    # At a cut between trials, the first excluded sample has index ends.
    mask=np.ones(len(raw),bool) if code is None else assign==code
    cut=np.r_[0,mask.cumsum()][ends]
    length=np.minimum(cut,history)
    assert (length>0).all()
    a=raw[mask]
    total=np.vstack([np.zeros((1,2*a.shape[1])),np.c_[a,a*a].cumsum(0)])
    return (total[cut]-total[cut-length])/length[:,None]

def batch(xs,y,start):
    dim=xs[0].shape[1]
    n=np.array([len(x) for x in xs])
    raw=np.concatenate(xs)
    cuts=np.r_[0,n.cumsum()][start:-1]
    assign=np.repeat(y,n)
    refs=np.stack([prefix_moments(raw,cuts,assign,j,750) for j in range(1,dim*2+1)])
    pooled=prefix_moments(raw,cuts,assign,None,1500)
    h=refs[:2].mean(0)
    result={'H':h,'P':pooled,'frozen_H':np.broadcast_to(h[0],h.shape),'frozen_P':np.broadcast_to(pooled[0],pooled.shape)}
    if dim==2:
        v=refs[2:].mean(0)
        result.update(V=v,F=refs.mean(0),own=np.where(np.array([True,False,True,False])[None,:],h,v))
    return result

def decisions(xs,y,start):
    result=batch(xs,y,start)
    x=xs[start:]
    for h,n in [('end',None),('1000',25)]:
        valid=np.array([True if n is None else len(a)>n for a in x])
        avg=np.stack([s[:n].sum(axis=0)/len(s[:n]) for s in x])
        for label,m in result.items():
            a,b=np.hsplit(m,2)
            dist=(avg-a)/np.sqrt(b-a*a)
            values=np.stack([dist,-dist],axis=-1).reshape(len(dist),-1)
            top=values==values.max(axis=1,keepdims=True)
            assert np.all(top.sum(1)==1)
            yield label,h,np.flatnonzero(valid)+start,(top.argmax(1)+1)[valid]

def boundary(root,dest):
    rows=[]
    for f in sorted((root/'central').glob('V??/S*-audit.json')):
        v=int(f.parent.name[1:])
        if not 5<=v<=11:continue
        q=json.loads(f.read_text())
        assert q['aux_sha256']==digest(f.with_suffix('.npz'))
        assert q['scalp_channels']==62 and q['version']==2
        check=json.loads(Path(str(f).replace('-audit.json','.json')).read_text())
        assert q['sha256_original']==check['sha256_original']
        rows.append(dict(visit=v,**q))
    a=pd.DataFrame(rows)
    assert len(a)==350 and a.sha256_original.nunique()==350
    x=a.groupby('visit').agg(files=('name','size'),within=('within','sum'),within_equal=('within_equal','sum'),
        cross=('across','sum'),cross_available=('across_supported_1000','sum'),cross_equal_1000=('across_equal_1000','sum'),
        unexpected_tail=('unexpected_tail','sum'),overlap_values=('overlap_values','sum'),max_abs_logpower_error=('max_abs_logpower_error','max'))
    assert x.within.sum()==x.within_equal.sum()==151200 and x.cross.sum()==5950 and x.cross_equal_1000.sum()==x.unexpected_tail.sum()==0
    x.to_csv(dest/'boundary.csv')
    print('within',int(x.within.sum()),'across',int(x.cross.sum()),'equal across',int(x.cross_equal_1000.sum()))

def check(s,dest):
    a=pd.concat(s,ignore_index=True)
    rows=[]
    for (axis,task,model,h),b in a.groupby(['axis','task','model','horizon']):
        hit=b.command==b.edge
        dwell=b.edge==0
        wrong=~hit&~dwell
        for m,mask,is_goal in [('reached',~dwell,False),('goal',pd.Series(True,index=b.index),True),
                               ('on_errors',wrong,False),('goal_on_errors',wrong,True),('on_hits',hit,False)]:
            truth=b.command if is_goal else b.edge
            match=(b.choice==truth)[mask]
            x=100*match.groupby(b.person[mask]).mean()
            if len(x)<2:continue
            tag=dict(axis=axis,task=task,model=model,horizon=h,metric=m)
            rows.append(dict(**tag,n=len(x),events=len(match),correct=int(match.sum()),mean=x.mean()))
    got=pd.DataFrame(rows)
    baseline=pd.read_csv(dest/'scores.csv')
    same=['axis','task','model','horizon','metric','n']
    before=baseline[(baseline.subset=='all')&(baseline.metric!='macro')][same+['mean']]
    z=before.merge(got,on=same,validate='1:1')
    assert len(z)==len(before)==len(got)
    np.testing.assert_allclose(z.mean_x,z.mean_y,atol=1e-10,rtol=0)
    got.to_csv(dest/'independent.csv',index=False)
    print('independent estimates',len(z),'max error',abs(z.mean_x-z.mean_y).max())

def stieger(root,dest):
    s=[]
    for v in (10,11):
        for p in split()[1]:
            path=f'V{v:02d}/S{p:02d}.npz'
            with np.load(root/'spectral'/path) as a,np.load(root/'central'/path) as b:
                k=b['keys']
                np.testing.assert_array_equal(k,a['keys'])
                amp=np.sqrt(a['power'][:,1-int(a['first']):])
            raw=amp@np.array([[-1.,-1.],[1.,-1.]])
            for task,axis in enumerate(('LR','UD','2D'),1):
                for ids in np.split(np.where(k[:,1]==task)[0],2):
                    assert len(ids)==75
                    y=k[ids,4].copy();u=k[ids,5].copy()
                    x=[raw[j,:int(k[j,6]/40)] for j in ids]
                    if task!=3:
                        if task==2:
                            y-=2;u[u!=0]-=2
                        x=[z[:,task-1:task] for z in x]
                    for m,h,ix,z in decisions(x,y,25):
                        s.append(pd.DataFrame(dict(person=p,axis=axis,task='MI',model=m,horizon=h,command=y[ix],edge=u[ix],choice=z)))
    check(s,dest)
    boundary(root,dest)
if __name__=='__main__':stieger(Path(sys.argv[1]),Path(sys.argv[2]))
