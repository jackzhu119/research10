"""S270. Verify original bytes; align digital and recorded target traces without condition labels."""
import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from kinematic_design import verify_source,header,AUX
SIGNS=np.array([[0,1],[1,0],[0,-1],[-1,0]],dtype=int)
def read(base,pid,jobs=None):
    a=verify_source(base)
    key=f'Kinematic-{pid:03}'
    row=a[a.dataset==key].iloc[0]
    src=base/'ms'/key/row.file
    if jobs:
        code=f'Kinematic-Raw-{pid:02}'
        path=jobs/code
        q=json.loads(path.with_suffix('.json').read_text())
        v=json.loads(path.with_suffix('.reassembled').read_text())
        assert v['mode']=='verifyall' and v['split']==1 and v['originals']==1 and v['bytes']==row.bytes
        assert len(q['groups'])==v['verified_volumes']
        assert all(len(u)==1 and 'sha256:'+u[0]['sha256']==row.identity for u in q['groups'])
    with src.open('rb')as f:
        if 'sha256:'+hashlib.file_digest(f,'sha256').hexdigest()!=row.identity:raise IOError('source digest')
    h=header(base,pid,['chanlocs','nbchan','srate','pnts','data','event'])
    labels=[q['labels']for q in h['chanlocs']]
    assert (h['nbchan'],h['srate'],h['data'])==(71,500,src.name)
    assert labels[64:]==AUX and labels[:4]==['EOGL1','EOGL2','EOGL3','EOGR1']
    assert labels[4:9]==['AF7','AF3','AFz','AF4','AF8']
    x=np.memmap(src,'<f4','r').reshape(h['pnts'],71)
    bounds=np.array([0]+[int(v['latency']-.5)for v in h['event']if v['type']=='boundary']+[len(x)])
    assert len(bounds)==11
    return x,labels,bounds

def axis(v):
    """Columns x,y. A tie, zero or nonfinite receives code zero."""
    val=v@SIGNS.T
    j=np.argmax(val,axis=-1)
    ok=((val==np.max(val,axis=-1,keepdims=True)).sum(-1)==1)&np.isfinite(val).all(-1)
    return np.where(ok,j+1,0)

def strokes(v):
    """Exact departures and arrivals of a recorded position, no duration/emission cutoffs."""
    if v.ndim!=2 or v.shape[1]!=2 or not np.isfinite(v).all():raise ValueError('invalid target data')
    grid=np.isin(v,[-350,-175,0,175,350]).all(1)&((v!=0).sum(1)<=1)
    moving=np.any(v[1:]!=v[:-1],axis=1)
    l=np.flatnonzero(moving & ~np.r_[False,moving[:-1]] & grid[:-1])
    r=np.flatnonzero(moving & ~np.r_[moving[1:],False] & grid[1:])+1
    # If there is no terminal or initial grid point, do not invent one.
    j=np.searchsorted(r,l,side='right')
    ok=j<len(r)
    a=l[ok];z=r[j[ok]]
    if len(a)>1 and np.any(z[:-1]>a[1:]):raise ValueError('overlapping strokes')
    keep=np.any(v[a]!=v[z],axis=1)
    return a[keep]+1,z[keep],dict(changes=int(np.sum(moving&~np.r_[False,moving[:-1]])),
          unmatched_starts=int(np.sum(~ok)),unmatched_ends=len(r)-len(z),zero_moves=int((~keep).sum()))

def ordered(short,long):
    """Ordered injection of a shorter series into a longer one, minimum L1 cost.

    Each path has r extra observations of the long series. Index j records
    how many were skipped by the time the i-th observation is matched.
    The transition is a prefix minimum over the previous skipped count.
    """
    n=len(short);m=len(long);r=m-n
    if r<0:raise ValueError
    if not n:return np.array([],dtype=int),0,False
    if not r:return np.arange(n),int(np.abs(short-long).sum()),False
    idx=np.arange(r+1)
    costs=np.abs(long[idx]-short[0])
    ways=np.ones(r+1,int)
    parents=[]
    for i in range(1,n):
        best=np.minimum.accumulate(costs)
        k=np.where(np.r_[True,np.diff(best)<0],idx,0)
        anc=np.maximum.accumulate(k)
        parents.append(anc)
        s=np.cumsum(np.where(costs==best,ways,0))
        ways=np.minimum(2,s-np.r_[0,s][anc])
        costs=best+np.abs(long[i+idx]-short[i])
    j=int(np.argmin(costs))
    tie=ways[costs==costs[j]].sum()>1
    path=np.zeros(n,dtype=int);path[-1]=j
    for i in range(n-1,0,-1):path[i-1]=parents[i-1][path[i]]
    return np.arange(n)+path,int(costs[j]),bool(tie)
def pair(cues,stamps):
    if len(cues)<=len(stamps):
        p,c,t=ordered(cues,stamps);return np.arange(len(cues)),p,c,t
    p,c,t=ordered(stamps,cues);return p,np.arange(len(stamps)),c,t

def assignment(t,v,bounds):
    n=len(t)
    left=np.full(n,-1,int);right=left.copy();meta=[]
    for block,(start,end)in enumerate(zip(bounds[:-1],bounds[1:])):
        ix=np.flatnonzero(t.block.to_numpy()==block)
        l,r,q=strokes(v[start:end]);l+=start;r+=start
        u=t.iloc[ix];g,h,c,tie=pair((u.cue+u.stop).to_numpy(),l+r)
        left[ix[g]]=l[h];right[ix[g]]=r[h]
        meta.append(dict(block=block,events=len(ix),strokes=len(r),matched=len(g),timing_cost_2x=c,
                         ambiguous=tie,**q))
    return left,right,pd.DataFrame(meta)

def clips(x,at,left,right,lo,hi,*,width=None):
    ok=(at+lo>=left)&(at+hi<=right)&(at>=0)
    n=len(at)
    if width is None:shape=(n,x.shape[1])
    else:
        if (hi-lo)%width:raise ValueError
        shape=(n,(hi-lo)//width,x.shape[1])
    a=np.full(shape,np.nan,dtype=np.float32 if width else float)
    take=np.flatnonzero(ok)
    for i in range(0,len(take),32):
        j=take[i:i+32]
        h=x[at[j,None]+np.arange(lo,hi)]
        if width is None:a[j]=h.mean(1,dtype=float)
        else:a[j]=h.reshape(len(j),-1,width,x.shape[1]).mean(2,dtype=float)
    return a

def extract(x,t,bounds):
    v=np.ascontiguousarray(x[:,69:]);V=x[:,68]
    idx=t.block.to_numpy();lo=bounds[idx];hi=bounds[idx+1]
    e=t.cue.to_numpy();s=t.stop.to_numpy();m=t.end.to_numpy()
    l,r,meta=assignment(t,v,bounds)
    g=l!=-1
    features={}
    for key,start,stop in [('event',e,s),('target',l,r),('earlier',np.minimum(e,l),r)]:
        for name,i,j in [('early',-375,-250),('late',-175,-50),('base',-125,0)]:
            features[key+'_'+name]=clips(x,start,lo,hi,i,j)
        features[key+'_stop']=clips(x,stop,lo,hi,-125,0)
    features['hand_end']=clips(x,m,lo,hi,-125,0)
    features['event_trace']=clips(x,e,lo,hi,-500,1750,width=25)
    features['target_trace']=clips(x,l,lo,hi,-500,1750,width=25)
    a=features['event_base'];z=features['event_stop'];h=features['hand_end']
    p=t[['person','block','scheduled','run','slot','inward','cue','stop','end','dir','far','feedback','timeout']].copy()
    p['departure']=l;p['arrival']=r;p['matched']=g
    p['lag']=np.where(g,l-e,np.nan);p['stop_lag']=np.where(g,r-s,np.nan)
    p['trace_length']=np.where(g,r-l,np.nan)
    p['end_shifted']=np.where(g,m+np.rint(((l-e)+(r-s))/2).astype(int),-1)
    features['hand_end_shifted']=clips(x,p.end_shifted.to_numpy(),lo,hi,-125,0)
    U=np.where(g[:,None],v[np.maximum(0,l-1)],np.nan);W=np.where(g[:,None],v[np.maximum(0,r)],np.nan)
    intended=np.where(t.inward.to_numpy()[:,None]==1,-U,W)
    p['axis_expected']=axis(intended)
    p['distance_grid']=np.max(np.abs(intended),axis=1)
    p['noncenter']=np.any(np.where(t.inward.to_numpy()[:,None]==1,W,U)!=0,axis=1)&g
    p['nominal_target']=axis(z[:,69:]-a[:,69:])
    p['cam_axis']=axis(h[:,64:66]-a[:,64:66])
    p['cam_shifted']=axis(features['hand_end_shifted'][:,64:66]-features['target_base'][:,64:66])
    p['change_axis']=axis(W-U)
    p['valid']=np.array([np.all(V[i-125:j]==1)for i,j in zip(e,m)])
    p['centered_pre']=np.array([np.all(v[i-375:i-50]==0)for i in e])
    p['constant_pre']=np.array([np.all(v[i-375:i-50]==v[i-375])for i in e])
    p['cue_early']=g&(l<e-50)
    p['joint_guard']=(np.minimum(e,l)-500>=lo)&(np.maximum(e,l)+500<=hi)&g
    p['from_x'],p['from_y']=U.T;p['to_x'],p['to_y']=W.T
    return p,features,meta

def main(base,pid,jobs=None):
    d=base/'s270';d.mkdir(exist_ok=True)
    x,labels,bounds=read(base,pid,jobs)
    t=pd.read_csv(base/'s268/legs.csv')
    t=t[t.person==pid].reset_index(drop=True)
    stem=f'p{pid:03}'
    p,f,q=extract(x,t,bounds)
    qc=pd.DataFrame(dict(person=pid,name=labels,missing=(~np.isfinite(x)).sum(0),samples=len(x),
         min=np.nanmin(x,axis=0),max=np.nanmax(x,axis=0)))
    p.to_csv(d/(stem+'.csv'),index=False);q.to_csv(d/(stem+'_clock.csv'),index=False)
    qc.to_csv(d/(stem+'_channels.csv'),index=False)
    k=d/(stem+'.npz')
    np.savez_compressed(k,labels=labels,bounds=bounds,**f)
    with np.load(k)as z:
        for key in f:np.testing.assert_array_equal(f[key],z[key])
    # Preserve exact external state and a 20 Hz raw mean trace for independent checks.
    # Native EEG is retained at source rate on private Drive.
    o=base/'s270state';o.mkdir(exist_ok=True)
    whole=x[:len(x)//25*25].reshape(-1,25,71).mean(1,dtype=float).astype('<f4')
    k=o/(stem+'.npz')
    np.savez_compressed(k,external=x[:,64:],pooled=whole,bounds=bounds)
    with np.load(k)as z:
        np.testing.assert_array_equal(z['external'],x[:,64:])
        np.testing.assert_array_equal(z['pooled'],whole)
    print(pid,'samples',len(x),'verified windows',len(p),'clock entries',q.matched.sum(),'missing',qc.missing.sum(),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3])if len(sys.argv)>3 else None)
