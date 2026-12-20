"""S16. Fixed event-relative readouts. Never infer a cue clock from labels."""
import sys,json,hashlib
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from stats_common import describe,holm
EPOCH=['earliest','middle','latest','change']
# The resampling filter has support +-40 original samples. Keep an interior only.
def powers(a):
    starts=a['latency']-1
    assert np.all(starts%40==0)
    assert np.all(np.diff(starts)-a['duration'][:-1]==4000)
    assert a['n_samples']-starts[-1]-a['duration'][-1]==1000
    offsets=np.arange(-3000,0,1000)+40
    idx=(starts[:,None,None]+offsets[None,:,None])//4+np.arange(230)
    assert np.all((idx[:,:,0]*4-40)==starts[:,None]+offsets-40)
    assert np.all(idx[:,:,-1]*4+40<starts[:,None]+offsets-40+1000)
    assert idx.min()>=0 and idx.max()<a['lap'].shape[1] and a['fs']==250
    raw=np.asarray(a['lap'],float)[:,idx].transpose(1,2,0,3)
    ts=np.arange(230)[:,None]
    kernel=np.hanning(230)[:,None]*np.exp(-2j*np.pi*ts*np.arange(11,14)/250)
    val=np.log(np.sum(np.abs((raw-raw.mean(3,keepdims=True))@kernel)**2,axis=3))
    assert np.isfinite(val).all()
    return np.concatenate([val,(val[:,2]-val[:,0])[:,None,:]],axis=1)
def readouts(z,axis,role):
    c3,c4,p3,p4,pz,poz,fp,f=np.moveaxis(z,2,0)
    mi,osa=(c4-c3,p3-p4) if axis=='x' else (-c3-c4,-pz-poz)
    return np.stack([mi,osa,fp,f] if role=='MI' else [osa,mi,fp,f],axis=2)
def gather(root):
    native=pd.read_csv(Path(__file__).resolve().parents[1]/'results/S12/source.csv')
    task_by_name={Path(r.source).stem:r.native_task for r in native.itertuples()}
    rows=[]
    for path in sorted(root.glob('P*/*.npz')):
        with np.load(path) as a:
            t=a['task'].item();p=a['person'].item();v=a['session'].item()
            if t=='MIOSA':continue
            scope='swap' if t in ['MIOSA1','MIOSA2'] else t
            if scope=='swap' and (p,v) in ((9,2),(20,3)):continue
            assert t==task_by_name[path.stem]
            if 'native_task' in a:assert t==a['native_task'].item()
            assert hashlib.sha256(path.read_bytes()).hexdigest()==json.loads(path.with_suffix('.json').read_text())['cache_sha256']
            z=powers(a)
            y=a['Y'];u=a['U']
            for axis,plus,minus in [('x',1,2),('y',3,4)]:
                role=t if scope!='swap' else ('MI' if (axis=='x')==(t=='MIOSA1') else 'OSA')
                score=readouts(z,axis,role)
                requested=np.isin(y,[plus,minus])
                off=(u==plus).astype(int)-(u==minus).astype(int)
                target=(y==plus).astype(int)-(y==minus).astype(int)
                assert (np.abs(target)==requested).all()
                for metric,ok,value in [
                    ('off',~requested,off),('goal',requested,target),
                    ('history',np.r_[False,(~requested[1:])&(~requested[:-1])],np.r_[0,off[:-1]])]:
                    ii,jj=np.triu_indices(len(y),1)
                    keep=ok[ii]&ok[jj]&(value[ii]!=value[jj])
                    if metric!='goal':keep &= y[ii]==y[jj]
                    if metric=='history':keep &= y[ii-1]==y[jj-1]
                    i,j=ii[keep],jj[keep]
                    if not len(i):continue
                    s=50*np.sign((score[i]-score[j])*(value[i]-value[j])[:,None,None])
                    assert s.shape==(len(i),4,4)
                    for label,res in zip(EPOCH,s.sum(0)):
                        rows.append((scope,metric,p,t,v,role,axis,label,len(i),*res))
    return pd.DataFrame(rows,columns=['scope','metric','person','task','visit','role','axis','phase','n','assigned','exchanged','front1','front2'])
def contrast(a):
    k=['assigned','exchanged','front1','front2']
    p=a.groupby('person')[k+['n']].sum()
    t=p[k].div(p.n,axis=0)
    t['advantage']=t.assigned-t.exchanged
    return t
def analysis(root,dest):
    a=gather(root)
    out=[];supp=[]
    for (scope,metric),m in a.groupby(['scope','metric']):
        for label,sub in [('all',m)]+[(k+'='+v,h) for k in ('axis','role','task') for v,h in m.groupby(k) if m[k].nunique()>1]:
            allphase={}
            for phase,h in sub.groupby('phase'):
                x=contrast(h)
                allphase[phase]=x
                if phase=='earliest':
                    supp.append(dict(scope=scope,metric=metric,subset=label,people=len(x),comparisons=h.n.sum()))
                for key in x:
                    pri=scope=='swap' and label=='all' and phase=='earliest' and key=='advantage'
                    out.append(dict(scope=scope,metric=metric,subset=label,phase=phase,measure=key,primary=pri,**describe(x[key])))
            delta=allphase['latest']-allphase['earliest']
            for k in ['assigned','exchanged','advantage']:
                sel=scope=='swap' and label=='all' and k=='advantage' and metric in ('off','goal')
                out.append(dict(scope=scope,metric=metric,subset=label,phase='latest_minus_earliest',measure=k,primary=sel,**describe(delta[k])))
        if scope=='swap':
            for phase,sub in m.groupby('phase'):
                d=pd.concat({(axis,role):contrast(h).advantage for (axis,role),h in sub.groupby(['axis','role'])},axis=1).dropna()
                b=(d.x.MI+d.y.MI-d.x.OSA-d.y.OSA)/2
                if len(b)>1:
                    out.append(dict(scope=scope,metric=metric,subset='MI_minus_OSA_equal_axes',phase=phase,measure='advantage',
                                    primary=metric=='off' and phase=='latest',**describe(b)))
    dest.mkdir(parents=True,exist_ok=True)
    support=pd.DataFrame(supp)
    check=support[(support.subset=='all')&(support.scope=='swap')].set_index('metric')
    assert check.loc['off','comparisons']==13175 and check.loc['history','comparisons']==1169
    support.to_csv(dest/'counts.csv',index=False)
    res=pd.DataFrame(out)
    assert res.primary.sum()==6
    res.loc[res.primary,'holm']=holm(res.loc[res.primary,'p'])
    res.to_csv(dest/'estimates.csv',index=False)
    print(res.loc[res.primary,['metric','subset','phase','n','estimate','lo','hi','positive','holm']].round(5).to_string(index=False))
    s=res[(res.scope=='swap')&(res.subset=='all')&res.measure.isin(['assigned','exchanged','advantage','front1','front2'])]
    print(s.pivot(index=['metric','phase'],columns='measure',values='estimate').round(2).to_string())
if __name__=='__main__':analysis(Path(sys.argv[1]),Path(sys.argv[2]))
