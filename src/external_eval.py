"""S31. Cross-release reconstruction. No outcome or current cue in blind inference."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from public_files import ROOT
from stieger_eeg import digest
from terminal_order import MODELS,weights,choices
from transport_replay import MAPS
from stats_common import describe,holm

PROJECTIONS={'MI_X':MAPS['MI'][0],'OSA_X':MAPS['OSA'][0],'literal_X':MAPS['MIOSA'][0],'sum_X':MAPS['sum'][0],
       'MI_Y':MAPS['MI'][1],'OSA_Y':MAPS['OSA'][1],'sum_Y':MAPS['sum'][1]}
ONE=('H','P','frozen_H','frozen_P')
def roster(axis):
    return (tuple(MAPS),MODELS,'MI') if axis=='2D' else (tuple(PROJECTIONS),ONE,'MI_X' if axis=='LR' else 'MI_Y')

def packets(path):
    r=json.loads(path.with_suffix('.json').read_text())
    assert digest(path)==r['derived']
    with np.load(path) as f:
        assert f['sensors'].tolist()==['C3','C4','P3','P4','PZ','POZ']
        first=int(f['first'])
        assert first in (-96,4)
        start=max(first,1)
        amp=np.sqrt(f['power'][:,start-first:])
        n=f['duration']//40
        assert np.array_equal(n*40,f['duration']) and len(n)==len(amp)
        eeg=[a[:max(0,k-start+1)] for a,k in zip(amp,n)]
        assert all(np.isfinite(e).all() for e in eeg)
        y=f['command'];u=f['edge']
        hit=(u==y).astype(int) if first<0 else f['hit']
        return [dict(amp=x,n=int(count),y=int(cmd),u=int(edge),hit=int(ok),first=start) for x,count,cmd,edge,ok in zip(eeg,n,y,u,hit,strict=True)]

def blocks(base,dataset,ledger):
    if dataset=='Kim':
        a=pd.read_csv(ledger/'kim.csv')
        assert len(a)==71 and a.allowed.sum()==70
        for g in a[a.allowed].itertuples():
            path=base/'kim'/Path(g.source).with_suffix('.npz')
            assert g.complete==1
            data=packets(path)
            with np.load(path) as q:
                for i in range(4):
                    ix=np.arange(i*75,(i+1)*75)
                    phase=['pre','post'][i//2];axis=['LR','UD'][i%2]
                    assert np.all(q['phase'][ix]==phase) and np.all(q['axis'][ix]==axis)
                    np.testing.assert_array_equal(q['run'][ix],np.repeat(np.arange(1,4)+3*(i%2),25))
                    np.testing.assert_array_equal(q['slot'][ix],np.tile(np.arange(1,26),3))
                    runs=[[data[j] for j in ids] for ids in np.split(ix,3)]
                    yield dict(dataset=dataset,axis=axis,person=g.person,visit=g.visit,period=phase,regular=True),runs
    else:
        a=pd.read_csv(ledger/'wang.csv')
        assert len(a)==392
        g=a[a.use=='candidate']
        for (p,v,axis),d in g.groupby(['person','visit','axis']):
            assert d.sort_values('run').run.tolist()==list(range(1,7))
            for section in (0,1):
                group=d.sort_values('run').iloc[3*section:3*(section+1)]
                runs=[]
                for row in group.itertuples():
                    assert int(row.gaps)==0
                    expected='R'+str((v-1)*6+row.run)+('UD' if axis=='UD' else '')
                    assert row.original==expected
                    run=packets(base/'wang'/(Path(row.source).stem+'.npz'))
                    assert len(run)==row.n
                    runs.append(run)
                clean=(p,v,axis,section)!=(2,4,'2D',0)
                if not clean:
                    assert runs[0][0]['n']==165
                    runs[0]=runs[0][1:]
                assert all(0<event['n']<=151 for run in runs for event in run)
                yield dict(dataset=dataset,axis=axis,person=p,visit=v,period=str(section+1),regular=clean),runs

def full_contrasts(axis):
    if axis=='2D':return np.array(list(MAPS.values()),float)
    return np.array(list(PROJECTIONS.values()),float)[:,None,:]

class Stream:
    """Shared raw moments, returned in mapping-major order for either dimensionality."""
    def __init__(self,axis):
        self.mat=full_contrasts(axis)
        self.dim=self.mat.shape[1]
        self.mem=[np.empty((0,len(self.mat),self.dim)) for _ in range(2*self.dim)]
        self.pooled=self.mem[0]
        self.initial=None
    def raw(self,amp):
        return np.einsum('tc,mdc->tmd',amp,self.mat)
    def observe(self,command,x):
        j=command-1
        assert 0<=j<len(self.mem)
        self.mem[j]=np.concatenate([self.mem[j],x])[-750:].copy()
        self.pooled=np.concatenate([self.pooled,x])[-1500:].copy()
    def moments(self):
        def stat(x):
            assert len(x)>0
            return np.stack([x.mean(0),(x**2).mean(0)],axis=-1)
        r=np.stack([stat(x) for x in self.mem])
        h=r[:2].mean(0);p=stat(self.pooled)
        if self.initial is None:self.initial=h,p
        if self.dim==1:all_m=[h,p,*self.initial]
        else:
            v=r[2:].mean(0)
            own=h.copy();own[:,1]=v[:,1]
            all_m=[h,v,own,r.mean(0),p,*self.initial]
        m=np.stack(all_m,axis=1)
        return m[...,0],np.sqrt(m[...,1]-m[...,0]**2)
    def step(self,x):
        mu,sd=self.moments()
        assert np.all(np.isfinite(sd)&(sd>0))
        return ((x[:,:,None,:]-mu)/sd).reshape(len(x),mu.shape[0]*mu.shape[1],self.dim)

def vote(d):
    if d.shape[1]==2:return choices(d)
    return np.column_stack([.5+.5*np.sign(d[:,0]),.5-.5*np.sign(d[:,0])])

def dispersion(end):
    assert len(end)>=2
    i,j=np.triu_indices(len(end),1)
    denominator=abs(end[i])+abs(end[j])
    return np.divide(abs(end[i]-end[j]),denominator,out=np.zeros_like(denominator,dtype=float),where=denominator>0).mean(0)

def blind_fit(axis,disp,steps,supported):
    mapping,refs,known=roster(axis)
    cap=(steps<151)&supported
    q=np.max(abs(disp[cap]),axis=2)
    assert len(q)>=2
    scale=np.median(q,axis=0)
    assert np.all(scale>0)
    loss=dispersion(q)
    base=mapping.index(known)*len(refs)
    mask=np.arange(base,base+len(refs))
    a=weights(loss)
    w={'hidden':a,'known':np.bincount(mask,weights=weights(loss[mask]),minlength=len(a)),
       'average':np.ones(len(a))/len(a)}
    for pos,name in zip(mask,refs):w[name]=np.eye(len(a))[pos]
    return w,scale,loss

def supervised(disp,step,valid,edge):
    use=valid&(edge>0)&(step<151)
    d=disp[use];e=edge[use]
    if len(d)<2:
        z=np.ones(disp.shape[1])/disp.shape[1]
        return dict(labelled=z,directed=z)
    acc=np.stack([vote(z)[:,u-1] for z,u in zip(d,e)]).mean(0)
    proj=d[np.arange(len(d)),:,(e-1)//2]*np.where(e%2,1,-1)[:,None]
    return dict(labelled=weights(-acc),directed=weights(dispersion(proj)))

def compute(meta,runs):
    axis=meta['axis'];maps,refs,known=roster(axis)
    state=Stream(axis)
    for t in runs[0]:
        state.observe(t['y'],state.raw(t['amp']))
    acc=[];ns=[];valid=[]
    for t in runs[1]:
        x=state.raw(t['amp'])
        steps=state.step(x)
        acc.append(steps.sum(0));ns.append(t['n']);valid.append(len(steps)>0)
        state.observe(t['y'],x)
    d=np.stack(acc);n=np.array(ns);ok=np.array(valid)
    w,scale,cost=blind_fit(axis,d,n,ok)
    sup=supervised(d,n,ok,np.array([t['u'] for t in runs[1]]))
    choices_log=[]
    for k in range(len(cost)):
        choices_log.append(dict(**meta,mapping=maps[k//len(refs)],reference=refs[k%len(refs)],loss=cost[k],
                               **{s:g[k] for s,g in {**w,**sup}.items() if s in ('hidden','known','labelled','directed')}))
    score=[];future=[]
    for j,t in enumerate(runs[2]):
        x=state.raw(t['amp']);steps=state.step(x)
        # Clip before indexing any labels. The final duration is not an input to a prefix.
        for h,m in [('end',None),('1000',25),('2000',50)]:
            if m is not None and t['n']<=m:continue
            now=steps if m is None else steps[:m-t['first']+1]
            delta=now.sum(0)
            ans=vote(delta) if len(now) else np.full((len(cost),state.dim*2),1/(state.dim*2))
            if m is not None:
                radius=np.abs(delta).max(axis=1)/scale
                future.append(dict(**meta,slot=j+1,horizon=h,y=t['y'],soon=int(t['n']<=m+25),
                                **{name:radius@g for name,g in w.items()}))
            u=t['u'];y=t['y'];hit=t['hit']
            results=[('goal',ans[:,y-1])]
            if u>0:results.append(('reached',ans[:,u-1]))
            if u>0 and not hit:results.extend([('on_errors',ans[:,u-1]),('goal_on_errors',ans[:,y-1])])
            if u!=0:
                results.append(('correctness',ans[:,y-1] if hit else 1-ans[:,y-1]))
                for tag,bound in [('lower',0.),('upper',1.)]:
                    results.append((tag,ans[:,u-1] if u>0 else np.full(len(ans),bound)))
            for metric,z in results:
                score.append(dict(**meta,slot=j+1,horizon=h,metric=metric,**{k:100*(z@g) for k,g in {**w,**sup}.items()}))
        state.observe(t['y'],x)
    eligible=dict(**meta,warmup=len(runs[0]),calibration=len(runs[1]),early=int(sum((n<151)&ok)),
               history_short=int(sum(len(t['amp'])==0 for r in runs[:2] for t in r)),ties=int(sum(w['hidden']>0)),
               test=len(runs[2]),too_short=int(sum(len(t['amp'])==0 for t in runs[2])),
               aborted=sum(t['u']==0 for t in runs[2]),unresolved=sum(t['u']<0 for t in runs[2]),
               attained=sum(t['u']>0 for t in runs[2]),mistakes=sum(t['u']>0 and not t['hit'] for t in runs[2]))
    return score,future,choices_log,eligible

def summarize(dataset,axis,group,dest):
    maps,refs,known=roster(axis)
    methods=['hidden','known','average',*refs,'labelled','directed']
    s=pd.DataFrame([r for i in group for r in i[0]])
    t=pd.DataFrame([r for i in group for r in i[1]])
    m=pd.DataFrame([r for i in group for r in i[2]])
    g=pd.DataFrame([i[3] for i in group])
    mass=m.groupby(['person','mapping','reference'])[['loss','hidden','known','labelled','directed']].mean()
    sel=mass.groupby(['mapping','reference']).mean().reset_index().assign(axis=axis)
    assert abs(sel.hidden.sum()-1)<1e-10
    cover=dict(dataset=dataset,axis=axis,people=g.person.nunique(),blocks=len(g),ambiguous=int(sum(g.ties>1)),
               **g[['warmup','calibration','early','history_short','test','too_short','aborted','unresolved','attained','mistakes']].sum().to_dict())
    scores=[];changes=[]
    def emit(b,methods,subset,horizon,metric):
        q=b.groupby('person')[methods].mean()
        if len(q)<2:return
        for k in methods:
            tag=dict(axis=axis,subset=subset,horizon=horizon,metric=metric,model=k)
            a=q[k]
            scores.append(dict(**tag,n=len(q),units=len(b),mean=a.mean(),sd=a.std(),median=a.median(),minimum=a.min(),maximum=a.max(),pooled=b[k].mean()))
            if k=='hidden' or metric not in ('reached','correctness','near_stop'):continue
            main=horizon=='end' and subset=='all' and metric=='reached' and ((dataset=='Kim' and k in ('P','frozen_H')) or (dataset=='Wang' and axis=='2D' and k in ('P','F')))
            changes.append(dict(**tag,primary=main,**describe(q.hidden-a)))
    for (h,metric),b in s.groupby(['horizon','metric']):
        emit(b,methods,'all',h,metric)
        if dataset=='Wang' and axis=='2D':emit(b[b.regular],methods,'regular',h,metric)
        if h=='end' and metric=='reached':
            for v,q in b.groupby('visit'):emit(q,methods,'v'+str(v),h,metric)
    # Strictly distinct triples, within subject, task, exact command, horizon.
    for h,b in t.groupby('horizon'):
        k=['person','visit','y']
        z=b[b.soon==1].merge(b[b.soon==0],on=k,suffixes=('','_other'))
        z=z[z.period!=z.period_other].copy()
        cols=['hidden','known',*refs]
        for c in cols:z[c]=50+50*np.sign(z[c]-z[c+'_other'])
        emit(z,cols,'cross_block',h,'near_stop')
    return scores,changes,sel,cover

def run(base,out,dataset):
    all_blocks={}
    for info,runs in blocks(base,dataset,out/'source'):
        all_blocks.setdefault(info['axis'],[]).append(compute(info,runs))
    s=[];c=[];m=[];g=[]
    for axis,items in all_blocks.items():
        a,b,h,r=summarize(dataset,axis,items,out)
        s.extend(a);c.extend(b);m.append(h);g.append(r)
    dest=out/dataset
    dest.mkdir(exist_ok=True,parents=True)
    a=pd.DataFrame(s);b=pd.DataFrame(c)
    assert b.primary.sum()==(4 if dataset=='Kim' else 2)
    b.loc[b.primary,'holm']=holm(b.loc[b.primary,'p' if dataset=='Kim' else 'sign_p'])
    a.to_csv(dest/'scores.csv',index=False);b.to_csv(dest/'changes.csv',index=False)
    pd.concat(m).to_csv(dest/'selection.csv',index=False)
    pd.DataFrame(g).to_csv(dest/'coverage.csv',index=False)
    print(dataset)
    print(a[(a.subset=='all')&(a.horizon=='end')&(a.metric=='reached')].pivot(index='axis',columns='model',values='mean').round(3).to_string())
    print(b[b.primary][['axis','model','n','estimate','lo','hi','positive','negative','holm']].round(5).to_string(index=False))
    print(pd.DataFrame(g).to_string(index=False))
if __name__=='__main__':
    for name in ['Kim','Wang']:run(Path(sys.argv[1]),Path(sys.argv[2]),name)
