"""S26. Recover actuator direction from raw components and historical prompts.
The current tag is only passed to observe(), after all candidate outputs exist.
No stopping rule. End-conditioned and 25-step prefix analyses are kept apart.
"""
from pathlib import Path
from itertools import product
import sys,json
import numpy as np
import pandas as pd
from stats_common import describe,holm
from null_projection import split
from reconstruct import FIRST,cache_record

class Replay:
    def __init__(self,dimension):
        assert dimension in (1,2)
        self.dim=dimension
        self.memory={k:np.empty((0,dimension)) for k in range(1,dimension*2+1)}
        self.pooled=np.empty((0,dimension))
        self.initial=None
    def observe(self,completed_command,x):
        assert completed_command in self.memory and len(x)>0
        assert x.shape[1]==self.dim and np.all(np.isfinite(x))
        self.memory[completed_command]=np.concatenate([self.memory[completed_command],x])[-750:].copy()
        self.pooled=np.concatenate([self.pooled,x])[-1500:].copy()
    def references(self):
        def moments(z):
            return np.stack([z.mean(0),(z*z).mean(0)])
        if not all(len(t) for t in self.memory.values()):return {}
        m=np.array([moments(z) for z in self.memory.values()])
        h=m[:2].mean(0);p=moments(self.pooled)
        if self.initial is None:self.initial=h.copy(),p.copy()
        out={'H':h,'P':p,'frozen_H':self.initial[0],'frozen_P':self.initial[1]}
        if self.dim==2:
            v=m[2:].mean(0)
            out.update(own=np.column_stack([h[:,0],v[:,1]]),V=v,F=m.mean(0))
        return out
    def predict(self,x):
        # No future length enters a prefix. Mean or sum has identical direction.
        assert x.ndim==2 and x.shape[1]==self.dim
        y=x.mean(0)
        out={}
        for k,m in self.references().items():
            sd=np.sqrt(m[1]-m[0]**2)
            if np.all(np.isfinite(sd)&(sd>0)):
                z=(y-m[0])/sd
                score=np.stack([z,-z],axis=1).ravel()
                idx=(score==score.max())
                out[k]=idx/idx.sum()
        return out

def block(trials,dim,meta):
    state=Replay(dim)
    for run,slot,x,command,edge in trials:
        if run>1:
            saved=[('end',state.predict(x))]
            if len(x)>25:saved.append(('1000',state.predict(x[:25])))
            for horizon,answers in saved:
                for key,answer in answers.items():
                    yield dict(**meta,run=run,slot=slot,steps=len(x),horizon=horizon,model=key,command=command,edge=edge,
                              observed=100*answer[edge-1] if edge>0 else np.nan,goal=100*answer[command-1],
                              tie=(answer.max()<1))
        state.observe(command,x)
def stieger(base,visits):
    people=split()[1]
    records=[];totals=[];proof=[]
    for v in visits:
        for p in people:
            f=base/f'spectral/V{v:02d}/S{p:02d}.npz'
            if not f.exists():cache_record(base,p,v)
            with np.load(f) as q:
                assert int(q['first'])==FIRST
                k=q['keys'];x=np.sqrt(q['power'][:,1-FIRST:])
            rec=json.loads((base/f'central/V{v:02d}/S{p:02d}.json').read_text())
            audit=json.loads((base/f'central/V{v:02d}/S{p:02d}-audit.json').read_text())
            assert rec['sha256_original']==audit['sha256_original']
            proof.append({**{m:rec[m] for m in ['name','bytes','publisher_md5','sha256_original','trialdata_compared']},
                         **{m:audit[m] for m in ['within','within_equal','across_equal_1000','max_abs_logpower_error']}})
            comp=np.stack([x[:,:,1]-x[:,:,0],-x.sum(2)],axis=2)
            for dim,label in enumerate(['LR','UD','2D'],1):
                group=np.flatnonzero(k[:,1]==dim)
                assert len(group)==150
                for sec in (0,1):
                    ids=group[75*sec:75*sec+75]
                    assert np.all(np.diff(ids)==1)
                    raw=[]
                    for r,i in enumerate(ids):
                        assert k[i,2]==k[ids[0],2]+r//25
                        n=k[i,6]//40
                        assert n>0 and n*40==k[i,6]
                        y,u=k[i,4:6]
                        s=comp[i,:n]
                        if dim<3:
                            s=s[:,dim-1:dim]
                            y=1+(y-1)%2;u=1+(u-1)%2 if u else 0
                        raw.append((1+r//25,1+r%25,s,int(y),int(u)))
                    meta=dict(person=p,visit=v,axis=label,task='MI',block=sec+1)
                    totals.append(dict(**meta,all_events=len(raw),startup=25))
                    records.extend(block(raw,2 if dim==3 else 1,meta))
    return pd.DataFrame(records),pd.DataFrame(totals),pd.DataFrame(proof)

def summarize(scores,totals,out,temporal=False):
    out.mkdir(parents=True,exist_ok=True)
    performance=[];changes=[];coverage=[]
    for (axis,task),a in scores.groupby(['axis','task']):
        t=totals[(totals.axis==axis)&(totals.task==task)]
        for h,g in a.groupby('horizon'):
            x=g[g.model=='H']
            assert not x.duplicated(['person','visit','block','run','slot']).any()
            expected=t.all_events.sum()-t.startup.sum()
            assert g.groupby('model').size().eq(len(x)).all()
            coverage.append(dict(axis=axis,task=task,horizon=h,people=x.person.nunique(),all_events=t.all_events.sum(),
                startup=t.startup.sum(),scheduled=expected,scored=len(x),not_scored=expected-len(x),
                reached=x.edge.ne(0).sum(),misses=(x.edge.ne(0)&x.edge.ne(x.command)).sum(),timeouts=x.edge.eq(0).sum(),ties=x.tie.sum()))
            for name,b in [('all',g)]+[(f'v{v}',z) for v,z in g.groupby('visit')]:
                hit=b[b.edge==b.command]
                error=b[b.edge.ne(0)&b.edge.ne(b.command)]
                macro=b[b.edge>0].groupby(['person','model','edge'])['observed'].mean()
                all_cells=macro.groupby(['person','model']).size()
                macro=macro.groupby(['person','model']).mean()[all_cells==(4 if axis=='2D' else 2)]
                for metric,val in [('reached',b.groupby(['person','model'])['observed'].mean()),
                                  ('goal',b.groupby(['person','model']).goal.mean()),
                                  ('on_errors',error.groupby(['person','model'])['observed'].mean()),
                                  ('goal_on_errors',error.groupby(['person','model']).goal.mean()),
                                  ('on_hits',hit.groupby(['person','model'])['observed'].mean()),('macro',macro)]:
                    q=val.unstack()
                    if 'H' not in q or len(q)<2:continue
                    for mod in q:
                        tags=dict(axis=axis,task=task,horizon=h,subset=name,metric=metric,model=mod)
                        z=q[mod].dropna()
                        if len(z)<2:continue
                        performance.append(dict(**tags,n=len(z),mean=z.mean(),sd=z.std(ddof=1),median=z.median(),minimum=z.min(),maximum=z.max()))
                        if mod=='H' or (name!='all' and metric!='reached'):continue
                        d=(q.H-q[mod]).dropna()
                        if len(d)<2:continue
                        main=temporal and axis=='2D' and task=='MI' and h=='end' and name=='all' and metric=='reached' and mod in ['own','F','P','frozen_H']
                        changes.append(dict(**tags,primary=main,**describe(d)))
    a=pd.DataFrame(changes)
    if temporal:
        assert a.primary.sum()==4
        a.loc[a.primary,'holm']=holm(a.loc[a.primary,'p'])
        print(a[a.primary][['model','n','estimate','lo','hi','positive','holm']].round(5).to_string(index=False))
    a.to_csv(out/'changes.csv',index=False)
    perf=pd.DataFrame(performance)
    perf.to_csv(out/'scores.csv',index=False)
    pd.DataFrame(coverage).to_csv(out/'coverage.csv',index=False)
    sel=perf[(perf.model=='H')&(perf.subset=='all')]
    print(sel.pivot(index=['task','axis','horizon'],columns='metric',values='mean').round(3).to_string())
def run(base,out,visits):
    d,t,proof=stieger(base,visits)
    summarize(d,t,out,list(visits)==[10,11])
    proof.to_csv(out/'source.csv',index=False)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),list(map(int,sys.argv[3:])))
