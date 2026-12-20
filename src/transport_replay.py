"""S27. Transport of the frozen replay to the Forenzo control assignments."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from stats_common import describe,holm
from replay import block,summarize
from check_replay import decisions,check
from forenzo_source import sha
from reconstruct import FIRST

EXCHANGE={'MI':'OSA','OSA':'MI','MIOSA1':'MIOSA2','MIOSA2':'MIOSA1','MIOSA':'sum'}
# Independent linear contrast matrices in C3 C4 P3 P4 PZ POZ order.
X_M=[-1,1,0,0,0,0]; Y_M=[-1,-1,0,0,0,0]
X_O=[0,0,1,-1,0,0]; Y_O=[0,0,0,0,-1,-1]
Y_C=[-1,-1,0,0,-1,-1]
MAPS={'MI':(X_M,Y_M),'OSA':(X_O,Y_O),'MIOSA1':(X_M,Y_O),'MIOSA2':(X_O,Y_M),
      'MIOSA':([-1,1,-1,1,0,0],Y_C),'sum':([-1,1,1,-1,0,0],Y_C)}

def controls(amp,task,axis):
    c3,c4,p3,p4,pz,poz=amp.T
    mx=c4-c3;my=-c3-c4;ox=p3-p4;oy=-pz-poz
    x,y={'MI':(mx,my),'OSA':(ox,oy),'MIOSA1':(mx,oy),'MIOSA2':(ox,my),
         'MIOSA':(c4+p4-c3-p3,-c3-c4-pz-poz),'sum':(mx+ox,my+oy)}[task]
    if axis=='2D':return np.c_[x,y]
    return (x if axis=='LR' else y)[:,None]

def ledger(csv):
    src=pd.read_csv(csv)
    assert len(src)==2025 and src.n.sum()==50619 and src.sha256.nunique()==len(src)
    summary=[]
    for (p,v,axis,task),g in src.groupby(['person','session','axis','task']):
        g=g.sort_values('native_run')
        n=g.native_run.tolist()
        status='usable'
        if axis=='2D':
            if task in ('MIOSA1','MIOSA2') and (p,v) in ((9,2),(20,3)):status='unpaired_or_conflicting'
            if task=='MIOSA' and (p,v)==(20,3):status='conflicting_labels_same_day'
        if len(g)!=3:status='not_triple'
        if status=='usable':
            assert len(set(n))==3 and (g.native_task==task).all()
        summary.append(dict(person=p,visit=v,axis=axis,task=task,files=len(g),trials=g.n.sum(),status=status,
                            regular=n==[1,2,3] and g.n.eq(25).all() and status=='usable',
                            renumbered=int((g.run!=g.native_run).sum())))
    a=pd.DataFrame(summary)
    assert (a.status=='usable').sum()==669 and a.files.sum()==2025
    return src,a

def groups(base,src,summary):
    table=summary.set_index(['person','visit','axis','task'])
    for key,g in src.groupby(['person','session','axis','task']):
        p,v,axis,task=key
        row=table.loc[key]
        if row.status!='usable':continue
        g=g.sort_values('native_run')
        trials=[]
        for r,f in enumerate(g.itertuples(),1):
            loc=base/'ferspec'/f'P{p:02d}'/(Path(f.source).stem+'.npz')
            rec=json.loads(loc.with_suffix('.json').read_bytes())
            assert rec['sha256']==f.sha256 and rec['derived']==sha(loc.read_bytes())
            with np.load(loc) as d:
                assert (d['person'],d['session'],d['axis'],d['task'])==key and d['native_run']==f.native_run
                assert d['channels'].tolist()==['C3','C4','P3','P4','PZ','POZ'] and d['first']==FIRST
                amp=np.sqrt(d['power'][:,1-FIRST:]);n=d['duration']//40
                y=d['command'];u=d['edge']
            for i in range(len(y)):
                a=amp[i,:n[i]]
                assert np.isfinite(a).all() and len(a)>0
                trials.append((r,i+1,a,int(y[i]),int(u[i])))
        meta=dict(person=p,visit=v,axis=axis,task=task,block=1,regular=bool(row.regular))
        yield meta,trials,int(g.n.iloc[0])

def evaluate(base,src,summary):
    rows=[];totals=[];verified=[]
    for meta,events,start in groups(base,src,summary):
        task=meta['task'];axis=meta['axis']
        totals.append(dict(**meta,all_events=len(events),startup=start))
        for arm,sensor in [('assigned',task),('alternate',EXCHANGE[task])]:
            trials=[(r,s,controls(a,sensor,axis),y,u) for r,s,a,y,u in events]
            dim=2 if axis=='2D' else 1
            d=pd.DataFrame(block(trials,dim,meta))
            assert len(d[(d.model=='H')&(d.horizon=='end')])==len(events)-start
            if arm=='alternate':d=d[d.model=='H'].copy()
            d['arm']=arm;rows.append(d)
            # Separate matrix expression, prefix sums over sensor-derived commands.
            m=np.array(MAPS[sensor],dtype=float)[{'LR':[0],'UD':[1],'2D':[0,1]}[axis]].T
            x=[a@m for _,_,a,_,_ in events]
            cmd=np.array([y for _,_,_,y,u in events]);edge=np.array([u for _,_,_,y,u in events])
            for model,h,idx,choice in decisions(x,cmd,start):
                if arm=='alternate' and model!='H':continue
                b=d[(d.model==model)&(d.horizon==h)]
                np.testing.assert_array_equal(b.command,cmd[idx])
                np.testing.assert_array_equal(b.edge,edge[idx])
                np.testing.assert_array_equal(b.goal,100*(choice==cmd[idx]))
                np.testing.assert_array_equal(b['observed'],np.where(edge[idx],100*(choice==edge[idx]),np.nan))
                if arm=='assigned':
                    verified.append(pd.DataFrame(dict(person=meta['person'],axis=axis,task=task,model=model,horizon=h,
                                                  command=cmd[idx],edge=edge[idx],choice=choice)))
    return pd.concat(rows,ignore_index=True),pd.DataFrame(totals),verified

def contrasts(d,out,full):
    h=d[d.model=='H'].copy()
    ix=['person','axis','task','visit','run','slot','horizon','edge','command']
    z=h.pivot(index=ix,columns='arm',values=['observed','goal'])
    assert np.all(z.goal.notna()) and np.all(z['observed'].notna().nunique(axis=1)==1)
    results=[]
    for labels,g in z.groupby(level=['axis','task','horizon']):
        axis,task,horizon=labels
        u=g.index.get_level_values('edge')
        y=g.index.get_level_values('command')
        for name,col,use in [('reached','observed',u>0),('goal','goal',y>0),('on_errors','observed',(u>0)&(u!=y))]:
            q=g[col][use].groupby(level='person').mean().dropna()
            if len(q)<2:continue
            primary=full and name=='reached' and horizon=='end' and ((axis=='2D' and task in ('MI','MIOSA1','MIOSA2','MIOSA')) or (axis=='LR' and task=='MIOSA'))
            z0=q.assigned-q.alternate
            if task=='MIOSA' and axis=='UD':assert (z0==0).all()
            results.append(dict(axis=axis,task=task,horizon=horizon,metric=name,alternative=EXCHANGE[task],
                         assigned=q.assigned.mean(),alternate=q.alternate.mean(),primary=primary,**describe(z0)))
    a=pd.DataFrame(results)
    if full:
        assert a.primary.sum()==5
        a.loc[a.primary,'holm']=holm(a.loc[a.primary,'p'])
        print(a[a.primary][['axis','task','assigned','alternate','n','estimate','lo','hi','positive','holm']].round(4).to_string(index=False))
    a.to_csv(out/'exchange.csv',index=False)

def run(base,dest):
    src,summary=ledger(dest/'source.csv')
    q=summary.groupby(['axis','task','status','regular']).agg(groups=('person','size'),files=('files','sum'),
                              trials=('trials','sum'),renumbered=('renumbered','sum'))
    q.to_csv(dest/'eligibility.csv')
    a,t,v=evaluate(base,src,summary)
    for exact,out in [(False,dest),(True,dest/'regular')]:
        d=a[a.regular] if exact else a
        tx=t[t.regular] if exact else t
        summarize(d[d.arm=='assigned'],tx,out,temporal=not exact)
        contrasts(d,out,not exact)
    check(v,dest)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
