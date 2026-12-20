"""S38. Fit on one-axis stopped streams, predict sign under a neutral command."""
import json,sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd
from softmax import Logistic,metrics
from observer import signed
from controller import Replay,MAPS
from stream_input import heldout,split,known,STRICT,STEP,ROOT
from transport_replay import ledger
from stats_common import describe,holm
from stieger_eeg import digest
B=STRICT-50
C=STRICT-25
EXCHANGE={'MIOSA1':'MIOSA2','MIOSA2':'MIOSA1'}
MODES=['Chance','Command','Drive','Joint','B','C','Prior','Frozen','Exchanged']
assert min(B)>=0 and min(C)>max(B) and min(STRICT)>max(C)

def stg_one(base,people,visits):
    for p in people:
        for v in visits:
            with np.load(base/f'spectral/V{v:02d}/S{p:02d}.npz') as q:
                assert q['first']==1-STEP
                k=q['keys'];amp=np.sqrt(q['power'])
            for task,axis in [(1,'LR'),(2,'UD')]:
                runs=np.unique(k[k[:,1]==task,2])
                assert len(runs)==6
                for b,r in enumerate(np.split(runs,2),1):
                    ix=np.flatnonzero(np.isin(k[:,2],r));z=k[ix]
                    assert np.all(np.diff(ix)==1) and np.all(z[:,1]==task)
                    assert np.all(z[:,6]%40==0)
                    cmd=z[:,4]-2*(task-1);edge=np.where(z[:,5]==0,0,z[:,5]-2*(task-1))
                    tag=dict(person=p,visit=v,block=b,dataset='early' if v<=4 else 'later',task='MI',axis=axis)
                    yield tag,amp[ix],cmd,edge,z[:,6]//40,sum(z[:,2]==r[0]),sum(z[:,2]!=r[-1])

def kim_one(base):
    table=pd.read_csv(ROOT/'results/S31/source/kim.csv')
    for rec in table[table.allowed].itertuples():
        path=base/'kim'/Path(rec.source).with_suffix('.npz')
        receipt=json.loads(path.with_suffix(".json").read_text())
        assert digest(path)==receipt["derived"] and receipt["sha256"]==rec.sha256
        with np.load(path) as d:
            assert d['first']==1-STEP
            a=np.sqrt(d['power']);y=d['command'];u=d['edge'];n=d['duration']//40
            for i,ix in enumerate(np.split(np.arange(300),4)):
                axis=['LR','UD'][i%2]
                assert np.all(d['axis'][ix]==axis)
                assert np.array_equal(d['slot'][ix],np.tile(np.arange(1,26),3))
                tag=dict(person=rec.person,visit=rec.visit,dataset='Kim',block=i//2+1,axis=axis,task='MI')
                yield tag,a[ix],y[ix],u[ix],n[ix],25,50

def fer_one(base):
    s,m=ledger(ROOT/'results/S27/source.csv')
    for e in m[(m.status=='usable')&(m.axis!='2D')].itertuples():
        runs=s[(s.session==e.visit)&(s.person==e.person)&(s.task==e.task)&(s.axis==e.axis)].sort_values('native_run')
        parts=[];cmd=[];edges=[];length=[]
        for r in runs.itertuples():
            path=base/'ferspec'/f'P{r.person:02d}'/(Path(r.source).stem+'.npz')
            with np.load(path) as d:
                assert d['first']==1-STEP and d['axis']==e.axis
                assert d['native_run']==r.native_run and d['task']==r.task
                a=np.sqrt(d['power']);parts.append(np.pad(a,((0,0),(0,STEP+226-a.shape[1]),(0,0)),constant_values=np.nan))
                cmd.append(d['command']);edges.append(d['edge']);length.append(d['duration']//40)
        assert len(runs)==3
        tag=dict(person=e.person,visit=e.visit,dataset='Forenzo',axis=e.axis,task=e.task,block=1)
        yield tag,np.concatenate(parts),np.concatenate(cmd),np.concatenate(edges),np.concatenate(length),len(cmd[0]),len(cmd[0])+len(cmd[1])

def into_two(base):
    for meta,a,y,u,n,start in heldout(base):
        yield dict(**meta,axis='2D'),a,y,u,n,start,start+25

def test_blocks(base):
    _,people=split()
    yield from stg_one(base,people,range(1,12))
    yield from fer_one(base)
    yield from kim_one(base)
    yield from into_two(base)

def precondition(tags,a):
    dim=2 if tags['axis']=='2D' else 1
    mapping,mode=known(tags)
    rows={'LR':[0],'UD':[1],'2D':[0,1]}[tags['axis']]
    M=np.asarray(MAPS[mapping])[rows,:a.shape[2]].T
    return dim,M,mode if dim==2 else 'H'

def forecast_axes(a,y,n,start,test,dim,M,mode):
    """No u. Emit both signed-axis rows before updating using the stopped packet."""
    mem=Replay(dim)
    last={}
    out=[]
    for i,cmd in enumerate(y):
        cur=a[i,STRICT].mean(0)@M
        if i>=start:
            r=mem.references()[mode]
            mu,sd=r[0],np.sqrt(r[1]-r[0]**2)
            if i==start:m0,s0=mu.copy(),sd.copy()
        if i>=test:
            prior=last.get(cmd,np.full(dim,np.nan))
            def norm(x):return np.arcsinh((x-mu)/sd)
            z=norm(cur);c=norm(a[i,C].mean(0)@M);b=norm(a[i,B].mean(0)@M)
            prev=norm(prior)
            frozen=np.arcsinh((cur-m0)/s0)
            for j in range(dim):
                on=(cmd-1)//2==j
                out.append(dict(index=i,j=j,request=signed(cmd) if on else 0,
                         D=z[j],B=b[j],C=c[j],Prior=prev[j],Frozen=frozen[j]))
        x=a[i,STEP:STEP+n[i]]@M
        assert len(x)==n[i] and np.isfinite(x).all()
        if i>=test:
            # Label proxy for 1D source fitting only, never part of a forecast.
            for j in range(dim):
                out[-dim+j]['proxy']=int(x[:,j].mean()>mu[j])
        last[cmd]=cur
        mem.observe(cmd,x)
    return out

def records(item):
    meta,a,y,u,n,start,test=item
    dim,M,mode=precondition(meta,a)
    rows=forecast_axes(a,y,n,start,test,dim,M,mode)
    assert y.min()>=1 and y.max()<=dim*2 and u.min()>=0 and u.max()<=dim*2
    if meta['task'] in EXCHANGE:
        mat=np.asarray(MAPS[EXCHANGE[meta['task']]]).T
        comp=forecast_axes(a,y,n,start,test,dim,mat,mode)
    else:comp=None
    for s,r in enumerate(rows):
        i,j=r['index'],r['j']
        r.update(meta)
        r['Exchanged']=comp[s]['D'] if comp is not None else np.nan
        r['component']='x' if meta['axis']=='LR' or (dim==2 and j==0) else 'y'
        r['group']='1D' if dim==1 else ('requested' if r['request'] else 'perpendicular')
        r['nsteps']=n[i];r['edge']=u[i];r['chosen']=bool(u[i] and (u[i]-1)//2==j)
        r['hit']=y[i]==u[i]
        r['positive']=int(u[i]%2) if r['chosen'] else -1
    return rows

def fit(a,dest):
    assert (a.group=='1D').all() and set(a.dataset)=={'early'}
    a=a[a.nsteps<151]
    assert np.isfinite(a[['request','D']]).all().all()
    w=1/a.groupby('person').person.transform('size').values
    coef=[];betas={}
    for name,fields in [('Command',['request']),('Drive',['D']),('Joint',['request','D'])]:
        X=a[fields].values;y=a.proxy.values
        model=Logistic().fit(np.vstack([X,-X]),np.r_[y,1-y],np.r_[w,w])
        ref=model.B[:,1]-model.B[:,0]
        b=ref[1:]/model.scale
        bias=ref[0]-model.mean@b
        assert abs(bias)<1e-9
        betas[name]=dict(zip(fields,b))
        coef.append(dict(model=name,n=len(a),people=a.person.nunique(),intercept=bias,
                    command=betas[name].get('request',0.),drive=betas[name].get('D',0.),
                    max_gradient=model.maxgrad))
    pd.DataFrame(coef).to_csv(dest/'coefficients.csv',index=False)
    return betas

def logits(q,betas):
    z={}
    u=q.request.values
    z['Chance']=np.zeros(len(q))
    z['Command']=betas['Command']['request']*u
    z['Drive']=betas['Drive']['D']*q.D.values
    b=betas['Joint']
    for code in ['D','B','C','Prior','Frozen','Exchanged']:
        z['Joint' if code=='D' else code]=b['request']*u+b['D']*q[code].values
    return z

def evaluate(all_rows,betas,dest):
    # Compute sign probabilities on both axes before selecting by observed axis.
    z=logits(all_rows,betas)
    valid=all_rows.chosen.values
    t=all_rows[valid].reset_index(drop=True)
    y=t.positive.values
    results={}
    for name,v in z.items():
        q=v[valid]
        ok=np.isfinite(q)
        l=np.column_stack([-np.logaddexp(0,q[ok]),-np.logaddexp(0,-q[ok])])
        m=metrics(l,y[ok])
        for metric,s in [('loss',1000*m['loss']),('brier',1000*m['brier']),('accuracy',50+50*np.sign((y[ok]-.5)*q[ok]))]:
            a=np.full(len(y),np.nan);a[ok]=s;results[name+'_'+metric]=a
    d=pd.concat([t,pd.DataFrame(results)],axis=1)
    support=[];scores=[];changes=[]
    for (ds,group),f in d.groupby(['dataset','group']):
        src=all_rows[(all_rows.dataset==ds)&(all_rows.group==group)]
        for task,g in [('all',f)]+([] if ds!='Forenzo' else list(f.groupby('task'))):
            for axis,x in [('both',g)]+list(g.groupby('component')):
                a=src
                if task!='all':a=a[a.task==task]
                if axis!='both':a=a[a.component==axis]
                key=dict(dataset=ds,group=group,task=task,axis=axis)
                support.append(dict(**key,people=x.person.nunique(),forecasts=len(a),reached=len(x),positive=int(x.positive.sum()),
                     wrong_goal=int((~x.hit).sum()),timed_out=sum(a.edge==0),timeout_151=sum((a.edge==0)&(a.nsteps==151)),
                     timeout_226=sum((a.edge==0)&(a.nsteps==226)),prior_missing=x.Prior.isna().sum(),B_missing=x.B.isna().sum(),
                     C_missing=x.C.isna().sum(),D_missing=x.D.isna().sum()))
                for metric in ['loss','accuracy','brier']:
                    root=axis=='both' and task=='all'
                    for name in MODES:
                        if name=='Exchanged' and task not in EXCHANGE:continue
                        ref=name+'_'+metric;alt='Joint_'+metric
                        h=x[x[ref].notna()&x[alt].notna()].groupby('person')[[ref,alt] if ref!=alt else [alt]].mean()
                        v=h[ref]
                        scores.append(dict(**key,method=name,metric=metric,n=len(v),mean=v.mean(),sd=v.std(),median=v.median()))
                        if not len(v) or name=='Joint' or (not root and metric!='loss'):continue
                        main=group=='perpendicular' and ds!='later' and axis=='both' and metric=='loss' and (
                            (root and name in ('Chance','B','Prior')) or (name=='Exchanged' and task in EXCHANGE))
                        diff=(h[ref]-h[alt])*(-1 if metric=='accuracy' else 1)
                        changes.append(dict(**key,metric=metric,base=name,model='Joint',primary=main,**describe(diff)))
    c=pd.DataFrame(changes)
    assert c.primary.sum()==8
    c.loc[c.primary,'holm']=holm(c.loc[c.primary,'p'])
    for file,rows in [('coverage',support),('changes',c),('scores',scores)]:
        pd.DataFrame(rows).to_csv(dest/(file+'.csv'),index=False)
    print(c[c.primary][['dataset','task','base','estimate','lo','hi','positive','holm']].round(5).to_string(index=False))

def run(base,dest,workers):
    dest.mkdir(exist_ok=True,parents=True)
    with Pool(workers) as pool:
        src=pd.DataFrame([r for block in pool.imap(records,stg_one(base,split()[0],range(1,5))) for r in block])
        betas=fit(src,dest)
        held=pd.DataFrame([r for block in pool.imap(records,test_blocks(base)) for r in block])
    evaluate(held,betas,dest)

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 1)
