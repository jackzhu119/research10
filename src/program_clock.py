"""S106. Anonymous six-way physical program assignment on a fixed clock prefix."""
from pathlib import Path
import json,sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from native_signal import Axes,project,simulate,DEFAULT
from entry_repeat import files
from forenzo_verify import subset
from public_files import ROOT
from repr_blocks import data

OPTIONS=('MI','OSA','MIOSA1','MIOSA2','MIOSA','literal')

def initial(name,reference):
    return Axes(reference if name=='MIOSA2' else DEFAULT)

def signal(a,name):
    if name!='literal':return project(a,name)
    c3,c4,p3,p4,pz,poz=a.T
    return np.column_stack([c4+p4-c3-p3,-c3-c4-pz-poz])

def advance(series,history,program):
    out=[]
    for a,k in series:
        x=signal(a,program)
        pred=simulate(x,history.affine())
        out.append(pred)
        if k is not None:history.consume(k,x)
    return np.array(out,int)

def choose(observations,previous,reference):
    """No reached targets, file identifiers or labels enter this function."""
    if len(observations)!=13 or len(previous)!=12:raise ValueError('Use only 13 recorded streams and 12 preceding commands')
    t=[len(x) for x in observations]
    series=list(zip(observations,[*previous,None],strict=True))
    cost={}
    for k in OPTIONS:
        first=advance(series,initial(k,reference),k)
        cost[k]=np.count_nonzero(first[:,1]!=t)
    return [k for k,v in cost.items() if v==min(cost.values())],cost

def sample(base,tmp,table,use):
    for row in table.itertuples():
        if row.source in use:
            yield next(files(tmp,table[table.source==row.source]))
            continue
        n,x,_=data(base,'Forenzo',row.source)
        p=base/'ferspec'/f'P{row.person:02}'/Path(row.source).with_suffix('.npz').name
        with np.load(p) as f:
            np.testing.assert_array_equal(n*40,f['duration'])
            yield [np.sqrt(u[:,1].astype(float)) for u in x],f['command'],f['edge']

def details(g,series,actual,ref,first_group,prehistory=None):
    n1=int(g.iloc[0].n)
    held,cost=choose([x for x,_ in series[:13]],[k for _,k in series[:12]],ref)
    filename=g.task.unique().item()
    native=g.native_task.unique().item()
    assert len(g)==3 and len(series)==len(actual)==g.n.sum()
    split=sorted(cost.values())
    out=[]
    for name in OPTIONS:
        h=initial(name,ref)
        pred=advance(series,h,name)
        q=[('prefix',0,13),('rest',13,n1),('later',n1,len(series))]
        forecasts=[('fresh',pred)]
        if prehistory is not None:
            before=initial(name,ref)
            advance(prehistory,before,name)
            forecasts.append(('continued',advance(series,before,name)))
        for start,ans in forecasts:
            for section,i,j in q:
                ok=actual[i:j]==ans[i:j]
                out.append(dict(**first_group,filename=filename,native=native,start=start,program=name,
                         winner=name in held,ties=len(held),cost=cost[name],margin=split[1]-split[0],
                         section=section,blocks=1,trials=len(ok),time=ok[:,1].sum(),side=ok[:,0].sum(),
                         joint=ok.all(1).sum(),unresolved=(ans[i:j,1]==-1).sum()))
    return out

def unit(job):
    base,tmp,p,v,g,use,ref=job
    out=[]
    for prog,r in g.groupby('native_task'):
        r=r.sort_values('native_run')
        assert len(r) in (3,6) and r.native_run.is_unique
        before=None
        for j in range(0,len(r),3):
            h=r.iloc[j:j+3]
            items=list(sample(base,tmp,h,use))
            series=[(x,k) for u,y,_ in items for x,k in zip(u,y,strict=True)]
            obs=np.column_stack([np.concatenate([w for _,_,w in items]),[len(x) for x,k in series]])
            dbl=h.source.isin(use)
            assert dbl.all() or not dbl.any()
            key=dict(person=p,visit=v,chunk=j//3+1,anomaly=len(r)==6,precision='double' if dbl.all() else 'compact')
            out.extend(details(h,series,obs,ref,key,before))
            before=series
    return out

def run(base,raw,tmp,dest,workers,all_double=False):
    a=pd.read_csv(ROOT/'results/S27/source.csv').query("axis=='2D'")
    ref=pd.read_csv(ROOT/'results/S105/donor.csv',float_precision='round_trip')[['mu','sd']].values
    use=set(a.source if all_double else subset().source)
    jobs=[(base,raw,p,v,g,use,ref) for (p,v),g in a.groupby(['person','session'])]
    with ProcessPoolExecutor(workers) as pool:z=pd.DataFrame([r for part in pool.map(unit,jobs) for r in part])
    tmp.mkdir(exist_ok=True,parents=True);dest.mkdir(exist_ok=True,parents=True)
    z.to_csv(tmp/'assignment.csv.gz',index=False)
    anomalous=z[z.anomaly]
    assert len(anomalous)==(4+2)*len(OPTIONS)*3
    anomalous.drop(columns='precision').to_csv(dest/'anomalies.csv',index=False)
    chosen=z[z.winner&z.start.eq('fresh')]
    keys=['person','visit','native','chunk','section']
    summary=chosen.groupby(keys).agg(filename=('filename','first'),choices=('program',lambda x:'|'.join(x)),
            precision=('precision','first'),anomaly=('anomaly','first'),ties=('ties','first'),min_margin=('margin','min'),
            trials=('trials','first'),blocks=('trials','size'),time_lo=('time','min'),time_hi=('time','max'),
            joint_lo=('joint','min'),joint_hi=('joint','max'),side_lo=('side','min'),side_hi=('side','max')).reset_index()
    assert len(summary)==375*3 and summary.trials.sum()==a.n.sum()
    summary['blocks']=1
    fields=['trials','blocks','time_lo','time_hi','joint_lo','joint_hi','side_lo','side_hi']
    for name,cols in [('total',['precision','anomaly','section','ties']),('confusion',['native','filename','precision','choices','section','anomaly','ties'])]:
        g=summary.groupby(cols)
        g[fields].sum().join(g.min_margin.min()).join(g.person.nunique().rename('people')).reset_index().to_csv(dest/(name+'.csv'),index=False)
    print(summary[summary.anomaly][keys+['filename','choices','ties','min_margin','trials','time_lo','joint_lo']].to_string(index=False))
    print(summary.groupby(['anomaly','section','ties'])[fields].sum().to_string())
    print(summary[summary.section=='prefix'].groupby(['native','filename','choices']).size().to_string())
if __name__=='__main__':run(*map(Path,sys.argv[1:5]),int(sys.argv[5]))
