"""S107. Isolated representation effects with identical commands, entry states and clocks."""
from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import program_clock
from public_files import ROOT
from native_signal import project,Axes,DEFAULT
from contact_fast import batch,native
from forenzo_verify import digest
from clock_exit import Epochs
from clock_code import PATHS,infer
from path_decode import bank

@dataclass
class Sequence:
    axis:str
    task:str
    person:int
    visit:int
    part:int
    command:np.ndarray
    actual:np.ndarray
    n:np.ndarray
    run:np.ndarray
    activity:dict
    eligible:bool
    @property
    def dim(self):return 2 if self.axis=='2D' else 1
    @property
    def cap(self):return 151 if self.dim==2 or self.task=='MI' else 226
    def fields(self):
        return dict(person=self.person,visit=self.visit,part=self.part,axis=self.axis,task=self.task,
                    cap=self.cap,eligible=self.eligible)
    def projected(self,version):
        x=project(self.activity[version],self.task)
        if self.axis=='LR':x=x[:,:1]
        if self.axis=='UD':x=x[:,1:]
        return Epochs(self.run,self.command,self.n,np.split(x,self.n.cumsum()[:-1]),0,self.dim,self.cap)
    def initial(self):
        if self.task=='MIOSA2' and (self.person,self.visit)!=(1,1):
            return donor()
        return DEFAULT
    def path(self):
        if not self.eligible:return 'CC',False
        a=self.projected('A')
        ix,_,ok,candidates,*_=bank(a,('carry','HV' if self.dim==2 else 'H',750))
        selected,_,_,_,cert=infer(candidates[:,:,1],a.n[ix],ok)
        return PATHS[selected[-1]],bool(cert[-1])

from functools import lru_cache
@lru_cache(maxsize=1)
def donor():
    return pd.read_csv(ROOT/'results/S105/donor.csv',float_precision='round_trip')[['mu','sd']].values

def sequence(base,folder,g,j=1,compact=True):
    assert len(g)==3
    r=next(g.itertuples())
    excluded=r.axis=='2D' and ((r.person,r.session)==(20,3) and r.native_task.startswith('MIOSA') or
                            (r.person,r.session)==(9,2) and r.native_task in ('MIOSA1','MIOSA2'))
    # The six-file collection at P09 day 2 is also outside S27.
    excluded|=(r.person,r.session,r.axis,r.native_task)==(9,2,'2D','MIOSA')
    eligible=(r.axis=='2D' or r.native_task=='MI') and not excluded
    versions={'C':[]}
    if compact:versions.update(A=[],B=[])
    events=[]
    for i,q in enumerate(g.itertuples(),1):
        path=folder/Path(q.source).with_suffix('.npz').name
        rec=json.loads(path.with_suffix('.json').read_text())
        assert rec['sha256']==q.sha256 and rec['derived']==digest(path)
        with np.load(path) as z:
            n=z['n']
            events.append((z['command'],z['actual'],n,np.full(len(n),i)))
            versions['C'].append(z['x'])
            if not compact:continue
            versions['B'].append(np.sqrt(z['shifted'].astype(float)))
        with np.load(base/'repr/Forenzo'/path.name) as v:
            np.testing.assert_array_equal(v['n'],n)
            versions['A'].append(np.sqrt(v['steps'][:,2 if r.axis=='LR' else 1].astype(float)))
    controls={k:np.concatenate(a) for k,a in versions.items()}
    s=Sequence(r.axis,r.native_task,r.person,r.session,j,*(np.concatenate(a) for a in zip(*events,strict=True)),
                controls,eligible)
    assert s.n.sum()==len(controls['C'])
    return s

def sequences(base,folder,t,compact=True):
    for _,g in t.groupby(['person','session','axis','native_task']):
        g=g.sort_values('native_run')
        assert len(g) in (3,6)
        for i in range(0,len(g),3):
            yield sequence(base,folder,g.iloc[i:i+3],1+i//3,compact)
def simulate(b,version,code):
    a=b.projected(version)
    out=[];empty=[]
    for i,x in enumerate(a.x):
        if i==0 or (a.run[i-1]!=a.run[i] and code[a.run[i]-2]=='R'):
            h=Axes(b.initial(),route='H' if a.dim==1 else 'HV')
        empty.append(any(h.empty()))
        mu,sd=h.affine().T
        out.append((x-mu)/sd)
        h.consume(a.command[i],x)
    z=np.concatenate(out)
    pred=batch(z,a.n,feedback=1.5 if a.cap==151 else 2.25,cap=a.cap)
    return pred,np.array(empty)

def score(b):
    path,cert=b.path()
    rows=[]
    ix=np.concatenate([np.arange(1,np.sum(b.run==r)+1) for r in (1,2,3)])
    truth=np.column_stack([b.actual,b.n])
    for state,code in [('fixed','CC'),('decoded',path)]:
        if state=='decoded' and not b.eligible:continue
        output={}
        for t in 'ABC':
            prediction,empty=simulate(b,t,code)
            side,tick=(prediction==truth).T
            output.update({t:side&tick,t+'_edge':side,t+'_tick':tick})
        for a,c in [('A','B'),('A','C'),('B','C')]:
            output.update({a+c+'_fix':~output[a]&output[c],a+c+'_loss':output[a]&~output[c]})
        rows.append(pd.DataFrame(dict(**b.fields(),state=state,code=code,certified=cert,empty=empty,
                     run=b.run,slot=ix,trials=1,**output)))
    return rows

def unit(job):
    return pd.concat([q for b in sequences(*job) for q in score(b)],ignore_index=True)
def run(base,folder,tmp,dest,workers):
    native()
    t=pd.read_csv(ROOT/'results/S27/source.csv')
    todo=[(base,folder,g) for _,g in t.groupby('person')]
    with ProcessPoolExecutor(workers) as pool:a=pd.concat(list(pool.map(unit,todo)),ignore_index=True)
    assert len(a[a.state=='fixed'])==50619
    assert len(a[(a.state=='decoded')&(a.run!=1)])==23448
    tmp.mkdir(exist_ok=True,parents=True);dest.mkdir(exist_ok=True,parents=True)
    a.to_csv(tmp/'precise.csv.gz',index=False)
    cols=list(a.columns[a.columns.get_loc('trials'):])
    for name,keys in [('total',['state','cap']),('phase',['state','axis','task','eligible','run','empty']),
                      ('paths',['state','axis','task','eligible','code','certified'])]:
        g=a.groupby(keys)
        g[cols].sum().join(g.person.nunique().rename('people')).reset_index().to_csv(dest/(name+'.csv'),index=False)
    print(a.groupby(['state','cap','axis','task'])[['trials','A','B','C','AC_fix','AC_loss','BC_fix','BC_loss']].sum().to_string())
    program_clock.run(base,folder,tmp/'new',dest/'S106',workers,True)
if __name__=='__main__':run(*map(Path,sys.argv[1:5]),int(sys.argv[5]))
