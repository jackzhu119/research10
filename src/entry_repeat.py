"""S105. Independent queues and first contact; S102 decisions use no opening time."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from native_signal import Axes,project,simulate,DEFAULT
from forenzo_verify import subset,digest
from public_files import ROOT
from repr_blocks import forenzo
from memory_boundary import law
from path_decode import bank
from clock_code import infer,PATHS

def files(cache,rows):
    for r in rows.sort_values('native_run').itertuples():
        fname=cache/Path(r.source).with_suffix('.npz').name
        rec=json.loads(fname.with_suffix('.json').read_text())
        assert rec['derived']==digest(fname) and rec['sha256']==r.sha256
        with np.load(fname) as z:
            x=z['x'];n=z['n'];y=z['command'];u=z['actual']
        yield np.split(x,n.cumsum()[:-1]),y,u

def reset_labels(base):
    labels={}
    for p in range(1,26):
        for b in forenzo(base,p):
            if b.axis!='2D' or b.task!='MIOSA2':continue
            rep,rule=law(b)
            ix,_,used,pred,*_=bank(b.project(rep),rule)
            selected,tied,d,e,cert=infer(pred[:,:,1],b.n[ix],used)
            assert cert[-1]
            labels[p,b.visit]=PATHS[selected[-1]]
    assert len(labels)==73 and sum(s=='RC' for s in labels.values())==4
    assert set(labels.values())=={'CC','RC'}
    return labels

def donor(source):
    state=Axes()
    for raw,y,_ in source:
        for packet,cmd in zip(raw,y,strict=True):
            state.consume(cmd,project(packet,'MIOSA2'))
    return state

def assign(k,label):
    if k==(1,1):return 'source'
    if label is None:return 'quarantine'
    return 'restarted' if label=='RC' else 'retained'

def check(k,records,code,prior):
    part=assign(k,code)
    out=[]
    starts={'cold':DEFAULT,'parameters':prior.affine(),'samples':prior.affine()}
    machine={}
    for j,(steps,command,attained) in enumerate(records,1):
        restart=j==1 or code is not None and code[j-2]=='R'
        if restart:
            machine={name:Axes(q) for name,q in starts.items()}
            machine['samples'].seed(prior)
        force=Axes(prior.affine())
        carry=Axes(DEFAULT)
        for i,(amp,y,u) in enumerate(zip(steps,command,attained,strict=True),1):
            x=project(amp,'MIOSA2')
            local=carry.empty()
            state=lambda e:('both' if e[0] and e[1] else 'x' if e[0] else 'y' if e[1] else 'warm')
            physical=state(machine['parameters'].empty())
            for method,h in {**machine,'force_cold':carry,'force_parameters':force}.items():
                side,tick=simulate(x,h.affine())
                h.consume(y,x)
                out.append(dict(person=k[0],visit=k[1],part=part,run=j,slot=i,state=physical,
                   method=method,local=state(local),n=1,exact=int(side==u and tick==len(x)),
                   time=int(tick==len(x)),edge=int(side==u),up=int(side==3),actual_up=int(u==3),
                   reached=int(u>0),correct=int(y==u),unresolved=int(tick<0)))
    return out

def run(base,cache,tmp,dest):
    meta=subset().query('task=="MIOSA2"')
    t={k:list(files(cache,g)) for k,g in meta.groupby(['person','session'])}
    assert len(t)==75
    prior=donor(t[1,1])
    labels=reset_labels(base)
    a=pd.DataFrame([r for k,data in t.items() for r in check(k,data,labels.get(k),prior)])
    z=pd.read_csv(ROOT/'results/S104/params.csv').query("model=='terminal'").iloc[0]
    old=np.array([[z.mu_x,z.sd_x],[z.mu_y,z.sd_y]])
    p=prior.affine()
    print('new',p,'change',p-old)
    dest.mkdir(exist_ok=True,parents=True);tmp.mkdir(exist_ok=True,parents=True)
    a.to_csv(tmp/'repeat.csv.gz',index=False)
    pd.DataFrame(dict(axis=['X','Y'],mu=p[:,0],sd=p[:,1],delta_mu=p[:,0]-old[:,0],
                      delta_sd=p[:,1]-old[:,1])).to_csv(dest/'donor.csv',index=False)
    cols=['n','exact','time','edge','up','actual_up','reached','correct','unresolved']
    for name,g,ix in [('full',a,['part','run','state','method']),
             ('opening',a[a.local!='warm'],['part','run','method']),
             ('new',a[((a.part=='quarantine')&(a.run==1))|((a.part=='restarted')&(a.run==2))],
                      ['part','state','method'])]:
        d=g.groupby(ix)
        d[cols].sum().join(d.person.nunique().rename('people')).reset_index().to_csv(dest/(name+'.csv'),index=False)
    print(a[(a.local!='warm')&(a.run<3)].groupby(['part','run','method'])[['n','exact','time','edge','up','actual_up']].sum().to_string())
    print(a[(a.part!='source')&(a.run==1)].groupby(['method','state'])[['n','exact']].sum().to_string())
    print('S102 resets + donor',a[a.method==np.where(a.part=='source','cold','parameters')].groupby('part')[['n','exact','time','edge']].sum().to_string())
if __name__=='__main__':run(*map(Path,sys.argv[1:5]))
