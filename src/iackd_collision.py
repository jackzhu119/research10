"""S230b. Check processed preparations against raw recordings and one another."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
from iackd_validate import files
from iackd_clock import KEY,FS,ROOT,paths
from iackd_native import normalize,interp
from iackd_link import mutual
from multisite_source import columns

GRID=np.array([np.arange(-91,-51),np.arange(-45,-5)])*.01
NAMES='FP1 FP2 F7 F3 FZ F4 F8 FC3 FCZ FC4 T7 C3 CZ C4 T8 CP3 CPZ CP4 P7 P3 PZ P4 P8 O1 OZ O2'.split()

def prep(base,k):
    file=paths(base/'phase',*k)[2]
    return Path(str(file).replace('IACKD-Motion','IACKD-Prepare').replace('movement-execution','pre-movement').replace('_eeg_leap_','_pre_eeg_'))

def tensors(base,t,processed):
    data=[];meta=[]
    for k,g in t.groupby(KEY):
        if processed:
            with h5py.File(prep(base,k),'r') as f:
                c=[''.join(map(chr,f[x][()].ravel()))for x in f['meta/chanlabels'][()].ravel()]
                ids=columns(c,NAMES)
                for j,x in enumerate(g.itertuples()):
                    if not x.keep:continue
                    tm=f[f['times_1s'][0,j]][()].ravel();v=f[f['segs_1s'][0,j]][()][:,ids]
                    if not np.isfinite(v).all():continue
                    data.append(interp(v,tm,GRID))
                    meta.append((*k,int(x.tick),int(x.pid)))
        else:
            p,_=files(base,k)
            with np.load(p)as z:
                x=z['trace'][:,0]
                ids=columns(z['channels'].tolist(),NAMES)
                times=(16*np.arange(192)+7.5)/FS-1
                for y in g.itertuples():
                    v=x[y.event][:,ids]
                    if y.pre<0 or not np.isfinite(v).all():continue
                    data.append(interp(v,times-(y.tick-y.pre)/FS,GRID))
                    meta.append((*k,y.tick,y.event))
    d=np.stack(data)
    x=np.stack([normalize(d[:,j]) for j in range(2)])
    return x,pd.DataFrame(meta,columns=KEY+['tick','index_in_file'])

def compare(x,t,y,g,same):
    key=lambda v:v.run.to_numpy()+10*v.hand.eq('right').to_numpy()
    sr=key(t);target=key(g)
    mask=sr[:,None]==target[None,:];tick=t.tick.to_numpy()[:,None]==g.tick.to_numpy()
    idx=np.arange(len(t))
    a=t.copy()
    wins=[]
    for j in range(2):
        score=x[j]@y[j].T
        if same:score[mask]=-np.inf
        m=score.argmax(1);wins.append(m)
        a['win'+str(j)]=target[m]
        a['top'+str(j)]=score[idx,m]
        a['reciprocal'+str(j)]=mutual(score)==m
    a['self']=a.win0==sr
    a['both']=wins[0]==wins[1]
    a['other']=a.both&~a.self
    a['other_exact']=a.other&tick[idx,wins[0]]
    a['self_exact']=a.both&a.self&tick[idx,wins[0]]
    a['mutual_other_exact']=a.other_exact&a.reciprocal0&a.reciprocal1
    a['paired_tick']=g.tick.to_numpy()[wins[0]]
    a['paired_row']=g.index_in_file.to_numpy()[wins[0]]
    return a

def main(base):
    t=pd.read_csv(base/'s230/prepare.csv')
    e=pd.read_csv(base/'s224/events.csv')
    out=ROOT/'results/S230';private=base/'s230'
    chunks=[]
    for p,h in t.groupby('person'):
        x,s=tensors(base,h,True)
        y,r=tensors(base,e[e.person==p],False)
        for target,z in [('preparation_other',compare(x,s,x,s,True)),('native_any',compare(x,s,y,r,False))]:
            chunks.append(z.assign(target=target))
    b=pd.concat(chunks,ignore_index=True);b.to_csv(private/'collisions.csv',index=False)
    sample=np.select([b.person.eq(5)&b.hand.eq('right')&b.run.eq(j) for j in (6,5)],['questioned','reference'],default='remaining')
    summary=[]
    for (target,group),u in b.assign(sample=sample).groupby(['target','sample']):
        m=u[u.other_exact]
        summary.append(dict(target=target,group=group,epochs=len(u),people=u.person.nunique(),sessions=u.groupby(KEY).ngroups,
              both=u.both.sum(),own_same_tick=u.self_exact.sum(),different_exact_tick=len(m),
              mutual_other=u.mutual_other_exact.sum(),same_row=(m.index_in_file==m.paired_row).sum(),median_cos0=m.top0.median(),
              median_cos1=m.top1.median(),links_to_reference=(m.win0==15).sum(),links_to_questioned=(m.win0==16).sum()))
    q=pd.DataFrame(summary);q.to_csv(out/'collisions.csv',index=False);print(q.round(4).to_string(index=False))

if __name__=='__main__':main(Path(sys.argv[1]))
