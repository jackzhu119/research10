"""Long-window spectral assignment interactions with no future normalization."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from controller import MAPS
from public_files import ROOT
from octave import signs
from stieger_eeg import digest
from transport_replay import ledger
from stats_common import describe,holm
from detection_limits import sensitivity

BINS={6:[4,5,6],12:[9,10,11],24:[18,19,20],40:[31,32,33],80:[63,64,65]}
TIME=[-2960,-1960,-960]
CONFIG={'MIOSA1':('MI','OSA'),'MIOSA2':('OSA','MI'),'MI':('MI','MI'),'OSA':('OSA','OSA')}

def spectrum(wave):
    assert wave.shape[-1] in (200,800)
    x=wave.astype(float)
    p=abs(np.fft.rfft((x-x.mean(-1,keepdims=True))*np.hanning(x.shape[-1]),axis=-1))**2
    raw=p[...,np.array(list(BINS.values()))].sum(-1)
    if not np.isfinite(raw).all() or (raw<=0).any():raise ValueError('Bad spectrum')
    return np.log(raw)

def ranks(value,x):
    i,j=np.triu_indices(len(value),1)
    z=np.sign(value[i]-value[j])
    return np.einsum('n,n...->...',z,np.sign(x[i]-x[j])),len(i),np.count_nonzero(z)

def record(person,visit,task,ds,y,u,z):
    rows=[]
    for k in [0,1]:
        masks=[np.flatnonzero(y==a) for a in ([3,4] if k==0 else [1,2])]
        for mode in (['MI'] if ds=='Stieger' else ['MI','OSA']):
            coef=np.asarray(MAPS[mode][k])[:z.shape[2]]
            val=np.einsum('ntcf,c->ntf',z,coef)
            sums=np.zeros((len(TIME),len(BINS)))
            den=ninfo=0
            w=signs(y,u)
            for mask in masks:
                a,n,i=ranks(w[mask],val[mask])
                sums+=a;den+=n;ninfo+=i
            rows.append(dict(dataset=ds,person=person,visit=visit,task=task,mode=mode,
                    axis='xy'[k],active=mode==CONFIG[task][k],count=den,ninfo=ninfo,trials=sum(map(len,masks)),
                    **{t+str(b):sums[j,h] for j,t in enumerate('BCD') for h,b in enumerate(BINS)}))
    return rows

def one(job):
    ds,path,person,visit,task,h=job
    rec=json.loads(path.with_suffix('.json').read_text())
    out=[]
    if ds=='Forenzo':
        assert rec['mat_sha256']==h and rec['cache_sha256']==digest(path)
        with np.load(path) as f:
            s=f['latency']-1
            assert f['fs']==250 and np.all(s%4==0)
            idx=s[:,None,None]//4+np.array(TIME)[None,:,None]//4+np.arange(200)
            assert idx.min()>10 and np.all(idx[:,-1,-1]*4+40<=s-124)
            wave=f['lap'][:6,idx].transpose(1,2,0,3)
            z=spectrum(wave)
            out.extend(record(person,visit,task,ds,f['Y'],f['U'],z))
    else:
        assert digest(path)==rec['sha256_cache']
        with np.load(path) as f:
            k=f['keys'];idx=np.flatnonzero(k[:,1]==3)
            buf=f['lap'][idx,:,:4000]
            x=buf[:,:,4000+np.array(TIME)[:,None]+np.arange(800)].transpose(0,2,1,3)
            z=spectrum(x)
            for sl in np.split(np.arange(150),6):
                sub=k[idx[sl]]
                assert np.ptp(sub[:,2])==0
                out.extend(record(person,visit,task,ds,sub[:,4],sub[:,5],z[sl]))
    return out

def jobs(base):
    src,all_groups=ledger(ROOT/'results/S27/source.csv')
    ok=all_groups[(all_groups.axis=='2D')&(all_groups.status=='usable')&all_groups.task.isin(CONFIG)]
    for group in ok.itertuples():
        a=src[(src.person==group.person)&(src.session==group.visit)&(src.task==group.task)&(src.axis=='2D')]
        assert len(a)==3
        for row in a.itertuples():
            path=base/'forenzo'/f'P{row.person:02d}'/Path(row.source).with_suffix('.npz').name
            yield ('Forenzo',path,row.person,row.session,row.task,row.sha256)
    for path in sorted((base/'central').glob('V??/S??.npz')):
        if 5<=int(path.parent.name[1:])<=11:yield ('Stieger',path,int(path.stem[1:]),int(path.parent.name[1:]),'MI',None)

FEATURES=[t+str(b) for t in 'BCD' for b in BINS]
def effects(d):
    cross=d[d.task.isin(['MIOSA1','MIOSA2'])]
    panel=cross.groupby(['mode','active','person','visit','axis']).sum(numeric_only=True)
    assert len(panel)==73*2*2*2 and panel['count'].min()>0
    a=100*panel[FEATURES].div(panel['count'],axis=0)
    rows=[];by={}
    for name,g in [('both',a)]+list(a.groupby(level='axis')):
        v=g.groupby(level=['mode','active','person']).mean()
        for mode in ('MI','OSA'):
            active=v.loc[(mode,True)];inactive=v.loc[(mode,False)]
            diff=active-inactive
            if name=='both':by[mode]=diff
            for key,s in diff.items():
                rows.append(dict(scope='Forenzo',axis=name,mode=mode,signal=key,active=active[key].mean(),
                      inactive=inactive[key].mean(),**describe(s)))
    contrast={}
    for m in ('MI','OSA'):
        for k in ['D12','D24']:contrast[m+'_'+k]=by[m][k]
    contrast['MI_vs_OSA_24_minus_12']=(by['MI'].D24-by['MI'].D12)-(by['OSA'].D24-by['OSA'].D12)
    pair=.5*(by['MI']+by['OSA'])
    contrast['both_D12_minus_D80']=pair.D12-pair.D80
    contrast['both_D24_minus_D80']=pair.D24-pair.D80
    t=pd.DataFrame([dict(contrast=k,primary=True,**describe(s)) for k,s in contrast.items()])
    t['holm']=holm(t.p)
    return rows,t

def pure(d):
    f=d[d.task.isin(['MI','OSA'])&(d.active)]
    rows=[]
    for (ds,mode),g in f.groupby(['dataset','mode']):
        a=g.groupby(['person','axis']).sum(numeric_only=True)
        q=100*a[FEATURES].div(a['count'],axis=0)
        for axis,v in [('both',q)]+list(q.groupby(level='axis')):
            for key,x in v.groupby(level='person').mean().items():
                rows.append(dict(dataset=ds,mode=mode,axis=axis,signal=key,**describe(x)))
    return rows

def run(base,dest,workers):
    dest.mkdir(exist_ok=True,parents=True)
    source=list(jobs(base))
    assert len(source)==(73*2+75*2)*3+350
    with ProcessPoolExecutor(max_workers=workers) as pool:
        d=pd.DataFrame([r for group in pool.map(one,source,chunksize=5) for r in group])
    coverage=d.groupby(['dataset','task','mode','axis','active'])[['count','ninfo','trials']].sum()
    table,res=effects(d)
    src=pd.read_csv(ROOT/'results/S53/changes.csv')
    src['contrast']=src.dataset+'_'+src.model+'_vs_'+src.base
    sens=sensitivity(src,'S53')+sensitivity(res,'S54')
    for name,tab in [('assignment',table),('tests',res),('pure',pure(d)),('coverage',coverage.reset_index()),('sensitivity',sens)]:
        pd.DataFrame(tab).to_csv(dest/(name+'.csv'),index=False)
    print(res[['contrast','estimate','lo','hi','positive','holm']].round(5).to_string(index=False))
    print(pd.DataFrame(table).query("axis=='both'")[['mode','signal','active','inactive','estimate','lo','hi']].round(3).to_string(index=False))
    print(pd.DataFrame(sens).query('mode=="first_Holm" and power_target==0.8')[['study','n','paired_dz']].drop_duplicates().round(3))

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
