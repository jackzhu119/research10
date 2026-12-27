"""S512. Compute the coverage prediction from clocks, then separate test tensors and keys."""
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from brainform_raw import K
from blind_bags import panel
from bin_control import fixed_map
from typing_packets import digest
from rotation_decomposition import save

V=BASE/'s512views'
KEY=BASE/'s512keys'
OUT=BASE/'s512out'
G=BASE/'s380views'
D=BASE/'s493features'
E=BASE/'s497views'


def opportunity(e,t):
    x=np.asarray(e)
    v=np.asarray(t)
    n=len(v)
    if (np.diff(x)<=0).any()or (np.diff(v)<=0).any():raise ValueError('clock order')
    p0=q0=0
    possible=0
    for p in range(1,(len(x)-1)//2+1):
        d=x[p:]-x[:-p]
        if np.ptp(d):continue
        shifted=v+d[0]
        idx=np.searchsorted(v,shifted)
        crossed=idx<n
        possible+=int((v[idx[crossed]]==shifted[crossed]).sum())
        if p0:continue
        for q in range(1,min(p,n-1)+1):
            if np.all(v[q:]-v[:-q]==d[0]):
                p0=p;q0=q;break
    return dict(physical_p=p0,physical_q=q0,opportunity=int(p0>0),nominal_edges=possible)


def big():
    entries=[]
    for tag in 'AKLMO':
        for f in sorted(G.glob(tag+'-*/receipt.csv')):
            if f.parent.name.endswith('-00'):continue
            for a in pd.read_csv(f).itertuples():
                s=a.source.split('/')
                assert s[1]=='Study'+tag
                entries.append(dict(study='BigP3_'+tag,person=s[2],phase=s[4],condition=s[5],trials=a.trials,
                                    folder=f.parent.name,file=a.index,sha=a.sha256))
    assert len(entries)==len(set(a['sha']for a in entries))==1615
    return [('big',a)for a in entries]


def prepare():
    jobs=big()
    for group in ['EP','SP','Noble','BNCI']:
        d=pd.read_csv(D/group/'panel.csv').to_dict('records')
        for j in range(0,len(d),25):jobs.append(('S493',(group,d[j:j+25])))
    for key,g in pd.read_csv(E/'manifest.csv').groupby('key'):
        jobs.append(('S497',(key,g.to_dict('records'))))
    for a in panel()[0].itertuples():jobs.append(('S484',(a.source,a.unit)))
    return jobs


def items(job):
    kind,meta=job
    if kind=='big':
        prefix=G/meta['folder']/('%03d'%meta['file'])
        with np.load(str(prefix)+'-s.npz')as s,np.load(str(prefix)+'-x.npz')as z:
            t=s['tick'];lab=s['trial'];rate=int(s['rate'])
            x=z['x'];ok=z['supported']
            grid=np.ceil(np.arange(-4,13)*rate/20).astype(int)
            for m in range(meta['trials']):
                idx=(lab==m)&ok
                yield meta['study'],meta['person'],meta['phase'],meta['condition'],m,meta['sha'],int((lab==m).sum()),t[idx],grid,x[idx],None
    if kind=='S493':
        g,rows=meta
        for a in rows:
            with np.load(D/g/'signals'/a['file'])as z,np.load(D/g/'keys'/a['file'])as v:
                yield (a['tag'],str(a['person']),'all',g,a['trial'],g+'-'+a['file'],a['logged'],
                       v['tick'],z['grid'],z['recorded'],v['permutation'])
    if kind=='S497':
        name,rows=meta
        with np.load(E/(name+'-waves.npz'))as z,np.load(E/(name+'-scoring.npz'))as v:
            for a in rows:
                j=a['packet']
                yield (a['study'],str(a['who']),'all',str(a['session']),j,name,a['actual'],v[f'{j}_tick'],
                        z['grid'],z[f'{j}_box'],v[f'{j}_perm'])
    if kind=='S484':
        name,unit=meta
        with np.load(BASE/'s484views'/K/(name+'.npz'))as z:
            assert len(z['post'])==600
            yield 'BrainForm',str(unit),'copy','calibration',0,name,600,z['ticks'],fixed_map(250)[0][4:],z['post'].reshape(-1,12,8),None


def run_job(pair):
    i,job=pair
    rng=np.random.default_rng([512,i])
    storage={};keys={};rows=[]
    for j,(group,person,phase,kind,trial,source,total,t,grid,x,pi)in enumerate(items(job)):
        assert x.dtype==np.float32 and len(x)==len(t) and x.shape[1]==len(grid)-1 and np.isfinite(x).all()
        if pi is None:
            pi=rng.permutation(len(t));x=x[pi]
        assert np.array_equal(np.sort(pi),np.arange(len(t)))
        if len(x)>=2:
            storage[f'{j}']=x
            keys[f'{j}_perm']=pi
            keys[f'{j}_grid']=grid
            keys[f'{j}_tick']=t
        rows.append(dict(batch=i,key=j,study=group,person=person,phase=phase,condition=kind,trial=trial,
           record=source,n=total,kept=len(t),bins=x.shape[1],channels=x.shape[2],**opportunity(grid,t)))
    if storage:
        save(V/f'{i:04d}.npz',**storage)
        save(KEY/'timing'/f'{i:04d}.npz',**keys)
    return rows


def run():
    jobs=prepare()
    print('batches',len(jobs),flush=True)
    rows=[]
    with ProcessPoolExecutor(3)as pool:
        for i,r in enumerate(pool.map(run_job,enumerate(jobs),chunksize=4)):
            rows.extend(r)
            if i%500==499:print(i+1,len(rows),flush=True)
    d=pd.DataFrame(rows)
    assert len(d)==10574+2134+726+60 and (d.kept<=d.n).all()
    assert not d.duplicated(['study','record','trial']).any()
    d.to_csv(KEY/'roster.csv',index=False)
    data=[]
    for tag,g in d.groupby('study'):
        data.append(dict(study=tag,people=g.person.nunique(),packets=len(g),eligible=g.kept.ge(2).sum(),events=g.n.sum(),
             kept=g.kept.sum(),cropped=(g.kept<g.n).sum(),opportunity=g.opportunity.sum(),interlaced=g.physical_q.gt(1).sum(),
             possible=g.nominal_edges.sum(),any_edges=g.nominal_edges.gt(0).sum()))
    seal=[dict(kind=k,**digest(sorted(place.glob('*.npz'))))for k,place in [('signals',V),('time',KEY/'timing')]]
    seal.append(dict(kind='solver',**digest([ROOT/'src/chain_phases.py',ROOT/'src/interval_integral.py'])))
    tab(512,'inputs',seal);tab(512,'opportunity',data)
    print(pd.DataFrame(data)[['study','packets','eligible','opportunity','interlaced','any_edges']].to_string(index=False))


if __name__=='__main__':run()
