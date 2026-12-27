"""S497. Lock all temporal calls before decoding either bits or stimulus IDs."""
from pathlib import Path
import hashlib,configparser
import numpy as np
import pandas as pd
from first_order import BASE,tab
from keyboard_views import raw,name,DATA,CHANNELS
from public_spellers import FOLDER as META
from prompt_sources import FOLDER,K,P
from erp_extract import eeg_view
from interval_integral import predict
from epoch_reassembly import exact
from rotation_decomposition import save
from concurrent.futures import ProcessPoolExecutor

OUT=BASE/'s497out'
VIEWS=BASE/'s497views'
ROLES=('recorded','gaussian','separate','permuted')
METHODS=('native','integral')


def pinefiles():
    result=[]
    for p in sorted((FOLDER/P).rglob('*_task-copyspelling_eeg.eeg')):
        base=p.relative_to(FOLDER/P).as_posix()[:-8]
        f=META/P/(base+'_events.tsv')
        t=pd.read_csv(f,sep='\t')
        w=t.trial_type.isin(['row_flash','column_flash'])
        g=(t.trial_type=='trial_start').astype(int).cumsum()
        assert (g[w]>0).all()
        blocks=[t.loc[w&(g==j),'sample'].to_numpy(int)for j in range(1,int(g.max())+1)]
        result.append(dict(who=int(p.name[4:6]),session=0,file=p,study='Pinegger',rate=250,
                    splits=blocks,pz=2,header=META/P/(base+'_eeg.vhdr')))
    assert len(result)==18
    return result


def kfiles():
    results=[]
    for p in sorted((FOLDER/'30084').glob('*.set')):
        w,s=name(p)
        f=DATA/f'{w}-{s}.npz'
        if not f.exists():continue
        with np.load(f)as z:blocks=z['tick'].reshape(14,165)
        results.append(dict(who=w,session=s,file=p,study='Kabbara',rate=500,splits=list(blocks),
                       pz=CHANNELS.index('Pz')))
    assert len(results)==37
    return results


def load(job):
    if job['study']=='Kabbara':
        X,t,_,_=raw(job['file'])
        np.testing.assert_equal(t,np.concatenate(job['splits']))
        return X
    q=configparser.ConfigParser(interpolation=None)
    txt=job['header'].read_text(encoding='utf-8-sig')
    q.read_string(txt[txt.index('[Common Infos]'):])
    h=q['Common Infos']
    if (h['DataFile']!=job['file'].name or h['DataOrientation']!='MULTIPLEXED'or h['SamplingInterval']!='4000'
            or q['Binary Infos']['BinaryFormat']!='IEEE_FLOAT_32'or h['NumberOfChannels']!='6'):
        raise ValueError('header mismatch')
    a=q['Channel Infos']
    for i,k in enumerate('Fz Cz Pz PO7 PO8 Oz'.split(),1):
        ch,_,scale,unit=a['Ch'+str(i)].split(',')
        if k!=ch or float(scale)!=1 or unit!='µV':raise ValueError('sensor metadata')
    X=np.fromfile(job['file'],dtype='<f4').reshape(-1,6)
    bad=np.flatnonzero(~np.isfinite(X).all(1))
    if len(bad):
        first=int(bad[0])
        if not np.isnan(X[first:]).all() or first<np.concatenate(job['splits']).max()+150:
            raise ValueError('gap at or before last epoch')
        X=X[:first]
    return X


def time_call(z):
    path,_,t=exact(z)
    if path is None:return np.full(len(z),-1),np.full(len(z),-1)
    return path,t


def box_call(z,grid,step):
    _,route,_=predict(z.astype(float),grid,step)
    return np.full(len(z),-1) if route is None else route


def within(a,edges,fs):
    rng=np.random.default_rng([480,fs])
    q=edges-edges[0]
    indices=np.concatenate([rng.permutation(np.arange(i,j))for i,j in zip(q[:-1],q[1:])])
    b=a[:,indices]
    np.testing.assert_array_equal(a,b[:,np.argsort(indices)])
    if not all(np.array_equal(np.sort(a[:,i:j],axis=1),np.sort(b[:,i:j],axis=1))for i,j in zip(q[:-1],q[1:])):
        raise ValueError('modified support')
    return b


def view(x,t,fs,pz):
    grid=np.ceil(np.arange(-4,13)*fs/20).astype(int)
    bins=eeg_view(x,dict(tick=t,rate=fs))
    if not bins['supported'].all():raise ValueError('unsupported')
    u=x[t[:,None]+np.arange(grid[0],grid[-1]),pz].astype(float)
    u=(u-u[:,:-grid[0]].mean(1,keepdims=True)).astype('float32')
    return u,bins['x']


def run(job):
    p,s=job['who'],job['session']
    key=f"{job['study']}-{p:02d}-{s}"
    rate=job['rate'];donor=job['spacing']
    rng=np.random.default_rng([497]+list(key.encode()))
    X=load(job);pz=job['pz']
    grid=np.ceil(np.arange(-4,13)*rate/20).astype(int)
    total=np.concatenate(job['splits'])
    ok=(total+grid[0]>=0)&(total+grid[-1]<=len(X))
    t=total[ok]
    n=len(t)
    real,coarse=view(X,t,rate,pz)
    if s:
        with np.load(DATA/f'{p}-{s}.npz')as z:
            np.testing.assert_array_equal(z['mask'],ok)
            np.testing.assert_array_equal(z['raw_bins'],coarse)
    w,f=view(rng.normal(size=X.shape),t,rate,pz)
    width=grid[-1]-grid[0]
    a,b=view(rng.normal(size=(n*width,X.shape[1])),np.arange(n)*width-grid[0],rate,pz)
    rev=within(real,grid,rate)
    branches=dict(recorded=(real,coarse),gaussian=(w,f),separate=(a,b),permuted=(rev,coarse))
    # The coarse nodes are invariant by construction. The native control permutes Pz within each bin.
    prediction={};keys={};storage={};m=[];old=0;cursor=0
    for j,full in enumerate(job['splits']):
        idx=ok[old:old+len(full)];old+=len(full)
        r=idx.sum()
        if r<2:raise ValueError('fewer than two supported events')
        if s and r==164 and not np.array_equal(idx,np.arange(165)>0):raise ValueError('unexpected missing event')
        u=rng.permutation(r)
        span=cursor+u;cursor+=r
        keys[f'{j}_perm']=u;keys[f'{j}_tick']=full[idx]
        storage[f'{j}_box']=coarse[span]
        info=dict(study=job['study'],key=key,who=p,session=s,packet=j,actual=len(full),
                  supported=r,spacing=donor,rate=rate)
        m.append(info)
        for k,(Z,U)in branches.items():
            prefix=f'{j}_{k}_'
            prediction[prefix+'native'],prediction[prefix+'offsets']=time_call(Z[span])
            prediction[prefix+'integral']=box_call(U[span],grid,donor)
        np.testing.assert_array_equal(prediction[f'{j}_recorded_integral'],prediction[f'{j}_permuted_integral'])
    assert old==len(total) and cursor==len(t)
    f=OUT/(key+'.npz')
    save(f,**prediction)
    save(VIEWS/(key+'-scoring.npz'),**keys)
    save(VIEWS/(key+'-waves.npz'),grid=grid,**storage)
    return m,hashlib.sha256(f.read_bytes()).hexdigest()


def panel():
    all_jobs=[]
    for files in (kfiles(),pinefiles()):
        for record in files:
            gaps=[np.diff(x)for a in files if a['who']!=record['who']for x in a['splits']]
            d=int(np.rint(np.median(np.concatenate(gaps))))
            if (np.concatenate(gaps)<=0).any():raise ValueError('duplicate times')
            record['spacing']=d
        all_jobs.extend(files)
    return all_jobs


def start():
    with ProcessPoolExecutor(3)as pool:q=list(pool.map(run,panel()))
    rows=pd.DataFrame([e for m,_ in q for e in m])
    digests={m[0]['key']:d for m,d in q}
    rows.to_csv(VIEWS/'manifest.csv',index=False)
    results=[]
    for k,t in rows.groupby('study'):
        h=hashlib.sha256('\n'.join(digests[v]for v in sorted(t.key.unique())).encode()).hexdigest()
        results.append(dict(study=k,people=t.who.nunique(),records=t.key.nunique(),packets=len(t),
            actual=t.actual.sum(),supported=t.supported.sum(),min_step=t.spacing.min(),max_step=t.spacing.max(),
            sha256=h))
    tab(497,'seal',results)
    print(pd.DataFrame(results).to_string(index=False))


if __name__=='__main__':start()
