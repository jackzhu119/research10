"""S455. Re-extract Cattan clocks and labels separately using auxiliary indicators.

One public archive includes the signal and annotations. The scoring arrays
cannot contain flag magnitudes or mask codes in any clock feature column.
"""
import hashlib,sys
import numpy as np
import pandas as pd
from scipy.io import loadmat
from additional_marker_sources import HOME as RAW,record,filenames
from first_order import BASE,tab
from terminal_views import STORE
from rotation_decomposition import save

OUT=BASE/'s455views'

def isolate(arr):
    if arr.shape[0]<arr.shape[1]:arr=arr.T
    assert arr.shape[1]==22
    # Union the two columns to a single pulse BEFORE timing extraction.
    # Only integer index, not which indicator fired, crosses that boundary.
    onset=np.flatnonzero(np.any(arr[:,18:20]>0,axis=1))
    end=np.flatnonzero(arr[:,21]!=0)
    starts=np.flatnonzero(arr[:,20]!=0)
    assert np.array_equal(arr[starts,20],np.arange(1,13))
    assert np.array_equal(arr[end,21],np.tile(np.arange(1,6),12))
    assert len(onset)==720 and len(end)==60
    t=onset.reshape(60,12)
    assert np.array_equal(np.searchsorted(onset,end),np.arange(12,721,12))
    assert np.array_equal(np.searchsorted(onset,starts),np.arange(0,720,60))
    assert np.array_equal(np.searchsorted(end,starts),np.arange(0,60,5))
    q=np.column_stack([t,end])
    dt=np.diff(q)
    assert np.all(dt>0)
    seconds=np.diff(arr[q,0])
    z=np.nan_to_num(arr[:,17],nan=0.)
    on2=np.flatnonzero((z>=20)&(z<100))
    assert np.array_equal(on2,onset) and np.array_equal(end,np.flatnonzero(z==102))
    assert np.array_equal(np.flatnonzero(z==100),starts)
    # No timing features are constructed after this point.
    event=arr[t,17]
    assert np.array_equal(event,event.astype(int))
    flag=arr[t,18]==1
    assert np.array_equal(~flag,arr[t,19]==1)
    assert np.array_equal(flag,event>=60)
    # Independent dictionary, without using flag to map an event.
    mapping={20*i+c:6*((i-1)%2)+c for i in [1,2,3,4]for c in range(6)}
    clean=np.vectorize(mapping.__getitem__,otypes=[int])(event.astype(int))
    assert np.all(np.sort(clean[:,:6])==np.arange(6))and np.all(np.sort(clean[:,6:])==np.arange(6,12))
    assert np.all(flag.reshape(-1,6).sum(1)==1)
    labels=np.sort(clean[flag].reshape(60,2),axis=1)
    codes=(labels[:,0]*6+labels[:,1]-6).reshape(12,5)
    return dt,seconds,t,end,flag,clean,codes

def make():
    fields=record('vr')
    catalog=[]
    for j,file in enumerate(filenames('vr')):
        path=RAW/'vr'/('%02d'%(j//6+1))/file
        with path.open('rb')as f:assert 'md5:'+hashlib.file_digest(f,'md5').hexdigest()==fields[file]['checksum']
        who=int(file.split('_')[1])
        dev=file.split('_')[2].split('.')[0]
        dt,seconds,t,end,Y,C,pair=isolate(loadmat(path)['data'])
        slug='%02d-01-%02d'%(who,1 if dev=='PC'else 2)
        with np.load(STORE/'vr'/path.parent.name/(slug+'.npz'))as orig:
            for k,v in [('ticks',t),('stop',end),('labels',Y),('clean',C)]:
                np.testing.assert_array_equal(v,orig[k])
        stable=(pair==pair[:,:1]).all(axis=1)
        name=dev+('_%02d.npz'%who)
        save(OUT/'clock'/name,dt=dt)
        save(OUT/'eval'/name,Y=Y,C=C,choice=pair,stable=stable)
        err=abs(seconds-dt/512)
        catalog.append(dict(person=who,device=dev,onsets=t.size,stops=len(end),stable=stable.sum(),blocks=len(pair),
                     distinct_pairs=len(np.unique(pair)),increasing=np.sum(seconds>0),
                     valid=int(np.isfinite(seconds).sum()),timepoints=seconds.size,
                     exact_rounding=int(np.sum(err<=.5/512)),max_error=float(np.nanmax(err))))
    f=pd.DataFrame(catalog)
    assert len(f)==42 and f.person.nunique()==21
    f.to_csv(OUT/'audit.csv',index=False)
    agg=[]
    for name,d in [('primary',f[f.person!=1]),('all',f)]:
        for dev,e in d.groupby('device'):
            counts=np.zeros(36,int)
            for ident in e.person:
                with np.load(OUT/'eval'/(dev+'_%02d.npz'%ident))as z:
                    counts+=np.bincount(z['choice'][z['stable'],0],minlength=36)
            agg.append(dict(sample=name,device=dev,people=len(e),observed_codes=(counts>0).sum(),
              min_code_use=counts.min(),max_code_use=counts.max(),distinct_per_session=e.distinct_pairs.mean(),
              **e.drop(columns=['device','person','distinct_pairs','max_error']).sum().to_dict(),max_error=e.max_error.max()))
    tab(455,'source_checks',agg)
    print(pd.DataFrame(agg).round(6).to_string(index=False))

def check_clock():
    """Independent tick and count construction. Do not read the held evaluation
    file to create a prediction. Source training requires its own annotations."""
    from terminal_observers import OUT as ref
    out=[]
    for source in ('PC','VR'):
        for dev in ('PC','VR'):
            with np.load(ref/('vr_'+source+'_'+dev+'_primary.npz'))as a:
                p=a['people'];h=a['fold']
                assert np.array_equal(p,np.repeat(np.arange(2,22),60))
                result=[]
                for k in np.unique(h):
                    train=np.unique(p[h!=k]);test=np.unique(p[h==k])
                    assert not np.intersect1d(train,test).size
                    dt=[];lab=[]
                    for i in train:
                        tag=source+'_%02d.npz'%i
                        with np.load(OUT/'clock'/tag)as x:dt.extend(x['dt'])
                        with np.load(OUT/'eval'/tag)as y:lab.extend(y['Y'])
                    D=np.array(dt);Y=np.array(lab)
                    from collections import Counter
                    tables=[]
                    for col in [slice(0,11),11]:
                        d=D[:,col].ravel();t=Y[:,col].ravel()
                        A=Counter(d[t]);B=Counter(d[~t]);m=len(set(d))+1
                        tables.append((A,B,m+int(t.sum()),m+int((~t).sum())))
                    for i in test:
                        tag=dev+'_%02d.npz'%i
                        with np.load(OUT/'clock'/tag)as u:
                            assert u.files==['dt']
                            d=u['dt']
                        q=np.empty(d.shape)
                        for j in range(12):
                            A,B,r,s=tables[int(j==11)]
                            q[:,j]=[np.log((A[v]+1)*s/((B[v]+1)*r))for v in d[:,j]]
                        q11=q.copy();q11[:,-1]=0
                        result.append((i,q,q11))
                mx=0.
                for ident,q,q11 in result:
                    for label,val in [('density12',q),('density11',q11)]:
                        x=a[label][p==ident]
                        assert x.shape==val.shape==(60,12)
                        mx=max(mx,np.max(np.abs(x-val)))
                        np.testing.assert_allclose(x,val,rtol=0,atol=2.e-14)
                out.append(dict(train=source,test=dev,people=len(result),groups=len(p),maxdiff=mx))
    tab(455,'blind_checks',out)
    print(out)

if __name__=='__main__':make();check_clock()
