"""S650. Agreement engineering checks only. Inputs omit target labels."""
import io,json,sys
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from shu_predict import BASE,ROOT,TS,keys,MOTOR,read,heads,load_head,subset,measured,data,aggregate,seal,save,tab
from shu_archive import RAW,sha
from mi_replay import pack,epochs,rest
from rest_state import Model,State,sites
from bipolar_seal import MASKS,FULL,VIEWS,CHECK,DEST,digest,hashlist
import shu_inflight as flight

B6=BASE/'s650model/model6.npz'
B7=BASE/'s592model/model7.npz'
HERE=BASE/'s650replay'
PRIOR=BASE/'s650legacy'
OLD=BASE/'s628blind/base'
GROUPS={'PhysioNet1_MI':'phy-*','Lee1_test':'lee-*-1-test','Lee2_test':'lee-*-2-test',
        'Cho1_MI':'cho-*','Dreyer1_MI':'dreyer-*','Graz1_MI':'graz-*-1','Graz2_MI':'graz-*-2'}
FS=dict(phy=160,lee=1000,cho=512,dreyer=512,graz=250)
IND=[MASKS.index(tuple(i for i in range(7)if i!=j))for j in range(7)]


def export():
    h=heads()
    load_head(7)
    inv=np.stack([h[s+'_inverse']for s in MOTOR])
    scale=np.stack([h[s+'_scale']for s in MOTOR])
    save(B6,tri=pack(inv),scale=scale,d=5,channels=MOTOR)
    a=Model(B6)
    np.testing.assert_allclose(a.inv,inv,atol=1.e-10,rtol=0)
    np.testing.assert_array_equal(a.scale,scale)
    rows=[]
    for path,n,num,parameters in [(B6,6,1,7*(5*2*15+5)),(B7,7,29,5*2*21+5)]:
        t=Model(path)
        rows.append(dict(quiet_sites=n,sha256=t.sha,weight_bytes=path.stat().st_size,
                         shared_values=parameters,personal_values=num,personal_bytes=8*num))
    tab(650,'bank',rows)


@lru_cache(None)
def models():
    m,n=Model(B6),Model(B7)
    assert [m.sha,n.sha]==list(pd.read_csv(ROOT/'results/S650/bank.csv').sha256)
    return m,n


def prepare(h,q,fs,missing=None):
    state=State.prepare(h,q,fs,missing)
    after=State.load(h,io.BytesIO(state.serialized()))
    np.testing.assert_array_equal(after.values,state.values)
    assert after.fs==fs and after.missing==missing
    return after


def physical(b,scale,zero):
    if b.dtype!='u1' or b.ndim!=4 or b.shape[-1]!=3 or b.shape[1]!=len(scale)or len(zero)!=len(scale):
        raise ValueError('BDF digital and transfer columns do not match')
    # BDF 24-bit two's complement. The missing column is absent on entry.
    v=np.empty(b.shape[:-1]+(4,),dtype='u1')
    v[...,:3]=b
    v[...,3]=np.where(b[...,2]>=128,255,0)
    return v.view('<i4')[...,0]*scale[None,:,None]+zero[None,:,None]


def sample(k):
    r=RAW/(k+'.npz')
    m=json.loads((TS/'meta'/(k+'.json')).read_text())
    assert k==m['key'] and sha(r)==m['digital']
    with np.load(r,allow_pickle=False)as z:
        assert list(z['sites'])==MOTOR
        rb=z['rest'][:1];raw=z['data'][:,:,:3000]
        scale=z['scale'];zero=z['zero']
    def view(missing):
        names=sites(missing)
        ix=[MOTOR.index(t)for t in names]
        def observed(x):return physical(x[:,ix],scale[ix],zero[ix])
        return (rest(observed(rb)[0],names,1000,names),
                epochs(observed(raw),names,1000,names))
    h,g=models()
    small=[]
    # No complete recording, transition state or prior prediction is
    # available to the direct decoder, including during calibration.
    matrices=[]
    for site in MOTOR:
        q,x=view(site)
        small.append(prepare(h,q,1000,site).predict(x,site))
        matrices.append(x)
    q,x=view(None)
    large=prepare(g,q,1000)
    lost=[large.predict(a,s)for s,a in zip(MOTOR,matrices)]
    d=data(k)
    ref=prepare(g,d['first'],1000)
    pooled=[]
    for site in MOTOR:
        p=subset(MOTOR,sites(site))
        pooled.append(ref.predict(measured(d['task'],p),site))
    assert np.shape(lost)==np.shape(small)==np.shape(pooled)==(7,m['n'])
    save(HERE/(k+'.npz'),six=np.stack(small),lost=np.stack(lost),
         pooled=np.stack(pooled),intact=large.predict(x))
    return k


def run(g,lo,hi,workers):
    work=[k for k in keys(g)if lo<=int(k.split('-')[1])<=hi]
    assert len(work)==(hi-lo+1)*3
    with ProcessPoolExecutor(workers)as ex:
        for i,k in enumerate(ex.map(sample,work)):
            if i%6==0:print(g,i+1,k,flush=True)
    print('complete',g,lo,hi,len(work),flush=True)


def previous():
    principal=pd.read_csv(ROOT/'results/S606/seal.csv').set_index('dataset')
    extra=pd.read_csv(ROOT/'results/S628/seal.csv').set_index('dataset')
    for ds,pattern in GROUPS.items():
        files=sorted(OLD.glob(pattern+'.npz'))
        assert aggregate(files)==extra.loc[ds,['files','size','sha256']].to_dict()
        assert hashlist(digest(DEST/f.name)for f in files)==principal.loc[ds,'seal']
        assert len(files)==principal.loc[ds,'n']
        yield ds,[f.stem for f in files]


def legacy(k):
    p=VIEWS/'inputs'/(k+'.npz')
    meta=json.loads((CHECK/(k+'.json')).read_text())
    assert sha(p)==meta['inputs']
    fs=FS[k.split('-')[0]]
    # Historical, already filtered covariances. PhysioNet has three
    # records with 160-Hz rest and three 128-Hz task runs. This call
    # attaches the rest rate only. CLI waveform replay refuses rate changes.
    rates=list(map(int,str(meta['fs']).split('/')))
    assert rates[0]==fs and (set(rates)=={fs}or (k.startswith('phy-')and rates==[160,160,128,128,128]))
    sub=subset(FULL,MOTOR)
    with np.load(p,allow_pickle=False)as z:
        q,x=[measured(z[w],sub)for w in ('rest','task')]
    h,g=models()
    whole=prepare(g,q,fs)
    six=[];lost=[];zero=[]
    for site in MOTOR:
        v=subset(MOTOR,sites(site))
        quiet,task=measured(q,v),measured(x,v)
        act=prepare(h,quiet,fs,site)
        six.append(act.predict(task,site))
        zero.append(h.direct(task,site))
        lost.append(whole.predict(task,site))
    save(PRIOR/(k+'.npz'),six=np.stack(six),lost=np.stack(lost),zero=np.stack(zero),
         intact=whole.predict(x),mixed=len(set(rates))>1)
    return k


def old(workers=3):
    with ProcessPoolExecutor(workers)as pool:
        for ds,ks in previous():
            assert list(pool.map(legacy,ks))==ks
            print(ds,len(ks),flush=True)


def locked(write=False):
    models()
    rows=[]
    for g in [2,3]:
        rows.append(dict(dataset=f'WBCIC_{g}C',**aggregate([HERE/(k+'.npz')for k in keys(g)])))
    for ds,ks in previous():
        rows.append(dict(dataset=ds,**aggregate([PRIOR/(k+'.npz')for k in ks])))
    if write:tab(650,'seal',rows)
    else:assert rows==pd.read_csv(ROOT/'results/S650/seal.csv').to_dict(orient='records')


def check_native(k):
    r=read(k)
    with np.load(HERE/(k+'.npz'),allow_pickle=False)as z:s=dict(z)
    with np.load(flight.OUT/(k+'.npz'),allow_pickle=False)as z:
        t=z['fault'];stream=z['stream']
    six=r['masked_task']-r['masked_first'][:,None]
    assert six.shape==stream.shape==t.shape==s['lost'].shape
    assert t.min()>=0 and t.max()<3000
    yield 'six_S633',s['six'],six
    yield 'intact_S633',s['intact'],r['teacher']
    yield 'lost_S634',s['lost'],r['own']
    yield 'pooled_S634',s['pooled'],r['own']
    yield 'stream_all_S642',s['lost'],stream
    for name,ix in [('before',t<2000),('during',t>=2000)]:
        yield 'stream_'+name+'_S642',s['lost'][ix],stream[ix]


def check_previous(k):
    name=k+'.npz'
    with np.load(PRIOR/name)as z:s=dict(z)
    with np.load(OLD/name)as z:
        ready=z['ready'][2,IND]
        zero=z['zero'][2,IND]
    with np.load(DEST/name)as z:
        keep,quiet,refit=z['keep'],z['quiet'],z['refit']
    yield 'six_S628',s['six'],ready
    yield 'six_S606',s['six'],refit
    yield 'zero_S628',s['zero'],zero
    yield 'intact_S606',s['intact'],keep
    yield 'lost_S606',s['lost'],quiet


def summarize(ds,group,ks,runner):
    stats={}
    for k in ks:
        for name,x,y in runner(k):
            assert x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all()
            u=stats.setdefault(name,[])
            u.append((x.size,float(abs(x-y).sum()),float(abs(x-y).max()),int(((x>0)!=(y>0)).sum())))
    for name,a in stats.items():
        assert len(a)==len(ks)
        n,e,m,d=zip(*a)
        yield dict(dataset=ds,group=group,comparison=name,records=len(ks),decisions=sum(n),
                   mean_error=sum(e)/sum(n),max_error=max(m),changed=sum(d))


def compare():
    locked();seal();flight.seal()
    native=[];proj=[]
    for g in [2,3]:
        for category in ['held','pilot']:
            ks=[k for k in keys(g)if (k.split('-')[1]=='001')==(category=='pilot')]
            native.extend(summarize(f'WBCIC_{g}C',category,ks,check_native))
    for ds,ks in previous():
        mixed=0
        for k in ks:
            with np.load(PRIOR/(k+'.npz'))as z:mixed+=int(z['mixed'])
        proj.extend(dict(**r,mixed_rates=mixed)for r in summarize(ds,'projection',ks,check_previous))
    tab(650,'primary',native);tab(650,'projection',proj)
    for a in (native,proj):
        d=pd.DataFrame(a)
        print(d.groupby('comparison').agg(dict(decisions='sum',changed='sum',max_error='max')))


if __name__=='__main__':
    dict(export=export,run=run,pilot=lambda:[sample(k)for k in ['C2-001-1','C3-001-1']],
         previous=old,seal=lambda:locked(True),compare=compare)[sys.argv[1]](*map(int,sys.argv[2:]))
