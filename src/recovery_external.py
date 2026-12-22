"""S262. Context-based validation on fixed non-overlapping or physical-time crops."""
from pathlib import Path
import hashlib,sys,zipfile,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from physio_clock import edf
from grip_native import load_subject,ROOT
from band_recovery import solve,square,quadratic,decompose
from thapa_history import corrected
SITES=['C3','CAR','local']
def views(x,names):
    labels=[s.upper() for s in names]
    c3=x[labels.index('C3')].astype(float)
    adj=np.mean([x[labels.index(k)]for k in ['C1','C5','FC3','CP3']],axis=0,dtype=float)
    return np.stack([c3,c3-x.mean(0,dtype=float),c3-adj])
def nonoverlap(x,N):
    n=x.shape[-1]//N
    return x[:,:n*N].reshape(len(SITES),n,N).transpose(1,0,2)
def evaluate(x,fs):
    n=fs//2;N=5*n;u=np.sqrt(n)
    g=solve(n,N,fs)
    if x.shape[-1]!=N or not np.isfinite(x).all():raise ValueError
    v=x[...,g.l:g.l+n]
    z=(v@g.F.T)/u
    t=np.fft.rfft(x,axis=-1)
    f=np.fft.rfftfreq(N,1/fs)
    # Integer bins avoid comparing floats at named frequency boundaries.
    kk=np.arange(len(f))
    t[...,(kk*fs<14*N)|(kk*fs>=32*N)]=0
    long=np.fft.irfft(t,n=N,axis=-1)
    band=long[...,g.l:g.l+n]
    y=(band@g.F.T)/u
    np.testing.assert_allclose(y,x@g.B.T/u,atol=1.e-9,rtol=1.e-9)
    estimators={k:(z@m.T,y@m.T)for k,m in g.operators().items()}
    W=np.hanning(n)
    for k,m in [('padding',g.white),('bridge',g.bridge),
                ('hann',g.F*W/W.mean()),('hann_rms',g.F*W/np.sqrt(np.mean(W*W)))]:
        estimators[k]=(v@m.T/u,band@m.T/u)
    r=np.arange(n)-(n-1)/2
    def detrend(x):
        a=x-(x[...,-1:]-x[...,:1])/(n-1)*r
        return a@g.F.T/u
    estimators['endpoint']=(detrend(v),detrend(band))
    den=square(y)+square(z)
    r2=square(np.diff(x,axis=-1))+(x[...,0]-x[...,-1])**2
    band_budget=g.band_budget(z,r2);full_budget=g.full_budget(v,r2)
    if np.any(band_budget<full_budget-1.e-7) or np.any(full_budget<-1.e-7):raise ArithmeticError
    out=[]
    def mean(v):
        return np.nanmean(np.where(den>0,v,np.nan),axis=0)
    for method,risk in decompose(z,y,estimators):
        estimate,pure=estimators[method]
        err=square(estimate-y)
        a=dict(method=method,channel=SITES,n=len(x),zeros=np.sum(den==0,axis=0),
            abs_error=mean(err),abs_pure_loss=mean(square(pure-y)),true_energy=mean(square(y)),
            **{k:mean(a)for k,a in risk.items()})
        for full,budget,key,shape,name in [(False,band_budget,'difference',g.S,'band'),
                  (True,full_budget,'bridge',g.gap_shape,'crop')]:
            if not full and method not in g.operators():continue
            u0=estimators[key][0]
            error=square(u0-y)
            radius2=np.linalg.eigvalsh(shape)[-1]*np.maximum(0,budget)/n
            if np.any(error>radius2+1.e-7):raise ArithmeticError('exceeds certified bound')
            slack=g.score_margin(u0,estimate,budget,full)
            # Actual squared loss gap is bounded below by this extremal margin.
            if np.any(err-error<slack-1.e-7):raise ArithmeticError('score bound')
            a[name+'_certificate']=mean(slack>0)
            a[name+'_win']=mean(err>error)
            a[name+'_radius2']=mean(radius2)
            a[name+'_attainment']=mean(np.divide(error,radius2,out=np.full_like(err,np.nan),where=radius2>0))
        out.append(pd.DataFrame(a))
    return pd.concat(out,ignore_index=True)
def inventory(jobs):
    files={}
    for key in ['PhysioNet-Original','PhysioNet-Other']:
        p=json.loads((jobs/(key+'.json')).read_text())
        rec={r['name']:r for r in map(json.loads,(jobs/(key+'.ndjson')).read_text().splitlines())}
        for i,v in enumerate(p['groups']):
            ack=rec[f'{key}-{i+1:04}.zip']
            assert ack['remote'] and ack['bytes_read']
            for a in v:
                if not a['source'].endswith('.edf'):continue
                tag=Path(a['source']).name
                if tag in files and files[tag]!=a['sha256']:raise ValueError
                files[tag]=a['sha256']
    assert len(files)==1526
    return files
def physio_one(args):
    arc,pid,names=args;rows=[];q=[]
    with zipfile.ZipFile(arc)as z:
        for j in range(1,15):
            name=f'S{pid:03}R{j:02}.edf';buf=z.read(f'files/S{pid:03}/'+name)
            if hashlib.sha256(buf).hexdigest()!=names[name]:raise IOError('Source mismatch')
            x,channels,cues,info=edf(InMemory(buf))
            fs=cues.fs
            assert fs in [128,160] and len(channels)==64
            g='rest'if j<3 else ('execution'if j%2 else 'imagery')
            data=nonoverlap(views(x,channels),5*fs//2)
            summary=evaluate(data,fs)
            rows.append(summary.assign(person=pid,phase=g,fs=fs,run=j,study='PhysioNet'))
            q.append(dict(person=pid,run=j,fs=fs,phase=g,n=len(data),samples=x.shape[-1],rails=info['at_rail'],
                          flat=info['flat_channels'],file_sha256=names[name]))
    return pd.concat(rows,ignore_index=True),pd.DataFrame(q)
class InMemory:
    def __init__(self,b):self.b=b
    def read_bytes(self):return self.b
def phy(base,jobs,arc,workers=4):
    out=base/'s262';out.mkdir(exist_ok=True)
    f=inventory(jobs)
    with ProcessPoolExecutor(workers)as pool:
        a,b=[pd.concat(items,ignore_index=True)for items in zip(*pool.map(physio_one,[(arc,k,f)for k in range(1,110)]))]
    assert len(b)==1526
    a.to_csv(out/'physio.csv',index=False);b.to_csv(out/'physio_qc.csv',index=False)
    print(b.groupby(['fs','phase']).n.agg(['size','sum']))
def grip(base,code,ids,header):
    out=base/'s262';out.mkdir(exist_ok=True)
    ref=base/'restore'/code
    for pid in ids:
        s,t,r,labs,checks=load_subject(base,pid,source=ref,metadata=header)
        pd.testing.assert_frame_equal(s,pd.read_csv(base/f's247/g{pid:02}.csv'))
        pd.testing.assert_frame_equal(checks,pd.read_csv(base/f's247/g{pid:02}.sha'))
        vals={'rest':nonoverlap(views(r[:62],labs[:62]),2500),'led':[],'touch':[]}
        for h,ev in zip(t,s.itertuples(),strict=True):
            x=views(h['eeg'][:62],labs[:62])
            for key,pos in [('led',ev.led),('touch',ev.touch)]:
                if pos<0:continue
                if pos-1500<0 or pos+1000>9000:raise ValueError('support')
                vals[key].append(x[:,pos-1500:pos+1000])
        a=[]
        for key,u in vals.items():
            x=np.asarray(u)
            print(pid,key,len(x))
            a.append(evaluate(x,1000).assign(person=pid,phase=key,fs=1000,run=0,study='Lomele'))
        pd.concat(a,ignore_index=True).to_csv(out/f'grip{pid:02}.csv',index=False)
def finish(base):
    d=base/'s262';out=ROOT/'results/S262';out.mkdir(exist_ok=True)
    q=pd.read_csv(d/'physio_qc.csv')
    z=q.groupby(['fs','phase']).agg(people=('person','nunique'),files=('file_sha256','size'),unique=('file_sha256','nunique'),
          samples=('samples','sum'),windows=('n','sum'),flat=('flat','sum'),rails=('rails','sum'))
    z.to_csv(out/'physio.csv')
    a=pd.concat([pd.read_csv(k)for k in sorted(d.glob('grip??.csv'))]+[pd.read_csv(d/'physio.csv')],ignore_index=True)
    h=a.groupby(['study','phase','method','channel','person'])
    k=[k for k in a if k not in ['study','phase','method','channel','person','run','fs','n','zeros']]
    v=h[k].mean()
    v['n']=h.n.sum();v['zero']=h.zeros.sum();v=v.reset_index()
    v.to_csv(d/'people.csv',index=False)
    t=v.groupby(['study','phase','channel','method'])
    b=t[k].mean()
    b['trials']=t.n.sum();b['zeros']=t.zero.sum();b['people']=t.person.size()
    b.to_csv(out/'scores.csv')
    w=v[v.channel=='CAR']
    ch={}
    for (study,phase),s in w.groupby(['study','phase']):
        p=s.pivot(index='person',columns='method',values='risk')
        assert len(p)==(14 if study=='Lomele'else 109)
        for ref,new in [('ramp','difference'),('white','difference'),('padding','bridge'),('difference','bridge')]:
            ch[' '.join([study,phase,ref,new])]=p[ref]-p[new]
    assert len(ch)==24
    c=corrected(ch);c.to_csv(out/'tests.csv',index=False)
    print(b.xs('CAR',level='channel').risk.unstack('method').round(6).to_string())
    print(c[['test','estimate','lo','hi','positive','negative','holm_p','holm_sign_p']].round(6).to_string(index=False))
if __name__=='__main__':
    mode,base=sys.argv[1],Path(sys.argv[2])
    if mode=='physio':phy(base,Path(sys.argv[3]),Path(sys.argv[4]),*map(int,sys.argv[5:]))
    elif mode=='grip':grip(base,sys.argv[3],list(map(int,sys.argv[4].split(','))),Path(sys.argv[5]))
    elif mode=='finish':finish(base)
    else:raise ValueError
