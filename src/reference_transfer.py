"""S264. Transfer frozen short estimators to new sampling and new references."""
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import sys,zipfile,hashlib,re
import numpy as np,pandas as pd,pyedflib
from scipy.signal import fftconvolve
from harmonic_recovery import suite,square
from recovery_external import InMemory,inventory,edf,views,ROOT,corrected

def kernel(fs):
    t=np.arange(-2*fs,2*fs+1)
    w=np.hanning(len(t))
    h=(64*np.sinc(64*t/fs)-28*np.sinc(28*t/fs))*w/fs
    return h-w*(h.sum()/w.sum())

@lru_cache(maxsize=8)
def maps(fs):
    g,p,M=suite(fs);n=g.n
    E=np.pad(np.arange(n),2*n,mode='reflect')
    R=g.B@np.eye(n)[E]
    m=dict(M,reflection=R)
    for tag,op in [('50','line50'),('60','line60'),('both','both')]:
        H=p[op].H
        for k,U in [('ols',g.bridge),('reflect',R),('constant',m['constant'])]:
            m[k+tag]=U-(U@H)@H.T
    for key,B in m.items():np.testing.assert_allclose(B.sum(axis=1),0.,atol=2.e-12)
    G=fftconvolve(g.F,kernel(fs)[None],axes=1)
    assert G.shape==(len(g.F),9*n)
    return g,p,m,G

def frames(x,fs):
    """Grid of S262 first, longer *actual* data on the supported subset."""
    g,p,M,G=maps(fs);n=g.n
    loc=np.arange(x.shape[-1]//(5*n))*5*n+2*n
    j=(loc>=4*n)&(loc+5*n<=x.shape[-1])
    if not j.any():raise ValueError('file too short')
    t=x[...,loc[:,None]+np.arange(-2*n,3*n)]
    X=x[...,loc[j,None]+np.arange(-4*n,5*n)]
    c=t[...,2*n:3*n]
    np.testing.assert_array_equal(c[...,j,:],X[...,4*n:5*n])
    # Center at one sample. Constant signals become exact zero without using a tolerance.
    Y=(t-t[...,:1])@g.B.T/np.sqrt(n)
    Y2=(X-X[...,:1])@G.T/np.sqrt(n)
    return c-c[...,:1],Y,Y2,j

def scores(x,fs,channels):
    g,p,m,G=maps(fs);n=g.n
    c,Y,Y2,j=frames(x,fs)
    z=c@g.F.T/np.sqrt(n)
    rms={'band':square(z),'line50':square(c@p['line50'].H)/n,'line60':square(c@p['line60'].H)/n}
    rows=[]
    for reference,J,y in [('DFT',slice(None),Y),('DFT_matched',j,Y[:,j]),('FIR',j,Y2)]:
        den=square(z[:,J])+square(y)
        cnt=(den>0).sum(1)
        def mean(a):
            u=np.sum(np.where(den>0,a,0),axis=1)
            return np.divide(u,cnt,out=np.full(len(cnt),np.nan),where=cnt>0)
        power={k:mean(w[:,J])for k,w in rms.items()}
        for key,T in m.items():
            a=c[:,J]@T.T/np.sqrt(n)
            err=square(a-y)
            risk=mean(np.divide(err,den,out=np.zeros_like(den),where=den>0))
            for i,channel in enumerate(channels):
                rows.append(dict(channel=channel,reference=reference,method=key,windows=den.shape[1],
                    used=cnt[i],risk=risk[i],absolute=mean(err)[i],**{k:u[i] for k,u in power.items()}))
    return pd.DataFrame(rows)

def moving_read(f):
    with pyedflib.EdfReader(str(f))as r:
        labels=r.getSignalLabels()
        assert len(labels)==35 and labels[32:]==['X','Y','Z'] and np.all(r.getSampleFrequencies()==500)
        assert all(r.getPhysicalDimension(i)=='uV'for i in range(32))
        raw=np.stack([r.readSignal(i,digital=True)for i in range(32)])
        flat=np.ptp(raw,axis=1)==0
        lo=np.array([r.getDigitalMinimum(i)for i in range(32)])
        hi=np.array([r.getDigitalMaximum(i)for i in range(32)])
        rails=((raw==lo[:,None])|(raw==hi[:,None])).sum(1)
        x=np.stack([r.readSignal(i)for i in range(32)])
        np.testing.assert_array_equal(flat,np.ptp(x,axis=1)==0)
        return x,labels[:32],flat,rails,r.readAnnotations()

def moving(base):
    a=pd.read_csv(ROOT/'catalog/source_Moving_motion.csv')
    m=base/'ms'
    b=[];q=[]
    for r in a[a.dataset=='Moving-Original'].itertuples():
        f=m/r.dataset/r.file
        if 'sha256:'+hashlib.sha256(f.read_bytes()).hexdigest()!=r.identity:raise IOError('wrong EDF')
        pid=int(re.search(r'_Subj_(\d+)_',r.file)[1])
        x,names,flat,rails,annotations=moving_read(f)
        meta=pd.read_csv(next((m/'Moving-Meta'/f'sub-{pid}').rglob('*channels.tsv')),sep='\t')
        t=meta.set_index('name').loc[names]
        assert (t.type=='EEG').all()
        q.append(pd.DataFrame(dict(person=pid,name=names,samples=x.shape[1],flat=flat,rails=rails,
                              good=t.status.values=='good',unit='uV')))
        c=names.index('C3');C=x[c]
        channels=['C3','CAR'];z=[C,C-x.mean(0)]
        if not flat[c]:
            z.append(C-x[~flat].mean(0));channels.append('active')
        else:np.testing.assert_allclose(np.diff(z[1]),-np.diff(x.mean(0)),atol=1.e-10)
        b.append(scores(np.stack(z),500,channels).assign(phase='all',person=pid,run=0,study='MOVING'))
    return pd.concat(b,ignore_index=True),pd.concat(q,ignore_index=True)

def person(args):
    arc,pid,manifest=args
    rows=[]
    with zipfile.ZipFile(arc)as z:
        for j in range(1,15):
            name=f'S{pid:03}R{j:02}.edf'
            buf=z.read(f'files/S{pid:03}/'+name)
            if hashlib.sha256(buf).hexdigest()!=manifest[name]:raise IOError(name)
            x,names,cues,info=edf(InMemory(buf))
            phase='rest'if j<3 else ('execution'if j%2 else 'imagery')
            t=scores(views(x,names)[1:2],cues.fs,['CAR'])
            rows.append(t.assign(study='PhysioNet',person=pid,run=j,phase=phase))
    return pd.concat(rows,ignore_index=True)

def calibration():
    for fs in [128,160,500]:
        g,p,m,G=maps(fs);n=g.n
        for f in [5.25,13.75,14,14.25,20,31.75,32,32.25,50,50.25,60,60.25]:
            t=(np.arange(9*n)-4*n)*2*np.pi*f/fs
            X=np.column_stack([np.cos(t),np.sin(t)])
            c=X[4*n:5*n]
            for ref,y in [('DFT',g.B@X[2*n:7*n]),('FIR',G@X)]:
                def op(a):return np.linalg.norm(a,ord=2)/np.sqrt(n)
                for key,T in m.items():
                    yield dict(fs=fs,reference=ref,hz=f,method=key,target=op(y),output=op(T@c),error=op(T@c-y))

def summarize(a,q,d):
    out=ROOT/'results/S264';out.mkdir(exist_ok=True)
    check=q.assign(good_constant=q.good&q.flat).groupby('name').agg(n=('person','size'),
        constant=('flat','sum'),marked_good=('good','sum'),constant_marked_good=('good_constant','sum'),
        rails=('rails','sum'),samples=('samples','sum'))
    check.to_csv(out/'quality.csv')
    print('total, constant, marked good and constant',len(q),q.flat.sum(),(q.flat&q.good).sum())
    fields=['study','reference','channel','method','person']
    scores=['risk','absolute','line50','line60','band']
    person=a.groupby(fields+['phase'])[scores].mean().groupby(fields).mean()
    person=person.join(a.groupby(fields)[['windows','used']].sum())
    for k in ['line50','line60']:person[k+'_ratio']=person[k]/person.band
    person.to_csv(d/'people.csv')
    group=person.groupby(fields[:-1])
    t=group[scores].mean().join(group[['windows','used']].sum())
    for k in ['line50','line60']:t[k+'_ratio_median']=group[k+'_ratio'].median()
    t['people']=group.risk.count();t['total']=group.risk.size()
    t['median']=group.risk.median();t['peak']=group.risk.max()
    t.to_csv(out/'scores.csv')
    ch={};other=[]
    for (study,ref,channel),w in person.groupby(fields[:3]):
        if ref=='DFT_matched':continue
        f,o=('50','60')if study=='MOVING'else ('60','50')
        v=w.risk.unstack('method')
        for old,new in [('bridge','ols'+f),('ols'+o,'ols'+f),('line'+f,'ols'+f),
                        ('reflect'+f,'ols'+f),('ramp','difference')]:
            diff=v[old]-v[new]
            if study=='MOVING'and channel=='CAR':
                ch[' '.join([ref,old,new])]=diff
                assert len(diff)==11 and np.isfinite(diff).all()
            else:other.append(dict(study=study,reference=ref,channel=channel,old=old,new=new,n=diff.count(),
                        estimate=diff.mean(),median=diff.median(),positive=(diff>0).sum(),negative=(diff<0).sum()))
    assert len(ch)==10
    c=corrected(ch);c.to_csv(out/'tests.csv',index=False)
    pd.DataFrame(other).to_csv(out/'transfer.csv',index=False)
    pd.DataFrame(calibration()).to_csv(out/'calibration.csv',index=False)
    print(t.xs('CAR',level='channel').risk.unstack('method').T.round(6).to_string())
    print(c[['test','estimate','lo','hi','positive','negative','holm_p','holm_sign_p']].round(7).to_string(index=False))
    print(t.xs('DFT',level='reference').xs('ols50',level='method').round(6).to_string())
def main(base,jobs,arc):
    d=base/'s264';d.mkdir(exist_ok=True)
    f=inventory(jobs)
    with ProcessPoolExecutor(4)as pool:
        b=pd.concat(pool.map(person,[(arc,i,f)for i in range(1,110)]),ignore_index=True)
    cols=['person','run','phase','method']
    old=pd.read_csv(base/'s263/files.csv');v=old[old.channel=='CAR'].set_index(cols).risk.sort_index()
    w=b[b.reference=='DFT'].set_index(cols).risk.sort_index()
    pd.testing.assert_series_equal(v,w.loc[v.index],atol=1.e-11,rtol=1.e-11)
    assert len(v)==1526*11
    z,q=moving(base)
    a=pd.concat([z,b],ignore_index=True)
    a.to_csv(d/'files.csv',index=False);q.to_csv(d/'quality.csv',index=False)
    summarize(a,q,d)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
