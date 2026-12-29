"""S605. Recover the matched onsets from each original recording family.
The raw 0..600 ms features are local rectangles. Within a given offered
pair, only that pair's occurrences contribute to the direct difference.
"""
import hashlib,re,json,zipfile
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from appliance_eeg import regularized_direction
from prompt_calibration import calibrate
from guard_forecast import WEB
from unlit_forecast import OUT as S601,signature as check601
from matrix_views import load,seal,OB,name
from openbmi_table import NATIVE,JOBS
from language_inputs import AUDIT,DATA,CH,TAGS,field
from language_acquire import HOME,ID
from board_records import VIEW,LOW,SITES,runs,segment,DIR,stream,read_sequence
from board_predict import OUT as S602,signature as check602
from unlit_windows import centers
from rotation_decomposition import save
from typing_packets import digest

SAMPLES=BASE/'s605direct'


def remove_constant(z):
    assert z.ndim==4 and z.shape[2]==12
    a=z-z.mean(2,keepdims=True)
    a-=a.mean(3,keepdims=True)
    return a.reshape(*a.shape[:2],-1)


def rectangle(x,t,fs):
    q=(np.arange(13)*fs+19)//20
    assert np.isfinite(x).all()and t.min()>=0 and t.max()+q[-1]<=len(x)
    blocks=[]
    for a,b in zip(q,q[1:]):
        row=x[t[:,:,None]+np.arange(a,b)].mean(2,dtype=float)
        blocks.append(row)
    z=np.stack(blocks,axis=2)
    # Independent reduction at exact half-open time boundaries.
    xx=x[t[0,0]:t[0,0]+q[-1]]
    ref=np.stack([xx[a:b].mean(0,dtype=float)for a,b in zip(q,q[1:])])
    np.testing.assert_allclose(z[0,0],ref,rtol=1.e-12,atol=1.e-9)
    return remove_constant(z),centers(z[:,:,:5])


def train(x,y):
    y=y.ravel().astype(bool)
    z=x.reshape(-1,x.shape[-1]).astype(float)
    w=regularized_direction(z,y)
    np.testing.assert_allclose(w,calibrate(z,y)[0],rtol=1.e-7,atol=1.e-7)
    return w


def match(k,x,t):
    with np.load(LOW/(k+'.npz'))as z:
        np.testing.assert_array_equal(z['tick'],t)
        np.testing.assert_allclose(z['raw'],x,rtol=1.e-12,atol=1.e-10)
        n=int(z['training'])
        A=z['table'][:n]
    y=None
    if n:
        with np.load(VIEW/'cal'/(k+'.npz'))as z:
            y=A[np.arange(n),:,z['y']]
    return n,y


def write(k,x,w,rate,period):
    scores=x@w
    assert np.isfinite(scores).all()
    save(SAMPLES/(k+'.npz'),scores=scores,weight=w,rate=rate,period=period)


def first():
    seal(OB,True)
    for p,v in JOBS:
        if p<=2:continue
        key=f'Lee_{p}_{v}'
        for stage in ('train','test'):
            f=name(OB,p,v,stage)
            with np.load(NATIVE/'mapping'/f)as z:
                src=z['source']
                if stage=='train':y=z['source_order']
                t=z['t'].reshape(-1,60)
            a=load('wave',f)
            u=a['sums'][:,4:16,:]*(a['scale']/50.)
            x=remove_constant(u.reshape(-1,60,12,4))
            ref=remove_constant(a['x'].reshape(-1,60,12,4))
            np.testing.assert_allclose(x,ref,rtol=1.e-8,atol=2.e-9)
            x=x.reshape(-1,48)[np.argsort(src)].reshape(-1,60,48)
            if stage=='train':
                w=train(x,y)
            else:
                with np.load(S601/'packs'/(key+'.npz'))as old:np.testing.assert_array_equal(t,old['tick'])
                write(key,x,w,1000,12)
    print('Lee direct',flush=True)


def copy():
    bank={item['file'].rsplit('/',1)[-1][:-4]:item for item in
                  (json.loads(r)for r in (HOME/'manifest.ndjson').read_text().splitlines())}
    d=pd.read_csv(AUDIT/'files.csv')
    for (panel,i),g in d[d.phase=='copy'].groupby(['condition','person']):
        inputs={}
        records={}
        for f in g.itertuples():
            key=f'{panel}_{i}_{f.prompt}'
            b=bank[f.key]
            raw=(HOME/ID/b['file']).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==b['sha256']==f.file_hash
            L=int(re.search(rb'HeaderLen=\s*(\d+)',raw[:256])[1])
            h=raw[:L].decode('latin1')
            names=field(h,'ChannelNames').split()[1:]
            width=int(re.search(r'StatevectorLen=\s*(\d+)',h)[1])
            u=np.frombuffer(raw,dtype=np.dtype([('x','<f4',32),('unused','u1',width)]),offset=L)
            a=u['x'][:,[names.index(j)for j in CH]]
            with np.load(S601/'packs'/(key+'.npz'))as z:t=z['tick']
            inputs[f.prompt]=rectangle(a,t,256)[0]
            records[f.prompt]=f.key
        for j in (0,1):
            with np.load(DATA/'design'/(records[1-j]+'.npz'))as z:y=z['flags']
            w=train(inputs[1-j],y)
            write(f'{panel}_{i}_{j}',inputs[j],w,256,WEB[panel])
    print('ds005028 direct',flush=True)


def patients():
    data={}
    for r in runs(BASE):
        if r.tag=='char':continue
        k=f'{r.tag}-{r.person:02}-{r.run:02}'
        t,_=segment(r.codes,r.trial,r.rep)
        x=r.X[:,[r.channels.index(q)for q in SITES]]
        z,a=rectangle(x,t,r.fs)
        n,y=match(k,a,t)
        data[k]=(z,n,y)
    d=pd.read_csv(VIEW/'files.csv')
    for (tag,p),g in d[d.panel!='noble'].groupby(['panel','person']):
        inputs=[data[q.key]for q in g.itertuples()if q.calibration]
        w=train(np.vstack([a[:b]for a,b,c in inputs]),np.concatenate([c for a,b,c in inputs]))
        for q in g[g.assessment>0].itertuples():
            x,n,y=data[q.key]
            write(q.key,x[n:],w,256,12)
    print('BNCI direct',flush=True)


def noble():
    d=pd.read_csv(VIEW/'files.csv')
    for p,g in d[d.panel=='noble'].groupby('person'):
        path=DIR/'original'/f'Subject-{p}.zip'
        with zipfile.ZipFile(path)as z:
            def native(f):return stream(z.read(path.stem+'/'+f+'.ov'))
            original=[native(f'calibration-signal{j}')for j in (1,2)]
            for ch,rows in g.groupby('setting'):
                inputs=[]
                for j,r in enumerate(original):
                    ref=native(f'run-3-raw-{ch}')
                    ix=[r.labels.index(s)for s in ref.labels]
                    n=(3,5)[j]
                    tick=read_sequence(r.T,n,12)[3]
                    t=np.rint(tick*500).astype(int).reshape(n,-1)
                    x,a=rectangle(r.X[:,ix],t,500)
                    k=f'noble-{p:02}-{ch}-{j}'
                    count,y=match(k,a,t)
                    assert count==n
                    inputs.append((x,y))
                w=train(np.vstack([u[0]for u in inputs]),np.concatenate([u[1]for u in inputs]))
                for q in rows[rows.assessment>0].itertuples():
                    u=native(f'run-{q.run}-raw-{ch}')
                    assert u.labels==ref.labels
                    with np.load(LOW/(q.key+'.npz'))as f:t=f['tick']
                    x,a=rectangle(u.X,t,500)
                    assert match(q.key,a,t)[0]==0
                    write(q.key,x,w,500,12)
    print('Noble direct',flush=True)


def signature():
    return digest(list(SAMPLES.glob('*.npz')))


def run():
    for fn,p in [(check601,601),(check602,602)]:
        assert fn()==pd.read_csv(ROOT/f'results/S{p}/seal.csv').iloc[0].to_dict()
    first();copy();patients();noble()
    g=signature();assert g['files']==326
    tab(605,'direct',[g]);print(g)


if __name__=='__main__':run()
