"""S601. Frozen negative-only predictions on locally read raw samples."""
import hashlib,json,re
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from openbmi_native import NATIVE
from openbmi_table import codebook,JOBS,name,OB,digest
from matrix_views import seal as verify,load
from language_inputs import AUDIT,DATA,CH,TAGS,field
from language_acquire import HOME,ID
from rotation_decomposition import save
from unlit_windows import centers,from_samples,eligibility,train_rows,paired
from appliance_eeg import regularized_direction
from prompt_calibration import calibrate

OUT=BASE/'s601out'


def lee_file(book,p,v,phase):
    key=name(OB,p,v,phase)
    with np.load(NATIVE/'mapping'/key)as z:
        tick=z['t'];src=z['source']
        if phase=='train':
            roles=z['source_order'].reshape(-1,60)
            correct=(roles[:,:,None]==book[None]).all(1)
            assert (correct.sum(1)<=1).all()
            target=correct.argmax(1)if correct.sum(1).min()==1 else None
            if target is None:assert not correct.any()
        else:target=None
    w=load('wave',key);t=load('onset',key)
    np.testing.assert_equal(t['t'],tick[src])
    assert t['rate']==1000
    # S565 stored exact sums over bins and channel scales. No baseline used.
    u=centers(w['sums'][:,4:9,:]*(w['scale']/50.))
    reference=centers(w['x'].reshape(len(u),12,4)[:,:5])
    residual=float(abs(u-reference).max())
    np.testing.assert_allclose(u,reference,rtol=1.e-9,atol=2.e-9)
    # Independent direct read of each Pz exposure.
    ix=t['t'][:,None]+np.arange(250)
    raw=w['pz'][ix].reshape(len(u),5,50).sum(-1)
    np.testing.assert_array_equal(raw,w['sums'][:,4:9,2])
    x=u[np.argsort(src)].reshape(-1,60,u.shape[1])
    a=np.broadcast_to(book,(*x.shape[:2],36)).astype(bool)
    clock=tick.reshape(-1,60)
    return (x,a,clock,*eligibility(a,clock,1000),residual),target


def open_file(f,manifest):
    b=manifest[f.key]
    raw=(HOME/ID/b['file']).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==b['sha256']==f.file_hash
    # Only read native EEG here. No role codes or instructions to predict().
    L=int(re.search(rb'HeaderLen=\s*(\d+)',raw[:256])[1])
    h=raw[:L].decode('latin1')
    assert 'DataFormat= float32'in h[:256]or re.search('DataFormat= *float32',h[:256])
    width=int(re.search(r'StatevectorLen=\s*(\d+)',h)[1])
    u=np.frombuffer(raw,dtype=np.dtype([('x','<f4',32),('unused','u1',width)]),offset=L)
    labels=field(h,'ChannelNames').split()[1:]
    samples=u['x'][:,[labels.index(v)for v in CH]]
    with np.load(DATA/'design'/(f.key+'.npz'))as z:a=z['display'].reshape(10,-1,36)
    with np.load(DATA/'clock'/(f.key+'.npz'))as z:
        t=z['tick'].reshape(10,-1)
        assert z['ok'].all()
    x=from_samples(samples,t,256)
    with np.load(DATA/'wave'/(f.key+'.npz'))as z:
        prev=centers(z['coarse'][:,4:9,:]).reshape(x.shape)
    residual=float(np.max(abs(x-prev)))
    scale=abs(prev).max()
    assert residual<max(1.e-4,2.e-6*scale)
    return (x,a,t,*eligibility(a,t,256),residual)


def predict(k,cal,truth,test):
    s,A,T,pos,neg,e=cal
    x,a,t,near,far,d=test
    active=False;u=v=0;err=0.
    w=np.zeros(x.shape[-1]);rows=np.zeros(s.shape[:2],bool)
    if truth is not None:
        z,y,rows=train_rows(s,pos,neg,truth)
        u=int(y.sum());v=len(y)-u
        if u and v:
            w=regularized_direction(z,y)
            alt=calibrate(z,y)[0]
            err=abs(w-alt).max()
            np.testing.assert_allclose(w,alt,rtol=1.e-7,atol=1.e-7)
            active=True
    # Each pair only reads its own doubly protected slots.
    logits,delta,count=paired(x,w,near,far)
    if not active:assert not delta.any()
    key='{panel}_{person}_{visit}'.format(**k)
    save(OUT/'packs'/(key+'.npz'),scores=logits,margin=delta,number=count,active=active,
        weight=w,side=near,far=far,train=rows,tick=t,table=a)
    return dict(**k,key=key,eligible=int(active),training=len(s),positive_side=u,remote=v,
            test=len(x),slots=a.shape[1],candidate_pairs=delta.size,common=(count.min(-1)>0).sum(),
            max_difference=max(d,e),weights=err)


def signature():
    return digest([OUT/'fits.csv',*(OUT/'packs').glob('*.npz')])


def run():
    rows=[]
    verify(OB,True)
    assert digest(list((NATIVE/'mapping').glob('*.npz')))==pd.read_csv(
                 ROOT/'results/S566/seal.csv').set_index('tag').loc['mapping'].to_dict()
    b=codebook()
    for p,v in JOBS:
        if p<=2:continue
        s,y=lee_file(b,p,v,'train');x,_=lee_file(b,p,v,'test')
        rows.append(predict(dict(panel='Lee',person=p,visit=v),s,y,x))
    assert len(rows)==104 and sum(q['eligible']for q in rows)==103
    print('Lee calibration parity OK',flush=True)
    bank={item['file'].rsplit('/',1)[-1][:-4]:item for item in
                  (json.loads(r)for r in (HOME/'manifest.ndjson').read_text().splitlines())}
    a=pd.read_csv(AUDIT/'files.csv')
    for (tag,p),g in a[a.phase=='copy'].groupby(['condition','person']):
        files={q.prompt:q for q in g.itertuples()}
        assert set(files)=={0,1}and tag in TAGS
        batch={i:open_file(q,bank)for i,q in files.items()}
        for j in (0,1):
            tr=files[1-j]
            with np.load(DATA/'design'/(tr.key+'.npz'))as f:y=f['cue']
            rows.append(predict(dict(panel=tag,person=p,visit=j),batch[1-j],y,batch[j]))
    d=pd.DataFrame(rows)
    assert len(rows)==170 and d.key.nunique()==170 and d.test.sum()==4404
    d.to_csv(OUT/'fits.csv',index=False)
    stats=d.groupby('panel').agg(people=('person','nunique'),files=('person','size'),active=('eligible','sum'),
               test_commands=('test','sum'),train_side=('positive_side','sum'),train_remote=('remote','sum'),
               pair_slots=('candidate_pairs','sum'),supported_slots=('common','sum'),
               max_bin_error=('max_difference','max'),max_weight_error=('weights','max')).reset_index()
    tab(601,'fits',stats)
    h=signature();tab(601,'seal',[h])
    print(stats.to_string(index=False));print(h)


if __name__=='__main__':run()
