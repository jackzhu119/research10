"""S140. Native 14-channel extraction, trial crosswalks and frozen source models."""
from contextlib import contextmanager
from pathlib import Path
import sys,tempfile,zipfile,io,hashlib,json
import numpy as np
from scipy.io import loadmat
from scipy.signal import sosfilt,sosfilt_zi,butter
import h5py
import pandas as pd
from multisite_source import ROOT,originals,verified_archive,CORE,WIDE,sample,columns,native_path
from cross_site import subject
from duplication import H,unpack
from zju_source import verify

GEOMETRY=('ea_mdm','ea_fbcsp','slat','sym_equal')
DEEP=('deep','reve')
PREFIX='Research10-Merged/'

def verify_index(base,lookup):
    mapping=pd.read_csv(lookup).set_index('original_path') if lookup is not None else None
    def path(key,entry):
        f=base/mapping.loc[key,'drive_id'] if mapping is not None else base/key
        return verified_archive(f,entry)
    out={}
    for key,entry in originals().items():
        if not key.startswith(PREFIX) or not key.endswith('.zip'):continue
        tag=key.removeprefix(PREFIX)
        if tag.startswith(('Prepared/Train-F','Prepared/Models-','Prepared/Cache-PhysioNet-','Results/PhysioNet-','Prepared/Code.zip')):
            out[tag.split('/')[-1]]=path(key,entry)
    return out

@contextmanager
def legacy(folder):
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp)/'r6geometric'
        root.mkdir()
        with zipfile.ZipFile(folder['Code.zip']) as z:
            for k in ('__init__','engine','geometry','fusion','fit'):
                (root/(k+'.py')).write_bytes(z.read('model/'+k+'.py'))
            (root/'features.py').write_bytes(z.read('common/features.py'))
        sys.path.insert(0,temp)
        try:
            from r6geometric import engine,features
            assert features.CHANNELS==WIDE
            yield engine,features
        finally:sys.path.pop(0)

def load_models(index):
    original={}
    for i in range(1,26):
        with zipfile.ZipFile(index[f'Train-F{i:02}.zip']) as z:
            name=f'F{i:02}.npz';original[name]=H(z.read('mi_cache/Forenzo/'+name))
    models=[]
    for fold in range(1,6):
        with zipfile.ZipFile(index[f'Models-{fold:02}.zip']) as z:
            raw=z.read(f'models/fold{fold}.npz');d=unpack(raw)
            assert d['fold']==fold and list(d['channels'])==WIDE
            assert sorted(np.r_[d['source_ids'],d['calibration_ids'],d['held_ids']])==list(range(1,26))
            for n,f,h in zip(d['source_ids'],d['source_files'],d['source_sha256'],strict=True):
                assert f==f'F{n:02}.npz' and h==original[f]
            models.append((d,H(raw)))
    return models

def phy_index(files):
    result={}
    for k,path in files.items():
        if not k.startswith(('PhysioNet-','Cache-PhysioNet-')):continue
        mode='cov' if k.startswith('Cache') else 'scores'
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if not (name.endswith('/Trial-scores.npz') or (mode=='cov' and name.endswith('.npz'))):continue
                person=int(Path(name).stem[1:]) if mode=='cov' else int(name.split('/')[1][1:])
                if person in result and mode in result[person]:assert result[person][mode]==path
                result.setdefault(person,{})[mode]=path
    assert len(result)==109 and all(len(r)==2 for r in result.values())
    return result

def physionet(ref,p,v,models):
    with zipfile.ZipFile(ref['cov']) as z:
        raw=z.read(f'cache/PhysioNet/S{p:03}.npz');d=unpack(raw)
    index=np.flatnonzero(d['hand']!=-1)
    np.testing.assert_array_equal(v['y'],d['hand'][index])
    np.testing.assert_array_equal(v['event'],d['onset_sample'][index])
    np.testing.assert_array_equal(v['run'],d['run'][index])
    assert list(d['channels'])==WIDE
    scores=[]
    with zipfile.ZipFile(ref['scores']) as z:
        for fold,(_,mh) in enumerate(models,1):
            group=[]
            for lab in ('Trial','Deep','Reve'):
                f=f'PhysioNet/S{p:03}/fold{fold}/{lab}-scores.npz'
                a=unpack(z.read(f))
                assert int(a['fold'])==fold
                for k in ('trial_id','hand','run','session','trial'):np.testing.assert_array_equal(d[k],a[k])
                np.testing.assert_array_equal(a['horizons'],[1,1.5,2,2.5])
                assert np.all(a['common_mask'][index,-1]==15)
                if lab=='Trial':
                    assert mh==a['model_sha256'] and H(raw)==a['input_sha256']
                    cols=[a['methods'].tolist().index(k) for k in GEOMETRY]
                    group.append(a['scores'][index][:,:,cols])
                else:group.append(a['scores'][index,:,None])
            scores.append(np.concatenate(group,axis=-1))
    return d,index,np.stack(scores)

def filtering(x,fs,band):
    sos=butter(4,band,btype='bandpass',fs=fs,output='sos')
    flat=x.reshape(-1,x.shape[-1]).astype(float)
    initial=sosfilt_zi(sos)[:,None,:]*flat[None,:,:1]
    return sosfilt(sos,flat,axis=1,zi=initial)[0].reshape(x.shape)

def covariance(x,fs,marks):
    """Run-wise for HUST, trial-wise with real leading samples for epoched releases."""
    x=np.asarray(x,float)
    assert x.shape[-2]==14 and np.isfinite(x).all()
    a=filtering(x,fs,[1.,40.])
    output=np.empty((len(marks),16,14,14),'f4')
    for b,band in enumerate([(8.,30.),(8.,13.),(13.,20.),(20.,30.)]):
        u=filtering(a,fs,band)
        u-=u.mean(axis=-2,keepdims=True)
        for window in range(4):
            begin=np.asarray(marks)+window*fs//2
            ids=begin[:,None]+np.arange(fs)
            if ids.min()<0 or ids.max()>=x.shape[-1]:raise ValueError('Insufficient window')
            q=u[:,ids].transpose(1,0,2) if x.ndim==2 else u.transpose(0,2,1)[np.arange(len(x))[:,None],ids].transpose(0,2,1)
            q=q-q.mean(axis=2,keepdims=True)
            c=q@q.transpose(0,2,1)
            tr=np.trace(c,axis1=-2,axis2=-1)
            if not (tr>0).all():raise ValueError('Undefined covariance')
            output[:,window*4+b]=c/tr[:,None,None]
    return output

def native(ds,p,v,base,features):
    cache=[];err=0.;seen=[]
    for day,run in dict.fromkeys(zip(v['visit'],v['run'])):
        ix=np.nonzero((v['visit']==day)&(v['run']==run))[0]
        seen.extend(ix)
        if ds=='ZJU':
            folder=base/'incoming'
            phase='calibration' if run==1 else 'feedback'
            verify(folder)
            file=native_path(folder,'ZJU',f'sub-{p:02}/s{day}_{phase}.mat')
            channel=columns(pd.read_csv(folder/'ZJU/62channels_gNautilus.ced',sep='\t').labels,WIDE)
            data=loadmat(file,simplify_cells=True)
            y=data['labels'];sel=np.flatnonzero(y<=2)
            np.testing.assert_array_equal(sel,v['event'][ix])
            x=data['EEG_data'][channel][:,:,sel].transpose(2,0,1)
            y=y[sel]-1;marks=np.full(len(ix),256);fs=256
        elif ds=='Pan':
            path=f'Pan2023-P{p:02}-D{day}.zip'
            meta=originals()['Research10-Cloud-Validation/Source-Data/Pan2023-v1.0.0/'+path]
            with zipfile.ZipFile(verified_archive(base/'pan'/path,meta)) as z:
                key=json.loads(z.read('Native-Timing.json'))
                channel=columns(key['channels'],WIDE)
                raw=z.read(key['publisher_name']);assert H(raw)==key['original_sha256']
                with h5py.File(io.BytesIO(raw)) as h:
                    x=h['data'][()][:,:,channel].transpose(0,2,1)
                    y=h['label'][()].ravel()-1
            marks=np.full(len(ix),750);fs=250
        elif ds=='HUST':
            f=native_path(base/'restore/HUST-Originals','HUST',f'S{p}_session_{day:02}.npz')
            with np.load(f,allow_pickle=False) as z:
                channel=columns(z['channel_names'],WIDE)
                raw=z[f'block_{run:02}_raw'];x=raw[:,channel].T;fs=1000
                marks=np.flatnonzero(np.isin(raw[:,64],[1,2]));y=raw[marks,64]-1
            np.testing.assert_array_equal(marks,v['event'][ix])
        else:raise ValueError(ds)
        np.testing.assert_array_equal(y,v['y'][ix])
        reduced=x[columns(WIDE)] if x.ndim==2 else x[:,columns(WIDE)]
        np.testing.assert_array_equal(sample(reduced,fs,marks),v['wave'][ix])
        matrix=covariance(x,fs,marks)
        if x.ndim==3:
            witness=features.feature_windows(x[:3],fs,int(marks[0]))
            err=max(err,np.max(abs(matrix[:3]-witness)))
        else:
            a=features.feature_windows(x[None,...],fs,int(marks[0]))
            err=max(err,np.max(abs(matrix[0]-a[0])))
        cache.append(matrix)
    assert seen==list(range(len(v['y']))) and err<1.e-6
    return np.concatenate(cache),float(err)

def as_r6(v,ds,p,cov):
    n=len(v['y'])
    return dict(hand=v['y'],run=v['run'],trial=np.arange(n),task=np.full(n,'MI'),session=v['visit'],cov=cov,
          trial_id=np.array([f'{ds}-{p:03}-{i:04}' for i in range(n)]))
