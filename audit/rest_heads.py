"""S575. Refit all seven known failure masks in the frozen Forenzo folds."""
from concurrent.futures import ProcessPoolExecutor
import json
from io import BytesIO
from zipfile import ZipFile
from hashlib import sha256
import numpy as np
from scipy.linalg import helmert
from rest_sources import legacy, BASE, digest, tab
from rest_mdm import FULL, MOTOR, measured, subset, fit, spline

DEST=BASE/'s575model'


def train_cache():
    with ZipFile(legacy(913))as z:
        data=z.read('assets/forenzo-cache/Forenzo-Inputs.json')
    assert sha256(data).hexdigest()=='fedf16279e83315a6e3b13596be976208e6bc03a324f7f93cdc4445f3a3ca082'
    plan=json.loads(data)
    packs={}
    for row in plan['inputs']:
        p=row['person']
        i=int(p[1:])
        f=legacy(1865+i)
        assert digest(f)==row['sha256']
        with ZipFile(f)as z:
            bb=z.read(f'mi_cache/Forenzo/{p}.npz')
            receipt=json.loads(z.read(f'mi_source_receipts/{p}.json'))
        assert receipt['person']==p and sha256(bb).hexdigest()==receipt['features_sha256']
        with np.load(BytesIO(bb))as a:
            assert list(a['channels'])==FULL and set(a['task'])=={'MI'}
            b=a['valid_windows'][:,0].astype(bool)
            x=a['cov'][:,0].astype(float)
            np.testing.assert_array_equal(b,np.isfinite(x).all((1,2)))
            packs[i]=(measured(x[b],helmert(14)),a['hand'][b])
    return plan,packs


def build(fold):
    plan,boxes=train_cache()
    who=plan['folds'][str(fold)]
    train=who['train']
    assert set(train).isdisjoint(who['test']+who['calibration'])
    n=[len(boxes[i][1])for i in train]
    x=np.concatenate([boxes[i][0]for i in train])
    y=np.concatenate([boxes[i][1]for i in train])
    g=np.repeat(train,n)
    with ZipFile(legacy(915))as z:
        original=np.load(BytesIO(z.read('results/Seven-Source-Refit.npz')))
    assert list(original['channels_7'])==MOTOR
    assert list(original['channels_14'])==FULL
    h={}
    r={'fold':fold,'people':len(train),'trials':len(y),'right':int(y.sum())}
    seven=measured(x,subset(FULL,MOTOR))
    for name,target,code in [('full',x,'original_14'),('intact',seven,'source_7_direct')]:
        inv,s=fit(target,y,g)
        for key,a in [('inverse',inv),('scale',s)]:
            b=original[code+'_'+key][fold-1]
            d=np.max(abs(a-b));assert d<1e-9,d
            r[name+'_'+key+'_error']=d
            h[name+'_'+key]=b
    for q in MOTOR:
        reduced=measured(seven,subset(MOTOR,[k for k in MOTOR if k!=q]))
        h[q+'_inverse'],h[q+'_scale']=fit(reduced,y,g)
    return h,r


def run():
    with ProcessPoolExecutor(3)as ex:out=list(ex.map(build,range(1,6)))
    h={k:np.stack([r[0][k]for r in out])for k in out[0][0]}
    DEST.mkdir(parents=True,exist_ok=True)
    h['spline']=np.stack([spline(i)for i in range(7)])
    f=DEST/'heads.npz'
    np.savez_compressed(f,**h)
    tab(575,'refit',[r[1]for r in out])
    tab(575,'head_seal',[dict(file=digest(f),masks=7,folds=5)])
    print('recomputed frozen 14 and 7, directly fitted 35 masks',digest(f))


if __name__=='__main__':run()
