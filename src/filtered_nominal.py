"""S542. A conventional band and a single nominal lag. No exact overlap search."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.signal import butter,sosfiltfilt
from first_order import BASE,tab
from won_blind import original,projection,windows,center,complete
from verify_won_blind import check
from rotation_decomposition import save
from prompt_calibration import calibrate
from typing_packets import digest

OUT=BASE/'s542out'
VIEWS=BASE/'s542waves'
CASES=['recorded','shared','independent','scramble','completed']
SOS=butter(4,[1,10],btype='bandpass',fs=512,output='sos')


def salience(x):
    """Larger if the closest one-step window correlation is smaller."""
    if x.ndim!=2 or len(x)<2 or x.shape[1]<=13 or not np.isfinite(x).all():raise ValueError('window matrix')
    def unit(z):
        a=z.astype(float)
        a-=a.mean(1,keepdims=True)
        b=np.linalg.norm(a,axis=1,keepdims=True)
        return np.divide(a,b,out=np.zeros_like(a),where=b>0)
    v=unit(x[:,13:])@unit(x[:,:-13]).T
    np.fill_diagonal(v,-np.inf)
    return -np.maximum(v.max(0),v.max(1))


def prepare(k):
    x,s,t,y=original(k)
    name=f'{k:03d}.npz'
    i,=np.flatnonzero(s=='Pz')
    split=int(t[19,-1]+t[20,0])//2
    waves={};maps={};erp=[]
    rng=np.random.default_rng([542,k,0])
    for h,(a,b)in enumerate([(0,split),(split,len(x))]):
        v=t[20*h:20*(h+1)]-a
        upper,keep,ok=complete(v)
        filt=sosfiltfilt(SOS,x[a:b].astype(float),axis=0)
        X=projection(filt,v)
        np.testing.assert_array_equal(X,projection(filt,upper)[keep])
        erp.append(X)
        obs=windows(filt[:,i],v)[:,::4]
        completed=windows(filt[:,i],upper)[:,::4]
        np.testing.assert_array_equal(obs,completed[keep])
        white=sosfiltfilt(SOS,rng.standard_normal(b-a))
        shared=windows(white,v)[:,::4]
        ind=sosfiltfilt(SOS,rng.standard_normal((300,615+2048)),axis=1)
        independent=center(ind[:,1024:1024+615])[:,::4]
        scramble=rng.permuted(obs,axis=1)
        for j,view in enumerate([obs,shared,independent,scramble,completed]):
            q=np.random.default_rng([542,k,h,j+1]).permutation(len(view))
            m=CASES[j]+str(h)
            waves[m]=view[q];maps[m]=q
        maps['keep'+str(h)]=keep
        maps['ok'+str(h)]=ok
    save(VIEWS/name,**waves)
    save(OUT/'keys'/name,**maps)
    save(OUT/'erp'/name,x=np.concatenate(erp),y=y.ravel())


def calls(k):
    f=f'{k:03d}.npz'
    with np.load(VIEWS/f)as z:scores={name:salience(z[name])for name in z.files}
    save(OUT/'blind'/f,**scores)


def physiology(k):
    f=f'{k:03d}.npz'
    with np.load(OUT/'erp'/f)as z:x=z['x'];y=z['y']
    predictions=[];estimates=[];error=[]
    for h in (0,1):
        test=np.arange(600)//300==h
        w,err=calibrate(x[~test],y[~test])
        predictions.append(x[test]@w);estimates.append(w);error.append(err)
    save(OUT/'wave'/f,score=np.concatenate(predictions),w=np.stack(estimates),error=np.array(error))


def run():
    check()
    people=range(1,56)
    with ProcessPoolExecutor(3)as pool:
        for op in (prepare,calls,physiology):
            for j,_ in enumerate(pool.map(op,people),1):
                if j%25==0:print(op.__name__,j,flush=True)
    tab(542,'inputs',[dict(kind=g,**digest(list(q.glob('*.npz'))))for g,q in
             [('anonymous',VIEWS),('key',OUT/'keys'),('erp',OUT/'erp')]])
    m=digest(list((OUT/'blind').glob('*.npz'))+list((OUT/'wave').glob('*.npz')))
    tab(542,'seal',[m]);print(m)


if __name__=='__main__':run()
