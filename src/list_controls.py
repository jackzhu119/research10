"""S543. Measure ranking effects of target-dependent eligibility on fixed scores."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.signal import sosfiltfilt
from first_order import BASE,tab
from filtered_nominal import SOS,salience,original,center,windows,complete,OUT as BEFORE
from verify_filtered_nominal import verify
from rotation_decomposition import save
from typing_packets import digest

OUT=BASE/'s543out'
DRAWS=16


def generate(k):
    name=f'{k:03d}.npz'
    x,_,t,label=original(k)
    split=int(t[19,-1]+t[20,0])//2
    state={}
    for h,(a,b)in enumerate([(0,split),(split,len(x))]):
        r=t[20*h:20*h+20]-a
        ticks,keep,valid=complete(r)
        count=np.where(valid,21,15)
        starts=count.cumsum()-count
        ix=starts[valid,None]+np.arange(21)
        with np.load(BEFORE/'keys'/name)as key,np.load(BEFORE/'blind'/name)as calls:
            order=key['completed'+str(h)]
            scores=calls['completed'+str(h)][np.argsort(order)][ix]
            np.testing.assert_array_equal(key['keep'+str(h)],keep)
        local=(keep.reshape(20,15)-starts[:,None])[valid]
        obs=label[20*h:20*h+20][valid]
        y=local[obs]
        # For each completed sequence check the actual 15 rows exactly.
        for selected,target in zip(local,y):
            cut=np.abs(np.arange(21)-target)
            np.testing.assert_array_equal(np.flatnonzero((cut>3)|(cut==0)),selected)
        white=[];alone=[]
        for draw in range(DRAWS):
            rng=np.random.default_rng([543,k,draw]).spawn(2)[h]
            contiguous=sosfiltfilt(SOS,rng.standard_normal(b-a))
            w=windows(contiguous,ticks)[:,::4]
            independent=sosfiltfilt(SOS,rng.standard_normal((len(ticks),615+2048)),axis=1)
            v=center(independent[:,1024:1024+615])[:,::4]
            white.append(salience(w)[ix])
            alone.append(salience(v)[ix])
        state['real'+str(h)]=scores
        state['shared'+str(h)]=np.stack(white)
        state['independent'+str(h)]=np.stack(alone)
        state['target'+str(h)]=y
        state['selected'+str(h)]=local
        state['valid'+str(h)]=valid
    save(OUT/'scores'/name,**state)


def run():
    verify()
    with ProcessPoolExecutor(3)as pool:
        for i,_ in enumerate(pool.map(generate,range(1,56)),1):
            if i%10==0:print('control scores',i,flush=True)
    h=digest(list((OUT/'scores').glob('*.npz')))
    tab(543,'seal',[h]);print(h)


if __name__=='__main__':run()
