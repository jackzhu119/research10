"""S540. Joint cross-day score and frozen design-only competitors."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from first_order import BASE,tab
from zheng_blind import CASES,tasks,features_for,load
from verify_zheng_blind import check,calls
from layout_prior import unordered
from prompt_calibration import calibrate
from typing_packets import digest
from rotation_decomposition import save

OUT=BASE/'s540out'
METHODS=['interior','spaced','masked_eeg','spaced_eeg']
CLOCKS=['explicit',*CASES]


def predict(job):
    p,files=job
    values={k:[]for k in CLOCKS}
    usable=[]
    weights=[];errors=[];primary=[]
    # The two recorded dates remain disjoint for both feature fitting and scoring.
    for f in (0,1):
        a=files[3*(1-f):3*(1-f)+3]
        b=files[3*f:3*f+3]
        assert len(a)==len(b)==3 and not (set(a)&set(b))
        x=features_for(a);y=load(a)['y'].ravel()
        w,err=calibrate(x,y)
        weights.append(w);errors.append(err)
        for file in b:
            v=features_for([file])@w
            primary.append(v)
            active=[]
            for name in CLOCKS:
                if name=='explicit':
                    group=np.repeat(np.arange(14),100)
                    clock=np.tile(np.arange(100),14)
                else:
                    group,clock=calls(file,name)
                # 'calls' applies the inverse random storage permutation.
                # Randomize once more to ensure neither sort order nor implicit
                # batch boundaries are passed to the clock-based readout.
                q=np.random.default_rng([540,int(file)]).permutation(1400)
                scores,bits=unordered(v[q],group[q],clock[q])
                ix=np.argsort(q)
                values[name].append(scores[ix])
                active.append(bits[ix])
            usable.append(np.stack(active,1))
    save(OUT/'scores'/f'{p:03d}.npz',weights=np.stack(weights),errors=np.array(errors),eeg=np.concatenate(primary),
           valid=np.concatenate(usable),**{m:np.concatenate(v)for m,v in values.items()})


def run():
    check()
    jobs=tasks()
    assert all(np.array_equal(f,np.arange(6)+6*(p-1))for p,f in jobs)
    with ProcessPoolExecutor(2)as pool:
        for j,_ in enumerate(pool.map(predict,jobs),1):
            if j%5==0:print('cross-day',j,flush=True)
    m=digest(list((OUT/'scores').glob('*.npz')))
    tab(540,'seal',[m]);print(m)


if __name__=='__main__':run()
