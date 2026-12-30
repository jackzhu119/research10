"""S657 compares prospective test designs, never rescores EEG."""
from pathlib import Path
import numpy as np,pandas as pd,zipfile,io
from scipy.io import loadmat
from position_verify import inputs
from first_order import ROOT,BASE,tab
from rotation_decomposition import save
from typing_packets import digest
from slot_risk import prepare,profile,simulate
from shu_archive import sha

DATA=BASE/'s657risk'


def contest(which):
    name='labels'+which+'.zip'
    f=BASE/'research/s184'/name
    other=BASE/'impact_search'/('graz_sol'+which[:1]+'.zip')
    assert f.read_bytes()==other.read_bytes()
    z=zipfile.ZipFile(f)
    return {k[:-4]:loadmat(io.BytesIO(z.read(k)),simplify_cells=True)['classlabel'].astype(int)
            for k in z.namelist()}


def jobs():
    for panel,unit,phase,a,b in inputs():
        yield panel,unit,phase,'held_people',a[::2],a[1::2]
    a=contest('')
    assert len(a)==18
    def stack(rows):return np.stack(list(rows))
    yield 'Graz2a','item',2,'held_visit',stack(a[f'A{i:02d}T']for i in range(1,10)),stack(a[f'A{i:02d}E']for i in range(1,10))
    v=contest('2b')
    assert len(v)==45
    for j in (4,5):
        def sample(t):
            return stack(v[f'B{i:02d}0{t}'+('T'if t==3 else'E')][:120]for i in range(1,10))
        yield 'Graz2b','prefix',j,'held_visit',sample(3),sample(j)


def evaluate(i,panel,unit,phase,split,train,held):
    a,y,p=prepare(train,held,[657,i])
    state=profile(a,y,p)
    info=dict(panel=panel,unit=unit,phase=phase,split=split,train=len(train))
    sims=simulate(a,y,p,[657,i,1])
    f=DATA/f'{panel}_{unit}_{phase}.npz'
    save(f,training_guesses=a,actual=y,balanced=p,replicates=sims)
    checks=[]
    for z,mode in enumerate(['ind','balanced']):
        draws=sims[:,z]
        n=len(draws)
        mean=draws.mean();sd=draws.std(ddof=1)
        mid=state['expected'];scale=state[mode+'_sd']
        varse=((draws-mid)**2).std(ddof=1)/np.sqrt(n)
        pwin=np.mean(draws-state['constant']>1.e-12)
        assert draws.max()<=state[mode+'_max']+1.e-10
        if scale<1.e-10:assert np.allclose(draws,mid,atol=1.e-10,rtol=0)
        state.update({mode+'_beat_constant':pwin,mode+'_mcse':(pwin*(1-pwin)/n)**.5,
                       mode+'_p95':np.quantile(draws,.95,method='inverted_cdf')})
        delta=mean-mid
        err=np.mean((draws-mid)**2)-scale**2
        checks.append(dict(**info,mode=mode,n=n,mean=mean,mean_error=delta,sd=sd,sd_error=sd-scale,
                          standardized_mean=delta*np.sqrt(n)/scale if scale>1.e-10 else 0.,
                          standardized_variance=err/varse if varse>1.e-14 else 0.))
    return dict(**info,**state),checks,dict(**info,**digest([f]))


if __name__=='__main__':
    rows=[];checks=[];files=[]
    for i,job in enumerate(jobs()):
        print(i,*job[:3],flush=True)
        r,c,f=evaluate(i,*job);rows.append(r);checks.extend(c);files.append(f)
    assert len(rows)==30
    tab(657,'risk',rows);tab(657,'verification',checks);tab(657,'seal',files)
