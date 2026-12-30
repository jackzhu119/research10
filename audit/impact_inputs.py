"""S654-655. Matched, chronologically ordered samples at the inherited cutoff."""
from pathlib import Path
from functools import lru_cache
import numpy as np,pandas as pd,json
from forecast_lock import SETS,exposure,load,TS,ROOT,BASE,tab,save,aggregate,measured,subset,MOTOR,VIEWS,CHECK,sha,FULL
from direct_six import HERE,PRIOR
from rest_state import Model,sites
from personal_quiet import Personal
from shu_archive import EV

A=BASE/'s654pre'
B=BASE/'s655pre'
MID=BASE/'s650model/model6.npz'
ALL=list(SETS)+['Graz2a']
LATE='WBCIC_2C_late'


def roster(panel):
    if panel=='Graz2a':
        return [([f'graz-{i:02d}-{v}'for v in [1,2]],[True])for i in range(1,10)if i!=4]
    chronological=load(panel)
    z=[exposure(panel,i+2)for i in range(SETS[panel][0])]
    np.testing.assert_array_equal([v for k,v in z],chronological['valid'])
    return z


def path(k,labels=False):
    if k.startswith('C2-'):
        meta=json.loads((TS/'meta'/(k+'.json')).read_text())
        folder='truth'if labels else 'signal'
        f=TS/folder/(k+'.npz')
        assert meta['key']==k and sha(f)==meta[folder]
        assert sha(EV/(k+'.bdf'))==meta['events']
    else:
        meta=json.loads((CHECK/(k+'.json')).read_text())
        f=VIEWS/('labels'if labels else 'inputs')/(k+'.npz')
        assert k==meta['key'] and sha(f)==meta['truth'if labels else 'inputs']
    return f


def target(k):
    with np.load(path(k,True),allow_pickle=False)as z:
        y=z['hand'if k.startswith('C2-')else'y'].astype(int)
    assert set(y)=={0,1}
    return y


def signal(k,window='task'):
    with np.load(path(k),allow_pickle=False)as z:
        if k.startswith('C2-'):return z['first'],z[window]
        return tuple(measured(z[t],subset(FULL,MOTOR))for t in ['rest',window])


def verify_old():
    t=pd.read_csv(ROOT/'results/S650/seal.csv').set_index('dataset')
    for panel,src,fmt in [('WBCIC_2C',HERE,'C2-*.npz'),('Lee1_test',PRIOR,'lee-*-1-test.npz'),
                            ('Lee2_test',PRIOR,'lee-*-2-test.npz')]:
        assert aggregate(list(src.glob(fmt)))==t.loc[panel].to_dict()
    assert sha(MID)==pd.read_csv(ROOT/'results/S650/bank.csv').iloc[0].sha256


def forecast6(panel):
    model=Model(MID)
    frozen=load(panel)['offset']
    keys=[];error=0.
    for i,(names,eligible)in enumerate(roster(panel)):
        for t,k in enumerate(names):
            q,x=signal(k)
            qq=[];xx=[]
            for site in MOTOR:
                p=subset(MOTOR,sites(site))
                qq.append(model.direct(measured(q,p),site))
                xx.append(model.direct(measured(x,p),site))
            qr=np.stack(qq);raw=np.stack(xx)
            np.testing.assert_allclose(qr.sum(1)/52.,frozen[i,t],rtol=0,atol=1.e-10)
            prior=HERE if panel=='WBCIC_2C'else PRIOR
            with np.load(prior/(k+'.npz'))as z:
                error=max(error,float(np.max(np.abs(z['six']-(raw-frozen[i,t,:,None])))))
                # S652 already compares the direct six-lead replay and projected scores at 1e-8.
                np.testing.assert_allclose(z['six'],raw-frozen[i,t,:,None],atol=1.e-8,rtol=0)
                np.testing.assert_array_equal(z['six']+frozen[i,t,:,None]>0,raw>0)
                np.testing.assert_array_equal(z['six']>0,raw>frozen[i,t,:,None])
                if prior==PRIOR:np.testing.assert_array_equal(z['zero']>0,raw>0)
            f=A/(k+'.npz')
            save(f,quiet=qr,raw=raw)
            keys.append(f)
    return dict(panel=panel,max_abs_replay=error,flips=0,**aggregate(keys))


def previous_model(panel):
    window='late'if panel==LATE else 'task'
    obs=roster(panel.removesuffix('_late'))
    paths=[]
    for names,valid in obs:
        for before,now,use in zip(names,names[1:],valid):
            if not use:continue
            q,s=signal(before,window)
            a,x=signal(now,window)
            head=Personal(s,target(before),q)
            state=head.prepare(a)
            z=head.apply(x,state)
            f=B/panel/(now+'.npz')
            save(f,weight=head.weight,root=head.root,bias=head.bias,**{'state_'+k:v for k,v in state.items()},**z)
            paths.append(f)
    assert len(paths)=={'OpenBMI':53,'WBCIC_2C':91,'Graz2a':8}[panel.removesuffix('_late')]
    return dict(panel=panel,people=len(obs),**aggregate(paths))


def check_seal(n,panel):
    place=A if n==654 else B/panel
    pat=('lee-*.npz'if panel=='OpenBMI'else'C2-*.npz')if n==654 else '*.npz'
    m=pd.read_csv(ROOT/f'results/S{n}/seal.csv').set_index('panel').loc[panel]
    assert aggregate(list(place.glob(pat)))==m[['files','size','sha256']].to_dict()


if __name__=='__main__':
    verify_old()
    tab(654,'seal',[forecast6(k)for k in SETS])
    tab(655,'seal',[previous_model(k)for k in ALL+[LATE]])
