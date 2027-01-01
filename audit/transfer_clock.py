"""Held-out Study I. S762 fixed-access readouts and S769 shared layout fits."""
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np,pandas as pd
from terminal_access import (clk,BASE,ROOT,tab,groups,coefficients,seal,one)
from terminal_eval import aggregate
from terminal_inflation import main as exposed
from layout_readout import paired,correct
import layout_equal as eq

FOCUS=[('I','PB'),('I','CB')]
OUT=BASE/'s769fit'
REPLAY=BASE/'s762measures'


def clocks():
    clk.run('I',762)
    assert clk.snapshot('I')==pd.read_csv(ROOT/'results/S762/seal.csv').set_index('panel').loc['I'].to_dict()
    x,t=coefficients('I')
    prior=pd.read_csv(ROOT/'results/S761/coefficient.csv').set_index('panel')
    assert abs(x['I']-prior.loc['K','beta'])<1.e-10
    jobs=[(a,b,x['I'])for a,b in groups('I')]
    assert len(jobs)==13
    with ProcessPoolExecutor(3)as pool:d=pd.DataFrame([s for r in pool.map(one,jobs)for s in r])
    q=d.groupby(['panel','phase','condition','window_samples'],as_index=False).sum()
    assert q.loc[q.phase=='Test','actions'].sum()==948 and q.loc[q.phase=='Train','actions'].sum()==641
    tab(762,'coefficient',t)
    tab(762,'eeg_plan',q.to_dict('records'))
    tab(762,'eeg_seal',[dict(panel='I',**seal('I'))])
    print(q.to_string(index=False))


def layout_task(z):
    g,i,d=z
    a={c:d['Train',c]for c in eq.LAYOUTS[g]}
    b={c:[u for u in v if u['index']!=116]for c,v in a.items()}
    assert len(b['PB'])==len(b['CB'])
    r=[]
    for k in range(len(b['PB'])):
        q={c:[eq.signal(t,True)for j,t in enumerate(h)if j!=k]for c,h in b.items()}
        heads=eq.both(q)
        for c,v in b.items():
            x=v[k];p=eq.signal(x)
            assert len(p['times'])==6 and p['times'].exposures.eq(120).all()
            s=eq.forecast(x,p,heads,OUT)
            assert s['shortest']==s['longest']==116
            r.append(s)
    q={c:[eq.signal(x,True)for x in v]for c,v in a.items()}
    heads=eq.both(q)
    for c in a:
        for x in d['Test',c]:
            s=eq.forecast(x,eq.signal(x),heads,OUT)
            with np.load(eq.name(x,OUT))as t:
                from terminal_access import OUT as plans
                with np.load(clk.name(x,plans))as p:
                    np.testing.assert_allclose(p['stream'],t['margins'][0],atol=1.e-10,rtol=1.e-11)
                    np.testing.assert_array_equal(p['probability'][1,0],t['decision'][0,t['positions'].cumsum()-1])
            r.append(s)
    return r


def states():
    return eq.digest([eq.name(x,OUT)for x in eq.sequence('I')if x['index']!=116])


def layouts():
    eq.verify('I')
    panel=pd.read_csv(BASE/'s754timing/I.csv')
    short=panel[panel.trials!=6]
    assert short['index'].tolist()==[116]and short.trials.tolist()==[5]and short.phase.tolist()==['Train']
    with ProcessPoolExecutor(3)as pool:
        d=pd.DataFrame([s for v in pool.map(layout_task,eq.roster('I'))for s in v])
    assert d.disagreements.sum()==0 and d.files.sum()==264
    u=d.groupby(['panel','condition','phase'],as_index=False).agg(dict(files='sum',commands='sum',
             retained='sum',shortest='min',longest='max',delta='max',disagreements='sum',
             choices='min',head_count='min'))
    tab(769,'fits',u.to_dict('records'));tab(769,'seal',[states()])
    print(u.to_string(index=False))


def score():
    REPLAY.mkdir(exist_ok=True)
    aggregate('I',num=762,focus=FOCUS,out=REPLAY/'clock')
    exposed('I','S762/eeg_seal',REPLAY/'eeg',762,FOCUS)
    tests=[]
    for kind in ['clock','eeg']:
        t=pd.read_csv(ROOT/f'results/S762/{kind}_primary.csv')
        for a in t.itertuples():
            tag=a.outcome+'_'+a.metric if kind=='clock'else a.budget+'_bonus'
            x,y=(a.available,a.same_run)if kind=='clock'else (a.exposed,a.baseline)
            tests.append(dict(panel='I',condition=a.condition,endpoint=tag,active=x,control=y,
                **{k:getattr(a,k)for k in ['n','change','lo','hi','wins','losses','ties','p']}))
    assert len(tests)==8
    correct(tests)
    tab(762,'primary',tests)
    print(pd.DataFrame(tests).round(6).to_string(index=False))


if __name__=='__main__':
    if sys.argv[1]=='prepare':
        clocks();layouts()
    elif sys.argv[1]=='layout':layouts()
    else:
        assert sys.argv[1]=='score'
        score()
