"""Generate forecast material from pre-task quiet ONLY. Existing cohorts."""
import io,json,sys
import numpy as np,pandas as pd
from shu_predict import key,TS,ROOT,BASE,tab,save,aggregate,measured,subset,MOTOR
from shu_archive import sha
from shu_chronology import order
from bipolar_seal import VIEWS,CHECK,FULL
from rest_state import State,Model,sites
from quiet_forecast import forecast

OUT=BASE/'s652forecast'
SETS={'OpenBMI':(53,2),'WBCIC_2C':(50,3)}


def exposure(panel,i):
    if panel=='OpenBMI':
        return [f'lee-{i:02d}-{d}-test'for d in (1,2)],[True]
    rule=order(2,i)
    assert rule['chronological']and rule['dates']>1 and len(rule['forward'])==2
    return [key(2,i,d+1)for d in rule['order']],[bool(r[2])for r in rule['forward']]


def quiet(panel,k):
    if panel=='OpenBMI':
        f=VIEWS/'inputs'/(k+'.npz')
        assert sha(f)==json.loads((CHECK/(k+'.json')).read_text())['inputs']
        with np.load(f,allow_pickle=False)as z:return measured(z['rest'],subset(FULL,MOTOR))
    f=TS/'signal'/(k+'.npz')
    assert sha(f)==json.loads((TS/'meta'/(k+'.json')).read_text())['signal']
    with np.load(f,allow_pickle=False)as z:return z['first']


def freeze(panel):
    model=Model(BASE/'s650model/model6.npz')
    assert model.sha==pd.read_csv(ROOT/'results/S650/bank.csv').iloc[0].sha256
    n,m=SETS[panel]
    table=np.zeros((n,m,7))
    sign=np.zeros((n,m,7),int)
    drift=np.zeros((n,7),int)
    valid=np.zeros((n,m-1),bool)
    for person in range(n):
        keys,valid[person]=exposure(panel,person+2)
        anchor=[]
        for v,k in enumerate(keys):
            q=quiet(panel,k)
            for j,site in enumerate(MOTOR):
                z=measured(q,subset(MOTOR,sites(site)))
                state=State.prepare(model,z,1000,site)
                st=State.load(model,io.BytesIO(state.serialized()))
                if v==0:anchor.append(st)
                u=forecast(st,anchor[j]if v==m-1 else None)
                sign[person,v,j]=u['forecast_sign']
                table[person,v,j]=st.values[0]
                if v==m-1:drift[person,j]=u['change_sign']
    assert np.all(valid.any(1))
    assert np.array_equal(sign,np.sign(table))and np.array_equal(drift,np.sign(table[:,-1]-table[:,0]))
    save(OUT/(panel+'.npz'),offset=table,sign=sign,drift=drift,valid=valid)
    return dict(panel=panel,people=n,sessions=m,updates=int(valid.sum()),
                **aggregate([OUT/(panel+'.npz')]))


def load(panel):
    f=OUT/(panel+'.npz')
    row=pd.read_csv(ROOT/'results/S652/seal.csv').set_index('panel').loc[panel]
    assert aggregate([f])==row[['files','size','sha256']].to_dict()
    with np.load(f,allow_pickle=False)as z:return dict(z)


if __name__=='__main__':
    if sys.argv[1]!='seal':raise ValueError()
    tab(652,'seal',[freeze(k)for k in SETS])
