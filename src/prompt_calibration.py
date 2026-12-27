"""S494. Genuine within-user independent calibration, transferred prompt and waveform."""
import numpy as np
import pandas as pd
from sklearn.covariance import oas
from first_order import BASE,tab
from ov_calibration import DATA
from rotation_decomposition import save
from instruction_positions import visible,winner,blind
from marker_inference import direction,sufficient
from script_transfer import adjust
from appliance_eeg import idx,interval
from composition_scores import sign_test
from noble_native import OUT as VER
from whole_run_inference import auc

OUT=BASE/'s494out'
PEOPLE=range(1,11)
ACQ=(4,6,8,16)
REPEATS=(3,5,10)


def calibrate(X,y):
    X=X.astype(float)
    if y.dtype!=bool or len(y)!=len(X)or not y.any()or y.all():raise ValueError('binary calibration')
    w=direction([sufficient(X,y)])
    m=np.stack([X[~y].mean(0),X[y].mean(0)])
    cov,_=oas(X-m[y.astype(int)],assume_centered=True)
    alt=np.linalg.solve(cov,m[1]-m[0])
    np.testing.assert_allclose(w,alt,rtol=1.e-8,atol=1.e-8)
    return w,float(np.max(abs(w-alt)))


def predict(w,display,X,repetitions):
    X=np.asarray(X,float)
    if len(display)!=len(X)or len(X)!=60*repetitions or np.ndim(w)!=1:raise ValueError('invalid packet')
    flash=X@w
    first=[];scores=[]
    for a,b in zip(display.reshape(5,-1),flash.reshape(5,-1)):
        i,s=visible(a,b)
        first.append(i);scores.append(s)
    return dict(first=np.array(first),scores=np.stack(scores),flash=flash)


def waveform():
    fits=[]
    for who in PEOPLE:
        bank={}
        with np.load(DATA/f'train-{who:02d}.npz')as a,np.load(DATA/f'test-{who:02d}.npz')as b:
            for ch in ACQ:
                np.testing.assert_array_equal(a[f'{ch}_labels'],b[f'{ch}_labels'])
                w,err=calibrate(a[f'X_{ch}'],a['y'])
                bank[f'w_{ch}']=w
                fits.append(dict(person=who,acq=ch,flashes=len(a['y']),max_error=err))
                for rep in REPEATS:
                    key=f'{ch}_{rep}_'
                    bag=predict(w,b[key+'physical'],b[key+'X'],rep)
                    bank.update({key+k:v for k,v in bag.items()})
        save(OUT/f'wave-{who:02d}.npz',**bank)
    t=pd.DataFrame(fits)
    t.to_csv(OUT/'fits.csv',index=False)
    tab(494,'parity',[dict(models=len(t),max_weight_error=t.max_error.max(),flashes_per_model=t.flashes.min())])


def source_keys():
    keys={}
    for who in PEOPLE:
        with np.load(DATA/f'train-{who:02d}.npz')as a,np.load(DATA/f'test-{who:02d}.npz')as b:
            keys[who,'THE']=a['cues'][:3]
            keys[who,'QUICK']=a['cues'][3:]
            for ch in ACQ:
                for rep in REPEATS:
                    keys[who,(ch,rep)]=b[f'{ch}_{rep}_cues']
    return keys


def transfer(keys):
    rows=[]
    for donor in ('THE','QUICK'):
        for task in ('THE','QUICK'):
            for who in PEOPLE:
                train=np.stack([keys[p,donor]for p in PEOPLE if p!=who])
                test=keys[who,task]
                n=min(len(test),train.shape[1])
                probs=winner(np.eye(36)[train[:,:n]].sum(0))
                rows.append(dict(donor=donor,recipient=task,person=who,n=n,
                    hit=probs[np.arange(n),test[:n]].sum(),shared=len(set(test)&set(train.flatten()))))
    r=pd.DataFrame(rows)
    r.to_csv(OUT/'calibration.csv',index=False)
    tab(494,'prompt_control',r.groupby(['donor','recipient']).agg(people=('person','size'),matching_positions=('n','sum'),
                              hits=('hit','sum'),mean_shared_symbols=('shared','mean')).reset_index())


def forecast(first,scores,other,cal):
    # S485 joint restricts the eligible support. No log or true label in this routine.
    a=blind(other,scores)
    out=dict(wave=a['erp'],first_group=np.eye(36)[first],uniform=a['count'],
        repeated_position=a['ordinal'],repeated_set=a['pool'],wave_position=a['joint'],
        wave_set=a['pool_joint'],rerouted=a['joint_rerouted'])
    b=blind(cal[None,:],scores)
    for k,j in [('cal_position','ordinal'),('cal_set','pool'),('wave_cal_position','joint'),('wave_cal_set','pool_joint')]:
        out[k]=b[j]
    return out


def evaluate(keys):
    cases=[]
    for who in PEOPLE:
        with np.load(OUT/f'wave-{who:02d}.npz')as p,np.load(DATA/f'test-{who:02d}.npz')as a:
            for ch in ACQ:
                for rep in REPEATS:
                    key=f'{ch}_{rep}_'
                    other=np.stack([keys[w,(ch,rep)]for w in PEOPLE if w!=who])
                    models=forecast(p[key+'first'],p[key+'scores'],other,keys[who,'QUICK'])
                    true=keys[who,(ch,rep)]
                    q=auc(p[key+'flash'],a[key+'y'])
                    for j in range(5):
                        entry=dict(person=who,channels=ch,repeats=rep,position=j,auc=q)
                        cases.append(dict(**entry,**{k:o[j,true[j]] for k,o in models.items()}))
    table=pd.DataFrame(cases)
    assert len(table)==600 and table.first_group.sum()==14
    logs=pd.read_csv(VER/'checks.csv')
    table=table.merge(logs[['person','channels','repeats','raw_log_last']],on=['person','channels','repeats'],
                      how='left',validate='many_to_one').rename(columns={'raw_log_last':'logged_run_mean'})
    assert not table.isna().any().any()
    table.to_csv(OUT/'scores.csv.gz',index=False)
    outputs=[];effects=[]
    for (ch,rep),d in [(('all','all'),table),*table.groupby(['channels','repeats']),
                     *[((q,'all'),v)for q,v in table.groupby('channels')],
                     *[(('all',q),v)for q,v in table.groupby('repeats')]]:
        g=d.drop(columns=['channels','repeats','position']).groupby('person').mean()
        assert len(g)==10
        I=idx('Noble',[0]*len(g),seed=494)
        head=dict(channels=ch,repeats=rep,people=len(g),commands=len(d))
        for tag,u in g.items():
            outputs.append(dict(**head,method=tag,credit=d[tag].sum()if tag not in ('auc','logged_run_mean')else np.nan,
                         **interval(u.to_numpy(),I)))
        if ch==rep=='all':
            for tag in ('wave_position','wave_set'):
                x=(g[tag]-g.wave).to_numpy()
                pos,neg,p=sign_test(x)
                effects.append(dict(left=tag,right='wave',pos=pos,neg=neg,p=p,**interval(x,I)))
    for t,p in zip(effects,adjust([r['p']for r in effects])):t['holm']=p
    data=pd.DataFrame(outputs)
    tab(494,'conditions',data)
    tab(494,'primary',effects)
    print(data[(data.channels=='all')&(data.repeats=='all')][['method','credit','estimate','ci025','ci975']].to_string(index=False))
    print(pd.DataFrame(effects).to_string(index=False))


if __name__=='__main__':
    waveform()
    K=source_keys()
    transfer(K)
    evaluate(K)
