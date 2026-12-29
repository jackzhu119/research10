"""S602. Independent calibration files, BNCI native feedback split."""
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from board_records import VIEW,LOW,signature as original
from unlit_windows import paired,train_rows
from typing_packets import digest
from guard_forecast import OUT as OLD,counts
from appliance_eeg import regularized_direction
from prompt_calibration import calibrate
from rotation_decomposition import save
from rank_guard import RankGuard

OUT=BASE/'s602out'


def train(g):
    parts=[];truth=[]
    for r in g[g.calibration>0].sort_values('run').itertuples():
        k=r.calibration
        with np.load(LOW/(r.key+'.npz'))as q:
            parts.append({j:q[j][:k]for j in ['regular','raw','table','side','far']})
        truth.append(np.load(VIEW/'cal'/(r.key+'.npz'))['y'])
    z={key:np.concatenate([p[key]for p in parts])for key in parts[0]}
    target=np.concatenate(truth)
    r=z['regular'].astype(float)
    x=r.reshape(-1,r.shape[-1])
    y=z['table'][np.arange(len(r)),:,target].astype(bool)
    w=calibrate(x,y.ravel())[0]
    np.testing.assert_allclose(w,regularized_direction(x,y.ravel()),rtol=1.e-8,atol=1.e-8)
    u,s,h=train_rows(z['raw'],z['side'],z['far'],target)
    fit=np.any(s)and np.any(~s)
    weight=np.zeros(z['raw'].shape[-1])
    if fit:
        weight=regularized_direction(u,s)
        np.testing.assert_allclose(weight,calibrate(u,s)[0],rtol=1.e-8,atol=1.e-8)
    return w,y,(x@w).reshape(y.shape),weight,bool(fit),h,int(s.sum()),int((~s).sum())


def assess_file(row,params):
    w,y,cal,u,ok,h,n1,n0=params
    with np.load(LOW/(row.key+'.npz'))as f:
        z={j:f[j][row.calibration:] for j in ['regular','raw','table','side','far','tick']}
    x=z['regular'].astype(float)
    scores=(x.reshape(-1,x.shape[-1])@w).reshape(*x.shape[:2])
    gap=0.
    extra={}
    if row.panel=='als':
        s=RankGuard.fit(cal,y);prior=counts(y)
        b=s.apply(scores)
        joint=scores+prior
        protected=RankGuard.fit(cal+prior,y).apply(joint)
        np.testing.assert_allclose(b,protected,atol=1.e-10,rtol=0.)
        extra=dict(cal=cal,y=y,prior=prior,guarded=b,joint=joint)
    else:
        key=f'{row.panel}_{row.person}_0_0_oas_native'
        if row.panel=='noble':key=f'noble_{row.person}_{row.run}_{row.setting}_oas_native'
        with np.load(OLD/'scores'/(key+'.npz'))as f:
            np.testing.assert_array_equal(f['layout'],z['table'])
            earlier=f['scores'][0]
            gap=np.max(abs(scores-earlier))
            np.testing.assert_allclose(scores,earlier,rtol=1.e-8,atol=1.e-8)
    logits,delta,n=paired(z['raw'],u,z['side'],z['far'])
    save(OUT/(row.key+'.npz'),scores=logits,margin=delta,number=n,active=ok,
         regular=scores,word_weight=w,negative_weight=u,training=h,**extra)
    return dict(panel=row.panel,key=row.key,setting=row.setting,person=row.person,run=row.run,
           n=len(x),events=scores.size,adequate=int(ok),train_n=len(cal),n_side=n1,n_remote=n0,
           support=(n.min(-1)>0).sum(),pairs=delta.size,original_error=gap)


def signature():
    return digest([OUT/'log.csv',*OUT.glob('*.npz')])


def run():
    assert original()==pd.read_csv(ROOT/'results/S602/inputs.csv').iloc[0].to_dict()
    d=pd.read_csv(VIEW/'files.csv')
    rows=[]
    for key,g in d.groupby(['panel','person','setting']):
        model=train(g)
        for r in g[g.assessment>0].itertuples():rows.append(assess_file(r,model))
    a=pd.DataFrame(rows)
    assert a.n.sum()==920 and a.key.nunique()==len(a)==156
    a.to_csv(OUT/'log.csv',index=False)
    t=a.groupby('panel').agg(people=('person','nunique'),files=('key','size'),
            active=('adequate','sum'),commands=('n','sum'),events=('events','sum'),
            min_side=('n_side','min'),min_remote=('n_remote','min'),pairs=('pairs','sum'),
            supported=('support','sum'),previous_logit_error=('original_error','max')).reset_index()
    tab(602,'fits',t)
    tab(602,'seal',[signature()])
    print(t.to_string(index=False))


if __name__=='__main__':run()
