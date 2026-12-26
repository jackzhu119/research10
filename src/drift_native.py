"""S302, S303b. Supplemental fixed-budget diagnostics using S300 stored axes."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from polarity_blind import PRIMARY,GROUPS,load,online,folders,training,subsets
from drift_moment import drift_fifth
from drift_small import small
from trial_moment import trial_cubic,trial_fifth
from harmonic_check import all_cubic
from gain_orientation import cubic,residual
from panel_native import ROOT
OUT=ROOT/'results/S303/native'

def compute(x):
    t=x.shape[-2]
    a=residual(x)
    # Fully distinct cubic is already the invariant projection.
    return {k:float(np.mean(v))for k,v in dict(row5=trial_fifth(x),row3=trial_cubic(x),
            drift5=small(x)if (x.shape[-3]==3 and t==3) else drift_fifth(x),
            cross3=all_cubic(a),raw3=cubic(a.mean(-3))).items()}

def fit(base,tag):
    d=base/f's300fits-{tag}'
    path=base/f's303native-{tag}';path.mkdir(exist_ok=True)
    a=pd.read_csv(d/'available.csv',dtype={'budget':str})
    previous=pd.read_csv(d/'sign.csv',dtype={'budget':str}).set_index(['person','budget','method'])
    bnci=tag in GROUPS
    p=load(base,tag)if bnci else folders(base,tag)
    rows=[]
    for z in a.itertuples():
        if not z.available or z.budget=='all':continue
        user=z.person
        with np.load(d/f'forecast-{user}.npz',allow_pickle=False)as f:w=f['w']
        ix=list(map(int,z.selected.split()))
        if bnci:
            item=p[user];L=len(item.rows)//2
        else:
            item,*_=training(p[user])
            L=len(item.rows)
        assert L==z.calibration
        if L<3:continue
        y=np.stack([(x[:L]@w).transpose(2,0,1)[ix]for x in item.X])
        scores=compute(y)
        for k,v in scores.items():
            if k in ['raw3','cross3']:
                a0=previous.loc[(user,z.budget,k),'value']
                np.testing.assert_allclose(v,a0,atol=1.e-12,rtol=1.e-10)
            rows.append(dict(person=user,budget=z.budget,method=k,value=v,sign=int(np.sign(v))))
    pd.DataFrame(rows).to_csv(path/'estimates.csv',index=False)
    print('blind',tag,len(rows))

def evaluate(base,tag):
    from polarity_test import answers,load_truth,outcome
    from stats_common import describe
    from scipy.stats import t as student
    d=base/f's300fits-{tag}';dst=base/f's303native-{tag}'
    a=pd.read_csv(dst/'estimates.csv',dtype={'budget':str})
    bnci=tag in GROUPS
    t=answers(base,tag,load(base,tag))if bnci else load_truth(base,tag)
    rows=[]
    for i,entries in a.groupby('person'):
        with np.load(d/f'forecast-{i}.npz',allow_pickle=False)as f:
            z=f['keys']
            if bnci:
                valid=np.arange(len(z));y=t[i][z]
            else:
                meta=t.xs((i,1),level=['person','stage']).loc[list(z)]
                valid=np.flatnonzero(meta.score.to_numpy())
                if not len(valid):continue
                y=meta.choice.to_numpy(int)[valid,None]
            h=outcome(f,valid,y)
        A=h['post_plus'];B=h['post_minus']
        for s in entries.itertuples():
            p=(1+s.sign)/2
            rows.append(dict(person=i,budget=s.budget,method=s.method,trials=len(valid),sign=s.sign,
                hit=(p*A+(1-p)*B).mean(),reverse=((1-p)*A+p*B).mean(),
                slope=.5+.5*s.sign*np.sign(h['direction']),
                pre=(p*h['pre_plus']+(1-p)*h['pre_minus']).mean()))
    r=pd.DataFrame(rows)
    q=pd.read_csv(base/f's300out-{tag}/persons.csv.gz',dtype={'budget':str})
    same=r[r.method.isin(['raw3','cross3'])].merge(q,on=['budget','method','person'],validate='one_to_one')
    assert len(same)*5==len(r)*2
    np.testing.assert_allclose(same.hit_x,same.hit_y,atol=1.e-12)
    r.to_csv(dst/'people.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    f=OUT/tag;f.mkdir(exist_ok=True,parents=True)
    summary=r.groupby(['method','budget']).agg(n=('hit','size'),trials=('trials','sum'),accuracy=('hit','mean'),
             reversed=('reverse','mean'),slope=('slope','mean'),pre=('pre','mean')).reset_index()
    summary.insert(0,'tag',tag);summary.to_csv(f/'scores.csv',index=False)
    print(tag,summary.pivot(index='budget',columns='method',values='accuracy').round(4).to_string())
    contrasts=[]
    for n in ['3','5']:
        z=r[r.budget==n].pivot(index='person',columns='method',values='hit')
        for k in ['row5','raw3']:
            if len(z)<2:e=dict(n=len(z),sign_p=1.)
            else:
                v=(z.drift5-z[k]).to_numpy()
                e=describe(v)
                err=student.ppf(.975,len(v)-1)*np.std(v,ddof=1)/np.sqrt(len(v))
                e.update(t_lo=v.mean()-err,t_hi=v.mean()+err)
            contrasts.append(dict(tag=tag,budget=n,reference=k,**e))
    pd.DataFrame(contrasts).to_csv(f/'paired.csv',index=False)

def collect():
    from stats_common import holm
    files=[OUT/k/'paired.csv'for k in PRIMARY]
    if not all(v.exists()for v in files):return
    z=pd.concat([pd.read_csv(f)for f in files],ignore_index=True)
    assert len(z)==32
    z['holm_sign_p']=holm(z.sign_p)
    z.to_csv(OUT/'tests.csv',index=False)
    pd.concat([pd.read_csv(f.with_name('scores.csv'))for f in files],ignore_index=True).to_csv(OUT/'scores.csv',index=False)
    print(z[['tag','budget','reference','n','estimate','holm_sign_p']].round(4).to_string(index=False))
if __name__=='__main__':
    for k in sys.argv[3:]:
        if sys.argv[2]=='fit':fit(Path(sys.argv[1]),k)
        elif sys.argv[2]=='test':evaluate(Path(sys.argv[1]),k)
        else:raise ValueError('stage')
    if sys.argv[2]=='test':collect()
