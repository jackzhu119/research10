"""S300. Read frozen scores before matching later-trial outcomes."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import t as student
from polarity_blind import PRIMARY,GROUPS,load
from support_test import answers
from tu_test import load_truth
from stats_common import describe,holm
from panel_native import ROOT

OUT=ROOT/'results/S300'
PAIRS=[('3','raw3'),('3','cross3'),('5','cross5'),('5','raw3'),('5','likelihood')]

def aucodes(a,v,axes):
    # Each axis maps to the selected item for this trial.
    A=a[:,:, :][:,v]
    return A[np.arange(len(A))[:,None],np.arange(len(v)),axes.T]

def outcome(f,valid,y):
    h={}
    for k in ['post','pre']:
        for d in ['plus','minus']:
            a=aucodes(f[k+'_'+d],valid,y)
            h[k+'_'+d]=np.prod(a,axis=0)
    s=f['post_scores']
    g=aucodes(s-s.mean(-1,keepdims=True),valid,y)
    h['direction']=float(g.mean())
    return h

def run(base,tag):
    folder=base/f's300fits-{tag}'
    folder_out=base/f's300out-{tag}';folder_out.mkdir(exist_ok=True)
    avail=pd.read_csv(folder/'available.csv',dtype={'budget':str})
    entries=pd.read_csv(folder/'sign.csv',dtype={'budget':str})
    paths=sorted(folder.glob('forecast-*.npz'))
    assert len(paths)==avail.groupby('person').available.max().sum()
    bnci=tag in GROUPS
    if bnci:
        t=answers(base,tag,load(base,tag))
    else:t=load_truth(base,tag)
    rows=[]
    for path in paths:
        i=int(path.stem.split('-')[1])
        with np.load(path,allow_pickle=False)as f:
            a=f['keys']
            if bnci:
                valid=np.arange(len(a));y=t[i][a]
                assert a[0]==len(t[i])//2
            else:
                m=t.xs((i,1),level=['person','stage']).loc[list(a)]
                assert m.covered.all()
                valid=np.flatnonzero(m.score.to_numpy())
                if not len(valid):continue
                y=m.choice.to_numpy(int)[valid,None]
            h=outcome(f,valid,y)
        A=h['post_plus'];B=h['post_minus']
        C=h['pre_plus'];D=h['pre_minus']
        for s in entries[entries.person==i].itertuples():
            p=(1+s.sign)/2
            main=(p*A+(1-p)*B).mean()
            rev=((1-p)*A+p*B).mean()
            lo=min(A.mean(),B.mean());hi=max(A.mean(),B.mean())
            rows.append(dict(person=i,budget=s.budget,method=s.method,hit=main,reversed=rev,
                 sign=s.sign,correct=.5+.5*s.sign*np.sign(h['direction']),slope=h['direction'],
                 signed=h['direction']*s.sign,best=hi,worst=lo,regret=hi-main,loss=1-main,
                 pre=(p*C+(1-p)*D).mean(),trials=len(valid),unstable=hi==lo))
    x=pd.DataFrame(rows)
    x.to_csv(folder_out/'persons.csv.gz',compression={'method':'gzip','mtime':0},index=False)
    out=OUT/tag;out.mkdir(exist_ok=True,parents=True)
    avail.groupby('budget').agg(n=('person','size'),retained=('available','sum'),min_gap_ms=('gap_ms','min'),
        min_views=('views','min'),min_calibration=('calibration','min')).to_csv(out/'coverage.csv')
    s=x.groupby(['budget','method']).agg(n=('person','size'),trials=('trials','sum'),hit=('hit','mean'),
             agree=('correct','mean'),reversed=('reversed','mean'),best=('best','mean'),regret=('regret','mean'),
             pre=('pre','mean'),zero=('sign',lambda z:int((z==0).sum())),same_accuracy=('unstable','sum')).reset_index()
    s.insert(0,'tag',tag)
    s.to_csv(out/'summary.csv',index=False)
    print(tag,s.pivot(index='method',columns='budget',values='hit').round(4).to_string())
    tests=[]
    for n,k in PAIRS:
        z=x[x.budget==n].pivot(index='person',columns='method',values='hit')
        if len(z)<2:
            e=dict(n=len(z),sign_p=1.,p=1.)
        else:
            v=(z.harm5-z[k]).to_numpy()
            e=describe(v)
            err=student.ppf(.975,len(v)-1)*np.std(v,ddof=1)/np.sqrt(len(v))
            e.update(t_lo=v.mean()-err,t_hi=v.mean()+err)
        tests.append(dict(tag=tag,budget=n,reference=k,**e))
    pd.DataFrame(tests).to_csv(out/'paired.csv',index=False)
def all_tests():
    paths=[OUT/tag/'paired.csv'for tag in PRIMARY]
    if not all(f.is_file() for f in paths):return
    z=pd.concat([pd.read_csv(f)for f in paths],ignore_index=True)
    assert len(z)==40
    z['holm_sign_p']=holm(z.sign_p)
    z.to_csv(OUT/'tests.csv',index=False)
    u=pd.concat([pd.read_csv(f.with_name('summary.csv'))for f in paths],ignore_index=True)
    u.to_csv(OUT/'summary.csv',index=False)
    print(z[['tag','budget','reference','n','estimate','positive','negative','holm_sign_p']].round(5).to_string(index=False))
if __name__=='__main__':
    for k in sys.argv[2:]:run(Path(sys.argv[1]),k)
    all_tests()
