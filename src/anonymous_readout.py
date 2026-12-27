"""S497. Decode the sealed shuffled bags. Keep position and attention evidence separate."""
import numpy as np
import pandas as pd
import hashlib
from first_order import BASE,ROOT,tab
from anonymous_orders import OUT,VIEWS,ROLES,METHODS
from arabic_prompts import table
from keyboard_readout import OUT as EARLIER
from whole_run_inference import auc
from appliance_eeg import idx,interval
from scipy.stats import rankdata

SCORES=BASE/'s497scores'


def check():
    panel=pd.read_csv(VIEWS/'manifest.csv')
    for ref in pd.read_csv(ROOT/'results/S497/seal.csv').itertuples():
        v=panel[panel.study==ref.study]
        hashes=[hashlib.sha256((OUT/(name+'.npz')).read_bytes()).hexdigest()for name in sorted(v.key.unique())]
        if hashlib.sha256('\n'.join(hashes).encode()).hexdigest()!=ref.sha256:
            raise ValueError('changed calls')
        assert ref.packets==len(v)
    return panel


def priors(views,who,session,mode):
    banks=[x for (person,s),(_,x) in views.items() if person!=who and
           ((mode=='binary'and s==session and x.max()==1)or (mode=='physical'and x.max()==11))]
    if not banks or any(not np.array_equal(z,banks[0])for z in banks):
        raise ValueError('not a shared template')
    if mode=='physical':
        if not np.all(banks[0]==banks[0][:1]):raise ValueError('command-specific display')
        return banks[0][0]
    seed=banks[0]
    return seed,seed.mean(axis=0)


def apply(route,pattern,fallback):
    n=len(route)
    if n>len(pattern)or n==0:raise ValueError('packet support')
    if np.all(route==-1):return np.full(n,fallback)
    if not np.array_equal(np.sort(route),np.arange(n)):raise ValueError('not a path')
    guess=np.empty(n,float)
    guess[route]=pattern[-n:]
    return guess


def assessment(route,perm,aligned,pooled,labels,erp):
    if not set(np.unique(aligned)).issubset({0,1}):raise ValueError('binary template')
    n=len(perm)
    aligned_vote=apply(route,aligned,aligned.mean())[np.argsort(perm)]
    anonymous=apply(route,pooled,pooled.mean())[np.argsort(perm)]
    rank=rankdata(erp)/(2*(n+1))
    if n!=len(erp)or n!=len(labels):raise ValueError('length')
    pred=aligned_vote+rank
    return dict(exact_bits=int(np.array_equal(aligned_vote,labels)),aligned=auc(aligned_vote,labels),
           anonymous=auc(anonymous,labels),erp=auc(erp,labels),joint=auc(pred,labels),
           perfectly_matched=int((aligned_vote==labels).sum()),anonymous_oracle=auc(pooled[-n:],labels))


def score():
    d=check();views=table()
    out=[]
    for k,c in d.groupby('key'):
        who=c.who.iloc[0];s=c.session.iloc[0]
        if s:
            _,gold=views[who,s]
            tag='binary'if gold.max()==1 else 'physical'
            ref=priors(views,who,s,tag)
            if tag=='binary':
                with np.load(EARLIER/f'{who}-{s}.npz')as z:eeg=z['cross_event']
                assert len(eeg)==c.supported.sum()
        else:tag='unkeyed'
        cursor=0
        with np.load(OUT/(k+'.npz'))as v,np.load(VIEWS/(k+'-scoring.npz'))as z:
            for a in c.itertuples():
                j=a.packet
                p=z[f'{j}_perm'];tick=z[f'{j}_tick'];n=len(p)
                assert n==a.supported and np.array_equal(np.sort(p),np.arange(n))
                for branch in ROLES:
                    for algo in METHODS:
                        prefix=f'{j}_{branch}_'
                        path=v[prefix+algo]
                        ok=int(path[0]>=0)
                        correct=int(ok and np.array_equal(p[path],np.arange(n)))
                        row=dict(study=a.study,tag=tag,who=who,session=s,trial=j,signal=branch,
                            method=algo,supported=n,available=ok,exact=correct)
                        if algo=='native':
                            row['clock']=int(correct and np.array_equal(v[prefix+'offsets'],tick-tick[0]))
                        if tag=='physical':
                            forecast=apply(path,ref,-1)[np.argsort(p)]
                            hit=(forecast==gold[j,-n:])
                            row.update(full_id=int(hit.all()),id_credit=hit.mean(),id_count=int(hit.sum()))
                        elif tag=='binary':
                            row.update(assessment(path,p,ref[0][j],ref[1],gold[j,-n:].astype(bool),eeg[cursor:cursor+n]))
                        out.append(row)
                cursor+=n
    z=pd.DataFrame(out)
    assert len(z)==len(ROLES)*len(METHODS)*len(d)
    SCORES.mkdir(exist_ok=True)
    z.to_csv(SCORES/'packets.csv.gz',index=False)
    return z


def report():
    z=score()
    metrics=[];counts=[]
    for (study,tag,k,m),v in z.groupby(['study','tag','signal','method']):
        people=v.who.nunique()
        base=dict(study=study,tag=tag,signal=k,model=m,people=people,bags=len(v))
        rec=dict(**base,events=v.supported.sum())
        for metric in ('available','exact','clock','full_id','id_count','exact_bits','perfectly_matched'):
            rec[metric]=v[metric].sum(min_count=1)
        counts.append(rec)
        I=idx(study,[0]*people,seed=497)
        for key in ('exact','id_credit','exact_bits','aligned','anonymous','anonymous_oracle','erp','joint'):
            if v[key].isna().all():continue
            u=v.groupby('who')[key].mean().to_numpy()
            metrics.append(dict(**base,metric=key,**interval(u,I)))
    contrast=[]
    focus=z[z.tag=='binary']
    a=focus.groupby(['method','signal','who'])[['aligned','anonymous','erp','joint']].mean()
    for kind in METHODS:
        b=a.loc[kind];r=b.loc['recorded'];control=b.loc['separate']
        for tag,u in [('joint_vs_erp',r.joint-r.erp),('aligned_vs_anon',r.aligned-r.anonymous),
             ('aligned_gain',r.aligned-control.aligned),
             ('gain_interaction',(r.aligned-control.aligned)-(r.anonymous-control.anonymous))]:
            contrast.append(dict(model=kind,contrast=tag,**interval(u.to_numpy(),idx(kind,[0]*len(u),seed=497))))
    tab(497,'counts',counts)
    tab(497,'scores',metrics)
    tab(497,'contrast',contrast)
    t=pd.DataFrame(counts)
    v=pd.DataFrame(metrics)
    print(t.query("signal=='recorded'").to_string(index=False))
    print(v[v.tag=='binary'].pivot(index=['model','signal'],columns='metric',values='estimate').round(4).to_string())
    print(pd.DataFrame(contrast).round(4).to_string(index=False))


if __name__=='__main__':report()
