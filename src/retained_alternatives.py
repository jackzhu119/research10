"""Evaluate a reduced, label-blind choice block with no added EEG epochs."""
import numpy as np
import pandas as pd
from first_order import BASE,tab
from verify_list_controls import check
from list_controls import OUT as INPUT
from verify_filtered_nominal import verify
from filtered_nominal import salience,VIEWS,OUT as SCORE
from candidate_graph import designs,rates
from gap_prior import evaluate_score
from appliance_eeg import interval,idx
from rotation_decomposition import save

OUT=BASE/'s544out'


def support(k):
    with np.load(INPUT/'scores'/f'{k:03d}.npz')as z:
        out=[]
        for h in range(2):
            valid=z['valid'+str(h)]
            for j,stream in enumerate(np.flatnonzero(valid)+20*h):
                a=z['selected'+str(h)][j]
                q=z['target'+str(h)][j]
                assert q in a
                out.append((stream,q,a))
    return out


def voter(k):
    f=f'{k:03d}.npz'
    with np.load(SCORE/'wave'/f)as q:values=q['score'].reshape(40,15)
    return values


def decision(k,history):
    part='pilot'if k==4 else 'held'
    cases=['recorded','shared','independent']
    f=f'{k:03d}.npz'
    rows=support(k)
    data=voter(k)
    active,choices=designs(21,3)
    possible=np.flatnonzero(active)
    # A fixed four-slot priority list, reaching the theoretical maximum in
    # the original exposure-dependent evaluation under a uniform prior.
    priority=-np.argsort(np.array([8,9,7,10]+[i for i in range(21)if i not in (7,8,9,10)]))
    assert rates(priority,choices['selected'],active)[0].sum()==4
    out=[];sets=[];subjects=[]
    with np.load(VIEWS/f)as signals,np.load(SCORE/'keys'/f)as ids:
        own={};v={}
        for h in [0,1]:
            alt=[q for st,q,a in rows if st//20!=h]
            own[h]=np.bincount(alt,minlength=21)
            for tag in cases:
                name=tag+str(h)
                v[h,tag]=signals[name][np.argsort(ids[name])].reshape(20,15,-1)
        for j,q,a in rows:
            members=possible[possible%4==q%4]
            loc=np.searchsorted(a,members)
            np.testing.assert_array_equal(a[loc],members)
            # Exactly this block is visible, no gap coordinates and no
            # additional windows. Shuffle before the permutation-equivariant readout.
            order=np.random.default_rng([544,k,int(j)]).permutation(len(loc))
            slot=loc[order]
            m=members[order]
            y=m==q;h=j//20
            z={'eeg':data[j,slot],'opposite_half':own[h][m],'donors':history[m],'stress':priority[m]}
            for tag in cases:
                items=v[h,tag][j%20,slot]
                z[tag]=salience(items)
            for method,score in z.items():
                one=evaluate_score(score,y)
                base=1/len(slot)
                out.append(dict(part=part,person=k,stream=j,method=method,block=q%4,slots=len(slot),
                         chance=base,adjusted=(one['top']-base)/(1-base),**one))
                # Sum of fractional top credits across the alternatives.
                ranks=[evaluate_score(score,np.arange(len(m))==target)for target in np.arange(len(m))]
                assert abs(sum(w['top']for w in ranks)-1)<1.e-12
                assert abs(sum(w['auc']for w in ranks)/len(ranks)-.5)<1.e-12
            sets.append(np.r_[j,q%4,np.pad(m,(0,4-len(slot)),constant_values=-1)])
            subjects.append(np.stack([np.pad(a.astype(float),(0,4-len(a)),constant_values=np.nan)for a in z.values()]))
    save(OUT/'scores'/f,visible=np.stack(sets),votes=np.stack(subjects),methods=np.array(list(z)))
    return out


def run():
    check();verify()
    dist=np.stack([np.bincount([q for _,q,_ in support(k)],minlength=21)for k in range(1,56)])
    d=pd.DataFrame([v for k in range(1,56)for v in decision(k,dist.sum(0)-dist[k-1])])
    d.to_csv(OUT/'blocks.csv.gz',index=False)
    a=d[d.method=='eeg']
    tab(544,'coverage',a.groupby(['part','block']).agg(people=('person','nunique'),streams=('stream','size'),
                alternatives=('slots','max'),used=('slots','sum')).reset_index())
    ans=[]
    for (stage,m),g in d.groupby(['part','method']):
        z=g.groupby('person')[['top','auc','adjusted','chance']].mean()
        I=idx(stage,[0]*len(z),seed=544)
        v=interval(z.auc.to_numpy(),I)
        ans.append(dict(part=stage,method=m,people=len(z),streams=len(g),raw=g.top.mean(),top=z.top.mean(),
              chance=z.chance.mean(),adjusted=z.adjusted.mean(),auc=v['estimate'],lower=v['ci025'],upper=v['ci975']))
    tab(544,'reduced',ans)
    print(pd.DataFrame(ans).iloc[:7].round(6).to_string(index=False))


if __name__=='__main__':run()
