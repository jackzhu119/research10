"""S513. Compare within-packet event AUC and across-packet same-rank evidence."""
import numpy as np
import pandas as pd
from first_order import ROOT,tab
from clinical_phase import PANELS,OUT,OLD,D,split,target
from protected_projection import credit,restricted
from typing_packets import digest
from appliance_eeg import idx,interval
from composition_scores import sign_test
from script_transfer import adjust

GROUPS=('real','white','separate','altered')
EXTRA=['visible_rank','visible_joint','prior_personal','prior_auxiliary']
METHODS=EXTRA+[g+'_'+s for g in GROUPS for s in ['wave','rank','joint']]


def estimate(tag,p,test):
    old=pd.read_csv(OLD/(tag+'.csv'))
    old=old[(old.model=='eeg')&(old.person==p)].sort_values('number')
    rows=[];data={k:[]for k in METHODS};ys=[]
    with np.load(OUT/'pred'/f'{tag}-{p}.npz')as z:
        for a in test.sort_values('number').itertuples():
            k=str(a.number)+'_'
            with np.load(D/'BNCI/keys'/a.file)as ref:
                true=ref['permutation']
                assert int(ref['cue'])==old[old.number==a.number].iloc[0].y
            y=target(a.file)[true]
            methods={s:z[k+s]for s in METHODS}
            outcomes={}
            for key,values in methods.items():
                good,tot=credit(values,y)
                outcomes[key]=good/tot
            rank=z[k+'real_path']
            if np.any(rank<0)or not np.array_equal(true[rank],np.arange(len(true))):
                raise ValueError('real chronology required for restricted comparison')
            for s in ['rank','joint']:
                np.testing.assert_equal(methods['real_'+s],methods['visible_'+s])
            ys.append(y[rank])
            for key in data:data[key].append(methods[key][rank])
            checks={}
            for g in GROUPS:
                path=z[k+g+'_path']
                checks[g+'_success']=int(np.array_equal(path,rank))
                checks[g+'_calls']=int(path[0]>=0)
            w=methods['real_wave'];u=methods['altered_wave']
            changes=np.sum(np.sign(w[y,None]-w[None,~y])!=np.sign(u[y,None]-u[None,~y]))
            rows.append(dict(tag=tag,person=p,number=a.number,events=len(y),changed_pairs=changes,
                        comparisons=tot,**outcomes,**checks))
    y=np.array(ys)
    pairs=[]
    for method in ['real_wave','real_joint','real_rank','prior_personal','altered_wave','altered_joint','altered_rank']:
        s=np.array(data[method])
        correct,n=credit(s,y)
        m=restricted(s,y)
        pairs.append(dict(tag=tag,person=p,method=method,events=y.size,total=n,retained=m['comparisons']/n,
                            pooled=correct/n,**m))
    return rows,pairs


def run():
    ref=pd.read_csv(ROOT/'results/S513/seal.csv').set_index('kind')
    for k in ref.index:assert digest(list((OUT/k).glob('*.npz')))==ref.loc[k].to_dict()
    records=[];pairs=[]
    for tag in PANELS:
        t=split(tag)
        for p,d in t[t.test].groupby('person'):
            a,b=estimate(tag,p,d);records.extend(a);pairs.extend(b)
    v=pd.DataFrame(records)
    v.to_csv(OUT/'bycommand.csv',index=False)
    e=pd.DataFrame(pairs);e.to_csv(OUT/'restricted.csv',index=False)
    stats=[];tests=[];checks=[];changes=[];support=[]
    for tag,h in v.groupby('tag'):
        people=h.groupby('person')[METHODS].mean()
        I=idx(tag,[0]*len(people),seed=513)
        base=dict(study=tag,people=len(people),commands=len(h),events=h.events.sum())
        compare=dict(rank_vs_half=people.real_rank-.5,joint_vs_wave=people.real_joint-people.real_wave,
             wave_change=people.altered_wave-people.real_wave,rank_change=people.real_rank-people.altered_rank,
             joint_change=people.real_joint-people.altered_joint,transfer_vs_personal=people.real_rank-people.prior_personal)
        for metric,col in people.items():
            stats.append(dict(**base,metric=metric,**interval(col.to_numpy(),I)))
        for k,x in compare.items():
            b=dict(**base,contrast=k,**interval(x.to_numpy(),I))
            changes.append(b)
            if k in ('rank_vs_half','joint_vs_wave'):
                pos,neg,p=sign_test(x.to_numpy());tests.append(dict(**b,pos=pos,neg=neg,p=p))
        checks.append(dict(**base,**{k:h[k].sum()for k in h if k.endswith(('_success','_calls'))
                            or k in ('comparisons','changed_pairs')}))
        for m,q in e[e.tag==tag].groupby('method'):
            assert len(q)==len(people)
            t=q.auc.to_numpy()
            support.append(dict(**base,method=m,pooled=q.pooled.mean(),positions=q.positions.sum(),
                events_used=q.supported.sum(),total=q.total.sum(),comparisons=q.comparisons.sum(),
                mass=q.retained.mean(),**interval(t,I)))
    for r,x in zip(tests,adjust([r['p']for r in tests])):r['holm']=x
    tab(513,'estimates',stats);tab(513,'differences',changes);tab(513,'paired',tests)
    tab(513,'checks',checks);tab(513,'same_position',support)
    print(pd.DataFrame(stats).pivot(index='metric',columns='study',values='estimate').round(5))
    print(pd.DataFrame(tests)[['study','contrast','estimate','ci025','ci975','pos','neg','holm']].round(5).to_string(index=False))
    z=pd.DataFrame(support)
    print(z[z.method.isin(['real_wave','real_rank','real_joint'])][['study','method','pooled','mass','estimate']].round(6).to_string(index=False))
    print(pd.DataFrame(checks)[['study','comparisons','changed_pairs','altered_calls','white_success','separate_calls']].to_string(index=False))


if __name__=='__main__':run()
