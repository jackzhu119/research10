"""S531. Verify frozen timing calls, held physiology and the intervention."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from first_order import ROOT,tab
from won_blind import OUT,KEY,WAVES,CASES,original,projection,log_odds,verify
from gap_prior import gap_score,evaluate_score
from verify_pooled_epochs import match,physical
from appliance_eeg import interval,idx
from typing_packets import digest
from composition_scores import sign_test
from script_transfer import adjust


def check():
    verify()
    for name,path in [('seal',OUT/'pred')]:
        s=pd.read_csv(ROOT/'results/S531'/f'{name}.csv').iloc[0].to_dict()
        assert digest(list(path.glob('*.npz')))==s
    v=pd.read_csv(ROOT/'results/S531/inputs.csv').set_index('view')
    for a,p in zip(['unlabelled','orders','calls'],[WAVES,KEY,OUT/'blind']):
        assert digest(list(p.glob('*.npz')))==v.loc[a].to_dict()


def validate(calls,key,name,t,g):
    e=calls[name+'_edges'].astype(int)
    p=key[name]
    o=np.argsort(p)
    np.testing.assert_array_equal(p[o],np.arange(len(g)))
    e[:,:2]=p[e[:,:2]]
    b=calls[name+'_group'][o];w=calls[name+'_time'][o]
    h=set(map(tuple,e))
    true=set()if name in ('independent','scramble')else set(map(tuple,physical(t,615)))
    a,both=e[:,0],e[:,1]
    common=len(true&h)
    cross=int((g[a]!=g[both]).sum())
    across=int(((g[a]<20)!=(g[both]<20)).sum())
    info=dict(arm=name,windows=len(t),expected=len(true),edges=len(e),verified=common,
             spurious=len(e)-common,absent=len(true)-common,cross=cross,cross_half=across,
             unresolved=int((w<0).sum()),**match(g,t,b,w))
    return info


def assess(k):
    name=f'{k:03d}.npz'
    x,sensors,t,labels=original(k)
    wave=projection(x,t)
    y=labels.ravel()
    part='pilot'if k==4 else 'held'
    compiled=[];clocks=[];diagnostic=[]
    with np.load(OUT/'pred'/name)as res,np.load(KEY/name)as key,np.load(OUT/'blind'/name)as calls,np.load(WAVES/name)as raw:
        np.testing.assert_array_equal(key['original'],t)
        a=key['expanded'];keep=key['keep']
        np.testing.assert_array_equal(a[keep],t.ravel())
        original_pz=raw['recorded'][np.argsort(key['recorded'])]
        np.testing.assert_array_equal(original_pz,raw['completed'][np.argsort(key['completed'])][keep])
        np.testing.assert_array_equal(wave,projection(x,a)[keep])
        arms={'explicit':np.concatenate([gap_score(v)for v in t])}
        for mode in CASES:
            full=mode=='completed'
            tt=a if full else t.ravel()
            g=np.repeat(np.arange(40),np.where(key['support'],21,15)if full else 15)
            q=validate(calls,key,mode,tt,g)
            clocks.append(dict(part=part,person=k,**q))
            for v in ['score','lead']:
                b=calls[mode+'_'+v][np.argsort(key[mode])]
                np.testing.assert_array_equal(res[mode+'_'+v],b[keep]if full else b)
            arms[mode]=res[mode+'_score']
        for h in ['wave','joint','fixed_joint']:arms[h]=res[h]
        for j in (0,1):
            held=np.repeat([0,1],300)==j
            h=log_odds(y[~held],res['recorded_lead'][~held])
            assert h==res['betas'][j]
            np.testing.assert_allclose(wave[held]@res['weights'][j],arms['wave'][held],rtol=1e-13,atol=1e-13)
            for z,m in [('joint','recorded'),('fixed_joint','completed')]:
                np.testing.assert_array_equal(arms[z][held],arms['wave'][held]+h*res[m+'_lead'][held])
        for arm,v in arms.items():
            for j,(z,b)in enumerate(zip(v.reshape(-1,15),labels)):
                compiled.append(dict(part=part,person=k,stream=j,arm=arm,**evaluate_score(z,b)))
        diagnostic=dict(part=part,person=k,valid=int(key['support'].sum()),added=len(a)-len(y),
                equal_waveforms=len(y),unchanged_erp=len(y),unchanged_after=int(np.sum(arms['wave']==arms['fixed_joint'])),
                flags=int(res['recorded_lead'].sum()),flags_after=int(res['completed_lead'].sum()),
                beta_min=res['betas'].min(),beta_max=res['betas'].max(),distance=int(res['separation']),
                issue=float(res['error']))
    return compiled,clocks,diagnostic


def report(d,graph,fixed):
    d.to_csv(OUT/'metrics.csv.gz',index=False)
    graph.to_csv(OUT/'checks.csv',index=False)
    fixed.to_csv(OUT/'intervention.csv',index=False)
    tab(531,'clocks',graph.groupby(['part','arm']).sum(numeric_only=True).drop(columns=['person']).reset_index())
    tab(531,'intervention',fixed.groupby('part').agg(people=('person','size'),complete=('valid','sum'),
       added=('added','sum'),equal_pz=('equal_waveforms','sum'),equal_features=('unchanged_erp','sum'),
       equal_final=('unchanged_after','sum'),unique_leaders=('flags','sum'),leaders_after=('flags_after','sum'),
       min_beta=('beta_min','min'),max_beta=('beta_max','max'),min_half_gap_samples=('distance','min'),
       max_oas_error=('issue','max')).reset_index())
    summary=[];tests=[];support=[]
    for part,f in d.groupby('part'):
        top=f.pivot(index=['person','stream'],columns='arm',values='top').groupby('person').mean()
        auc=f.pivot(index=['person','stream'],columns='arm',values='auc').groupby('person').mean()
        I=idx(part,[0]*len(top),seed=531)
        for h in top:
            g=f[f.arm==h]
            b=interval(auc[h].to_numpy(),I)
            summary.append(dict(group=part,method=h,people=len(top),units=len(g),unique=g.unique.sum(),hits=g.top.sum(),
                 **interval(top[h].to_numpy(),I),minimum=top[h].min(),maximum=top[h].max(),
                 auc=b['estimate'],auc025=b['ci025'],auc975=b['ci975']))
        if part=='held':
            for x,y in [('recorded','chance'),('joint','wave'),('joint','fixed_joint')]:
                diff=(top[x]-(1/15 if y=='chance'else top[y])).to_numpy()
                pos,neg,p=sign_test(diff)
                tests.append(dict(first=x,second=y,people=len(diff),positive=pos,negative=neg,
                          **interval(diff,I),p=p))
                da=(auc[x]-(.5 if y=='chance'else auc[y])).to_numpy()
                support.append(dict(first=x,second=y,people=len(da),**interval(da,I)))
    for r,p in zip(tests,adjust([u['p']for u in tests])):r['holm']=p
    tab(531,'outcomes',summary);tab(531,'paired',tests);tab(531,'auc_diff',support)
    print(pd.DataFrame(summary).iloc[:9].round(5).to_string(index=False))


def run():
    check()
    with ProcessPoolExecutor(3)as pool:a=list(pool.map(assess,range(1,56)))
    report(pd.DataFrame([x for g,_,_ in a for x in g]),pd.DataFrame([x for _,g,_ in a for x in g]),
           pd.DataFrame([h for _,_,h in a]))


if __name__=='__main__':run()
