"""S517. All supported comparisons of a frozen clinical history predictor."""
import numpy as np
import pandas as pd
from first_order import ROOT,tab
from fit_forecasts import load,CHECK,OUT
from typing_packets import digest
from protected_projection import credit
from composition_scores import sign_test
from appliance_eeg import idx,interval
from script_transfer import adjust

KEYS=['history','learned','same','same_joint','past','past_joint']


def auc(s,y):
    k,n=credit(s,y)
    return k/n


def win(z,y):
    a=z==np.max(z)
    return a[y].sum()/a.sum()


def score_run(r):
    k=r.file
    z=np.load(OUT/'pred'/f'{k:03d}.npz')
    c=load('clock',k);y=load('answers',k)['target']
    g=c['group'];valid=c['valid']
    present=y[valid]
    base=dict(file=k,person=r.person,visit=r.session,mode=r.mode,phase=r.phase)
    methods=KEYS if r.phase=='copy'else ['history']
    scores={s:z[s][valid]if s in ['history','learned']else z[s]for s in methods}
    assert all(len(v)==len(present)for v in scores.values())
    h=z['history']
    z.close()
    eligible=int(present.any()and not present.all())
    reference=dict(**base,all_events=len(y),available=len(present),positive=present.sum(),eligible=eligible,
             **{tag:auc(v,present)if eligible else np.nan for tag,v in scores.items()})
    out=[]
    cuts=np.r_[0,np.where(np.diff(g)!=0)[0]+1,len(g)]
    for j,(a,b)in enumerate(zip(cuts,cuts[1:])):
        if a==b:continue
        val=y[a:b]
        if not val.any():continue
        assert val.sum()==1 and valid[a:b].all()and valid[:b].all()
        q=dict(**base,inquiry=j,n=b-a,carried=h[a:b].sum())
        for tag,v in scores.items():
            x=v[a:b]
            d=x[val][0]
            q[tag]=np.mean((d>x[~val])+.5*(d==x[~val]))
            q[tag+'_hit']=win(x,val)
        if r.phase=='copy':
            p=h[a:b]
            assert abs(q['history']-(.5+.5*(p[val].item()-p[~val].mean())))<1.e-12
        out.append(q)
    return out,reference


def personmean(x,keys):
    return x.groupby(['person','mode'])[keys].mean().groupby('person').mean()


def summarize():
    s=pd.read_csv(ROOT/'results/S517/seal.csv').iloc[0].to_dict()
    assert digest(list((OUT/'pred').glob('*.npz')))==s
    d=pd.read_csv(CHECK/'files.csv')
    v=[];f=[]
    for r in d.itertuples():
        rows,z=score_run(r);v.extend(rows);f.append(z)
    ans=pd.DataFrame(v)
    files=pd.DataFrame(f)
    ans.to_csv(OUT/'inquiry.csv.gz',index=False);files.to_csv(OUT/'run.csv',index=False)
    copy=ans[ans.phase=='copy'];cal=ans[ans.phase=='cal']
    assert len(copy)==5620 and len(cal)==4109
    runs=files[(files.phase=='copy')&files.eligible.eq(1)]
    reports=[];contrasts=[];tests=[];matched=[]
    for scope,h in [('copy',copy),('copy14',copy[copy.n==14]),('copy28',copy[copy.n==28]),
                     ('cal',cal),('all_events_by_run',runs)]:
        for mode,b in [('both',h),*h.groupby('mode')]:
            metrics=['history']if scope=='cal'else KEYS
            if scope!='all_events_by_run':metrics=metrics+[k+'_hit'for k in metrics]
            panel=personmean(b,metrics)
            assert not panel.isna().any().any()
            I=idx(mode,[0]*len(panel),seed=517)
            group=dict(scope=scope,mode=mode,people=len(panel),observations=len(b))
            for k,vals in panel.items():reports.append(dict(**group,metric=k,**interval(vals.to_numpy(),I)))
            if scope=='cal':continue
            delta={'history_vs_half':panel.history-.5,'add_same':panel.same_joint-panel.same,
                   'add_past':panel.past_joint-panel.past}
            if scope!='all_events_by_run':
                delta.update(add_hit_same=panel.same_joint_hit-panel.same_hit,add_hit_past=panel.past_joint_hit-panel.past_hit)
            for k,x in delta.items():
                v=x.to_numpy()
                r=dict(**group,contrast=k,**interval(v,I));contrasts.append(r)
                if mode=='both'and scope=='copy'and k in ['history_vs_half','add_same']:
                    pos,neg,p=sign_test(v)
                    tests.append(dict(**r,pos=pos,neg=neg,p=p))
    q=ans[ans.n.eq(14)&ans.inquiry.gt(0)].groupby(['person','mode','phase']).history.mean().unstack().dropna()
    for mode,t in [('both',q),*q.groupby(level='mode')]:
        group=t.groupby(level='person').mean()
        I=idx(mode,[0]*len(group),seed=517)
        matched.append(dict(mode=mode,people=len(group),matched_groups=len(t),cal=group.cal.mean(),copy=group['copy'].mean(),
            **interval((group['copy']-group.cal).to_numpy(),I)))
    for r,x in zip(tests,adjust([t['p']for t in tests])):r['holm']=x
    tab(517,'primary',tests);tab(517,'estimates',reports);tab(517,'effects',contrasts);tab(517,'matched',matched)
    tab(517,'coverage',files.groupby(['phase','mode']).agg(files=('file','size'),eligible=('eligible','sum'),
             total=('all_events','sum'),complete=('available','sum'),target=('positive','sum')).reset_index())
    tab(517,'donor',pd.read_csv(OUT/'donors.csv').groupby('mode').agg(models=('beta','size'),min_people=('people','min'),
        max_people=('people','max'),min_informative=('inquiries','min'),max_informative=('inquiries','max'),
        min_odds=('odds','min'),max_odds=('odds','max')).reset_index())
    t=pd.DataFrame(reports)
    print(t[t['mode']=='both'].pivot(index='metric',columns='scope',values='estimate').round(5).to_string())
    print(pd.DataFrame(tests).round(6).to_string(index=False))
    print(pd.DataFrame(matched).round(5).to_string(index=False))


if __name__=='__main__':summarize()
