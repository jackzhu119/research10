"""S785/786. Compare equal early responses with and without future timing.

No change to the margins and hence no change in flash AUC or target recall
is possible when the manipulation is applied only after aggregation.
"""
import numpy as np,pandas as pd
from clinical_clock import (BASE,ROOT,PLAN,READ,NUM,ARMS,native,path,seal,tab,digest,
               METHODS,BUDGET,VIEWS,split_max)
from prior_link import JOIN,SUMMARY,RECORDS
from layout_readout import paired,correct,rankauc,recall
from stop_curve import matched

ENDPOINTS=['output','early','final']


def readout(g,b):
    s=PLAN/(g+'.csv')
    n=NUM[g]
    assert dict(meta=digest([s])['sha256'],**seal(g))==pd.read_csv(ROOT/f'results/S{n}/seal.csv').iloc[0].to_dict()
    clocks=pd.read_csv(s)
    assert clocks.unseen.eq(1).all()and clocks.gap.eq(0).all()
    meta=native(g);details=[];auc=[];events={}
    for k,x in clocks.groupby('file'):
        p,h=meta[k]
        target=b[b.relative_path==p].sort_values('trial_number')
        assert len(target)==len(x)and target.valid.eq(1).all()and target.instruction.eq(1).all()
        assert target.coordinate.eq(1).all() and target.conflict.eq(0).all()
        y=target.code.to_numpy(int);out=target.native_output.to_numpy(int)
        np.testing.assert_array_equal(target.trial_number.to_numpy(),x.action.to_numpy()+1)
        with np.load(path(g,k))as r:
            m=r['masks'];j=r['trial'];l=r['length'];u=r['usable'];v=r['margins']
            prob=r['prob'];offer=r['offer'];mem=r['member'];logs=r['w']
            beta=float(r['coefficient']);clock=r['eligible']
            assert r['views'].tolist()==list(VIEWS)and r['methods'].tolist()==METHODS
            assert r['budget'].tolist()==BUDGET
            np.testing.assert_array_equal(l,target.events)
            np.testing.assert_array_equal(l,clock+4)
            np.testing.assert_array_equal(l,r['counts']+2)
            np.testing.assert_array_equal(r['end'],l*64)
            np.testing.assert_array_equal(r['ticks'],np.concatenate([np.arange(w)*64 for w in l]))
        for a in x.itertuples():
            w=a.action;sel=j==w;t=m[sel];mask=t[-4]
            assert w+1==target.iloc[w].trial_number
            actual=out[w];goal=y[w]
            roles=t[:,goal];member=t[:,actual]
            np.testing.assert_array_equal(mem[w,0],mask)
            np.testing.assert_array_equal(mem[w,1],t.mean(0))
            r=dict(panel=g,person=a.person,visit=a.visit,condition=a.condition,file=k,action=w,
                constant=int(l.max()==l.min()),flashes=len(t),command_time=a.horizon/256,
                released=int(target.iloc[w].in_model),logged=int(actual==goal),
                hit_output=member[-4],ref_output=member.mean(),first_output=member[0],last_output=member[-1],
                hit_goal=roles[-4],ref_goal=roles.mean(),first_goal=roles[0],last_goal=roles[-1],
                output=float(member[-4])-member.mean(),intent=float(roles[-4])-roles.mean(),
                output_credit=offer[w,0,actual],output_random=offer[w,1,actual],
                goal_credit=offer[w,0,goal],goal_random=offer[w,1,goal])
            for z,tag in enumerate(BUDGET):
                length=3 if z==0 else len(t)-2
                values=v[sel][:length];flags=roles[:length]
                np.testing.assert_allclose(values@t[:length],logs[z,w],atol=1.e-10,rtol=0)
                key=(a.person,a.visit,a.condition,tag)
                events.setdefault(key,[]).append(np.array([values,flags]))
                r[tag+'_recall']=recall(flags,values)
                r[tag+'_events']=len(values)
                for z0,name in enumerate(METHODS):
                    q=prob[z,z0,w]
                    extra=[np.zeros_like(mask),t[0],t[-1],mask][z0]
                    np.testing.assert_array_equal(q,split_max(logs[z,w]+beta*extra))
                    r[tag+'_'+name]=q[goal];r[tag+'_'+name+'_match']=q[actual]
                r[tag]=r[tag+'_clock']-r[tag+'_eeg']
                r[tag+'_benefit']=max(r[tag],0)
                r[tag+'_harm']=max(-r[tag],0)
                r[tag+'_agreed']=r[tag+'_clock_match']-r[tag+'_eeg_match']
            details.append((r,member,roles))
    for (i,v,c,tag),x in events.items():
        scores,flags=np.concatenate(x,axis=1)
        level,pairs=rankauc(flags,scores)
        auc.append(dict(panel=g,person=i,visit=v,condition=c,budget=tag,auc=level,
                   flash_pairs=pairs,measured=len(scores),targets=int(flags.sum())))
    d=pd.DataFrame([a[0]for a in details]);u=pd.DataFrame(auc)
    for _,t in d.groupby(['person','visit','condition']):
        for l,name in [(1,'output'),(2,'goal')]:
            r=matched([details[h][l] for h in t.index],3)
            np.testing.assert_array_equal(t['hit_'+name],r['ended'])
            d.loc[t.index,'ongoing_'+name]=r['continuing']
            d.loc[t.index,'contrast_'+name]=r['difference']
    return d,u


def summarize(d):
    cols=['output','early','final','intent','logged','hit_output','ref_output','first_output','last_output',
        'hit_goal','ref_goal','first_goal','last_goal','goal_credit','goal_random','output_credit','output_random',
        'command_time','contrast_output','ongoing_output','contrast_goal','ongoing_goal']
    cols+=[t+'_'+s for t in BUDGET for s in METHODS+['recall','agreed','harm','benefit']+[k+'_match'for k in METHODS]]
    z=d.groupby(['person','visit','condition'])
    p=z[cols].mean()
    p['correct_display_min']=60*z.logged.sum()/z.command_time.sum()
    p['early_hypothetical_seconds']=282/256
    return p


def test(g,d,u):
    n=NUM[g];allrows=[];tests=[];extra=[];profile=[]
    for variant in (['all','regular_fixed']if g=='F'else ['all']):
        view=d if variant=='all'else d[(d.condition!='Static')|d.constant.eq(1)]
        a=summarize(view)
        v=a.groupby(['person','condition']).mean()
        for c in ARMS[g]:
            b=v.xs(c,level=1);s=view[view.condition==c]
            info=dict(panel=g,condition=c,cohort=variant,people=len(b),files=s.file.nunique(),commands=len(s),
                       outside_release=len(s)-s.released.sum(),ongoing=s.contrast_output.notna().sum(),
                       paired_subjects=b.contrast_output.notna().sum())
            allrows.append(dict(**info,**b.mean().to_dict()))
            for t in ENDPOINTS+['intent','early_agreed','final_agreed']:
                data=paired(b[t],n)
                if g=='N'and t in ENDPOINTS:tests.append(dict(panel=g,condition=c,metric=t,**data))
                data.pop('p')
                extra.append(dict(**info,metric=t,**data))
            if variant!='all':continue
            for k in BUDGET:
                h=u[(u.condition==c)&(u.budget==k)]
                profile.append(dict(panel=g,condition=c,budget=k,people=h.person.nunique(),sessions=len(h),
                    commands=len(s),events=h.measured.sum(),targets=h.targets.sum(),
                    auc=h.groupby('person').auc.mean().mean(),recall=b[k+'_recall'].mean(),
                    raw=b[k+'_eeg'].mean(),end_exposed=b[k+'_clock'].mean(),
                    credited=s[k+'_benefit'].sum(),spoiled=s[k+'_harm'].sum(),device=b.logged.mean()))
        if g=='F':
            p,q,s=[a.xs(c,level='condition').sort_index()for c in ARMS[g]]
            assert len(p)==len(q)==len(s)==30 and p.index.equals(q.index)and q.index.equals(s.index)
            for tag,x,y in [('dynamic_minus_static',(p+q)/2,s),('language_minus_dynamic',q,p)]:
                h=(x-y).groupby('person').mean()
                for key in ENDPOINTS+['intent','logged','command_time','correct_display_min','early_agreed','final_agreed']:
                    r=paired(h[key],n)
                    item=dict(panel=g,condition=tag,cohort=variant,metric=key,
                       left=x[key].mean(),right=y[key].mean())
                    if variant=='all'and tag=='dynamic_minus_static'and key in ENDPOINTS:
                        tests.append(dict(**item,**r))
                    r.pop('p');extra.append(dict(**item,**r))
    assert len(tests)==(3 if g=='F'else 6)
    correct(tests)
    # Use consistent column order for both arm estimates and paired interactions.
    for h,k in [('levels',allrows),('primary',tests),('effects',pd.DataFrame(extra).to_dict('records')),('flash',profile)]:
        tab(n,h,k)
    print(pd.DataFrame(tests).round(6).to_string(index=False))
    a=pd.DataFrame(allrows);print(a.loc[a.cohort=='all',['condition','hit_output','ref_output',
        'contrast_output','early_eeg','early_clock','final_eeg','final_clock','logged']].round(5).to_string(index=False))


def main():
    assert digest([RECORDS,SUMMARY,JOIN])==pd.read_csv(ROOT/'results/S781/readout.csv').iloc[0].to_dict()
    b=pd.read_csv(JOIN)
    READ.mkdir(exist_ok=True)
    for g in 'FN':
        t,u=readout(g,b)
        assert len(t)==(1079 if g=='F'else 480)
        f=[READ/(g+'.csv'),READ/(g+'_flash.csv')]
        t.to_csv(f[0],index=False);u.to_csv(f[1],index=False)
        test(g,t,u);tab(NUM[g],'readout',[digest(f)])


if __name__=='__main__':main()
