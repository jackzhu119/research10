"""S416. Do realized display frequencies follow instructed or recorded choices?

All predictors receive only a mask list. The acquisition state traces enter only
coverage, post hoc filtering and error-stratified evaluation. They never define
the prediction window.
"""
import sys
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from first_order import BASE,tab
from marker_masks import fetch,pmf,OUT as CONTROL
from appliance_eeg import idx,interval
from script_transfer import adjust

OUT=BASE/'s416out'
AUD=BASE/'s416trace'


def exposure(A):
    if not len(A)or A.ndim!=2 or (A.sum(1)==0).any():raise ValueError
    n=len(A)
    for tag,s in [('first',A[:1]),('head17',A[:17]),('half',A[:(n+1)//2]),('tail17',A[-17:]),('full',A)]:
        if tag.endswith('17')and n<17:continue
        x=s.sum(0,dtype=int)
        size=s.sum(1)
        yield tag,x,pmf(x),len(s),size.mean(),size.std()


def sign(score):
    return .5+.5*np.sign(score)


def audit(g):
    files=sorted(p for p in AUD.glob(g+'-??/*.csv')if not p.parent.name.endswith('-00'))
    time=pd.concat([pd.read_csv(p)for p in files],ignore_index=True)
    assert not time.duplicated(['file_hash','trial']).any()
    clock=time.set_index(['file_hash','trial'])
    check=pd.read_csv(CONTROL/(g+'.csv')).set_index(['file_hash','trial','budget'])
    details=[];analysis=[]
    for m,A,shape in fetch(g):
        k=m['k'];tag=(m['file_hash'],m['trial'])
        v=clock.loc[tag]
        assert v.exposures==len(A)
        cue=m['cue'];out=m['selected']
        cued=m['status']=='usable'
        known=0<=out<k
        after=(v.selected_at>v['last'])
        one=(v.output_unique==out+1 and v.post_values==1 and known)
        late=(v.selected_active==0 and v.selection_phase==3 and after)
        shown_late=(v.display_at>v['last']or v.display_at==-1)
        override=(v.override>0)
        early_fake=(v.override_at>=0 and v.override_at<=v['last'])
        valid=(cued and one and late and shown_late and not early_fake)
        use=valid and v.override==0
        details.append(dict(**m,known=known,correct=float(out==cue) if known and cued else np.nan,
           after_last=after,single_post=one,active=v.selected_active,late=late,
           phase3=v.selection_phase==3,display_header=v.display_recorded,display_positive=v.display_at>=0,
           display_early=not shown_late,override_positive=override,fake_early=early_fake,
           override_diff=override and v.override!=out+1,valid=valid,no_override=use,
           delay_ms=1000*(v.selected_at-v['last'])/256 if v.selected_at>=0 else np.nan))
        if not cued or not known or m['phase']!='Test':continue
        for b,n,p,length,ms,sd in exposure(A):
            if b in ('first','head17','full'):
                base=check.loc[(*tag,'prefix17' if b=='head17'else b)]
                assert np.isclose(base['most'],p[cue]) and np.isclose(base.most_selection,p[out])
            favor=(n[out]-n[cue])
            analysis.append(dict(**m,budget=b,events=length,mean_size=ms,sd_size=sd,
               wrong=out!=cue,late=valid,clean=use,any_display=v.display_at>=0,
               wrong_visible=bool(use and v.display_at>=0 and out!=cue),
               pair=sign(favor),above_half=sign(favor)-.5,margin=favor/length,
               tied=favor==0,wins=favor>0,losses=favor<0,top_cue=p[cue],top_output=p[out],
               excess=p[out]-p[cue]))
    assert len(details)==len(time)
    OUT.mkdir(exist_ok=True)
    d=pd.DataFrame(details);h=pd.DataFrame(analysis)
    d.to_csv(OUT/(g+'-control.csv'),index=False)
    h.to_csv(OUT/(g+'-masks.csv'),index=False)
    print(g,d[d.phase=='Test'].groupby('condition')[['known','after_last','late','active','valid','no_override','display_positive']].mean().to_string())
    print(h[(h.budget=='full')&h.wrong].groupby('condition')[['pair','tied','top_cue','top_output','margin']].mean().round(4).to_string())


def sign_test(x):
    a=np.array(x)
    n=(np.abs(a)>1e-12).sum()
    pos=(a>1e-12).sum()
    return dict(pos=int(pos),neg=int(n-pos),ties=int(len(a)-n),p=binomtest(pos,n).pvalue if n else 1.)


def summary(groups):
    trac=[];results=[];comparisons=[];lengths=[];checks=[]
    for g in groups:
        a=pd.read_csv(OUT/(g+'-control.csv'))
        d=pd.read_csv(OUT/(g+'-masks.csv'))
        cond='AD'if g=='K'else 'ADdiff'
        for (phase,c),z in a.groupby(['phase','condition']):
            cols=['known','after_last','single_post','active','late','phase3','display_header','display_positive',
               'display_early','override_positive','fake_early','override_diff','valid','no_override']
            trac.append(dict(g=g,phase=phase,condition=c,n=len(z),people=z.person.nunique(),**{h:int(z[h].sum())for h in cols},
                median_selected_delay_ms=z.delay_ms.median(),min_selected_delay_ms=z.delay_ms.min(),correct_fraction=z.correct.mean()))
        for (condition,wrong),h in d[d.budget=='full'].groupby(['condition','wrong']):
            lengths.append(dict(g=g,condition=condition,wrong=wrong,people=h.person.nunique(),blocks=len(h),mean=h.length.mean(),
                 min=h.length.min(),max=h.length.max(),median=h.length.median(),mask_size=h.mean_size.mean()))
        pilot=set(a.person[a.discovery==1])
        for subset,z in [('all',d),('late',d[d.late]),('no_override',d[d.clean]),
                       ('visible',d[d.clean&d.any_display]),('no_pilot',d[~d.person.isin(pilot)])]:
            if z.empty:continue
            for case,q in [('wrong',z[z.wrong]),('unconditional',z)]:
                if q.empty:continue
                for (budget,c),h in q.groupby(['budget','condition']):
                    meta=dict(g=g,subset=subset,case=case,budget=budget,condition=c)
                    keys=['pair','tied','margin','top_cue','top_output','excess']
                    m=h.groupby('person')[keys].mean()
                    i=idx(g,[g]*len(m),seed=416)
                    for key in keys:
                        results.append(dict(**meta,stat=key,people=len(m),blocks=len(h),**interval(m[key].to_numpy(),i),
                               micro=h[key].mean(),wins=h.wins.sum(),losses=h.losses.sum(),equal=h.tied.sum()))
                for key in ['pair','margin','excess']:
                    p=q.pivot_table(index='person',columns=['condition','budget'],values=key)
                    for b in ['full','head17','first','half','tail17']:
                        if (cond,b)not in p or ('CB',b)not in p:continue
                        diff=p[cond,b]-p['CB',b]
                        delta={'adaptive_minus_cb':diff,'adaptive_vs_zero':p[cond,b]-(.5 if key=='pair'else 0)}
                        if b=='tail17'and (cond,'head17')in p and ('CB','head17')in p:
                            delta['change_minus_cb']=diff-(p[cond,'head17']-p['CB','head17'])
                        for comp,x in delta.items():
                            v=x.dropna().to_numpy()
                            if not len(v):continue
                            r=dict(g=g,contrast=comp,case=case,stat=key,budget=b,subset=subset,people=len(v),
                                 **sign_test(v),**interval(v,idx(g,[g]*len(v),seed=416)))
                            if subset=='all':comparisons.append(r)
                            else:checks.append(r)
    for pool in [comparisons,checks]:
        if len(pool):
            for r,v in zip(pool,adjust([k['p']for k in pool])):r['holm']=v
    for tag,rows in [('timing',trac),('outcomes',results),('contrasts',comparisons),('sensitivity',checks),('length',lengths)]:
        if len(rows):tab(416,tag,rows)
    print(pd.DataFrame(comparisons).query("case=='wrong' and stat=='pair' and contrast=='adaptive_minus_cb'").round(5).to_string(index=False))


if __name__=='__main__':
    if sys.argv[1]=='summary':summary(sys.argv[2:])
    else:
        for g in sys.argv[1:]:audit(g)
