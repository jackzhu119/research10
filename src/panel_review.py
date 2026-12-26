"""S308/S309/S312/S316/S322. Aggregate within individual first, preserving design strata."""
import sys,re
from pathlib import Path
import pandas as pd
import numpy as np
from stats_common import holm,describe
from measure_source import BASE,ROOT,contents
from context_bound import CONTEXTS,context
from context_estimator import classification

SIZES=dict(things=10,images32=4,angles32=4,images2800=7,nist=1)
COLS=['scaled_trace','scaled_power2','scaled_area2','scaled_paired2','scaled_power4','scaled_area4',
      'scaled_paired4','scaled_gap_area','scaled_gap_power','scaled_gap_square','scaled_gap_estimand',
      'scaled_paired_difference','scaled_skew_contrast','scaled_random_sd','scaled_ordered',
      'scaled_ref_power','scaled_ref_area','scaled_ref_paired','scaled_one_loss','scaled_full_loss',
      'scaled_order_loss','scaled_loss_drop','scaled_correct_loss','scaled_plug_loss',
      'scaled_area2_loss','scaled_area4_loss','loss_reduction','area_negative']
MOUSE=['images32','angles32','images2800']
def dst(k):
    p=ROOT/'results'/f'S{k}'
    p.mkdir(exist_ok=True)
    return p
def identity(g,j):
    if g in MOUSE:return re.search(r'M[0-9]+_MP[0-9]+',contents()[g,j]['title'])[0]
    return str(j)
def record(k,g,j,name):
    a=pd.read_csv(BASE/f's{k}-{g}-{j:02}/{name}.csv')
    if 'group' in a:assert (a.group==g).all()
    if 'number' in a:assert (a.number==j).all()
    return a.assign(group=g,unit=identity(g,j),number=j)
def summary(a,keys,fields):
    x=a.groupby([*keys,'unit'],observed=True)[fields].mean()
    if not np.isfinite(x.values).all():raise ValueError('missing metric')
    g=x.groupby(level=list(range(len(keys))))
    return g.mean().assign(units=g.size()).reset_index()
def tests(p,vals):
    t=pd.DataFrame([dict(contrast=k,**describe(v))for k,v in vals.items()])
    t['holm_sign_p']=holm(t.sign_p)
    t.to_csv(p/'tests.csv',index=False)
    print(t[['contrast','estimate','positive','negative','holm_sign_p']].to_string(index=False))
def scores(k,z):
    p=dst(k)
    assert not z.duplicated(['group','number','view','stage']).any()
    out=summary(z,['group','view','stage'],COLS)
    out['paired_loss_gain']=1-out.scaled_full_loss/out.scaled_one_loss
    out['area4_vs_two']=out.scaled_area2_loss-out.scaled_area4_loss
    out['power4_vs_two']=out.scaled_plug_loss-out.scaled_correct_loss
    out.to_csv(p/'quartets.csv',index=False)
    post=z[(z.view=='post')&(z.stage=='first')].set_index('unit')
    if k==308:
        assert len(post[post.group=='things'])==10
        tests(p,{k:post.loc[post.group=='things','scaled_'+k].values for k in ['gap_power','gap_area','gap_estimand','loss_drop']})
    if k==322:
        v={}
        for key in ['gap_power','gap_area']:
            h=post.pivot(columns='group',values='scaled_'+key)
            assert h.shape==(16,2)
            for hz in ['5Hz','20Hz']:v[hz+'_'+key]=h[hz].values
            v['20_minus_5_'+key]=(h['20Hz']-h['5Hz']).values
        tests(p,v)
    print(out.loc[out.stage.eq('first'),['group','view','units','scaled_trace','scaled_gap_power','scaled_gap_area','paired_loss_gain']].round(7).to_string(index=False))
def geometry(only=False):
    small=['things'] if only else ['things','images32','angles32','nist']
    if not only:
        rows=pd.concat([record(308,g,j,'design')for g in SIZES for j in range(SIZES[g])])
        a=rows.groupby('group')
        f=a.agg(units=('unit','nunique'),records=('unit','size'),total_events=('events','sum'),
              min_features=('features','min'),max_features=('features','max'),
              min_repeats=('minimum','min'),max_repeats=('maximum','max'),
              least_items=('retained','min'),most_items=('retained','max'),
              most_identical=('equal_rows','max'),gray=('gray',lambda x:x.sum(min_count=1)),
              min_period3=('period3','min'),max_period3=('period3','max'))
        assert f.loc['images2800','units']==6
        f.to_csv(dst(308)/'panel.csv')
        x=pd.concat([record(308,'images2800',j,'summary')for j in range(7)])
        summary(x,['group'],['scaled_trace','scaled_power2','scaled_area2','scaled_paired2','scaled_gap']).to_csv(dst(308)/'pairs.csv',index=False)
        pd.read_csv(BASE/'s308-nist-00/runs.csv').to_csv(dst(308)/'nist_ordinal.csv',index=False)
    z=pd.concat([record(308,g,j,'summary')for g in small for j in range(SIZES[g])])
    assert len(z)==(60 if only else 87)
    scores(308,z)
def lag():
    p=dst(309)
    z=pd.concat([record(309,g,j,'context')for g in MOUSE for j in range(SIZES[g])])
    v=summary(z,['group'],['conditions','comparable','same_previous','pairs','rank','components','max_component',
               'within_fraction','isolated','unique_predecessor','degree_mean','bits'])
    v.to_csv(p/'schedule.csv',index=False);print(v[['group','units','same_previous','rank','unique_predecessor']].to_string(index=False))
    z=pd.concat([record(309,g,j,'effects')for g in MOUSE[:2] for j in range(SIZES[g])])
    fields=['estimable','common_share','inflation','worst','minimum','marginal','marginal_area','direct','direct_area','change','change_area']
    a=summary(z,['group','model'],fields)
    a.to_csv(p/'geometry.csv',index=False)
    t=pd.concat([record(309,g,j,'predict')for g in MOUSE[:2] for j in range(SIZES[g])])
    ix=['group','model','subset']
    q=t.groupby(ix+['unit'])[['test','eligible','tss','sse','control']].sum().reset_index()
    q=q[q.tss>0].copy()
    q['gain']=(q.control-q.sse)/q.tss
    q['relative']=1-q.sse/q.control
    q['improves']=(q.gain>0).astype(float)
    assert (q.test<=q.eligible).all()
    b=summary(q,ix,['test','eligible','gain','relative','improves'])
    b.to_csv(p/'prediction.csv',index=False)
    print(b[b.subset=='all'][['group','model','gain','improves']].round(5).to_string(index=False))
def joint():
    data=[];graph=[]
    for j in range(7):
        g='images2800';d=record(312,g,j,'bounds')
        with np.load(BASE/f's308-{g}-{j:02}/sequence.npz',allow_pickle=False)as r:
            label,index=r['label'],r['index']
        assert set(d.context)==set(CONTEXTS)
        for a in d.itertuples(index=False):
            h=classification(*(context(label,v,CONTEXTS[a.context])for v in index))
            assert (h['rank'],h['common'],h['components'],h['vertices'])==(a.joint,a.common,a.components,a.vertices)
            graph.append(dict(unit=a.unit,number=j,context=a.context,nontrivial=int(h['rank']>=2),
                              nontrivial_possible=int(h['rank']>=2 and h['possible']),**h))
        data.append(d)
    z=pd.concat(data)
    fields=['items','joint','common','active','largest','largest_component','paired_edges','eligible_edges',
       'trace','area','expected_trace_share','expected_area_share','trace_share','area_share']
    v=summary(z,['context'],fields)
    for key in ['gray_rank','per_contrast','per_pair']:
        q=z.groupby(['context','unit'])[key].mean().groupby(level=0)
        v[key]=v.context.map(q.mean());v[key+'_units']=v.context.map(q.count())
    v.to_csv(dst(312)/'projections.csv',index=False)
    y=pd.DataFrame(graph)
    w=summary(y,['context'],['isolated','parallel','strong','weak','possible','nontrivial','nontrivial_possible'])
    w=w.merge(y.groupby('context').agg(total_records=('number','size'),rank_min=('rank','min'),rank_max=('rank','max'),
            common_min=('common','min'),common_max=('common','max'),nonzero_records=('nontrivial','sum'),
            estimable_nonzero_records=('nontrivial_possible','sum')).reset_index(),on='context')
    w.to_csv(dst(316)/'native.csv',index=False)
    print(v[['context','joint','common','gray_rank','trace_share','area_share']].to_string(index=False))
    print(w[['context','rank_min','rank_max','nonzero_records','estimable_nonzero_records']].to_string(index=False))
if __name__=='__main__':
    if sys.argv[1]=='things':geometry(True)
    elif sys.argv[1]=='all':geometry();lag();joint()
    else:raise ValueError('expected things or all')

