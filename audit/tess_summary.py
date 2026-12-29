"""S608 and S612. Aggregates only. No paths, subject codes or acquisition dates."""
import sys
from hashlib import sha256
import pandas as pd
import numpy as np
from tess_features import prepared,tab,ROOT,CHECK,BASE
from tess_trace import TRACE
from tess_zip import CHECKS


def minmax(a):
    a=a.dropna()
    return (a.min(),a.max())if len(a)else(np.nan,np.nan)


def clocks(d):
    all_=prepared(d)
    df=all_[all_.kind!='offline'].copy()
    o=df[df.kind=='online']
    q=df[df.kind=='quiet']
    diff=df.sort_values('gdf_time').groupby('person').apply(
         lambda a:a.gdf_time.diff()-a.seconds.shift(),include_groups=False).to_numpy().ravel()
    overlap=int(np.sum(diff< -1.1))
    mi,ma=minmax(df.clock_delta)
    days=o.groupby(['person','day']).ngroups
    code='d'+str(d)
    head=dict(archive=code,participants=o.person.nunique(),online_dates=days,records=len(all_),
       online=len(o),offline=len(all_)-len(df),quiet=len(q),all_cues=int(o.cue.sum()),
       matched_execution=int(o.target.sum()),matched_ends=int(o.result_events.sum()),
       eligible_runs=int(o.eligible.sum()),eligible_trials=int(o.n_kept.sum()),
       sensors=int(o.sites.min()),max_sensors=int(o.sites.max()),hardware_ref=int(o.cpz_self_difference.sum()),
       duplicates=int(all_.payload.duplicated().sum()),id_conflicts=int(df.label_conflict.sum()),
       cfg_match=int(o.config.sum()),traced=int(o.trace_markers.sum()),overlap=overlap,
       clock_min=mi,clock_max=ma,early_stops=int(o.short.sum()),prefix_min_ticks=int(o.cue_dmin.min()),
       prefix_max_ticks=int(o.cue_dmax.max()),max_same_nominal=int(o.joint_id_matches.max()),
       pilot_records=int(o.s1_pilot.sum()),distinct_outer_online=int(o.outer_id.nunique()),
       payload_set=sha256(''.join(all_.payload).encode()).hexdigest())
    tab(608,'identity'+str(d),[head])
    windows=[]
    for label,group in [('all',o),('nonpilot',o[o.s1_pilot==0])]:
        before=group.before!=''
        ready=group.ready_rest
        exact=group.nominal!=''
        future=group.future_match==1
        assert not (future&~exact).any()
        low,high=minmax(group.loc[ready,'gap_seconds'])
        count=lambda z:int(group.loc[z,'cue'].sum())
        windows.append(dict(archive=code,screen=label,subjects=group.person.nunique(),
             sessions_with_post=group[ready].groupby(['person','day']).ngroups,
             runs=len(group),trials=int(group.cue.sum()),nominal=int(exact.sum()),future=int(future.sum()),
             matched_trials=count(exact),future_trials=count(future),same_date_prior=int(before.sum()),
             same_date_supported=int(ready.sum()),supported_tasks=count(ready),
             missed_without_clock=int((ready&~exact).sum()),unmatched_both=int((~ready&~exact).sum()),
             gap_min_seconds=low,gap_max_seconds=high,
             short_supported=int(group.loc[ready,'short'].sum()),short_all=int(group.short.sum())))
    tab(608,'clock'+str(d),windows)
    print('clock',head['archive'],head['participants'],len(o),'future vs nominal',
           windows[0]['future'],windows[0]['nominal'],'valid',windows[0]['same_date_supported'],
           'short',head['early_stops'],'overlap',overlap,'UTC',mi,ma,flush=True)
    if len(q)>0:
        sep=q[['first_len','last_len','condition_len']]/512.
        tab(608,'timing'+str(d),[dict(archive=code,rows=len(q),complete=int(q.complete.sum()),
          **{z+'_'+f:float(getattr(sep[z],f)())for z in sep for f in ['min','median','max']})])


def consistency(d):
    p=pd.read_csv(TRACE/f'summary{d}.csv')
    rows=[]
    tab(612,'support'+str(d),p.groupby(['status','link'],dropna=False).agg(
               count=('code','size'),cues=('cue','sum'),starts=('target','sum')).reset_index())
    for key,a in p[p.status=='available'].groupby('link'):
        ix=a.unequal_criteria==1
        for name in ['same','cross']:
            def s(x):return int(a[x].sum())
            def q(x):return s(name+'_'+x)
            hits='hits_match'if name=='same'else 'hits_cross'
            wrong='match_wrong'if name=='same'else 'cross_wrong'
            valid=(a[hits]==1)&(a[name+'_'+wrong]==1)&(a[name+'_first']==1)&(a[name+'_ties']==0)
            rows.append(dict(archive='d'+str(d),link=key,criterion=name,people=a.person.nunique(),runs=len(a),
                 trials=s('n'),hits=s('hit'),nonhits=s('n')-s('hit'),raw_code2=s('end2'),raw_code4=s('end4'),
                 unequal_criteria=int(ix.sum()),asymmetric_pass=int(a.loc[ix,name+'_ok'].sum()),
                 unequal_hits=s('unequal_hits'),hit_counts_agree=s(hits),wrong_counts_agree=q(wrong),
                 match_endpoint=s('n')-q('bad'),wrong_endpoint=q('bad'),pass_run=q('ok'),
                 earlier_cross=q('early'),ties=q('ties'),all_ties=q('any_equal'),both=q('both'),
                 first_cross_checks=q('first'),complete_checks=int(valid.sum()),
                 called_hits=q('hits'),called_wrong=q('wrong'),called_timeout=q('expired'),
                 labelled_wrong=s('wrong'),clock_max_error=float(a.timing_error.max()),
                 sum_max_error_pct=float(a.column_error.max()),nonmonotone=s('nonmonotone'),
                 timing_incorrect_if_7sec=q('before_timeout'),samples=s('count')))
    tab(612,'check'+str(d),rows)
    for b in rows:print(b['archive'],b['link'],b['criterion'],'wrong',b['wrong_endpoint'],'complete checks',
                          b['complete_checks'],'/',b['runs'],flush=True)


if __name__=='__main__':
    for d in map(int,sys.argv[1:]):clocks(d);consistency(d)
