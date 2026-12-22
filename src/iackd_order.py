"""S230. Trial positions, two clocks and alternative release label streams."""
import sys
from pathlib import Path
import h5py
import pandas as pd
import numpy as np
from iackd_clock import KEY,FS,ROOT,paths
from iackd_link import read

def before(start,t):
    """Last raw behavioral trial whose start is <= t. Missing stays -1."""
    if not np.all(np.diff(start)>0):raise ValueError('unsorted times')
    return np.searchsorted(start,t,side='right')-1

def verification(r,e):
    out=[];g=r.groupby(KEY)
    for k,v in e.groupby(KEY):
        u=g.get_group(k).sort_values('trial');on=u.start.to_numpy()
        np.testing.assert_array_equal(u.trial,np.arange(len(u)))
        native=v.tick.to_numpy()/FS
        for method,j in [('uncorrected_go',before(on,native)),('uncorrected_prepare',before(on,v.pre.to_numpy()/FS)),
               ('nearest_go',np.abs(native[:,None]-on).argmin(1))]:
            w=v.copy();w['clock']=method;w['chosen']=j
            w['match']=(u.rs.to_numpy()[j.clip(0)]==w.target)&(u.rc.to_numpy()[j.clip(0)]==w.color)
            w['match_missing']=((j<0)&w.target.isna())
            w['joint']=(w.match&(j>=0))|w.match_missing
            out.append(w)
    return pd.concat(out,ignore_index=True)

def prepare(base,d):
    results=[];counts=[]
    for k in d[KEY].itertuples(index=False,name=None):
        file=paths(base/'phase',*k)[2]
        p=Path(str(file).replace('IACKD-Motion','IACKD-Prepare').replace('movement-execution','pre-movement').replace('_eeg_leap_','_pre_eeg_'))
        r=dict(zip(KEY,k))
        if not p.exists():
            counts.append(dict(**r,kind='absent'));continue
        with h5py.File(p,'r')as f:
            if 'label_code' not in f:
                assert f['START_CODE'][()].item()==14
                counts.append(dict(**r,kind='other_start14'));continue
            counts.append(dict(**r,kind='preparation'))
            def get(name):return f[name][()].ravel()
            def v(name):return np.array([f[x][()].item()for x in get('trial_info/'+name)])
            def tick(name):
                y=(v(name)-1)*FS/f['meta/srate'][()].item()
                np.testing.assert_array_equal(y,np.rint(y))
                return np.where(np.isfinite(y),np.rint(y)+1,np.nan)
            x=pd.DataFrame(dict(tick=tick('t14'),p55=tick('t55'),pid=get('trial_csv'),ys=get('direct_code')*2-1,
                yc=1-get('color_code')*2,keep=get('keep_mask_1s').astype(bool))).assign(**r)
            np.testing.assert_array_equal(get('label_code'),get('direct_code')+2*get('color_code'))
            results.append(x)
    return pd.concat(results,ignore_index=True),pd.DataFrame(counts)

def compare_prepare(base,d,e,r,v,out,private):
    p,streams=prepare(base,d)
    streams.kind.value_counts().to_csv(out/'prepare_sources.csv',header=['sessions'])
    assert p.tick.notna().all()
    p['tick']=p.tick.astype(int)
    z=p.merge(e,on=KEY+['tick'],how='left',validate='one_to_one')
    z=z.merge(r[KEY+['trial','rs','rc']],left_on=KEY+['pid'],right_on=KEY+['trial'],how='left',validate='many_to_one')
    z=z.merge(v[v.linked][KEY+['tick','ds','dc','lm_trial']],on=KEY+['tick'],how='left',validate='one_to_one')
    z.to_csv(private/'prepare.csv',index=False)
    rows=[]
    for name,t in [('all',z),('retained',z[z.keep])]:
        rows.append(dict(subset=name,segments=len(t),absent_pre=t.p55.isna().sum(),same_raw_id_label=((t.ys==t.rs)&(t.yc==t.rc)).sum(),tsv_clock=t.event.notna().sum(),
                tsv_prepare_tick=(t.p55==t.pre).sum(),tsv_labels=t.target.notna().sum(),same_tsv_label=((t.ys==t.target)&(t.yc==t.color)).sum(),
                execution_clock=t.ds.notna().sum(),same_trial=(t.lm_trial==t.pid).sum(),same_execution_label=((t.ys==t.ds)&(t.yc==t.dc)).sum()))
    pd.DataFrame(rows).to_csv(out/'prepare.csv',index=False)

def rank_residual(slot,s,c):
    a=np.eye(4)[np.asarray(slot,int)]
    b=np.column_stack([s,c,s*c])
    return int(np.linalg.matrix_rank(np.column_stack([a,b]))-np.linalg.matrix_rank(a))

def orders(r,t,w,out,private):
    x=r.copy()
    x['cell']=(x.rs+1+(x.rc+1)//2).astype(int)
    x['template']=x.trial%4
    x['state']=x.cell==x.template
    x['palm_checked']=(np.sign(x.auto)==x.rs*x.rc)&(x.anchors>0)
    x['both_positions']=x.palm_checked&(np.sign(x.rball)==x.rs)&(x.frame>0)
    x['phase']=np.where(x.person==1,'variable','repeated')
    x['group']=x.trial//4
    x['bits']=x.cell.astype(str)
    plans=x.groupby(KEY+['group']).bits.sum().reset_index()
    counts=plans.assign(phase=np.where(plans.person==1,'variable','repeated')).groupby(['phase','bits']).size()
    counts.to_csv(out/'cycles.csv',header=['groups'])
    sched=t[t.linked][KEY+['lm_trial','event','segment','tick','dual','label']].rename(columns=dict(lm_trial='trial'))
    merged=x.merge(sched,on=KEY+['trial'],how='left',validate='one_to_one')
    seed=x[(x.run==1)&(x.hand=='left')&(x.trial<4)].pivot(index='person',columns='trial',values='cell')
    assert (seed.nunique(axis=1)==4).all()
    records=[];cases=[]
    for f,phase in merged.groupby('phase'):
        for method in ['raw','linked_raw','event_ordinal','derivative_ordinal']:
            chunks=[]
            for pid,u in phase.groupby('person'):
                test=u[~((u.run==1)&(u.hand=='left'))].copy()
                if method!='raw':test=test[test.event.notna()].copy()
                i=test[dict(derivative_ordinal='segment',event_ordinal='event').get(method,'trial')].astype(int)%4
                test['pred']=seed.loc[pid].to_numpy()[i]
                test['pred_s']=2*(test.pred//2)-1;test['pred_c']=2*(test.pred%2)-1
                chunks.append(test)
            z=pd.concat(chunks)
            cases.append(dict(schedule=f,method=method,people=z.person.nunique(),sessions=z.groupby(KEY).ngroups,
                targets=len(z),pair=(z.pred==z.cell).sum(),screen=(z.pred_s==z.rs).sum(),color=(z.pred_c==z.rc).sum(),
                action=(z.pred_s*z.pred_c==z.rs*z.rc).sum()))
        ids=phase[KEY+['group']].drop_duplicates()
        records.append(dict(schedule=f,people=phase.person.nunique(),sessions=phase.groupby(KEY).ngroups,
            groups=len(ids),raw=len(phase),template_match=phase.state.sum(),direct_position_check=phase.both_positions.sum(),
            direct_check_template=(phase.both_positions&phase.state).sum(),time_links=phase.event.notna().sum(),
            wave_links=phase.dual.eq(True).sum(),additional_rank=rank_residual(phase.template,phase.rs,phase.rc)))
    merged.to_csv(private/'cycles.csv',index=False)
    pd.DataFrame(cases).to_csv(out/'prediction.csv',index=False)
    pd.DataFrame(records).to_csv(out/'order.csv',index=False)
    a=w[w.clock=='uncorrected_go'].merge(sched[KEY+['event','trial']],on=KEY+['event'],how='left',validate='one_to_one')
    a['offset']=a.chosen-a.trial
    a[a.trial.notna()&(a.chosen>=0)].groupby('offset').agg(number=('trial','size'),labeled=('target','count')).to_csv(out/'misalignment.csv')

def main(base):
    out=ROOT/'results/S230';out.mkdir(exist_ok=True);private=base/'s230';private.mkdir(exist_ok=True)
    d,e,m,r=read(base)
    t=pd.read_csv(base/'s226/validated.csv')
    x=pd.read_csv(base/'s225/frames.csv')
    v=verification(r,e);v.to_csv(private/'lookup.csv',index=False)
    s=v.assign(phase=np.where(v.person==1,'variable','repeated')).groupby(['phase','clock'])
    q=s.agg(executions=('event','size'),labeled=('target','count'),clipped_agreements=('match','sum'),missing_before_start=('match_missing','sum'),
           all_including_missing=('joint','sum'))
    q.to_csv(out/'lookup.csv')
    print(q.to_string())
    compare_prepare(base,d,e,r,t,out,private)
    orders(x,t,v,out,private)
if __name__=='__main__':main(Path(sys.argv[1]))
