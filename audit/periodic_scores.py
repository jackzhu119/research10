"""S488-S490. Separate evaluation of the fixed forecasts sealed before joining keys."""
import hashlib
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from blind_bags import STORE,panel,name
from brainform_raw import data,K
from whole_run_inference import OUT as LOCAL,auc
from periodic_order import apply_word
from appliance_eeg import idx,interval

METRICS=['auc','cycle']
TARGET='raw'


def percycle(v,Y):
    e=np.asarray(v).reshape(-1,10)
    y=np.asarray(Y).reshape(-1,10)
    if e.shape!=y.shape or y.dtype.kind!='b':raise ValueError('aligned binary outcomes')
    win=e>=e.max(1,keepdims=True)-1.e-10
    a=(win&y).sum(1)/win.sum(1)
    return np.where(y.sum(1)==1,a,np.nan)


def score(v,Y):
    ok=Y.any()and not Y.all()
    u=percycle(v,Y)
    return dict(auc=auc(v,Y)if ok else np.nan,cycle=u.mean()if np.isfinite(u).all()else np.nan)


def check(keys):
    seal=pd.read_csv(ROOT/'results/S489/sealed.csv').set_index('source')
    for group in seal.index:
        files=sorted(name(r) for r in keys if r.tag==group)
        h=hashlib.sha256()
        assert len(files)==seal.at[group,'files']
        for f in files:
            with (STORE/'blind'/(f+'.npz')).open('rb')as x:h.update(hashlib.file_digest(x,'sha256').digest())
        if h.hexdigest()!=seal.at[group,'predictions']:raise ValueError('seal')


def run():
    primary,rest=panel()
    rows=list(pd.concat([primary,rest]).itertuples())
    check(rows)
    out=[];counts=[];offset=[];baseline=[];coverage=[]
    reference={name(x):data(x)['trigger'][:,2] for x in primary.itertuples()}
    for r in rows:
        info=dict(group=r.tag,unit=r.unit,id=name(r))
        source=data(r)
        t=source['t']
        v=source['trigger']
        assert len(t)==600
        valid=r.keycheck==1
        y=v[:,2]==1
        good=y.reshape(-1,10).sum(1)==1
        c=dict(**info,events=len(t),cycles=len(good),valid=int(valid),
           flag_count=int(y.sum()),initial=int(y[::10].sum()),
           cycle_support=int(good.sum()),id_diff=int((v[:,1]!=1+np.arange(len(y))%10).sum()),
           id_flag_mismatch=int(((v[:,1]==1)!=y).sum()),all_at_first=int(np.array_equal(np.arange(len(t))%10==0,y)))
        counts.append(c)
        with np.load(STORE/'blind'/(name(r)+'.npz'))as p:
            w=p['word']
            methods=[a[:-5]for a in p.files if a.endswith('_vote')]
            for method in methods:
                def view(k):return p[method+'_'+k]
                pred=view('vote');order=view('order');lag=view('ticks')
                ordered=int(np.all(order>=0))
                seq=int(np.array_equal(order,np.arange(len(t))))
                timed=int(np.array_equal(lag,t-t.min()))
                exact=int(valid and np.array_equal(pred,y))
                acc=score(pred,y)if valid else dict(auc=np.nan,cycle=np.nan)
                if valid:
                    j=percycle(pred,y)
                    coverage.append(dict(group=r.tag,method=method,streams=1,full_cycle_files=int(good.all()),
                        candidate_cycles=len(j),one_target=int(good.sum()),credit=float(np.nansum(j))))
                out.append(dict(**info,method=method,recovered=ordered,sequence=seq,clock=timed,
                                exact=exact,edges=int(view('edge_count')),ambiguity=int(view('ambiguity')),
                                period=len(w),**acc))
                if method=='raw'and valid:
                    for j in range(len(w)):
                        z=apply_word(order if ordered else None,np.roll(w,j),len(t))
                        offset.append(dict(**info,shift=j,**score(z,y)))
            if r.tag=='primary':
                if not valid:raise ValueError('malformed source')
                with np.load(LOCAL/K/(r.source+'.npz'))as q:
                    np.testing.assert_array_equal(q['Y'],y)
                    methods={k:q[k]for k in ('erp','graph','joint','joint_perm','outgoing')}
                # One prediction per cycle from the empirical position
                # frequencies at the corresponding cycle in other people.
                pool=[reference[name(x)]for x in primary.itertuples()if x.unit!=r.unit]
                methods.update(index=np.mean(pool,axis=0),
                           first=(np.arange(600)%10==0).astype(float),
                           raw=p['raw_vote'],time_permuted=p['permuted_vote'])
                for key,z in methods.items():
                    baseline.append(dict(**info,method=key,**score(z,y)))
    f=pd.DataFrame(out);comp=pd.DataFrame(baseline);q=pd.DataFrame(counts);p=pd.DataFrame(offset)
    for key,b in [('rosters',f),('design',q),('scores',comp),('offset',p)]:
        b.to_csv(STORE/(key+'.csv.gz'),index=False)
    summary=q.drop(columns=['unit','id']).groupby('group').sum()
    summary['streams']=q.groupby('group').size()
    summary['sample_ids']=q.groupby('group').unit.nunique()
    summary['ids_in_reference']=q.groupby('group').unit.agg(
        lambda s:len(set(s)&set(primary.unit)))
    # Pilot IDs have a distinct namespace and no personal crosswalk.
    summary.loc['pilot','ids_in_reference']=np.nan
    tab(488,'support',summary.reset_index())
    conditions=[];results=[];dif=[]
    for group,d in f.groupby('group'):
        store=results if group=='primary'else conditions
        for method,a in d.groupby('method'):
            base=dict(source=group,method=method,files=len(a),ids=a.unit.nunique(),
                cycles=60*len(a),complete_cycle_files=a.cycle.notna().sum(),events=len(a)*600,
                period=a.period.max(),edges=a.edges.sum(),ambiguous=a.ambiguity.sum(),
                recovered=a.recovered.sum(),correct_order=a.sequence.sum(),correct_clock=a.clock.sum(),
                perfect_masks=a.exact.sum())
            for metric in METRICS:
                b=a.groupby('unit')[metric].mean().dropna()
                if not len(b):continue
                I=idx(group,[0]*len(b),seed=489)
                store.append(dict(**base,metric=metric,**interval(b.to_numpy(),I)))
    tab(489,'reconstruction',results);tab(490,'reconstruction',conditions)
    summary2=pd.DataFrame(coverage).groupby(['group','method']).sum().reset_index()
    summary2['all_valid_cycle_accuracy']=summary2.credit/summary2.one_target
    tab(490,'valid_cycles',summary2)
    shifted=[]
    for group,a in p.groupby('group'):
        b=a.groupby(['unit','shift'])[METRICS].mean().groupby(level=1).mean()
        for j,v in b.iterrows():shifted.append(dict(source=group,shift=str(j),**v.to_dict()))
        shifted.append(dict(source=group,shift='mean',**b.mean().to_dict()))
    tab(489,'alignment',shifted)
    report=[]
    for k in METRICS:
        b=comp.pivot_table(index='unit',columns='method',values=k,aggfunc='mean')
        I=idx(k,[0]*len(b),seed=489)
        for method,v in b.items():
            report.append(dict(metric=k,method=method,people=len(b),recordings=len(primary),
                   **interval(v.to_numpy(),I)))
        for j in ('erp','joint','graph','time_permuted'):
            z=(b['raw']-b[j]).to_numpy()
            dif.append(dict(metric=k,left='raw',right=j,positive=int((z>1e-10).sum()),
                 negative=int((z< -1e-10).sum()),**interval(z,I)))
    tab(488,'baselines',[r for r in report if r['method'] in ['first','index','erp']])
    tab(489,'scores',report);tab(489,'paired',dif)
    print(summary[['streams','cycle_support','initial','flag_count','all_at_first']].to_string())
    print(pd.DataFrame(results+conditions).query("metric=='cycle'")[
         ['source','method','files','recovered','correct_order','correct_clock','perfect_masks','estimate']].to_string(index=False))
    print(pd.DataFrame(report).pivot(index='method',columns='metric',values='estimate').round(6).to_string())


if __name__=='__main__':run()
