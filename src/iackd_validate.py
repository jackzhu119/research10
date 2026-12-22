"""S226. Compare BIDS, binary pulses, native waveforms, and inverse clock assignments."""
from pathlib import Path
import re,sys,hashlib
import numpy as np
import pandas as pd
from iackd_clock import FS,KEY,ROOT,paths
from iackd_native import fingerprint_stats,PHASE,BANDS,EYE,ROI,SEG

def files(base,k):
    path=base/'s226'/('s%02d_%s_%02d'%k)
    m=pd.read_csv(str(path)+'_meta.csv').iloc[0]
    p=path.with_suffix('.npz')
    if m.file!=p.name or hashlib.sha256(p.read_bytes()).hexdigest()!=m.sha256:raise ValueError(k)
    return p,m

def markers(a):
    vmrk=Path(str(a)+'_eeg.vmrk').read_text(encoding='utf-8-sig')
    m=np.asarray(re.findall(r'^Mk(\d+)=Stimulus,S\s*(\d+),(\d+),1,0',vmrk,re.M),int)
    assert vmrk.count('\nMk')==len(m)
    return m[:,2]-1,m[:,1]

def receipts(base):
    links=pd.read_csv(base/'s225/links.csv')
    hist=pd.read_csv(base/'s224/summary.csv').set_index(KEY)
    src=pd.read_csv(ROOT/'catalog/source_IACKD_phase.csv')
    digests=set(src[src.file.str.endswith('.eeg')].identity.str.split(':').str[-1])
    rows=[];pairs=[];stats=[];physical=[]
    for k,t in links.groupby(KEY):
        p,meta=files(base,k);a=paths(base/'phase',*k)[0]
        h=hist.loc[k]
        assert meta.recording_sha256 in digests and meta.samples==h.samples
        digests.remove(meta.recording_sha256)
        ranks=pd.read_csv(p.with_name(p.stem+'_ranks.csv'))
        d=pd.read_csv(str(a)+'_events.tsv',sep='\t')
        mt,mc=markers(a)
        with np.load(p) as z:
            np.testing.assert_array_equal(z['tick'],np.rint(d.query('trial_type=="execution"').onset.values*FS))
            w=fingerprint_stats(z['score'],t.event.values)
            pd.testing.assert_frame_equal(w,ranks.drop(columns=KEY),atol=1e-12)
            for name,values in zip(('phase','roi','eye_channels','eye_segments','bands'),(PHASE,ROI,EYE,SEG,BANDS)):
                np.testing.assert_array_equal(z[name],values)
            times=z['trigger_tick'];codes=z['trigger_value'].astype(float)*z['trigger_scale']
            np.testing.assert_allclose(codes,np.rint(codes),atol=1e-6)
            codes=np.rint(codes).astype(int)
            assert len(codes)==len(times)==meta.changes+1
            link=t.merge(ranks,on=KEY+['event','segment'],validate='one_to_one')
            link['supported_14']=np.isin(np.rint(link.pred_tick)+1,times[codes==14]+54)
            keys=dict(zip(KEY,k))
            for tick,code in zip(times,codes):
                if code:physical.append(dict(**keys,tick=tick,code=code))
            for event,c in [('premove',55),('execution',14),('hit',66)]:
                real=times[codes==c];b=real+54
                source=np.rint(d[d.trial_type==event].onset.values*FS).astype(int)
                u=np.unique(source)
                mr=np.unique(mt[mc==h[event+'_code']])
                near=source[:,None]-real
                lag=near[np.arange(len(source)),np.argmin(abs(near),axis=1)]
                rows.append(dict(**keys,kind=event,pulses=len(real),tsv=len(source),unique=len(u),matches=np.isin(source,b).sum(),
                    exact_unique=np.isin(u,b).sum(),no_lag=np.isin(u,real).sum(),unlisted=np.isin(b,u,invert=True).sum(),
                    marker=np.isin(b,mt).sum(),scored_marker=np.isin(b,mr).sum(),median=np.median(lag),min_lag=min(lag),max_lag=max(lag)))
            # Descriptive only. Identify whether all branches point to the same event.
            link['joint']=(link.w0_winner>=0)&(link.w0_winner==link.w1_winner)
            link['dual']=link.joint&(link.event==link.w0_winner)&link.linked
            link['other']=link.joint&~link.dual
            link['label']=np.select([~link.linked,link.target.isna(),(link.ds==link.target)&(link.dc==link.color)],
                                   ['off_table','missing','same'],default='different')
            pairs.append(link);stats.append(meta)
    assert not digests
    return pd.concat(pairs,ignore_index=True),pd.DataFrame(rows),pd.DataFrame(stats),pd.DataFrame(physical)

def check(t):
    u=t[t.linked]
    s=u[u.label.isin(['different','same'])]
    d=s[s.dual]
    return dict(segments=len(t),sessions=t.groupby(KEY).ngroups,assigned=len(u),physical=t.supported_14.sum(),dual=t.dual.sum(),
        joint_other=t.other.sum(),labeled_dual=len(d),incorrect_pair=(d.label=='different').sum(),
        incorrect_direction=(d.ds!=d.target).sum(),incorrect_color=(d.dc!=d.color).sum(),
        incorrect_action=(d.ds*d.dc!=d.target*d.color).sum(),
        **{f'w{j}_'+key:v for j in [0,1] for key,v in dict(top=(u[f'w{j}_rank']==1).sum(),
            mutual=(u[f'w{j}_winner']==u.event).sum(),median_cosine=u[f'w{j}_corr'].median(),
            minimum_winner=u[f'w{j}_max'].min(),median_margin=u[f'w{j}_margin'].median()).items()})

def main(base):
    private=base/'s226';out=ROOT/'results/S226';out.mkdir(exist_ok=True)
    pairs,row,stats,physical=receipts(base)
    for name,z in [('validated',pairs),('lag',row),('receipts',stats),('pulses',physical)]:
        z.to_csv(private/(name+'.csv'),index=False)
    a=row.assign(sample=np.where(row.person>3,'held','pilot')).groupby(['sample','kind'])
    y=a[['pulses','tsv','unique','matches','exact_unique','no_lag','unlisted','marker','scored_marker']].sum()
    y['runs']=a.run.size();y['median_run_lag']=a['median'].median();y['min']=a.min_lag.min();y['max']=a.max_lag.max()
    y.to_csv(out/'edges.csv')
    summaries=[dict(sample=name,**check(t))for name,t in [('all',pairs),('pilot',pairs[pairs.person<=3]),('held',pairs[pairs.person>3])]+list(pairs.groupby('label'))]
    z=pd.DataFrame(summaries);z.to_csv(out/'fingerprint.csv',index=False)
    grp=pairs.groupby(KEY)
    h=grp.agg(segments=('event','size'),assigned=('linked','sum'),both=('dual','sum'),other=('other','sum'))
    h['both_rate']=h.both/h.assigned
    h.describe().to_csv(out/'runs.csv')
    physical.code.value_counts().sort_index().to_csv(out/'pulses.csv',header=['quantity'])
    print(y.to_string());print(z.iloc[:,:14].to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]))
