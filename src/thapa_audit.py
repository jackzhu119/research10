"""Verify that all trial support derives from pinned session files."""
from pathlib import Path
import sys,hashlib
import numpy as np
import pandas as pd
from thapa_native import KEY,ROOT,CH,WINDOWS

def trials(base,with_features=False,mode='primary'):
    folder=base/'s234'
    xs=[];zs=[];pows=[]
    for f in sorted(folder.glob('p??d??.csv')):
        x=pd.read_csv(f,float_precision='round_trip')
        clock=x[['cue_diff','end_diff','acc_diff']].abs().le(1.000001).all(axis=1)
        derivative=x.discard.eq(0)&x.ordered&x.onehot
        np.testing.assert_array_equal(x.valid,clock&derivative&x.reported.eq(x.target))
        x['clock_ok']=clock;x['valid_mat']=derivative
        if with_features:
            meta=pd.read_csv(f.with_suffix('.sha')).iloc[0]
            p=f.with_suffix('.npz')
            assert hashlib.sha256(p.read_bytes()).hexdigest()==meta.feature_sha256
            with np.load(p)as z:
                np.testing.assert_array_equal(z['channels'],CH)
                np.testing.assert_array_equal(z['windows'],WINDOWS)
                for k in ['run','valid','trial','cue','move','end','target']:
                    np.testing.assert_allclose(x['reported' if k=='target' else k],z[k],equal_nan=True)
                xsupport=np.isfinite(z['mu']).all(axis=(1,2,3))&np.isfinite(z['power']).all(axis=(1,2))
                assert xsupport[derivative].all()
                zs.append(z['mu']);pows.append(z['power'])
        if mode=='mat':x['valid']=derivative
        elif mode!='primary':raise ValueError(mode)
        x['y']=x.reported.astype(int)-1
        x['S']=np.where(x.y<2,1,-1)
        x['U']=np.where(x.y.isin([0,3]),1,-1)
        x['W']=x.S*x.U
        np.testing.assert_array_equal(x.W,np.where(x.y%2==0,1,-1))
        xs.append(x)
    if len(xs)!=49:raise ValueError('incomplete release')
    q=pd.concat(xs,ignore_index=True)
    assert len(q)==7097 and q.groupby(KEY).ngroups==240 and q.person.nunique()==23
    assert not q.duplicated(KEY+['trial']).any() and q.trial.eq(q.row).all()
    if not with_features:return q
    a=np.concatenate(zs);b=np.concatenate(pows)
    return q,a,b

def main(base):
    folder=base/'s234';out=ROOT/'results/S234';out.mkdir(exist_ok=True)
    x,means,powr=trials(base,True)
    meta=pd.concat([pd.read_csv(f) for f in sorted(folder.glob('p??d??.sha'))])
    assert meta.sha256.nunique()==49 and meta.feature_sha256.nunique()==49
    cnt=pd.read_csv(ROOT/'catalog/source_Thapa_sessions.csv')
    assert len(meta.merge(cnt,on=['file','bytes'],validate='one_to_one'))==49
    meta[['file','bytes','sha256']].to_csv(ROOT/'catalog/Thapa_session_hashes.csv',index=False)
    d=pd.concat([pd.read_csv(f)for f in sorted(folder.glob('*.runs'))])
    assert len(d)==240 and d.same_len.all()
    q=d.groupby(['fs','header_channels','stored_channels']).agg(runs=('run','size'),frames=('frames','sum'),opaque=('opaque','sum'),
             short_row=('short_row','sum'),extra_column=('extra_col','sum'))
    q.to_csv(out/'headers.csv')
    records=[]
    for grp,z in [('all',x),('day1',x[x.day==1]),('held',x[x.day>1]),('primary',x[x.valid]),('reviewed',x[x.valid&x.manual.eq(1)])]:
        a=z[z.valid]
        records.append(dict(cohort=grp,people=z.person.nunique(),sessions=z.groupby(KEY[:2]).ngroups,runs=z.groupby(KEY).ngroups,slots=len(z),
                  starts=z.cue.notna().sum(),mat_valid=z.valid_mat.sum(),public_targets=z.target.notna().sum(),discarded=z.discard.sum(),
                  primary=z.valid.sum(),target_agreement=(z.target==z.reported).sum(),index_agreement=z.clock_ok.sum(),
                  fractional_move=(abs(z.move-z.move.round())>1e-7).sum(),manual=a.manual.sum(),rt_below_half=(a.rt<.5).sum(),rt_median=a.rt.median(),
                  rt_min=a.rt.min(),rt_max=a.rt.max(),conversion_discrepancy=(abs(z.converted-z.move)>1.e-7).sum()))
    t=pd.DataFrame(records);t.to_csv(out/'availability.csv',index=False)
    r=pd.read_csv(folder/'pilot.csv');r.to_csv(out/'native_pilot.csv',index=False)
    print(t.to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]))
