"""BI2013a source audit. Retain every structurally valid repetition in S446.
Secondary only: repeat the pooled S433-model fits excluding the two short
sequences preceding the otherwise standard five training segments in one file.
"""
import hashlib,io,zipfile
import numpy as np
import pandas as pd
from scipy.io import loadmat
from additional_marker_sources import HOME as RAW,record,filenames,SIZE
from first_order import BASE,tab
from marker_inference import read,infer

def check():
    g='bi2013'
    r,m,z=read(g)
    tr=r[r.phase.str.endswith('_training')]
    report=tr.groupby(['segments','longest','complete','targets'],as_index=False).size()
    row,=list(tr[tr.complete!=40].itertuples())
    archive='subject%02d_session%02d.zip'%(row.person,row.session)
    idx=filenames(g).index(archive)
    batch='%02d'%(idx//SIZE[g]+1)
    src=RAW/g/batch/archive
    with src.open('rb')as fd:assert 'md5:'+hashlib.file_digest(fd,'md5').hexdigest()==record(g)[archive]['checksum']
    with zipfile.ZipFile(src)as f:matrix=loadmat(io.BytesIO(f.read(row.file)))['data']
    assert hashlib.sha256(np.ascontiguousarray(matrix)).hexdigest()==row.matrix
    if matrix.shape[0]==17:matrix=matrix.T
    # Detect all nonzero pulses before examining any target aliases.
    v=matrix[:,16]
    assert np.isfinite(v).all()
    t=np.flatnonzero(v!=0)
    chunks=np.split(t,1+np.flatnonzero(np.diff(t)>=1024))
    assert list(map(len,chunks))==[12,12,96,96,96,96,96]
    y=(v[t]==33285).reshape(-1,12)
    group=np.flatnonzero(m.source.eq(row.key))
    np.testing.assert_array_equal(m['index'].to_numpy()[group],np.arange(len(group)))
    np.testing.assert_array_equal(y,z['labels'][group])
    np.testing.assert_array_equal(np.diff(t.reshape(-1,12),axis=1),z['gaps'][group]*512)
    tab(446,'training_lengths',report)
    tab(446,'training_prefix',[dict(files=len(tr),nonstandard=1,extra_segments=2,
            extra_groups=2,first_gap=chunks[1][0]-chunks[0][-1],
            gap_to_standard=chunks[2][0]-chunks[1][-1],fs=512,excess_targets=y[:2].sum(),
            body_repetitions=len(y)-2,primary_retains_all=True)])
    return r,m,z,group[:2]

def main():
    r,m,z,omitted=check()
    keep=m.person.ne(1).to_numpy() & (z['labels'].sum(1)==2)
    keep[omitted]=False
    j=np.flatnonzero(keep)
    a=pd.read_csv(BASE/'s423out/bi2013/scored.csv.gz')
    a=a[(a['subset']=='no_pilot')&(a.tag=='pooled')]
    b=infer('bi2013','format',m,z,j)
    key=['person','phase','ix','fold','model']
    match=b[key].merge(a[key],on=key,validate='one_to_one')
    assert len(match)==len(b)==len(a)-2*b.model.nunique()
    b.to_csv(BASE/'s423out/bi2013/format.csv.gz',index=False)
    def score(f):
        v=f.copy()
        v['session']=m.source.to_numpy()[v.ix]
        s=v.groupby(['person','session','phase','model']).auc.mean()
        return s.groupby(['person','phase','model']).mean().groupby(['phase','model']).mean()
    old=score(a);new=score(b);fixed=score(a[a.ix.isin(j)])
    d=pd.DataFrame(dict(full=old,fixed=fixed,refit=new,refit_change=new-old)).reset_index()
    tab(446,'format_sensitivity',d)
    print('primary, subset, max absolute phase AUC deviation',a.ix.nunique(),len(j),abs(d.refit_change).max())
if __name__=='__main__':main()
