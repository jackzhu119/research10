"""S471. One acquisition registry and separate technical and participant analyses.
Technical totals count 12-flash groups, never additional cohorts or participants.
"""
import hashlib,json
import pandas as pd
import numpy as np
from first_order import BASE,ROOT,tab
from pathlib import Path

RESULTS=ROOT/'results/S471'
RELEASES=('bi2012','bi2013','bi2014','bi2015','vr')
def sources():
    r=[]
    for name in (*RELEASES,'bi2014b','bi2015b'):
        p=BASE/'s376lit'/name
        if not p.exists():p=BASE/'s434lit'/(name+'_metadata')
        meta=json.loads(p.read_bytes())
        assert meta['doi']=='10.5281/zenodo.'+str(meta['id'])
        r.append(dict(release=name,archive='Zenodo',identifier=meta['doi'],version=str(meta['id']),
                  metadata_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                  independent_unit='recorded_pair'if name.endswith('b')else 'participant',
                  repeated='same_people_PC_and_VR'if name=='vr'else 'visits'if name=='bi2013'else
                      'paired_conditions'if name.endswith('b')else 'within_release'))
    app=pd.read_csv(ROOT/'catalog/appliance_sources.csv')
    for row in app[app.cohort.isin(['DL','TV','EL','BS'])].itertuples():
        r.append(dict(release=row.cohort,archive='NEMAR',identifier=row.nemar,version=row.version,
             metadata_sha256=row.metadata_sha256,independent_unit='participant',repeated='commands'))
    assert len(r)==11
    tab(471,'sources',r)

def registry():
    def fetch(what):
        return pd.concat([pd.read_csv(RESULTS/(g+'_'+what+'.csv'))for g in RELEASES],ignore_index=True)
    r=fetch('registry')
    assert not r.duplicated(['release','condition']).any()
    tech=r[r.condition=='all_recorded_technical'].copy()
    assert set(tech.release)==set(RELEASES) and (tech.events==tech.groups*12).all()
    tab(471,'technical',tech)
    keys=['release','condition']
    q=fetch('scores');q=q[q['sample']=='primary']
    v=fetch('agreement');v=v[v['sample']=='primary']
    a=q.pivot(index=keys+['people','groups'],columns='endpoint',values='estimate').reset_index()
    m=r[r.condition!='all_recorded_technical'].merge(a,on=keys+['people','groups'],how='outer',
            validate='one_to_one').merge(v,on=keys+['groups'],how='outer',validate='one_to_one')
    assert not m.isna().any().any()
    np.testing.assert_allclose(m.joint-m.eeg,m.augmented,atol=2.e-12)
    tab(471,'held',m)
    totals=dict(releases=len(tech),phases=len(m),all_groups=tech.groups.sum(),all_events=tech.events.sum(),
                 all_edges=tech.total_edges.sum(),mismatch_eeg=tech.eeg_mismatch.sum(),
                 mismatch_surrogate=tech.surrogate_mismatch.sum(),mismatch_path=tech.path_disagreement.sum(),
                 evaluated_groups=m.groups.sum(),mismatch_auc=m.difference_auc.sum(),
                 mismatch_recall=m.difference_recall.sum(),mismatch_joint_auc=m.difference_joint.sum())
    tab(471,'verification',[totals])
    print(pd.DataFrame([totals]).to_string(index=False))
    print(m[['release','condition','people','groups','formula','eeg','joint']].round(4).to_string(index=False))

if __name__=='__main__':sources();registry()
