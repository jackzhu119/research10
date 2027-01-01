"""Reconcile Python and standalone browser code on every sealed S790/791 case.
No participant-level material is exported. Free spelling has no target labels.
"""
import json,subprocess
from pathlib import Path
import pandas as pd,numpy as np
from raw_deadline import ROOT,DATA,OUT,EVAL,MODES,FILTERS,sealed,records,digest,tab
from deadline_review import analyze,HEADER
from hashlib import sha256

JS=ROOT/'audit/impactkit/Deadline.js'

def run():
    assert sealed()==pd.read_csv(ROOT/'results/S790/seal.csv').iloc[0].to_dict()
    assert digest([EVAL/'cases.csv'])==pd.read_csv(ROOT/'results/S790/readout.csv').iloc[0].to_dict()
    observed=pd.read_csv(EVAL/'cases.csv')
    stats=[];total=0
    def vec(p):return '|'.join(map(str,p.tolist()))
    for mode,shift in [('cut',1),('suffix',2)]:
        count={f:[0,0,0,0,0,0]for f in FILTERS}
        for i in range(1,12):
            with np.load(OUT/f'{i:02}.npz')as z:
                p=z['prob'];a=pd.DataFrame({k:z[k]for k in z if k!='prob'})
            meta=observed[observed.person==i].reset_index(drop=True)
            pd.testing.assert_frame_equal(meta[a.columns],a,check_exact=False,rtol=1.e-12,atol=1.e-14)
            train,free=records(i)
            items={}
            for (task,src),w in a.groupby(['task','source_id']):
                v=train[src]if task=='copy'else dict(free)[src]
                k=Path(v['file']).stem+'.npz'
                with np.load(DATA/'clock'/k)as f:t=f['tick'];j=f['trial']
                with np.load(DATA/'design'/k)as f:
                    m=f['display'];flag=f['flags']if task=='copy'else None
                for key,u in w.groupby('trial'):
                    ind=np.flatnonzero(j==key)
                    cue='-'
                    if flag is not None:
                        candidates=np.flatnonzero((m[ind]==flag[ind,None]).all(0))
                        assert len(candidates)==1
                        cue=str(candidates[0]+1)
                    for h,l in u.groupby('deadline'):
                        r=ind[t[ind]<t[ind[0]]+h]
                        shown='/'.join(''.join(map(str,v0))for v0 in m[r].astype(int).tolist())
                        for idx in l.index:items[idx]=(shown,cue)
            lines=[HEADER]
            for k,(ori,alt) in enumerate(p[:,[0,shift]]):
                display,goal=items[k]
                lines.append(','.join([str(1+k),display,vec(ori),vec(alt),goal,'-']))
            s='\n'.join(lines)
            q=analyze(s)
            js=json.loads(subprocess.run(['node','-e',
                'console.log(JSON.stringify(require(process.argv[1]).analyze(require("fs").readFileSync(0,"utf8"))))',
                str(JS)],input=s,text=True,capture_output=True,check=True).stdout)
            for r,v in zip(q['rows']+[q['summary']],js['rows']+[js['summary']],strict=True):
                assert r.keys()==v.keys()
                for param,value in r.items():
                    if value is None or type(value)in [int,bool]:assert value==v[param]
                    else:assert abs(value-v[param])<1.e-12
                    total+=1
            w=pd.DataFrame(q['rows'])
            np.testing.assert_array_equal(w.witness.to_numpy(),a['changed_'+mode].to_numpy())
            np.testing.assert_allclose(w.change_tv,a['tv_'+mode],atol=1.e-13,rtol=0)
            b=a.task=='copy'
            np.testing.assert_allclose(w.intent_gain[b],meta.score_whole[b]-meta['score_'+mode][b],rtol=0,atol=1.e-13)
            assert w.intent_gain[~b].isna().all()
            for f in FILTERS:
                u=w[a.method==f]
                z=[len(u),u.intent_gain.notna().sum(),u.witness.sum(),u.extra.sum(),
                      (u.witness&~u.extra).sum(),(u.intent_gain.fillna(0).abs()>1e-12).sum()]
                count[f]=[int(h+l)for h,l in zip(count[f],z)]
        for f,u in count.items():
            stats.append(dict(comparison=mode,method=f,
                     **dict(zip('tested copy changed role_residual hidden changed_credit'.split(),u))))
    assert sum(x['tested']for x in stats)==23832
    tab('791QA','deadline',stats)
    tab('791QA','software',[dict(comparisons=total,js=sha256(JS.read_bytes()).hexdigest(),
                  python=sha256((ROOT/'src/deadline_review.py').read_bytes()).hexdigest())])
    print(pd.DataFrame(stats).to_string(index=False),total)
if __name__=='__main__':run()
