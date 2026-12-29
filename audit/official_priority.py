"""S600. Implementation parity only, no paper bias estimated."""
import json,hashlib,re
import numpy as np
import pandas as pd
from speller_blind import FEATURE,OUT
from openbmi_table import ROOT,BASE,SOURCE,ITEMS,OB,JOBS,codebook,tab,name
from rotation_decomposition import save

DEST=BASE/'s600check'


def verify():
    source=json.loads((ROOT/'catalog/openbmi_analysis.json').read_text())
    def content(n):
        x,=[v for v in source if v['path'].endswith(n)]
        raw=(SOURCE/n).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==x['sha256']
        return raw.decode()
    def check(b,text):
        line,=[i for i,a in enumerate(b.splitlines(),1)if text in a]
        return line
    config=content('Anaylsis_ERP.m')
    names=re.search(r'MATRICES\s*=\s*{(.*?)}',config,flags=re.S)[1]
    assert ''.join(re.findall("'(.)'",names)).replace('_',' ')==ITEMS
    routine=content('ERP_performance.m')
    pred=json.loads((DEST/'predict.json').read_text())
    b=pred['data'].encode()
    assert hashlib.sha1(('blob %d\0'%len(b)).encode()+b).hexdigest()==pred['blob']
    assert pred['blob']=='1936eccf3f83bc02d519cd12b3ca3ebf9b778b17'
    detail={k:pred[k]for k in ['path','blob']}
    tab(600,'policy',[dict(repo='PatternRecognition/OpenBMI',**detail,sha256=hashlib.sha256(b).hexdigest(),
        linear_line=check(pred['data'],'cf_out= real( dat*opt.cf_param.w'),
        order_line=check(config,'MATRICES ='),seq_line=check(config,"'Nsequence', 5"),
        selection_line=check(routine,'[a1 a2]=min(Y);'),
        return_acc=check(routine,'final_acc = allsub_acc(5)'),
        return_itr=check(routine,'final_itr = allsub_ITR(5)'))])


def run():
    verify()
    r=[];a=codebook()
    for p,v in JOBS:
        f=name(OB,p,v,'test')
        with np.load(OUT/f)as u,np.load(FEATURE/f)as z:
            w=u['w'];eeg=u['shrink32']
            x=z['x'].reshape(36,60,-1)
        values={}
        for k in range(1,6):
            part=a[:12*k]
            s=eeg[:,:12*k]@part
            # Direct feature-space calculation with common affine terms omitted.
            table=np.stack([np.flatnonzero(mask)for mask in part.T])
            by_option=x[:,table,:].mean(axis=2)
            reversed_scores=-(by_option@w)
            ref=np.argmin(reversed_scores,1)
            win=s==s.max(1,keepdims=True)
            each=reversed_scores==reversed_scores.min(1,keepdims=True)
            np.testing.assert_array_equal(win,each)
            np.testing.assert_array_equal(win.argmax(1),ref)
            near=s>=s.max(1,keepdims=True)-1.e-10
            assert (near==win).all()
            err=np.max(abs(-s/(k*2)-reversed_scores))
            assert err<1.e-10
            for i in np.flatnonzero(win.sum(1)>1):
                ix=np.flatnonzero(win[i])
                assert not np.any(np.ptp(part[:,ix],axis=1))
                assert not np.any(np.ptp(by_option[i,ix],axis=0))
            values[f'{k}']=ref
            r.append(dict(seq=k,visit=v,held=int(p>2),commands=36,tied=sum(win.sum(1)>1),max_error=err))
        save(DEST/'replay'/f,**values)
    d=pd.DataFrame(r).groupby(['seq','visit','held']).agg(records=('visit','size'),
                commands=('commands','sum'),tied=('tied','sum'),max_error=('max_error','max')).reset_index()
    tab(600,'implementation',d)
    print(d[d.held==1].to_string(index=False))


if __name__=='__main__':run()
