"""S96. Rerun S90–S93 with a separate, verified sensor overlay, leaving all originals alone."""
import tempfile,sys,json
from pathlib import Path
import numpy as np
import pandas as pd
from cold_inverse import candidates
from cold_inverse_eval import read
from stieger_eeg import digest
from scalp import PRE
from rekernel import burg,independent
from long_kernel import active
from public_files import ROOT
import reach_cold,blocked_signal,schedule_control,reach_eval

def materialize(base,folder,tmp,dest):
    t=pd.read_csv(dest/'sensors.csv').query("not reverse")
    changed=t[t.choice!='native']
    source=pd.read_csv(ROOT/'results/S94/source/members.csv').set_index(['person','visit'])
    overlay=tmp/'projection'
    overlay.mkdir(parents=True,exist_ok=True)
    log=[]
    for p,v in changed[['person','visit']].drop_duplicates().itertuples(index=False,name=None):
        r=source.loc[(p,v)].to_dict();r.update(person=p,visit=v)
        with tempfile.TemporaryDirectory(dir=folder) as work:d,names=read(base,folder,r,Path(work))
        select=t[(t.person==p)&(t.visit==v)].set_index('center')
        W=[]
        for which in ['C3','C4']:
            w,codes=candidates(names,which)
            W.append(w[codes.index(select.at[which,'choice'])])
        W=np.array(W);cols=np.flatnonzero(np.any(W!=0,axis=0))
        durations=np.array([int(tr.resultind)-4001 for tr in d.TrialData])
        n=durations//40;assert (n>0).all() and (n*40==durations).all()
        start=4000+np.r_[0,(4000+durations).cumsum()[:-1]]
        wave=np.empty((2,(4000+durations).sum()),'f')
        for raw,on,dur in zip(d.data,start,durations,strict=True):
            wave[:,on-4000:on+dur]=W[:,cols]@np.asarray(raw[cols,:4000+dur],float)
        del d
        end=active(start,n)
        before=(start[:,None,None]+40*PRE).reshape(-1)
        allends=np.r_[end,before]
        loc=allends[:,None]-160+wave.shape[1]*np.arange(2)
        power=np.stack([burg(wave,loc,k) for k in (3,1,2)],1)
        assert np.isfinite(power).all() and power.min()>0
        check=[]
        for step in range(1,3):
            for z in np.linspace(0,len(allends)-1,24,dtype=int):
                j=z%2;stop=allends[z]
                witness=independent(wave[j,stop-160:stop],step)
                check.append(abs(witness/power[z,step,j]-1))
        assert max(check)<1.e-7
        short=power[len(end):].reshape(len(n),3,18,3,2)
        pre=np.stack([np.sqrt(short).mean(2),short.mean(2)],axis=2).astype('f')
        destfile=overlay/Path(r['source']).with_suffix('.npz').name
        with destfile.open('wb') as stream:np.savez_compressed(stream,n=n,steps=power[:len(end)].astype('f'),pre=pre,baseline=np.sqrt(short[:,0,:,1]))
        rec=dict(source=r['source'],sha256=r['sha256'],left=select.at['C3','choice'],right=select.at['C4','choice'],
            events=len(n),steps=n.sum().item(),checked=len(check),max_relative=max(check))
        destfile.with_suffix('.json').write_text(json.dumps(dict(rec,derived=digest(destfile)),indent=1)+'\n')
        log.append(rec)
    if {a.stem for a in overlay.glob('*.npz')}!={Path(a['source']).stem for a in log}:
        raise ValueError('Extra files in overlay')
    pd.DataFrame(log).to_csv(dest/'corrections.csv',index=False)
    return overlay

def run(base,folder,tmp,dest,j):
    correction=materialize(base,folder,tmp,dest)
    reach_cold.run(base,tmp,dest/'S90',j,correction)
    blocked_signal.run(base,dest/'S91',j,correction)
    schedule_control.run(base,dest/'S92',j,correction)
    reach_eval.run(base,tmp,dest/'S93',j,correction)
    a=pd.read_csv(dest/'S90/tasks.csv').query("dataset=='Stieger'")
    print(a.groupby('axis')[['trials','exact','blocked','blocked_hit','cone_violations']].sum())
if __name__=='__main__':run(*map(Path,sys.argv[1:5]),int(sys.argv[5]))
