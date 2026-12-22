"""S191. Recheck each epoch and derive fixed features regardless of schedule identity."""
from pathlib import Path
import zipfile,sys
import numpy as np
import pandas as pd
from fine_native import keys,checkfile,native,digest,extra
from tag_evidence import measure,FREQ
from multisite_source import sha

def run(base,target):
    target.mkdir(parents=True,exist_ok=True)
    extra(base)
    ch=[x.split('\t')[0] for x in (base/'Fine-code/task-motor-imagery_channels.tsv').read_text(errors='replace').splitlines()[1:]]
    assert len(ch)==32
    q=pd.read_csv(base/'s189/epochs.csv.gz').set_index(['person','run','trial'])['hash']
    rec=[]
    with zipfile.ZipFile(checkfile(base,'sourcedata')) as z:
        for p,r,m,name,_ in keys(z):
            x,e,y,o=native(z,name)
            assert e['Fs']==500 and e['stimMode']==m+5
            np.testing.assert_allclose(e['fps'],FREQ,atol=1.e-11,rtol=1.e-11)
            t=(o*500).astype(int)
            for j,i in enumerate(t):assert q.loc[p,r,j]==digest(x[i:i+1500])
            data=measure(x,t,ch)
            path=target/f'Fine-{p:02}-{r}.npz'
            np.savez_compressed(path,**data,y=y,mode=m,cue=t,rate=e['Fs'],fps=e['fps'])
            rec.append(dict(study='Fine',person=p,day=1,run=r,mode=m,file=path.name,bytes=path.stat().st_size,sha256=sha(path)))
            if len(rec)%80==0:print(len(rec),flush=True)
    pd.DataFrame(rec).to_csv(target/'receipts.csv',index=False)
if __name__=='__main__':run(*map(Path,sys.argv[1:3]))
