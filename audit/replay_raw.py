"""Retrieve released waveforms in restartable batches. No server archive."""
from pathlib import Path
from collections import defaultdict
import sys,hashlib,re
import pandas as pd
from replay_inputs import ROOT,members,download,verify,pin
from speller_native import LLP,MIX
from replay_source import participants

def part(base,k,num):
    if k in (LLP,MIX):
        rows=members(base,k,lambda _,p:p.startswith('sourcedata/') and p.endswith('.eeg'))
        subject=lambda w:int(re.search('/subject([0-9]+)',w['file'])[1])
        assert len(rows)==(342 if k==LLP else 360)
        rows=[w for w in rows if min((subject(w)-1)//4+1,3)==num]
    elif k in ('on004816','on004817','on004018'):
        rows=members(base,k,lambda _,p:p.startswith('sub-')and p.endswith('_eeg.eeg'))
        # Include only subjects with original stimulus condition tables.
        info=members(base,k,lambda _,p:p.startswith('sub-') and p.endswith('_events.tsv'))
        needed={w['file'][:-11]+'_eeg.eeg' for w in info}
        rows=[w for w in rows if w['file'] in needed]
        assert len(rows)==len(needed)>0
        people=sorted({u['file'].split('/')[0]for u in rows})
        per=2 if k=='on004018'else 3
        rows=[u for u in rows if u['file'].split('/')[0]in people[(num-1)*per:num*per]]
    elif k in ('nm000202','nm000244','nm000217','nm000215'):
        rows=members(base,k,lambda _,p:p.startswith('sub-') and p.endswith('.bdf'))
        rows=[u for j,u in enumerate(rows)if j//48==num-1]
    else:raise ValueError('release not planned')
    assert len(rows)
    return rows

def dirname(k,num):
    return f'wave-{k}-{num:02}'

def plan(base,keys):
    summary=[]
    for k,n in keys:
        files=set()
        for j in range(1,n+1):
            rows=part(base,k,j)
            assert not files&{u['file']for u in rows}
            files.update(u['file']for u in rows)
            summary.append(dict(dataset=k,group=j,files=len(rows),bytes=sum(u['size']for u in rows),
              source_identity='|'.join(sorted(set(u['method']for u in rows))),
              ordered_hash=pin(''.join(u['checksum']for u in rows).encode())))
    return pd.DataFrame(summary)
def get(base,k,num,workers=5):
    rows=part(base,k,num)
    d=download(base/dirname(k,num),rows,workers)
    assert all(w==v for w,v in zip(rows,d.drop(columns='sha256').to_dict('records')))
    if d.sha256.duplicated().any():print('duplicate file identities',d.sha256.duplicated().sum())

if __name__=='__main__':
    base=Path(sys.argv[1])
    if sys.argv[2]=='plan':
        keys=[(LLP,3),(MIX,3),('on004816',6),('on004817',6),('on004018',8),('nm000202',1)]
        v=plan(base,keys);print(v.groupby('dataset')[['files','bytes']].sum(),v.bytes.max())
        v.to_csv(ROOT/'catalog/replay_raw_plan.csv',index=False)
    else:get(base,sys.argv[2],int(sys.argv[3]))
