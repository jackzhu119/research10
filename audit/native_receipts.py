"""Index lossless sparse clock and continuous sensor inputs. No private IDs in public receipts."""
import csv
import json
import hashlib
from pathlib import Path
import sys


def digest(v):
    return hashlib.sha256(json.dumps(v,separators=(',',':')).encode()).hexdigest()


def make(root,private,units,version):
    meta=json.loads((private/'native_meta.json').read_text())
    u=json.loads((units/'DL.json').read_text())
    d=[[[*x['source'],*x['hashes']] for x in u['units']],
       [v for x in u['units'] for v in x['clock']],u['pairs']]
    checks=[digest(x)for x in d]
    assert [h[:12] for h in checks]==['93adc1ac778f','4d1a2d1a495f','7505864b65c0']
    rows={}
    for stem in ['receipt','receipt_combined']:
        with (root/'results/S280'/f'{stem}.csv').open() as f:
            for r in csv.DictReader(f):
                rows[r.get('g','AC')]=r
    assert len(meta)==5 and len(rows)==4
    named=[]
    for title,i,url,shared,can_download,tabs in sorted(meta):
        assert not shared and can_download and i in url
        g=title.split('-')[1]
        if title.endswith('-Units'):
            assert g=='DL' and [a[1] for a in tabs]==list(map(len,d))
            val='|'.join(checks)
            key='S281'
        else:
            row=rows[g]
            assert [a[1]for a in tabs]==list(map(int,[row['records'],row['clocks'],row['bins']]))
            assert int(row['means'])==(tabs[-1][2]-2)*tabs[-1][1]
            val=row['series_digest']
            key='S280'
        named.append(dict(name=title,stage=key,source_rows=tabs[0][1],marker_rows=tabs[1][1],
             payload=tabs[2][0],data_rows=tabs[2][1],columns=tabs[2][2],sha256=val,
             drive_id=i,url=url))
    for f,drop in [(private/'native_tables.csv',0),(root/'catalog'/f'training_native_{version}.csv',2)]:
        with f.open('w')as stream:
            w=csv.DictWriter(stream,fieldnames=list(named[0])[:len(named[0])-drop],lineterminator='\n',extrasaction='ignore')
            w.writeheader()
            w.writerows(named)
    print('Private training tables',len(named),'rows',sum(sum(v[1] for v in u[-1])for u in meta))


if __name__=='__main__':
    make(Path(__file__).resolve().parents[1],Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
