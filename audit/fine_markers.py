"""Yang et al. Figshare v4. Use numeric action codes only. No EEG files read."""
import json,sys,hashlib
from pathlib import Path
from external_sources import retrieve,save,ROOT
from nemar_screen import fetch
import pandas as pd
URL='https://api.figshare.com/v2/articles/33173546/versions/4'
def acquire(base):
    root=base/'Yang'
    rec=json.loads(fetch(URL,root/'source.json'))
    assert rec['doi']=='10.6084/m9.figshare.33173546.v4' and rec['version']==4
    rows=[]
    for i in rec['files']:
        if i['name'] not in ['soucedata_events.zip','task-motor-imagery_events.json']:continue
        assert i['computed_md5']==i['supplied_md5']
        row=dict(dataset='Yang',file=i['name'],url=i['download_url'],bytes=i['size'],
             identity='md5:'+i['computed_md5'],reference=rec['doi'])
        rows.append(retrieve((base,row)))
    assert len(rows)==2
    path=ROOT/'catalog/source_FineMarkers.csv'
    if path.exists():pd.testing.assert_frame_equal(pd.read_csv(path),pd.DataFrame(rows))
    else:save(path,rows)
if __name__=='__main__':acquire(Path(sys.argv[1]))
