"""R10-S230. Pin original authors' pre-movement derivatives separately."""
import sys,json,hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
from phase_release import SOURCES,ROOT,HOST,fetch,object_row,save,retrieve

def acquire(root,workers=6):
    ds,doi=SOURCES['IACKD']
    meta=pd.read_csv(ROOT/'catalog/phase_candidates.csv').set_index('dataset').loc[ds]
    pre=HOST+ds+'/'+meta.version+'/'
    raw=fetch(pre+'manifest.json',root/'research/nemar/phase'/ds/'manifest.json')
    assert hashlib.sha256(raw).hexdigest()==meta.manifest_sha256
    pins=[object_row(o,pre,'IACKD-Prepare',doi,meta.license)for o in json.loads(raw)
          if o['path'].startswith('derivatives/pre-movement/') and o['path'].endswith(('.mat','.json'))]
    dst=ROOT/'catalog/source_IACKD_prepare.csv'
    if dst.exists():pd.testing.assert_frame_equal(pd.DataFrame(pins),pd.read_csv(dst))
    else:save(dst,pins)
    assert len(pins)==157
    with ThreadPoolExecutor(workers) as pool:
        r=list(pool.map(retrieve,[(root/'phase',z)for z in pins]))
    print(len(r),sum(z['bytes']for z in r))
if __name__=='__main__':acquire(Path(sys.argv[1]))
