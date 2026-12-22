"""Public design check for simultaneous movement or gaze across external nonclinical studies."""
from phase_screen import examine,ROOT
from pathlib import Path
import sys,json,concurrent.futures
import pandas as pd

IDS='nm000173 nm000162 nm000178 nm000293 nm000322 nm000324 nm001341 on009152'.split()
def run(root):
    k=root/'research/nemar'
    existing={x['dataset_id']:x for p in k.glob('cat-*.json')for x in json.loads(p.read_bytes())['datasets']}
    def task(name):
        return examine(k/'kinematics',existing[name])
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        t=pd.DataFrame(list(pool.map(task,IDS)))
    dst=ROOT/'catalog/kinematic_candidates.csv'
    if dst.exists():pd.testing.assert_frame_equal(t,pd.read_csv(dst))
    else:t.to_csv(dst,index=False)
    print(t[['dataset','license','n','n_event_files','n_signal_files','first_missing','metadata']].to_string(index=False))
if __name__=='__main__':run(Path(sys.argv[1]))
