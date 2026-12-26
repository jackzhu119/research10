"""Read open sources for the sequence-count law as prior art."""
import time,sys,hashlib,subprocess
import pandas as pd
import requests
from response_sources import get,ROOT
from pathlib import Path
EXAMPLES=['2103.09383v1','1912.08880v5','0804.2496v1']
def run(base):
    d=base/'research/s290text';d.mkdir(exist_ok=True,parents=True)
    records=[]
    for a in EXAMPLES:
        url='https://arxiv.org/pdf/'+a;f=d/(a+'.pdf')
        try:
            b=get(url,f)
            assert b.startswith(b'%PDF')
            subprocess.run(['pdftotext',str(f),str(f.with_suffix('.txt'))],check=True)
            records.append(dict(paper=a,sha256=hashlib.sha256(b).hexdigest(),bytes=len(b)))
        except requests.RequestException:print('not recovered',a)
        time.sleep(3.4)
    print(len(records))
    pd.DataFrame(records).to_csv(ROOT/'catalog/count_readings.csv',index=False)
if __name__=='__main__':run(Path(sys.argv[1]))
