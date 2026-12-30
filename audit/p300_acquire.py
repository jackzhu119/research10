"""Checksum-verified public release. All binary inputs are private Drive objects."""
from new_p300 import *


def files(i):
    return sorted(k for k in manifest()if k.startswith(f'sub-{i}/')and
          any(k.endswith(a)for a in ['_eeg.edf','_channels.tsv','_eeg.json','_events.tsv','_events.json']))


def acquire(lo,hi):
    with cf.ThreadPoolExecutor(5)as pool:
        for i in range(lo,hi+1):
            names=files(i)
            assert len(names)==50
            for k,b in pool.map(fetch,names):
                assert b==manifest()[k]['size']
            print(i,len(names),sum(manifest()[k]['size']for k in names),flush=True)


if __name__=='__main__':acquire(int(sys.argv[1]),int(sys.argv[2]))
