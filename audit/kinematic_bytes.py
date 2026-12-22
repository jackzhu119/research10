"""Native BNCI bytes. Keep these source records in private Drive only."""
import sys
from pathlib import Path
from moving_glove import ranges
from kinematic_design import verify_source
def acquire(base,person):
    rows=verify_source(base)
    key='Kinematic-'+person
    row=rows[rows.dataset==key].iloc[0].to_dict()
    assert row['file'].endswith('.fdt')and row['identity'].startswith('sha256:')
    f=base/'ms'/key/row['file']
    sha=ranges(f,row,n=5)
    print(person,f.stat().st_size,'verified',sha==row['identity'][7:],flush=True)
if __name__=='__main__':
    for person in sys.argv[2:]:acquire(Path(sys.argv[1]),person)
