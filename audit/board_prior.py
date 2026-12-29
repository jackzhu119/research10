"""S598. Verify identifiers, metadata and the specific overlap of prior work.
Crossref is for metadata only. Read title-level records accordingly.
"""
import requests
import json
import csv
from first_order import ROOT,BASE

OUT=BASE/'s598lit'
WORK={
'10.1109/IEMBS.2007.4352840':'Human errors and distractor responses in the speller task already studied.',
'10.1016/j.clinph.2010.01.030':'Checkerboard prevention of adjacency and double flash errors predates these tests.',
'10.1088/1741-2552/aa7525':'Performance prediction with physiological constraints predates the proposed schedule.',
'10.1109/EMBC46164.2021.9630048':'Accounting for adjacency and refractoriness in stimulus selection is prior work.',
'10.1109/ICHMS59971.2024.10555607':'Title explicitly places adjacency inside a classifier. No claim to first use. Check full text before any claims about details.',
'10.1371/journal.pone.0303390':'Source study for ds005028. Online spelling speed needs its own test.',
'10.1109/EMBC60369.2026.11837832':'Nonadjacent flashing and calibration have also been investigated in a different geometry.'}


def main():
    rows=[]
    for d,note in WORK.items():
        path=OUT/(d.replace('/','_')+'.json')
        if not path.exists():
            r=requests.get('https://api.crossref.org/works/'+d,timeout=35)
            r.raise_for_status()
            path.write_bytes(r.content)
        w=json.loads(path.read_bytes())['message']
        assert d.lower()==w['DOI'].lower()and w['title']
        rows.append(dict(doi=d,title=w['title'][0],year=w['published']['date-parts'][0][0],
                 authors='|'.join(q.get('family','') for q in w['author']),scope=note))
        print(rows[-1]['title'])
    with (ROOT/'catalog/board_prior.csv').open('w',newline='')as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        out.writeheader();out.writerows(rows)


if __name__=='__main__':main()
