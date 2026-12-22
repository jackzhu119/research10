"""S246. Prior methods and known limitations for nonperiodic finite recordings."""
from pathlib import Path
import sys,json
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from search_history import ax
from search_schedule import search
E=['TITLE_ABS:((EEG OR electroencephalography OR MEG) AND ("spectral leakage" OR "finite window" OR "spectral smearing" OR "edge effects") AND (artifact OR movement OR transient OR saccade OR blink OR EMG))',
'TITLE_ABS:(("saccadic spike potential" OR "saccade-related spike" OR "microsaccade" OR "extraocular muscle") AND (EEG OR MEG) AND (gamma OR broadband OR artifact OR beta))',
'TITLE_ABS:(("motor preparation" OR "movement onset" OR "reaching movements") AND (EEG OR MEG) AND ("time locking" OR "onset alignment" OR "onset estimation" OR "movement artifacts" OR "movement artefacts"))',
'TITLE_ABS:((nonstationary OR "phase-locked" OR "phase resetting") AND ("temporal smearing" OR "transient power" OR "frequency leakage" OR "edge discontinuities") AND (EEG OR MEG))']
C=['Fourier analysis time series endpoint discontinuity spectral leakage linear trend end matching bridge detrending ramp projection',
'boundary discontinuity Fourier transform transient decomposition periodic step ramp subtraction frequency analysis discontinuous endpoints',
'periodic plus smooth image decomposition Moisan Fourier boundary effects extension difference',
'phase coherent projection of nonstationary signal jump Fourier coefficients Gibbs phenomenon concentration factors edge detection',
'DFT spectral power low frequency brain signal step jump broadband burst transient evoked potential EEG phase locked projections',
'Time series power law bridge detrending end matching Brownian motion FFT leakage periodogram',
'saccades extraocular muscle broadband EEG decoding hand movement direction electromyography head eye calibration corrected',
'EEG functional brain computer interface motor decoding movement onset artifact sensor fusion contamination eye motor pre-movement kinematics']
A=['(all:"spectral leakage" OR all:"end matching" OR all:"periodic plus smooth") AND (all:"discontinuity" OR all:"endpoints" OR all:"periodogram")',
'(all:"EEG" AND (all:"spectral leakage" OR all:"motion artefact" OR all:"spike potential") AND (all:"decoding" OR all:"power"))']
def run(base):
    root=Path(__file__).resolve().parents[1]
    base.mkdir(exist_ok=True,parents=True)
    jobs=[(e,q) for e,a in [('epmc',E),('crossref',C),('arxiv',A)] for q in a]
    def call(j):
        e,q=jobs[j]
        try:r=ax(j,q,base) if e=='arxiv' else search((j,e,q,base));return r,len(r)
        except Exception as exc:return [],type(exc).__name__
    with ThreadPoolExecutor(2) as pool:res=list(pool.map(call,range(len(E)+len(C))))
    res.extend(call(j) for j in range(len(res),len(jobs)))
    t=pd.DataFrame([r for u,n in res for r in u]);t=t[t.title!=''].copy()
    s=t.drop_duplicates('title',keep='first').copy()
    s=s[(s.doi=='')|(~s.duplicated('doi'))].reset_index(drop=True)
    s.to_csv(base/'detailed.csv',index_label='id')
    s.drop(columns='abstract').to_csv(root/'catalog/edge_search.csv',index_label='id')
    (root/'protocols/search14.json').write_text(json.dumps(dict(date_utc='2026-12-22',
        purpose='Focused prior evidence and counterexamples, without priority or completeness claims',
        queries=[dict(engine=e,text=q,returned=h[1]) for (e,q),h in zip(jobs,res)],
        limits=dict(arxiv=55,epmc=100,crossref=30),key='first exact title, then lowercase DOI when available',
        raw=len(t),unique=len(s)),indent=1)+'\n')
    print(len(t),len(s),[i for rows,i in res])
if __name__=='__main__':run(Path(sys.argv[1]))
