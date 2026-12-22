"""S261 prior results on bounded interpolation, phase leakage, clock matching and task design."""
from pathlib import Path
import sys,json
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from search_history import ax
from search_schedule import search
E=['TITLE_ABS:(("spectral leakage" OR "nonperiodic signals" OR "leakage bias") AND ("Brownian motion" OR "random walk" OR "aperiodic" OR EEG))',
'TITLE_ABS:((EEG OR MEG) AND ("temporal leakage" OR "prior information" OR "stimulus order") AND (decoding OR trial OR classifier))',
'TITLE_ABS:((EEG OR MEG) AND (clock OR synchronization) AND (triggers OR "event markers") AND (drift OR hardware))']
C=['optimal recovery linear functionals Hilbert space ellipsoid partial observations uncertainty set spectral approximation minimum norm interpolants',
'discrete Fourier transform random walk rank one Fourier coefficients Brownian bridge exact periodogram spectral densities Welch',
'Brownian single trajectory power spectrum time series DFT exact finite sample Fourier coefficient correlations rank one bias',
'time series power spectrum Fourier leakage correction red noise end matching bridge detrending nonstationary fBm',
'finite duration short time signal filter ideal bandpass minimum mean square error extrapolation Karhunen Loeve Slepian discrete prolate',
'Fourier series spectral leakage trend correction phase wrapping periodic plus smooth signals periodic extension derivative mismatch',
'periodogram estimation first differencing prewhitening postcoloring nonstationary random walk taper bias low frequency leakage',
'interval matching independent timestamp streams alignment cross clocks affine timestamps quantization bounds unknown labels',
'geometric pattern matching one dimensional point sets affine independent unknown clock drift data log time synchronization',
'linear programming clock synchronization offset skew deterministic worst case bounded timestamps round-trip error',
'brain-computer interface information leakage randomized stimuli sequence prediction decoding EEG trial order without replacement',
'minimum norm interpolation discrete Fourier samples periodic spline optimal recovery Fourier image deblurring Sobolev spaces']
A=['(all:"optimal recovery" AND all:"Hilbert" AND (all:"linear" OR all:"ellipsoid"))',
'(all:"spectral leakage" AND (all:"Brownian motion" OR all:"periodogram" OR all:"trend" OR all:"aperiodic"))',
'(all:"spectral density" AND all:"Brownian motion" AND all:"trajectory" AND (all:"Fourier" OR all:"single"))',
'(all:"synchronization" AND (all:"clock drift" OR all:"clock skew") AND (all:"timestamp" OR all:"event data"))']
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
    s.drop(columns='abstract').to_csv(root/'catalog/bounded_search.csv',index_label='id')
    (root/'protocols/search15.json').write_text(json.dumps(dict(date_utc='2026-12-22',
        purpose='Focused prior evidence and counterexamples, without priority or completeness claims',
        queries=[dict(engine=e,text=q,returned=h[1]) for (e,q),h in zip(jobs,res)],
        limits=dict(arxiv=55,epmc=100,crossref=30),key='first exact title, then lowercase DOI when available',
        raw=len(t),unique=len(s)),indent=1)+'\n')
    print(len(t),len(s),[i for rows,i in res])
if __name__=='__main__':run(Path(sys.argv[1]))
