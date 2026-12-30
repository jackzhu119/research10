"""Audit the chosen direct precedents against the recorded query results.
A limited near-neighbour search, with no first-in-field claim. The evidence
annotations describe what was actually checked, not a certainty score.
"""
import re,hashlib
import pandas as pd
from first_order import BASE,ROOT
D=BASE/'impact_search'
S=ROOT/'catalog'
# source, original position, scope, DOI, access level, prior result and open test
ROWS="""direct 7 A 10.1016/j.neuroimage.2010.03.022 abstract Resting SMR predicts BCI ability | Check cue-specific failure for a fixed head from the head's own quiet votes.
targeted 32 A 10.1007/s10548-015-0429-3 abstract Cross-session prediction from resting EEG entropy | Distinguish side imbalance from average ability in later requests.
closest 2 A 10.3389/fnins.2018.00093 abstract Screening for BCI inefficiency | Side of elevated error before starting a new task.
direct 12 A 10.1109/embc44109.2020.9175929 abstract Pretrial performance prediction | Use quiet binary responses only with the actual first cue.
direct 25 A 10.1088/1741-2560/9/4/046001 abstract Attention and performance vary with high gamma | Compare both sides within the same user and session.
root 101 A 10.1109/tbme.2010.2093133 abstract Unsupervised adaptation of LDA | Evaluate an unchanged classifier, with correction analysed separately.
targeted 0 A 10.1162/neco_a_00474 abstract EEG space adaptation for session shifts | Evaluate prospective conditional risk with no change to EEG decisions.
direct 3 A 10.1109/tbme.2024.3474049 abstract Task-free transfer with rest | Challenge the risk signal against equal seconds of decoded labelled task.
targeted 205 A 10.64898/2026.07.07.736991 preprint_abstract Cross-session geometric recentering | Check what survives translation or alignment.
root 143 B 10.3389/fninf.2026.1930795 abstract Participant overlap measured in windowed EEG | Audit temporal contact, command identities and quota-related access separately.
targeted 108 B 10.1038/s41598-023-43542-8 abstract Leakage in augmented EEG segments | Quantify effect on validation model choice and later unshared commands.
targeted 382 B 10.1088/1741-2552/aea4f7 abstract Audited participant-grouped decoding and coverage | Work within fixed sessions where the split unit is another source of dependence.
verification 15 B 10.3389/fninf.2026.1953177 abstract Identity and trial leakage in emotion EEG | Distinguish visible historical flash roles from participant ID or shared samples.
verification 7 B 10.20944/preprints202609.1327.v1 preprint_abstract Identity leakage in EEGMAT | Consider fixed roles and repeated physical stimuli per command.
verification 9 B 10.20944/preprints202612.0139.v1 preprint_abstract Identity leakage probability and analytical accuracy | Test quota and repeated-key predictions with actual schedules.
titles 36 B 10.1038/s41746-019-0178-x title Identity confounding in diagnostic machine learning | Avoid treating subject overlap itself as the novelty.
targeted 58 B 10.1371/journal.pone.0175856 abstract Learning from label proportions for BCI | Counts here are potential assessment information rather than a prescribed training aid.
ledger 34 B 10.1186/1471-2105-8-326 abstract Class stratification can bias validation estimates | Residual counts by fold and repetition, not just class proportions.
ledger 28 B 10.1177/0962280218795190 abstract Comparative AUC under leave-pair-out validation | Compare archived margins within a single trained fold.
ledger 74 B 10.1093/biomet/asp002 title Covariate adjusted ROC is established | Derive the two remaining-count strata and mixed within- and between-cycle probabilities.
ledger 98 B 10.1214/21-sts839 abstract Review of covariate-adjusted ROC | Verify exact invariance for order-preserving count overlays only.
titles 54 B 10.1145/3184400 title Multi-way number partitioning | Optimize exposure at imposed cycle capacities, permit intact alternatives.
titles 45 B 10.1007/978-3-030-67380-2_3 title Multiple knapsack | Do not claim a new general packing method.
targeted 136 C 10.1088/1741-2552/ac23e2 abstract Missing EEG channel reconstruction | Test equality with reduced-site fits under an externally known mask.
targeted 151 C 10.3390/s26082431 abstract EEG gap imputation review | Restricted deployment does not estimate missing waveforms.
direct 17 C 10.1093/biostatistics/kxy040 abstract Pattern submodel prediction | Precomputing a model per pattern is established.
closest 333 C 10.1609/aaai.v37i8.26179 abstract Sharing pattern submodels | Check physical re-referencing and exact packed prediction for particular masks.
closest 24 C 10.1109/embc60369.2026.11837437 abstract EEG electrode removal and permutation tests | Separate known dropout from actual detection and physical benefit.
targeted 576 C 10.23919/eusipco55093.2022.9909703 preprint_method Masked covariance estimation, conditional second moment in Eq. 11 of arXiv 2110.10011 | No priority claimed for conditional Gaussian reconstruction.
verification 332 C 10.1016/s0024-3795(03)00647-5 title Exponential metric increasing property | Problem-specific bound for rounding an already fitted head.
titles 0 C 10.1007/978-3-031-37703-7_20 title Quantization-error verification | Verify tangent and CSP sign intervals with independent high precision.
practical 104 C 10.1109/tbcas.2021.3137290 abstract Embedded mixed-precision Riemannian EEG decoding | Assess exact refinement traffic including packetization. No energy extrapolation.
practical 14 C 10.3109/17483107.2014.884174 abstract Exhaustive and greedy P300 electrode selection | Separate site choice and coefficients with independent later symbols.
practical 20 C 10.1016/j.jneumeth.2014.04.009 abstract Individualized speller channel selection | Preserve the selected-pair distribution when assigning to different people.
practical 19 C 10.1007/s11517-019-02065-z abstract Personal versus shared P300 sites across sessions | Compare single physical difference and later command utility.
practical 5 C 10.1109/embc53108.2024.10782158 abstract Electrode configurations and environmental effects | Explicitly distinguish offline replay from a hardware experiment.
practical 6 C 10.3389/fnhum.2026.1720969 abstract Individual calibration gains may not survive held-out P300 testing | Require independent command decisions, never use maximized validation AUC as performance.
practical 76 C 10.1109/tnsre.2023.3259991 abstract Online zero or shortened P300 calibration | Isolate site selection from decoder transfer in a fixed one-derivation design.
practical 78 C 10.1109/tnsre.2024.3420960 abstract Multi-centre transfer and active sampling for P300 | No universal efficiency or state-of-the-art comparison.
transfer 7 C 10.1109/tbme.2018.2889705 abstract Riemannian Procrustes analysis of EEG covariance distributions | S721 operates on paired donor coefficient directions, not test-user covariance alignment.
transfer 15 C 10.1109/jbhi.2023.3299837 abstract Multi-domain P300 alignment | Compare with a direct fixed-pair donor mean before attributing a transfer gain.
transfer 18 C 10.1088/1741-2560/11/3/036005 abstract ERP latency correction across protocols | Do not attribute a device difference to latency without timing evidence.
resilient 0 C 10.1016/j.jneumeth.2026.110757 abstract Dynamic channel selection with monitoring during an SSVEP experiment | Select a single extra measured site before simulated persistent loss in ERP.
resilient 4 C 10.3389/fninf.2023.1272791 abstract Region-based pooling with variable sensor layouts | Test actual retained derivations with precomputed refits.
resilient 92 C 10.1109/icra.2013.6630679 title Worst-case sensor performance under individual failure | Do not claim that the general robust design objective is novel.
resilient 96 C 10.1109/ipsn.2008.40 title Worst-case sensor selection | Compare spare chosen by worst or mean against intact choices, including loss of intact accuracy.
transfer 38 C 10.1109/embc46164.2021.9629679 abstract Subject-independent P300 classifier ensembles | Include simple donor comparators without marketing an ensemble as new.
conditional 3 B 10.1016/j.neuroimage.2017.12.083 methods Counterbalanced trial order can give below-chance decoding. Randomization and balance within validation folds are explicit remedies in the worked example | Do not claim either observation. Assess conditional guarantees and sharp costs with unequal multiclass inventories.
conditional 6 B 10.1126/sciadv.adx6976 methods Negative held-label association with training means under leave-out validation and rebalancing training sets | Use prespecified inventories across people at each position. Quantify design-induced Brier improvements without removing observed trials.
conditional 2 B 10.1016/j.neuroimage.2018.09.074 abstract Biases from post hoc subsampling and confound regression in decoding | Never move labels on measured EEG. Compare prospective allocations with the identical inventories.
conditional 25 B 10.1002/sim.10343 methods Conditional probabilities and correct guessing under restricted two-arm allocation | Compare assignments in all other folds versus past treatment allocations only.
conditional 100 B 10.1186/1745-6215-14-86 methods Predictability versus imbalance for minimisation in clinical trials | Distinguish pooling for position balance from design criteria that condition on the training folds.
conditional 219 B 10.1037/a0029310 abstract Graph constructions for counterbalancing carryover at different lags | Claim only single-position marginal protection. Do not claim sequential or transition balance.
conditional 559 B 10.1016/0167-7152(93)90036-i title Existing constructive work on unbiased controlled rounding | No claim of inventing randomized rounding or general combinatorial counterbalancing."""


def main():
    frames={};rows=[];q=[]
    sources='root targeted ledger closest direct verification titles practical transfer resilient conditional'.split()
    for src in sources:
        d=BASE/'s731prior'if src=='conditional'else D if src=='root'else D/src
        frames[src]=pd.read_csv(d/'documents.csv').fillna('')
        q.append(dict(search=src,records=len(frames[src]),
             distinct_dois=frames[src].doi.replace('',pd.NA).nunique(),abstracts=int((frames[src].abstract!='').sum())))
    df=pd.concat(frames.values())
    q.append(dict(search='combined',records=len(df),distinct_dois=df.doi.replace('',pd.NA).nunique(),abstracts=int((df.abstract!='').sum())))
    for s in ROWS.splitlines():
        source,i,line,doi,evidence,note=s.split(' ',5)
        r=frames[source].loc[int(i)]
        assert r.doi.lower()==doi,(r.doi,doi)
        if evidence.endswith('abstract'):assert len(r.abstract)>100
        if evidence=='methods':
            h=pd.read_csv(S/'conditional_methods.csv').set_index('pmc').loc[r.pmc]
            x=(BASE/'s731prior'/(r.pmc+'.xml')).read_bytes()
            assert h.doi==doi and h.sha256==hashlib.sha256(x).hexdigest()
        if evidence=='preprint_method':
            t=(D/'targeted/eusipco.txt').read_text().lower()
            assert 'riemannian' in t and '(11)' in t
        baseline,focus=note.split(' | ')
        rows.append(dict(line='10'+line,doi=doi,access=evidence,
            title=re.sub(r'\s+',' ',r.title).strip(),year=r.year,precedent=baseline,check=focus,
            search=source,query=r.key,rank=r['rank']))
    assert len(set(r['doi']for r in rows))==len(rows)
    a=pd.DataFrame(rows)
    a.to_csv(S/'impact_scope.tsv',index=False,sep='\t')
    pd.DataFrame(q).to_csv(S/'impact_screen.csv',index=False)
    print(q[-1],len(rows),a.access.value_counts().to_dict())


if __name__=='__main__':main()
