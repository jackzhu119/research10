"""Reprocess clinical data via the portable, outcome-free audit interface."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from first_order import ROOT, BASE, tab
from bciaut_blind import check, JOBS, PHASES, name, VIEWS, OUT, baseline
from verify_bciaut_blind import basis
from bci_audit_cli import split_audit, forecast
from safe_epochs import audit
from simultaneous_design import fingerprint


def replay(job):
    p, v = job
    f = name(p, v)
    with np.load(VIEWS/f) as z:
        x = baseline(np.concatenate([z[h+"_pz"] for h in PHASES]))
    with np.load(OUT/"splits"/f) as z:
        perm = z["permutation"]
        rnd = z["test_event"]
    calls, z = split_audit(dict(windows=x[perm]))
    with np.load(OUT/"blind"/f) as ref:
        for a, b in [("informative", "edges"), ("component", "group"), ("relative", "time")]:
            np.testing.assert_array_equal(z[a], ref["whole_"+b])
    keys, time, groups = basis(f)
    short = keys[1]
    m = len(rnd)
    off = len(x)-m
    official = np.arange(len(x)) >= off
    both, src = split_audit(dict(onset=time, stream=groups, fold=official.astype(int)), width=350)
    assert both["existing"]["crossing"] == 0
    pc = z.get("fold")
    if pc is not None:
        pc = pc[np.argsort(perm)]
        assert not audit(pc, src["edges"])["crossing"]
    row = dict(events=len(x), candidates=calls["candidates"], variable=calls["informative"],
               known=both["groups"], groups=calls["groups"], informative=calls["recovered_groups"],
               largest=calls["largest"], issued=int(pc is not None))
    # The full stored duration, including 1, 2 and 3 shared samples.
    one, src = split_audit(dict(onset=time[-m:], stream=groups[-m:], fold=rnd), width=350)
    perm = perm[perm >= off]-off
    two, wave = split_audit(dict(windows=x[off:][perm], fold=rnd[perm]))
    p2 = wave.get("fold")
    for tag, info in [("clock", one), ("wave", two)]:
        row.update({tag+"_"+k: info["existing"][k] for k in
                    ("windows", "edges", "crossing", "exposed", "planned", "kept")})
        row[tag+"_issued"] = int(info["proposed"] is not None)
        row[tag+"_groups"] = info["groups"]
    row["wave_check"] = 0
    if p2 is not None:
        h = audit(p2[np.argsort(perm)], src["edges"])
        assert h["crossing"] == 0 and h["kept"] == h["planned"]
        row["wave_check"] = h["kept"]
    # Reuse the frozen graph after the completely independent input check above.
    g = np.zeros((m, m), bool)
    i, j = perm[wave["informative"][:, :2].T]
    g[i, j] = g[j, i] = True
    b = m//50
    assert np.all(i//b == j//b)
    j0 = 7*(p-1)+v-1
    rates = []
    with np.load(BASE/"s555out"/"inputs"/f"{j0:03d}.npz") as z:
        matrices = z["whole"]
    for j in range(50):
        sl = slice(b*j, b*(j+1))
        assert np.array_equal(g[sl, sl], matrices[j])
        info, _ = forecast(1, 8, b//8, data=dict(graph=g[sl, sl], code=short["flash"][sl],
                             target=short["object"][j:j+1]))
        rates.append(dict(file=j0, block=j, fixed=info["fixed_observed"], rate=info["random_rotation"]["rate"]))
    return row, rates


def run():
    check()
    seals = pd.read_csv(ROOT/"results/S555/seal.csv")
    assert fingerprint(555) == seals.iloc[0].to_dict()
    jobs = [j for j in JOBS if j[0] != 1]
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(replay, jobs))
    t = pd.DataFrame([z[0] for z in rows])
    r = pd.DataFrame([a for _, rec in rows for a in rec])
    old = pd.read_csv(BASE/"s560out"/"predictions.csv.gz").query("study == 'bciaut'")
    q = r.merge(old, on=["file", "block"], validate="1:1")
    assert len(q) == len(old) == len(r) == 4900
    assert len(t) == 98
    np.testing.assert_allclose(q.rate_x, q.rate_y, atol=5.e-14, rtol=0)
    benchmark = pd.read_csv(ROOT/"results/S555/replay.csv").query("part == 'held' and held == 1")
    np.testing.assert_allclose(q.fixed.mean(), benchmark.observed.iloc[0], atol=5.e-12, rtol=0)
    a = {k: int(t[k].sum()) for k in t.columns if k != "largest"}
    a.update(visits=len(t), largest_max=t.largest.max(), largest_min=t.largest.min(),
             min_groups=t.groups.min(), max_groups=t.groups.max(), command_count=len(q),
             fixed=q.fixed.mean(), rotation=q.rate_x.mean(), worst=(q.rate_x-q.rate_y).abs().max())
    assert a["clock_kept"] == 98577
    tab(563, "replay", [a])
    print(a)


if __name__ == "__main__":
    run()
