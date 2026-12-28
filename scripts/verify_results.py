# SPDX-License-Identifier: GPL-3.0-only
"""Verify published score arithmetic and Holm adjustments using aggregate tables."""
from collections import defaultdict
from math import isclose
from pathlib import Path
from scripts.aggregate import ARMS, BENCHMARKS, CORE, PAIR, parse_csv

def close(a,b):
    if not isclose(float(a),float(b),rel_tol=0,abs_tol=5e-10):
        raise ValueError(f"Aggregate mismatch: {a} vs {b}")

def verify(base):
    totals=parse_csv(base/"score_totals.csv")
    assert len(totals)==27
    sums={(r["benchmark"],r["arm"]):(int(r["n_questions"]),float(r["score_sum"])) for r in totals}
    assert set(sums)=={(b,a) for b in BENCHMARKS for a in ARMS}
    pope={r["arm"]:r for r in parse_csv(base/"pope.csv")}
    original={r["arm"]:r for r in parse_csv(base/"scores.csv")}
    assert set(pope)==set(original)==set(ARMS)
    actual={}
    for arm in ARMS:
        tp,fp,tn,fn=[int(pope[arm][field]) for field in ("tp","fp","tn","fn")]
        assert tp+fn==fp+tn==237
        assert sums["POPE",arm]==(474,tp+tn)
        for field,value in {"accuracy":(tp+tn)/474,"precision":tp/(tp+fp),"recall":tp/(tp+fn),
                            "f1":2*tp/(2*tp+fp+fn),"yes_ratio":(tp+fp)/474}.items():
            close(100*value,pope[arm][field])
        actual[arm]={"POPE":100*2*tp/(2*tp+fp+fn)}
        for name in ("GQA","TextVQA"):
            n,s=sums[name,arm]
            assert n==300 and 0<=s<=n
            actual[arm][name]=100*s/n
    for arm in ARMS:
        a=actual[arm]
        a["relative"]=100*sum(a[b]/actual["M0"][b] for b in BENCHMARKS)/len(BENCHMARKS)
        for field,value in a.items():
            close(value,original[arm][field])
    contrasts=parse_csv(base/"paired_tests.csv")
    assert len(contrasts)==80 and len({(r["left"],r["right"],r["metric"]) for r in contrasts})==80
    assert {(r["left"],r["right"],r["metric"]) for r in contrasts}=={
        (l,r,m) for l,r in PAIR for m in (*BENCHMARKS,"relative")}
    families=defaultdict(list)
    for r in contrasts:
        l,rr,m=r["left"],r["right"],r["metric"]
        close(actual[l][m]-actual[rr][m],r["delta"])
        assert float(r["low"])<=float(r["high"])
        if (l,rr) in CORE:
            assert r["family"]==("primary" if m=="relative" else "secondary")
            assert 0<float(r["p_raw"])<=1
            families[r["family"]].append(r)
        else:
            assert not r["family"] and not r["p_raw"] and not r["p_holm"]
    assert {f:len(g) for f,g in families.items()}=={"primary":4,"secondary":12}
    significant=defaultdict(list)
    for fam,group in families.items():
        cumulative=0.
        for i,row in enumerate(sorted(group,key=lambda r:float(r["p_raw"]))):
            cumulative=max(cumulative,min(1.,(len(group)-i)*float(row["p_raw"])))
            close(cumulative,row["p_holm"])
            if cumulative<.05:
                significant[fam].append((row["left"],row["right"],row["metric"]))
    assert len(significant["primary"])==3
    assert significant["secondary"]==[("M4-64","M2-64","TextVQA")]
    print("PASS scores for 9 arms, 80 contrasts, and Holm adjustments for 16 tests")
    print("Bootstrap CIs and raw permutation p-values require the separate paired blocks.")

if __name__=="__main__":
    verify(Path(__file__).resolve().parents[1]/"results")
