# SPDX-License-Identifier: GPL-3.0-only
"""Recompute task scores and paired inference from ID-free image score blocks."""
import argparse
import csv
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

BENCHMARKS=("POPE","GQA","TextVQA")
ARMS=("M0",)+tuple(f"M{m}-{k}" for k in (64,128) for m in range(1,5))
CORE={(f"M4-{k}",f"M{m}-{k}") for k in (64,128) for m in (2,3)}
PAIR=[(f"M{a}-{k}", "M0" if not b else f"M{b}-{k}") for k in (64,128)
      for a,b in ((4,2),(4,3),(2,3),(2,1),(3,1),(4,1),(1,0),(2,0),(3,0),(4,0))]

def measure(benchmark, x):
    if benchmark=="POPE":
        numerator=2*x[...,0]
        denominator=numerator+x[...,1]+x[...,2]
    else:
        numerator,denominator=x[...,0],x[...,1]
    if np.any(denominator==0):
        raise ValueError("Undefined score")
    return 100*numerator/denominator

def parse_csv(path):
    with path.open(newline="",encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def get_arrays(path):
    rows=parse_csv(path)
    records={(r["dataset"],int(r["ordinal"]),r["arm"]):r for r in rows}
    if len(records)!=len(rows) or len(rows)!=679*9:
        raise ValueError("Image score blocks are incomplete or duplicated")
    for b,n in zip(BENCHMARKS,(79,300,300)):
        cols=["tp","fp","fn","tn"] if b=="POPE" else ["score","n"]
        data=np.array([[[float(records[b,i,a][f]) for f in cols] for a in ARMS] for i in range(n)])
        if not np.all(data.sum(-1)==6) and b=="POPE":
            raise ValueError("Expected six POPE questions per image and method")
        if b!="POPE" and not np.all(data[...,1]==1):
            raise ValueError("Expected one question per image and method")
        yield b,data

def observations(path):
    rng_boot=np.random.default_rng(42)
    rng_swap=np.random.default_rng(42)
    point={}
    boot={}
    null={pair:[] for pair in CORE}
    for b,data in get_arrays(path):
        n=data.shape[0]
        repeat=10000
        picks=rng_boot.integers(0,n,size=(repeat,n))
        # Direct indexing and summation are independent of the archived count-matrix implementation.
        totals=np.concatenate([data[chunk].sum(axis=1) for chunk in np.array_split(picks,100)])
        true=data.sum(0)
        point[b]=measure(b,true)
        boot[b]=measure(b,totals)
        flip=rng_swap.integers(0,2,size=(repeat,n),dtype=np.int8).astype(np.float64)
        for pair in CORE:
            i,j=map(ARMS.index,pair)
            swap=flip@(data[:,i,:]-data[:,j,:])
            null[pair].append(measure(b,true[i]-swap)-measure(b,true[j]+swap))
    point["relative"]=np.mean([100*point[b]/point[b][0] for b in BENCHMARKS],axis=0)
    boot["relative"]=np.mean([100*boot[b]/boot[b][:,:1] for b in BENCHMARKS],axis=0)
    score_rows=[dict(arm=a,**{b:float(v[i]) for b,v in point.items()}) for i,a in enumerate(ARMS)]
    tests=[]
    for l,r in PAIR:
        i,j=map(ARMS.index,(l,r))
        for pos,b in enumerate((*BENCHMARKS,"relative")):
            delta=point[b][i]-point[b][j]
            low,high=np.quantile(boot[b][:,i]-boot[b][:,j],[.025,.975])
            row=dict(left=l,right=r,metric=b,delta=delta,low=low,high=high,family="")
            if (l,r) in CORE:
                perm=null[l,r]
                if b=="relative":
                    simulated=np.mean([100*v/point[k][0] for k,v in zip(BENCHMARKS,perm)],axis=0)
                else:
                    simulated=perm[pos]
                row.update(family="primary" if b=="relative" else "secondary",
                           p_raw=(1+np.count_nonzero(np.abs(simulated)>=abs(delta)-1e-11))/10001)
            tests.append(row)
    for fam in ("primary","secondary"):
        family=sorted((r for r in tests if r["family"]==fam),key=lambda r:r["p_raw"])
        h=0
        for i,r in enumerate(family):
            h=max(h,min(1,r["p_raw"]*(len(family)-i)))
            r["p_holm"]=h
    return score_rows,tests

def check_rows(actual,expected,key,cols):
    actual={tuple(r[k] for k in key):r for r in actual}
    expected={tuple(r[k] for k in key):r for r in expected}
    if actual.keys()!=expected.keys():
        raise ValueError("Output keys differ")
    max_error=0.
    for k,r in actual.items():
        for c in cols:
            v=r.get(c,"")
            e=expected[k][c]
            if not e and v=="":
                continue
            if e=="" or v=="":
                raise ValueError((k,c,v,e))
            error=abs(float(v)-float(e))
            max_error=max(error,max_error)
            if error>5e-10:
                raise ValueError((k,c,v,e))
    return max_error

def export(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",encoding="utf-8",newline="") as file:
        w=csv.DictWriter(file,fields)
        w.writeheader()
        w.writerows(rows)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--reference",default=Path("results"),type=Path)
    p.add_argument("--blocks",required=True,type=Path,help="Path to externally authorized paired image blocks")
    p.add_argument("--output",required=True,type=Path)
    cfg=p.parse_args()
    with threadpool_limits(limits=2):
        scores,tests=observations(cfg.blocks)
    e=check_rows(scores,parse_csv(cfg.reference/"scores.csv"),["arm"],[*BENCHMARKS,"relative"])
    f=check_rows(tests,parse_csv(cfg.reference/"paired_tests.csv"),["left","right","metric"],
                 ["delta","low","high","p_raw","p_holm"])
    cfg.output.mkdir(parents=True,exist_ok=True)
    export(cfg.output/"scores-recomputed.csv",scores)
    export(cfg.output/"tests-recomputed.csv",tests)
    print(f"PASS 9 arms, 80 pair-by-metric rows; max score error {e:.3g}; max test error {f:.3g}")

if __name__=="__main__":
    main()
