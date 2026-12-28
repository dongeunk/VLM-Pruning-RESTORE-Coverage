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

def get_arrays(path, study=True):
    """Return paired arrays in fixed benchmark order and numeric ordinal order."""
    columns={"dataset","ordinal","arm","n","score","tp","fp","fn","tn"}
    with path.open(newline="",encoding="utf-8-sig") as stream:
        reader=csv.DictReader(stream)
        if not reader.fieldnames or not columns.issubset(reader.fieldnames):
            raise ValueError(f"Missing input columns: {sorted(columns-set(reader.fieldnames or []))}")
        records={}
        for line,row in enumerate(reader,2):
            try:
                benchmark,arm=row["dataset"],row["arm"]
                ordinal=int(row["ordinal"])
                n=int(row["n"])
                if benchmark not in BENCHMARKS or arm not in ARMS or ordinal<0 or n<1:
                    raise ValueError("Unknown dataset or arm, negative ordinal, or nonpositive n")
                identity=(benchmark,ordinal,arm)
                if identity in records:
                    raise ValueError(f"Duplicate image-arm row {identity}")
                if benchmark=="POPE":
                    counts=tuple(int(row[f]) for f in ("tp","fp","fn","tn"))
                    if any(v<0 for v in counts) or sum(counts)!=n:
                        raise ValueError("Invalid POPE confusion totals")
                    records[identity]=counts
                else:
                    score=float(row["score"])
                    if not np.isfinite(score) or not 0<=score<=n:
                        raise ValueError("Invalid score sum")
                    records[identity]=(score,n)
            except (TypeError,ValueError) as error:
                raise ValueError(f"Input row {line}: {error}") from error
    for b,expected_n in zip(BENCHMARKS,(79,300,300)):
        ids=sorted({i for benchmark,i,_ in records if benchmark==b})
        if not ids or (study and ids!=list(range(expected_n))):
            raise ValueError(f"{b}: missing images or image count/ordinals differ from the study")
        missing=[(i,a) for i in ids for a in ARMS if (b,i,a) not in records]
        if missing:
            raise ValueError(f"{b}: missing paired observations, first missing {missing[0]}")
        data=np.array([[records[b,i,a] for a in ARMS] for i in ids],dtype=float)
        if b=="POPE":
            positives=data[...,0]+data[...,2]
            negatives=data[...,1]+data[...,3]
            if np.any(positives!=positives[:,:1]) or np.any(negatives!=negatives[:,:1]):
                raise ValueError("POPE: truth counts must match across arms on every image")
            if study and np.any(data.sum(-1)!=6):
                raise ValueError("Expected six POPE questions per study image and method")
        else:
            n=data[...,1]
            if np.any(n!=n[:,:1]) or (study and np.any(n!=1)):
                raise ValueError(f"{b}: question counts differ across arms or from the study protocol")
        yield b,data

def observations(path, study=True):
    rng_boot=np.random.default_rng(42)
    rng_swap=np.random.default_rng(42)
    point={}
    boot={}
    null={pair:[] for pair in CORE}
    for b,data in get_arrays(path,study):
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
    for b in BENCHMARKS:
        if point[b][0]==0 or np.any(boot[b][:,0]==0):
            raise ValueError(f"{b}: relative performance is undefined for a zero Full score in the cohort or a bootstrap draw")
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
    p.add_argument("--mode",choices=["study","general"],default="study",help="Study mode verifies the archived reference")
    p.add_argument("--reference",type=Path,help="Reference directory in study mode (default: results)")
    p.add_argument("--blocks",required=True,type=Path,help="Path to externally authorized paired image blocks")
    p.add_argument("--output",required=True,type=Path)
    cfg=p.parse_args()
    if cfg.mode=="general" and cfg.reference is not None:
        p.error("--reference is supported only in study mode")
    try:
        with threadpool_limits(limits=2):
            scores,tests=observations(cfg.blocks,study=cfg.mode=="study")
        if cfg.mode=="study":
            reference=cfg.reference or Path("results")
            e=check_rows(scores,parse_csv(reference/"scores.csv"),["arm"],[*BENCHMARKS,"relative"])
            f=check_rows(tests,parse_csv(reference/"paired_tests.csv"),["left","right","metric"],
                         ["delta","low","high","p_raw","p_holm"])
    except (OSError,ValueError) as error:
        p.exit(1,f"{error}\n")
    cfg.output.mkdir(parents=True,exist_ok=True)
    export(cfg.output/"scores-recomputed.csv",scores)
    export(cfg.output/"tests-recomputed.csv",tests)
    if cfg.mode=="study":
        print(f"PASS 9 arms, 80 pair-by-metric rows; max score error {e:.3g}; max test error {f:.3g}")
    else:
        print("Computed 9 arms and 80 pair-by-metric rows for the supplied paired blocks.")

if __name__=="__main__":
    main()
