"""Run the archived Anchor and merging path on a user-owned feature array."""
import argparse
from pathlib import Path
import numpy as np
import torch
from src.anchors.select import select
from src.merging.reduce import merge,partition

def reduce(x,direct,method,k):
    if x.ndim!=2 or len(x)!=576 or len(direct)!=k//2 or k not in (64,128):
        raise ValueError("Expected 576 Post rows, K in {64,128}, and K/2 retained IDs")
    pool=partition(x,direct)
    anchor=select(method,pool.features,pool.ids,pool.raw,k//2)
    result=merge(x,pool,anchor)
    if not (result.source.sum(0)==1).all() or int(result.sizes.sum())!=576:
        raise ValueError("Invalid assignment")
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--features",type=Path,required=True)
    p.add_argument("--retained",type=Path,required=True)
    p.add_argument("--method",choices=["M2","M3","M4"],required=True)
    p.add_argument("--budget",type=int,choices=[64,128],required=True)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    features=np.load(a.features,allow_pickle=False)
    ids=np.load(a.retained,allow_pickle=False)
    if features.dtype not in (np.float16,np.float32) or ids.dtype!=np.int64:
        raise ValueError("Expected FP16/FP32 .npy features and int64 .npy retained IDs")
    x=torch.from_numpy(features).to(a.device)
    direct=torch.from_numpy(ids).to(a.device)
    result=reduce(x,direct,a.method,a.budget)
    fields={name:getattr(result,name).cpu().numpy()
            for name in ("features","sizes","positions","original","source","direct")}
    fields["anchors"]=result.anchors.original.cpu().numpy()
    np.savez_compressed(a.output,**fields)
    print(f"PASS {a.method} K{a.budget}; size sum {result.sizes.sum().item()}")

if __name__=="__main__":
    main()
