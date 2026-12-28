# SPDX-License-Identifier: GPL-3.0-only
"""Exercise the public merge path using synthetic CPU features."""
import argparse
import torch
from scripts.merge_features import reduce

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget",type=int,choices=(64,128),default=64)
    args=parser.parse_args()
    k=args.budget
    generator=torch.Generator(device="cpu").manual_seed(42)
    x=torch.randn(576,32,generator=generator)
    retained=torch.arange(k//2,dtype=torch.int64)
    print("Synthetic CPU demonstration. Retained IDs are supplied fixtures. No benchmark scores.")
    print(f"576 tokens / {len(retained)} directly retained / {len(x)-len(retained)} Anchor candidates")
    for name in ("M2","M3","M4"):
        result=reduce(x,retained,name,k)
        assert result.features.shape[0]==k
        assert int(result.sizes.sum())==576
        assert (result.source.sum(0)==1).all()
        print(f"{name}: {len(result.anchors.original)} anchors -> {len(result.sizes)} output tokens; size sum 576")

if __name__=="__main__":
    main()
