# Reproduction guide

Use Python 3.11 with [requirements.txt](../requirements.txt) and a compatible PyTorch build. The public CPU checks ran in the existing local environment. A fresh package installation and execution on other platforms remain unverified.

~~~bash
python -B -m unittest discover -s tests -v
python -B -m scripts.verify_results
python -B -m scripts.merge_features --features post.npy --retained retained.npy --method M4 --budget 64 --output merged.npz
~~~

- The public arithmetic check reads aggregate totals, recalculates the nine score rows and all 80 differences, and reapplies Holm correction to the reported raw p-values in the two prespecified families.
- For merging, supply your own 576×D FP16 or FP32 projector features in original token order and K/2 distinct int64 retained IDs from DivPrune. The CLI accepts K=64 or 128 and M2, M3 or M4. With a compatible PyTorch build, add --device cuda. Output includes features, source groups, sizes, original IDs, positions, retained IDs and anchors.
- The study team independently recalculated the 10,000-draw image-level bootstrap and permutation results from the archived image-level blocks. Those blocks are withheld because redistribution permission was not established. Exact intervals and raw p-values require equivalent paired blocks, so they cannot be regenerated from the public aggregates alone.

## With authorized image-level blocks

~~~bash
python -B -m scripts.aggregate --blocks authorized-task-blocks.csv --output reproduced
~~~

Each row has dataset, ordinal, arm, n, score, tp, fp, fn and tn. A benchmark's ordinal order must match across arms. The archived analysis used a fixed within-benchmark order and seed 42. Comparable datasets can be used to exercise the method, while matching the archived reference values requires the exact archived outcomes and order.

The full GPU sweep needs access to bczhou/tiny-llava-v1-hf at 70f28eb22f0265a8a41858f6aebc1928cedd53eb, the matching processor/tokenizer, exact image and question cohort, scorer, and the private TinyLLaVA runner. Public dataset downloads do not specify the exact COCO-based POPE-style subset. **Full end-to-end GPU inference from a separate public environment was not verified.** The published plots contain aggregate measurements. Case-study images, datasets, raw responses and inference logs remain local.

[Experiment settings](../configs/experiment.json) · [Method details](METHOD.md) · [Results](RESULTS.md)
