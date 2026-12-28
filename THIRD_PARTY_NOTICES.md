# Third-party notices and proposed release license

GPL-3.0-only applies to the RESTORE-derived code and new contributions in this repository. The [root license](LICENSE) is the GPLv3 text from the pinned RESTORE checkout. The code is supplied as source. Preserve applicable copyright, license and change notices in distributions. Object-code distributions are subject to GPLv3's corresponding-source provisions.

## RESTORE

Hyeonwoo Cho, Donghyeon Baek, Yewon Kim and Bumsub Ham. The upstream repository declares GPLv3. src/anchors/select.py, src/merging/reduce.py and src/calibration/bias.py adapt the documented selection, merge and calibration rules to TinyLLaVA. Local changes include the M3 threshold and empty-row rule, the M4 coverage selector, a shared FP32 anchor path, a caller-supplied retained-index boundary, lower-median layout, and the model-supplied RoPE frequencies. src/pruning/similarity.py supplies the validation and cosine similarity functions. File-level notices identify the adaptation date and pin. [Pinned RESTORE source](https://github.com/cvlab-yonsei/RESTORE/tree/38b952518ca5aa8f2e6e3770796cff8c7d32258e)

## MMTok and the prior personal study

Copyright (c) 2025 Zoom Communications, Inc. The upstream source credits Sixun Dong. src/pruning/coverage.py and tests/test_coverage.py retain their Apache-2.0 headers and adaptation notices. Changes from MMTok include vision-only row softmax, chunked candidate gains, optional sensitivity weighting and seed, canonical indexing, and standalone parity fixtures. The prior personal project retains its Apache-2.0 license. Preserve the [Apache-2.0 text](licenses/Apache-2.0.txt) and applicable notices. The combined release uses GPLv3, consistent with the direction of compatibility described by the Apache Software Foundation. [MMTok source](https://github.com/Ironieser/MMTok/tree/8e2686836ed5bbe05d064f1d1c20e50c73c70b94) · [Prior repository](https://github.com/dongeunk/VLM-Pruning-Sensitivity-Coverage) · [ASF compatibility guidance](https://www.apache.org/licenses/GPL-compatibility.html)

## Components prepared separately

The original DivPrune tree and its integration paths carry different notices. This package receives retained indices from an external authorized implementation. The local copied M4C/TextVQA evaluator, image and question material, weights, full model runner and upstream repository checkouts stay outside the distribution. Dependencies installed separately retain their own licenses. Per-image ordinal score blocks are withheld because redistribution permission was not established. The repository includes benchmark-level aggregates and analysis figures.
