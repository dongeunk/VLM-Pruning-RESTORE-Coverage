# Reproduction guide

[Overview](../README.md) · [Method](METHOD.md) · [Results](RESULTS.md)

Use Python 3.11 and a platform-appropriate PyTorch build with [requirements.txt](../requirements.txt). Commands below start from the repository root. A fresh package installation and other operating systems remain unverified.

## 1. Anchor selection and feature merging

~~~bash
python -B -m scripts.quick_start
python -B -m scripts.quick_start --budget 128
python -B -m unittest discover -s tests -v
~~~

Quick Start supplies deterministic synthetic CPU features and retained IDs as fixtures. The expected invariants are 576 total group size and K final tokens for M2, M3 and M4. It produces no benchmark scores.

For your own features, prepare a caller-owned 576×D FP16 or FP32 projector array in original token order and int64 retained IDs with exactly K/2 distinct entries. The DivPrune implementation is obtained separately.

~~~bash
python -B -m scripts.merge_features --features post.npy --retained retained.npy --method M4 --budget 64 --output merged.npz
~~~

The archive contains merged features, Source memberships, sizes, original IDs, positions, directly retained IDs and anchors. Add --device cuda if your PyTorch build supports it.

## 2. Scores and statistics

~~~bash
python -B -m scripts.verify_results
~~~

The public command recomputes nine score rows, 80 absolute differences and Holm adjustments for 16 prespecified tests from public totals and the reported raw p-values. It does not generate archive Bootstrap draws or raw permutation p-values. These require the withheld per-image paired blocks, whose redistribution rights were not established. A local independent recalculation with those blocks matched all reported intervals and p-values.

### Check the archived study

~~~bash
python -B -m scripts.aggregate --blocks authorized-study-blocks.csv --output reproduced
~~~

The command defaults to study mode. It requires the original benchmark dimensions and order, compares to results/ (or --reference), and checks the full scores and contrasts including individual 95% CIs, raw p and Holm p where applicable.

### Aggregate a different cohort

~~~bash
python -B -m scripts.aggregate --mode general --blocks my-paired-blocks.csv --output my-aggregate
~~~

General mode infers the number of distinct images in each benchmark and skips the published reference comparison. It preserves the nine arms, benchmark metrics, Full-relative calculation, contrasts, 10,000 draws, seed 42 and Holm families. It writes scores-recomputed.csv and tests-recomputed.csv. The named families in this mode are inherited analysis definitions; their use on new data is exploratory unless registered for that cohort.

Both modes expect dataset, ordinal, arm, n, score, tp, fp, fn and tn columns. Dataset values are POPE, GQA and TextVQA. Every benchmark image must have exactly one row for each of M0, M1-64 through M4-64, and M1-128 through M4-128. Ordinals are nonnegative integers and must refer to the same images across arms. General mode accepts gaps and sorts ordinals numerically. The script can detect incomplete or duplicate blocks and inconsistent per-image question or POPE label counts. The caller supplies the cross-method image identity alignment. POPE uses integer confusion counts, and GQA and TextVQA use bounded score sums and positive question counts. Undefined Full-relative denominators produce an error.

## 3. End-to-end GPU inference

Independent end-to-end GPU reproduction remains unverified. The archived TinyLLaVA sweep additionally needs the exact evaluation cohort (including the custom COCO-based POPE-style subset), model and processor/tokenizer pinned in [configs/experiment.json](../configs/experiment.json), separately authorized evaluators, an external DivPrune implementation, and the local generation runner. Images, manifests with example identities, raw responses, GPU ledgers and checkpoints are withheld. Case-study images also remain local.
