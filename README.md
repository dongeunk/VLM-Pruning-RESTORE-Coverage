# Coverage-Based Anchor Token Selection for Visual Token Merging

This controlled study transfers vision-only coverage from an earlier [ZOO-Prune × Coverage study](https://github.com/dongeunk/VLM-Pruning-Sensitivity-Coverage) to visual token merging. The three merging variants share DivPrune, the candidate set, raw-cosine assignment, averaging, lower-median positions, and dilution correction through attention calibration.

## Methods

- **M0 Full** retains 576 Post-projector tokens. **M1 DivPrune** retains K tokens.
- **M2 RESTORE-Code** uses the pinned public anchor rule with Rⱼ < Rᵢ.
- **M3 RESTORE-Paper** independently implements Equation 6’s direction Rⱼ > Rᵢ and adopts Dᵢ=1 for empty rows.
- **M4 RESTORE-Coverage** greedily adds K/2 columns of the row-softmax cosine matrix, τ=0.2, to maximize the mean row-wise maximum.

All merging methods directly retain K/2 tokens first and assign the complement to K/2 anchors. [Algorithm details](docs/METHOD.md)

![Pipeline overview](figures/01_pipeline.png)

## Results

On TinyLLaVA 1.4B, the fixed cohort comprised 79 images and 474 questions from a COCO-based POPE-style subset, 300 GQA images/questions, and 300 TextVQA images/questions. All 9,666 conditions were generated anew. Scores are percentages. The final column averages the three scores relative to Full.

| Method / K | POPE F1 | GQA Acc. | TextVQA Acc. | Avg. relative to Full |
|---|---:|---:|---:|---:|
| M0 | 75.20 | 66.67 | 43.73 | 100.00 |
| M1-64 | 70.96 | 58.00 | 31.50 | 84.46 |
| M2-64 | 69.93 | 64.33 | 33.30 | 88.54 |
| M3-64 | 69.62 | 62.00 | 33.73 | 87.57 |
| M4-64 | 70.12 | 66.00 | 38.83 | 93.68 |
| M1-128 | 70.89 | 62.33 | 33.63 | 88.22 |
| M2-128 | 70.76 | 64.00 | 36.27 | 91.01 |
| M3-128 | 70.66 | 66.33 | 37.33 | 92.94 |
| M4-128 | 71.30 | 66.00 | 40.77 | 95.68 |

Planned M4 gains over M2 and M3 were +5.14 and +6.11 points at K64, and +4.67 and +2.73 points at K128. Three comparisons passed Holm correction. M4 versus M3 at K128 had adjusted p=0.05299. [Scores and CIs](results/scores.csv) · [Paired tests](results/paired_tests.csv)

Mean reconstruction error fell by 24.2–28.0% and was lower on all 679 images in both budgets and both comparisons. P95 and group-size Gini also fell on average. Size-weighted Hausdorff distance rose while its fixed-denominator variants fell. Some rare-feature errors increased. Feature differences correlated weakly with changes in image-level answer scores. [Hausdorff diagnostic](results/hausdorff_sensitivity.csv) · [Correlations](results/feature_correlations.csv)

K64 TextVQA was the sole Holm-significant benchmark-level comparison, with M4 gaining 5.53 points over M2. Independent median E2E latency was 5,127 ms for Full and 2,059 / 2,548 ms for M4 at K64 / K128. [Detailed results and figures](docs/RESULTS.md)

## Reproduce

The tested environment used Python 3.11.15, PyTorch 2.13.0+cu126, Transformers 5.15.1, FP16, and an NVIDIA GTX 1660 SUPER 6GB. Use the matching platform build of PyTorch and the dependencies in [requirements.txt](requirements.txt).

~~~bash
python -B -m unittest discover -s tests -v
python -B -m scripts.verify_results
~~~

From the published aggregate tables, the verification command recalculates the headline scores, all 80 method-by-metric differences, and Holm adjustments from the reported raw p-values. Paired bootstrap intervals and permutation p-values were independently regenerated locally using the withheld image-level blocks. Full inference in a separate environment remains unverified. [Reproduction guide](docs/REPRODUCE.md)

## Scope and sources

These results concern one checkpoint and one fixed evaluation cohort. The implementation uses its RoPE dimension and common FP32 anchor scores. Cross-model or video/VLA generalization, the causal role of rare features, and the calibration overhead inside SDPA remain unverified. The observed direction difference is between the pinned public code and the paper equation. Access to the authors’ original experiment code and intent was unavailable.

[RESTORE paper](https://arxiv.org/abs/2606.01711v2) · [Pinned RESTORE implementation](https://github.com/cvlab-yonsei/RESTORE/tree/38b952518ca5aa8f2e6e3770796cff8c7d32258e) · [MMTok paper](https://arxiv.org/abs/2508.18264v2) · [License notices](THIRD_PARTY_NOTICES.md) · [한국어 README](README_KO.md)
