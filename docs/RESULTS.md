# Experimental results and interpretation

TinyLLaVA 1.4B / 679 images / 1,074 questions / 9,666 new inference conditions. The main intervention changes the anchor selector within a common RESTORE-style merging and attention path. The COCO-based POPE-style subset, GQA and TextVQA scores in [the main table](../README.md#results) come from one fixed cohort.

![Benchmark performance](../figures/phase78_01_scores.png)

## Statistical analysis

The endpoint averages the three benchmark-wise score ratios to Full, with equal weight per benchmark. Contrasts use unrounded scores. Bootstrap intervals are individual 95% percentile intervals from 10,000 paired image draws, with POPE's six questions grouped by image. Full denominators are recalculated in each draw. Raw p-values use 10,000 two-sided paired permutations. Holm adjusts the four primary comparisons separately from the 12 benchmark-level secondary comparisons.

| Budget | Comparison | Difference (percentage points) | Individual 95% CI | Raw p | Holm p |
|---:|---|---:|---|---:|---:|
| 64 | M4−M2 | +5.136 | [2.025, 8.275] | 0.00130 | 0.00270 |
| 64 | M4−M3 | +6.110 | [2.900, 9.384] | 0.00020 | 0.00080 |
| 128 | M4−M2 | +4.667 | [1.969, 7.375] | 0.00090 | 0.00270 |
| 128 | M4−M3 | +2.734 | [0.052, 5.526] | 0.05299 | 0.05299 |

Three primary comparisons pass the Holm-adjusted 0.05 threshold. The K128 M4−M3 individual interval excludes zero, while the prespecified permutation test has Holm p=0.05299. K64 TextVQA M4−M2 is the only significant adjusted secondary comparison (+5.533 points, Holm p=0.0240). Gains vary by benchmark. At K128 M4's GQA score (66.00%) is lower than M3's (66.33%). [Unrounded results](../results/paired_tests.csv)

![Paired differences and CIs](../figures/phase78_03_paired.png)

## Feature preservation

Each original feature is evaluated against its assigned representative. M4 lowers mean cosine reconstruction error by 24.2–28.0%, with an improvement on all 679 images in all four budget-baseline pairs. P95 and group-size Gini also decrease on average. The weighted Hausdorff distance increases by 2.08–8.61% when computed with actual group sizes. Holding the features fixed and setting sizes to 1 or 576/K reverses its direction in all four comparisons. [Mean error](../figures/phase6_02_full_cos_mean.png) · [P95](../figures/phase6_03_full_cos_p95.png) · [Weighted distance](../figures/phase6_01_full_hausdorff.png) · [Denominator diagnostic](../results/hausdorff_sensitivity.csv)

Rare tokens are the 5% of candidates with the lowest nearest-neighbor similarity after self-exclusion. Some cases have lower mean error and higher rare-token error. Rare-token status is based on features and does not identify answer-relevant content. Across the four comparisons, mean-error change has a maximum absolute Spearman correlation of 0.042 with image-level score change. TextVQA's Pearson correlation for rare-error change ranges from −0.098 to −0.017. These associations are descriptive. [Rare-feature trade-offs](../figures/03_rare_tradeoff.png) · [Rare-group comparisons](../results/rare_groups.csv) · [Correlations](../results/feature_correlations.csv)

## Inference efficiency

Median end-to-end latency for independent, warmed requests on a GTX 1660 SUPER was 5,127 ms for Full, 2,059 ms for M4 at K64 and 2,548 ms for M4 at K128. The speedups over Full are 2.49× and 2.01× for the full reduction pipeline in this small balanced probe (three images per benchmark). M4 anchor selection took 5.92 and 10.69 ms, versus approximately 1.1 ms for M2 and M3. The probe reports bias generation time separately. SDPA's internal calibration overhead was not isolated. [Timing table](../results/efficiency_probe_summary.csv) · [Latency and performance](../figures/phase78_09_latency.png)

## Scope

The evidence covers one checkpoint and one fixed cohort. M3 implements the paper's comparison direction and this study's empty-row rule. Direct replication of the original RESTORE model runs and generalization to other VLMs, video or VLA workloads remain unverified.
