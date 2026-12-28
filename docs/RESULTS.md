# Results and interpretation

[Overview](../README.md) · [Method](METHOD.md) · [Reproduction](REPRODUCE.md)

TinyLLaVA 1.4B, one fixed cohort, **679 images / 1,074 questions / 9,666 inference conditions**. All comparisons preserve the archived experimental settings. [Main scores](../results/scores.csv) · [Plots by benchmark](../figures/refined/en/04_benchmarks.png)

## Statistical analysis

The primary metric is the average of the three benchmark-wise score ratios to Full, expressed as a percentage. Differences use the unrounded scores and are reported in percentage points. Paired Bootstrap draws sample images separately within each benchmark, **10,000** times with seed 42. All six questions belonging to a POPE-style image travel together. The Full denominator is recalculated in each Bootstrap replicate.

The **two-sided paired permutation test** exchanges the two conditions' outcomes within each image block and computes a null distribution of the same difference using 10,000 permutations. Holm adjustment is applied separately to the **four primary** and **12 benchmark-level secondary** comparisons. The individual 95% Bootstrap interval estimates uncertainty for a single contrast; the adjusted permutation p-value governs the prespecified multiplicity decision.

| K | Comparison | Difference (pp) | Individual 95% CI | Raw p | Holm p |
|---:|---|---:|---|---:|---:|
| 64 | M4−M2 | +5.136 | [2.025, 8.275] | 0.00130 | **0.00270** |
| 64 | M4−M3 | +6.110 | [2.900, 9.384] | 0.00020 | **0.00080** |
| 128 | M4−M2 | +4.667 | [1.969, 7.375] | 0.00090 | **0.00270** |
| 128 | M4−M3 | +2.734 | [0.052, 5.526] | 0.05299 | 0.05299 |

Three primary comparisons passed the Holm-adjusted 0.05 threshold. The K128 M4−M3 individual interval excludes zero, while the adjusted permutation p-value is 0.05299. The **only** significant benchmark-level adjusted comparison was **K64 TextVQA M4−M2** (+5.533 pp, Holm p = 0.0240). At K128, for example, GQA was 66.00% for M4 and 66.33% for M3. [Unrounded comparisons](../results/paired_tests.csv)

![Primary contrasts and individual CIs](../figures/refined/en/06_statistics.png)

## POPE-style diagnostics

This is a COCO-based **POPE-style subset**, with 237 Yes and 237 No ground-truth labels. All metrics are percentages except counts. Specificity is TN/(TN+FP), and Yes ratio is (TP+FP)/474.

| Arm | Accuracy | Precision | Recall | F1 | Specificity | Yes ratio | TP | FP | FN | TN | Strict parse failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M0 | 67.30 | 60.57 | 99.16 | 75.20 | 35.44 | 81.86 | 235 | 153 | 2 | 84 | 0 |
| M1-64 | 59.07 | 54.99 | 100.00 | 70.96 | 18.14 | 90.93 | 237 | 194 | 0 | 43 | 5 |
| M2-64 | 57.17 | 53.88 | 99.58 | 69.93 | 14.77 | 92.41 | 236 | 202 | 1 | 35 | 0 |
| M3-64 | 56.54 | 53.51 | 99.58 | 69.62 | 13.50 | 93.04 | 236 | 205 | 1 | 32 | 0 |
| M4-64 | 57.38 | 53.99 | 100.00 | 70.12 | 14.77 | 92.62 | 237 | 202 | 0 | 35 | 0 |
| M1-128 | 59.28 | 55.16 | 99.16 | 70.89 | 19.41 | 89.87 | 235 | 191 | 2 | 46 | 1 |
| M2-128 | 58.86 | 54.88 | 99.58 | 70.76 | 18.14 | 90.72 | 236 | 194 | 1 | 43 | 0 |
| M3-128 | 58.65 | 54.76 | 99.58 | 70.66 | 17.72 | 90.93 | 236 | 195 | 1 | 42 | 0 |
| M4-128 | 59.92 | 55.53 | 99.58 | 71.30 | 20.25 | 89.66 | 236 | 189 | 1 | 48 | 0 |

The theoretical Always-Yes rule would produce TP=237, FP=237, FN=0, TN=0. Its F1 is **66.67%**, accuracy 50%, specificity 0% and Yes ratio 100%. This is a calculation for the balanced cohort. Coverage's F1 (70.12% / 71.30%) sits above this reference, alongside 92.62% / 89.66% Yes rates and 14.77% / 20.25% specificities. Full also tends to answer Yes, with an 81.86% Yes ratio. F1 alone understates the differences in negative-label discrimination and does not settle whether hallucinations were suppressed.

The archived scoring heuristic reads the first period-delimited segment, removes commas, and assigns No when a space-delimited token is exactly one of “No”, “no” or “not”. It assigns Yes otherwise. The separate strict Yes/No parser recorded six failures (five for M1 K64 and one for M1 K128). All remained in the heuristic totals. For TextVQA the existing EvalAI answer normalization is applied to the response and ten references before the VQA consensus score. Four nonempty outputs normalized to blank and remained in scoring. These diagnostics preserve the recorded evaluation rules. [POPE confusion and rate CSV](../results/pope_diagnostics.csv)

![POPE-style scores and response bias](../figures/refined/en/10_pope.png)

## Feature preservation, rare features and overlap

Reconstruction error is cosine distance to the merged feature actually assigned to each original token. Mean, P95 and P99 are computed per image, then averaged over 679 images. Rare tokens are the 5% of candidates with the lowest nearest-neighbor cosine after excluding self. Group-size Gini summarizes the concentration of sizes among merged groups. Lower Gini means a more even size distribution.

| K | Arm | Mean | P95 | P99 | Group-size Gini | Rare mean | Weighted Hausdorff |
|---:|---|---:|---:|---:|---:|---:|---:|
| 64 | M2 | 0.134921 | 0.375055 | 0.574999 | 0.533390 | 0.230422 | 0.008225 |
| 64 | M3 | 0.128412 | 0.327623 | 0.486461 | 0.572037 | 0.208453 | 0.007731 |
| 64 | M4 | 0.097200 | 0.246014 | 0.320906 | 0.514665 | 0.229745 | 0.008396 |
| 128 | M2 | 0.080612 | 0.238296 | 0.447427 | 0.580248 | 0.112572 | 0.008786 |
| 128 | M3 | 0.077887 | 0.221242 | 0.372830 | 0.603109 | 0.099834 | 0.008311 |
| 128 | M4 | 0.059025 | 0.166017 | 0.219520 | 0.540594 | 0.127518 | 0.009003 |

Mean error fell by **24.2–28.0%** with M4, and all four mean-error contrasts are **679 improved / 0 tied / 0 worsened**. Both tail summaries and group-size Gini fell on average, while rare-token outcomes differed. For K128 M4−M2, 463 images had lower common-feature error and higher rare-feature error. Rare tokens are defined in feature space; the analysis does not establish that they caused an answer to change.

Anchor overlap is measured within the matched image and budget. Mean Jaccard for M4−M2 was 0.0214 at K64 and 0.0941 at K128. For M4−M3 it was 0.0169 and 0.0579. [Image-averaged errors](../results/feature_preservation_summary.csv) · [Paired differences, 95% CIs and counts](../results/feature_preservation_comparisons.csv) · [Anchor overlap](../results/anchor_overlap_summary.csv) · [Rare groups](../results/rare_groups.csv)

![All-feature and rare-feature error changes](../figures/refined/en/07_rare.png)

### Error–performance association

The largest absolute Spearman correlation for **mean reconstruction error change** versus answer-score change is 0.042 across the four **pooled 679-image** comparisons. Comparing either baseline to M4 separately by benchmark produces different coefficients. For example, the K128 M4−M3 POPE-style subset gives ρ = −0.226 over 79 images. These subgroup results are descriptive.

In the pooled comparisons **598–626 of 679 images** had no score change. GQA contributes one binary item per image, POPE-style contributes a fraction of six items per image, and TextVQA contributes a discrete consensus score per image. The many tied changes and the differing benchmark score distributions limit interpretation of the pooled ranks. [Pooled and benchmark-level correlations](../results/feature_correlations.csv)

## Weighted Hausdorff sensitivity

Actual-size Weighted Hausdorff rose by **2.08–8.61%** in the four contrasts. The principal H2 verdict, **Not Supported**, is unchanged. Dividing every pairwise distance by the same 576/K scales unweighted Hausdorff uniformly within K. With either that shared denominator or sizes fixed to 1, all four contrasts favor Coverage. The same representatives were used throughout the denominator diagnostic. This reversal shows sensitivity to size weighting and does not isolate which feature changes caused downstream errors. [Denominator diagnostic](../results/hausdorff_sensitivity.csv) · [Archived hypothesis verdicts](../results/hypotheses.csv)

![Weighted and fixed-denominator Hausdorff comparisons](../figures/refined/en/08_hausdorff.png)

## Inference efficiency and limitations

In a warmed, uncached GTX 1660 SUPER probe with three images per benchmark, independent median end-to-end times were **5,127 ms** for Full and **2,059 / 2,548 ms** for M4 at K64 / K128. These are **2.49× / 2.01×** speedups for the complete token reduction path. Coverage Anchor selection took 5.92 / 10.69 ms, versus around 1.1 ms for M2 and M3. The probe does not isolate SDPA's internal Calibration overhead. [Probe summary](../results/efficiency_probe_summary.csv)

![End-to-end and Anchor selection timing](../figures/refined/en/09_latency.png)

The findings concern one TinyLLaVA checkpoint and a fixed evaluation cohort. Cross-model, video and VLA generalization, a direct reproduction of the original RESTORE model runs, and the causal role of rare features in specific answers remain unverified. Archived plots remain in the repository. The refreshed figures use the current aggregate CSV filenames.
