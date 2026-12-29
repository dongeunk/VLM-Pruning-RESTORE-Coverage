# RESTORE × Coverage — Anchor Token Selection for Visual Token Merging

[한국어](README.md) · [Method (KO)](docs/METHOD.md) · [Results (KO)](docs/RESULTS.md) · [Reproduce (KO)](docs/REPRODUCE.md)

An independent study of whether broader visual coverage at the Anchor selection step improves both feature preservation and VLM task performance. The controlled comparison adapts RESTORE to **TinyLLaVA 1.4B** and holds the rest of its merging pipeline fixed.

## Key findings

| Token budget | Coverage relative to Full | Observed gains in the prespecified primary comparisons |
|---|---:|---|
| **64** | **93.68%** | +5.14 pp vs RESTORE-Code, +6.11 pp vs RESTORE-Paper |
| **128** | **95.68%** | +4.67 pp vs RESTORE-Code, +2.73 pp vs RESTORE-Paper |

- **Inference.** Three of four primary comparisons were significant after Holm correction. The K128 comparison with RESTORE-Paper had adjusted p = 0.05299.
- **Feature preservation.** Mean reconstruction error fell by **24.2–28.0%** across the four comparisons. It decreased for **679 of 679 images in each comparison**.
- **Trade-offs.** Actual-size Weighted Hausdorff distance increased by **2.08–8.61%**. Mean rare-feature reconstruction error increased by **10.21%** at K64 and **27.73%** at K128 relative to RESTORE-Paper. Image-level error changes were weakly associated with answer-score changes.

The headline percentages average the three benchmark scores relative to Full. The gains are percentage-point differences in that average.

![Full-relative score by token budget](figures/refined/en/03_relative.png)

## Research motivation

RESTORE ranks candidates by **representativeness × discriminativeness**. Representativeness sums a candidate's cosine similarity with the candidate pool. Discriminativeness discounts a candidate with a close neighbor in the selected comparison direction. MMTok's coverage objective instead measures how well a *set* of selected anchors covers the pool. This study extends the vision-only coverage used in an earlier pruning project to merging. It asks whether better coverage preserves more feature information and whether those changes carry through to task performance. [Prior pruning project](https://github.com/dongeunk/VLM-Pruning-Sensitivity-Coverage) · [MMTok](https://arxiv.org/abs/2508.18264v2)

## Methodology

![K64 merging pipeline](figures/refined/en/01_pipeline.png)

At K64, DivPrune retains 32 of the 576 tokens directly. The pool contains the remaining 544 candidates, **including** the 32 that become anchors. The other **512** candidates are assigned using raw cosine. Merging yields 32 representatives, giving 64 output tokens with the directly retained set. Each anchor stays in its own group. In M2–M4, initial pruning, budgets, Anchor counts, assignments, weighted averaging, position retention and attention calibration use the same rules.

| Arm | Method | Selection rule |
|---|---|---|
| M0 | Full | Keep all 576 tokens |
| M1 | DivPrune | Retain K tokens using DivPrune |
| M2 | RESTORE-Code | Rank by R × D with comparisons against lower representativeness, Rⱼ < Rᵢ |
| M3 | RESTORE-Paper | Rank by R × D with Equation (6)'s direction, Rⱼ > Rᵢ |
| M4 | RESTORE-Coverage | Greedily add anchors with the largest gain in mean row-wise softmax coverage |

![RESTORE comparison masks and the Coverage rule](figures/refined/en/02_selectors.png)

The M2 direction follows the pinned public code. M3 is this study's implementation of the paper direction, with an explicit D = 1 for empty comparison rows. The authors' original run code and intent were not verified. [Equations, ties and edge cases](docs/METHOD.md) · [Official RESTORE commit](https://github.com/cvlab-yonsei/RESTORE/tree/38b952518ca5aa8f2e6e3770796cff8c7d32258e)

## Experimental setup and main results

**679 images · 1,074 questions · 9,666 conditions.** The fixed cohort comprised a COCO-based POPE-style subset (79 images / 474 questions), GQA (300 / 300), and TextVQA (300 / 300). The study used TinyLLaVA 1.4B, FP16 inference, FP32 Anchor scores, batch size 1, seed 42 and GTX 1660 SUPER 6GB. [Settings and checkpoint pin](configs/experiment.json)

**Bold numbers** indicate the best compressed method within each token budget. The same 576-token Full baseline is included as a reference in both tables; it was not run twice.

### K = 64 (token reduction 88.89%)

| Method | K | POPE-style F1 (%) | GQA Acc. (%) | TextVQA Acc. (%) | Avg. relative to Full (%) |
|---|---:|---:|---:|---:|---:|
| M0 Full | 576 | 75.20 | 66.67 | 43.73 | 100.00 |
| M1 DivPrune | 64 | **70.96** | 58.00 | 31.50 | 84.46 |
| M2 RESTORE-Code | 64 | 69.93 | 64.33 | 33.30 | 88.54 |
| M3 RESTORE-Paper | 64 | 69.62 | 62.00 | 33.73 | 87.57 |
| **M4 RESTORE-Coverage** | 64 | 70.12 | **66.00** | **38.83** | **93.68** |

### K = 128 (token reduction 77.78%)

| Method | K | POPE-style F1 (%) | GQA Acc. (%) | TextVQA Acc. (%) | Avg. relative to Full (%) |
|---|---:|---:|---:|---:|---:|
| M0 Full | 576 | 75.20 | 66.67 | 43.73 | 100.00 |
| M1 DivPrune | 128 | 70.89 | 62.33 | 33.63 | 88.22 |
| M2 RESTORE-Code | 128 | 70.76 | 64.00 | 36.27 | 91.01 |
| M3 RESTORE-Paper | 128 | 70.66 | **66.33** | 37.33 | 92.94 |
| **M4 RESTORE-Coverage** | 128 | **71.30** | 66.00 | **40.77** | **95.68** |

![Absolute benchmark scores](figures/refined/en/04_benchmarks.png)

[Scores with intervals](results/scores.csv) · [Statistics and POPE diagnostic](docs/RESULTS.md)

## Statistical and feature analysis

The study uses 10,000 paired image bootstrap draws and a two-sided paired permutation test. Holm correction was applied separately to four primary and 12 secondary comparisons. Of the secondary comparisons, only **K64 TextVQA M4 vs M2** was significant after correction (+5.53 pp). On the POPE-style subset, Coverage had high recall and a much lower specificity than Full. Positive-response bias makes F1 alone insufficient for interpreting hallucination suppression. [Paired tests, CIs and POPE breakdown](docs/RESULTS.md)

![Mean cosine reconstruction error](figures/refined/en/05_mean_error.png)

Mean reconstruction error decreased on all 679 images in all four contrasts, but rare-feature errors did not uniformly improve. Relative to RESTORE-Paper, rare-feature error increased on 514/679 images (75.7%) at K64 and 525/679 images (77.3%) at K128. Actual-size Weighted Hausdorff distance increased. The direction reversed when the same representatives were evaluated with every group size fixed to 1 or 576/K. The largest absolute Spearman correlation between changes in mean reconstruction error and answer score across the four **pooled 679-image** comparisons was **0.042**. [Tail errors, rare features, correlations and size weighting](docs/RESULTS.md)

## Inference efficiency and limitations

Independent median end-to-end (E2E) latency was **5,127 ms** for Full. The matched-budget comparison is:

| Method | K64 E2E (ms) | K128 E2E (ms) |
|---|---:|---:|
| RESTORE-Code | 2,059 | 2,541 |
| RESTORE-Paper | 2,041 | 2,539 |
| RESTORE-Coverage | 2,059 | 2,548 |

Coverage's anchor selection took longer, but the measured E2E differences between merging variants were small while Coverage achieved higher average relative scores. The Full-relative 2.49× and 2.01× speedups measure the entire token reduction path. The small timing probe does not establish statistical equivalence of latency.

The evidence covers one checkpoint and a fixed cohort, including a local COCO-based POPE-style subset. The study did not directly reproduce RESTORE's original model runs, establish the causal role of rare features, isolate SDPA's internal calibration overhead, or verify cross-model and video/VLA generalization. [Efficiency and limitations](docs/RESULTS.md)

## Conclusion

Replacing the anchor selector in a common RESTORE-style merging pipeline produced evidence of reduced mean reconstruction error and improved average Full-relative performance. The improvements were not universal across benchmarks or feature-preservation metrics. Rare-feature reconstruction and actual-size Weighted Hausdorff distance revealed important trade-offs. [Hypothesis verdicts and conclusion (KO)](docs/RESULTS.md#연구-결론-및-가설-검증)

## Reproduction

~~~bash
python -B -m scripts.quick_start
python -B -m unittest discover -s tests -v
python -B -m scripts.verify_results
~~~

Quick Start uses synthetic CPU data and requires no model or dataset. The published aggregate tables reproduce score arithmetic, observed deltas and Holm adjustments. The full bootstrap and permutation trace requires separately authorized paired blocks. Independent end-to-end GPU reproduction remains unverified. [Reproduction levels and general aggregation](docs/REPRODUCE.md)

## References and acknowledgments

[RESTORE paper](https://arxiv.org/abs/2606.01711v2) · [Pinned RESTORE code](https://github.com/cvlab-yonsei/RESTORE/tree/38b952518ca5aa8f2e6e3770796cff8c7d32258e) · [MMTok paper](https://arxiv.org/abs/2508.18264v2) · [Pinned MMTok code](https://github.com/Ironieser/MMTok/tree/8e2686836ed5bbe05d064f1d1c20e50c73c70b94) · [License and attribution](THIRD_PARTY_NOTICES.md)
