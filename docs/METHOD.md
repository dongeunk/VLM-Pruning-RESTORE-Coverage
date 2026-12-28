# Method and fidelity

[Research overview](../README.md) · [Results](RESULTS.md) · [Reproduction](REPRODUCE.md)

This study adapts RESTORE to one TinyLLaVA 1.4B checkpoint. M0 keeps all 576 Post-projector features and M1 keeps K using DivPrune. The three merging variants first retain K/2 tokens with the same DivPrune procedure. Their complement U, in original grid order, contains both the selected anchors and the non-anchors. The archived generator keeps the token allocation, number of anchors, assignment, merging, positions, attention calibration and inference settings fixed.

![K64 token accounting](../figures/refined/en/01_pipeline.png)

For K64, the counts are 576 original, 32 directly retained, 544 in U, 32 Anchor and 512 non-Anchor in U. Assignment and merging yield 32 group representatives. For K128, 64 stay directly, U contains 512, and 64 anchors represent themselves and the remaining 448 candidates.

## Anchor rules

Let xᵢ be the FP32-normalized candidate feature, Cᵢⱼ = xᵢᵀxⱼ its cosine similarity, and Rᵢ = Σⱼ Cᵢⱼ its representativeness, including the diagonal. For M2 and M3, Dᵢ = 1 − mᵢ discounts a row whose maximum eligible similarity mᵢ is large. The score is Rᵢ × Dᵢ. Both take the top K/2 scores, then sort the selected IDs for assignment.

| Arm | Comparison for row i | Mask and edge cases |
|---|---|---|
| **M2 RESTORE-Code** | **Rⱼ < Rᵢ** | Fill ineligible cells with −1. Compute the max of that row and replace a max equal to −1 with 0. This includes empty comparison rows and the boundary case of a valid max exactly −1. |
| **M3 RESTORE-Paper** | **Rⱼ > Rᵢ** | Fill ineligible cells with −∞. Independently set the max to 0 only on an empty row, giving Dᵢ = 1. A valid max of −1 stays −1. |
| **M4 RESTORE-Coverage** | Greedy set objective | Use Q = softmax(C/0.2, row-wise). Start bᵢ = 0. Add unselected j maximizing meanᵢ max(0, Qᵢⱼ − bᵢ) and update bᵢ to the new row maximum. Repeat K/2 times. |

For M2 and M3, equal representativeness is ineligible on both sides, so an entirely tied R vector gives D = 1 throughout. Sorting selected IDs does not guarantee the same across-device behavior for a score tie at the top-k cutoff. M4 uses first argmax in candidate order for exact marginal-gain ties, without sensitivity weights, seeded anchors or language conditioning.

In the official public code, `density.unsqueeze(1)` broadcasts Rⱼ over row i and `density.unsqueeze(2)` broadcasts Rᵢ over column j. The `<` expression therefore implements Rⱼ < Rᵢ. Equation (6) gives the opposite strict direction. M3 replicates that direction with this study's explicit empty-row policy. The authors' original experimental code version and intent remain unverified. [RESTORE Eq. 5–8](https://arxiv.org/html/2606.01711v2#S3.SS3) · [Pinned official source, 38b952518ca5aa8f2e6e3770796cff8c7d32258e](https://github.com/cvlab-yonsei/RESTORE/blob/38b952518ca5aa8f2e6e3770796cff8c7d32258e/tokenreduction/tore/merge.py#L106) · [MMTok](https://arxiv.org/abs/2508.18264v2)

![Comparison masks and Coverage](../figures/refined/en/02_selectors.png)

## Shared merging, positions and calibration

The row-softmax matrix in M4 is used to choose anchors. Assignment uses raw cosine for every merging arm. Each anchor stays in its own group, and all initial feature sizes are 1. Weighted averaging accumulates in FP32 and returns to the input dtype. The output includes each source membership and size. Groups use the lower-median original position and output order follows those positions. Sizes sum to 576.

The archived TinyLLaVA inference uses the actual RoPE dimension 64 and inverse frequencies at theta 10000. In prefill, visible pairs receive log(size) and log(2 − mean cosine of rotary distance); decode uses log(size). Layer zero uses uniform visual size 576/K, later layers use actual group sizes, and text uses size 1. The compressed physical KV layout retains original logical positions. The public feature CLI stops before decoder generation. [Reproduction scope](REPRODUCE.md)
