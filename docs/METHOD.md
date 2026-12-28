# Method and fidelity

The comparison starts with 576 FP16 Post-projector features (24×24 grid, CLS removed). At each K, an external DivPrune run produces K/2 directly retained IDs. The complement U is ordered by original ID. Normalize the U features in FP32, form cosine C, and use R_i=sum_j C_ij.

| Arm | Anchor score or objective |
|---|---|
| M2 | R_i × (1 − maximum). Compare R_j < R_i as implemented by density.unsqueeze(1) < density.unsqueeze(2). Masked entries use −1, and a maximum equal to −1 is replaced by 0. |
| M3 | R_i × (1 − maximum) with R_j > R_i, masked cells −∞, and a maximum of 0 for empty rows as adopted in this study. A valid −1 is kept. |
| M4 | Q=softmax(C/0.2, dim=1). Start with b_i=0, add the candidate j with maximum mean_i max(0,Q_ij−b_i), and update row maxima. Repeat K/2 times. |

M2 and M3 use top-k and then ascending candidate IDs for assignment. All three variants use raw cosine for assignment and each anchor stays in its own group. Group means accumulate in FP32 and return to the input dtype. Source memberships, sizes and positions follow first-source and lower-median position ordering. Sizes sum to 576. The CLI returns the reduction before language-model generation.

The archived generator used causal additive SDPA bias. Prefill adds log(size) and log(2−mean_m cos(distance × inv_freq_m)). Decode adds log(size). Layer 0 uses uniform visual size 576/K, later layers use actual group sizes, and text uses size 1. RoPE inverse frequencies come from TinyLLaVA's head dimension 64 and theta 10000. The physical KV cache uses the compressed sequence while the median visual and original text positions govern logical RoPE. Common FP32 anchor scores and FP32 bias construction are choices in this adaptation.

[RESTORE Eq. 5–8](https://arxiv.org/html/2606.01711v2#S3.SS3) · [Pinned source](https://github.com/cvlab-yonsei/RESTORE/blob/38b952518ca5aa8f2e6e3770796cff8c7d32258e/tokenreduction/tore/merge.py#L106) · [MMTok](https://arxiv.org/abs/2508.18264v2)
