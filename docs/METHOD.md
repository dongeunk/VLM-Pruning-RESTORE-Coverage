# 연구 방법 및 RESTORE 구현 일치성

[연구 개요](../README.md) · [실험 결과](RESULTS.md) · [재현 안내](REPRODUCE.md)

본 연구에서는 RESTORE를 TinyLLaVA 1.4B의 단일 체크포인트에 이식했다. M0는 576개의 Post-projector Feature를 모두 유지하며, M1은 DivPrune으로 K개를 보존한다. 세 가지 Merging 방식은 동일한 DivPrune 절차로 먼저 K/2개를 직접 보존한다. 원래 Grid 순서를 유지한 나머지 집합 U에는 선택될 Anchor와 비선택 Token이 모두 포함된다. 본실험에서 Token 예산 배분, Anchor 개수, Assignment, Merging, 위치 보존, Attention Calibration 및 추론 설정은 동일하게 유지했다.

![K64 Token 예산 배분](../figures/refined/ko/01_pipeline.png)

K64에서는 원본 576개 중 32개를 직접 보존하고, U의 544개 중 32개를 Anchor로 선택한다. 나머지 512개를 Anchor에 배정해 병합 그룹의 대표 Token 32개를 생성한다. K128에서는 64개를 직접 보존하고, U의 512개 중 64개 Anchor가 자신과 나머지 448개 후보를 대표한다.

## Anchor Token 선택 기준

xᵢ를 FP32로 정규화한 후보 Feature, Cᵢⱼ = xᵢᵀxⱼ를 Cosine Similarity라고 하자. Representativeness는 대각 원소를 포함한 Rᵢ = Σⱼ Cᵢⱼ로 계산한다. M2와 M3에서 Discriminativeness는 Dᵢ = 1 − mᵢ이며, 비교 대상의 최대 유사도 mᵢ가 높을수록 낮은 값을 부여한다. 최종 점수는 Rᵢ × Dᵢ다. 두 방식 모두 점수 상위 K/2개를 선택한 뒤 Assignment를 위해 선택된 ID를 정렬한다.

| 조건 | 행 i의 비교 기준 | Mask 및 예외 처리 |
|---|---|---|
| **M2 RESTORE-Code** | **Rⱼ < Rᵢ** | 비교 대상이 아닌 원소를 −1로 채운 뒤 행의 최댓값을 계산한다. 최댓값이 −1이면 0으로 치환한다. 비교 집합이 빈 경우와 유효한 최댓값이 정확히 −1인 경우가 모두 포함된다. |
| **M3 RESTORE-Paper** | **Rⱼ > Rᵢ** | 비교 대상이 아닌 원소를 −∞로 채운다. 비교 집합이 비어 있는 행에만 최댓값을 0으로 설정하여 Dᵢ = 1로 처리한다. 유효한 최댓값 −1은 그대로 유지한다. |
| **M4 RESTORE-Coverage** | Greedy 집합 최적화 | Q = softmax(C/0.2, 행 단위)로 계산하고 bᵢ = 0에서 시작한다. 아직 선택하지 않은 후보 j 중 meanᵢ max(0, Qᵢⱼ − bᵢ)가 가장 큰 후보를 추가한 후 bᵢ를 새로운 행별 최댓값으로 갱신한다. 이를 K/2회 반복한다. |

M2와 M3는 Representativeness가 같은 후보를 모두 비교 대상에서 제외한다. 따라서 모든 R 값이 동일하면 모든 D = 1이 된다. 선택된 ID를 정렬하더라도 Top-k 경계에서 점수가 동일한 후보의 선택 결과가 모든 장치에서 동일하다고 보장할 수는 없다. M4는 한계 이득이 정확히 동일할 때 후보 순서상 첫 번째 argmax를 선택하며, Sensitivity 가중치, 초기 고정 Anchor, 언어 조건은 사용하지 않는다.

공식 공개 코드에서는 `density.unsqueeze(1)`이 각 행 i에 Rⱼ를, `density.unsqueeze(2)`가 각 열 j에 Rᵢ를 Broadcasting한다. 따라서 `<` 비교는 Rⱼ < Rᵢ를 구현한다. 논문 식 (6)은 반대 방향의 엄격한 부등호를 사용한다. M3는 논문 방향을 본 연구의 명시적인 빈 행 처리 규칙과 함께 구현한 방식이다. 논문 저자의 실제 실험 코드 버전과 의도는 확인하지 못했다. [RESTORE 식 (5)~(8)](https://arxiv.org/html/2606.01711v2#S3.SS3) · [공식 고정 코드, 38b952518ca5aa8f2e6e3770796cff8c7d32258e](https://github.com/cvlab-yonsei/RESTORE/blob/38b952518ca5aa8f2e6e3770796cff8c7d32258e/tokenreduction/tore/merge.py#L106) · [MMTok](https://arxiv.org/abs/2508.18264v2)

![RESTORE 비교 Mask와 Coverage](../figures/refined/ko/02_selectors.png)

## 공통 Merging, Position Retention 및 Attention Calibration

M4의 행 단위 Softmax 행렬은 Anchor 선택에만 사용한다. 모든 Merging 방식에서 Assignment는 Raw Cosine Similarity를 사용한다. 각 Anchor는 자신의 그룹에 포함되며 초기 Feature의 크기(Size)는 모두 1이다. Weighted Average는 FP32로 누적한 뒤 입력 dtype으로 변환한다. 출력에는 각 그룹의 원본 Token 구성과 Size가 포함된다. 그룹 위치는 원본 위치의 Lower Median으로 정하고 위치 순서에 따라 출력 Token을 정렬한다. 전체 Size의 합은 576이다.

본실험의 TinyLLaVA 추론에서는 실제 RoPE 차원 64, theta 10000의 역주파수를 사용했다. Prefill에서는 접근 가능한 Token 쌍에 log(size) 및 log(2 − Rotary Distance의 평균 cosine)을 적용하며, Decode에서는 log(size)만 적용한다. Layer 0에서는 시각 Token의 Size를 576/K로 통일하고 이후 Layer에서는 실제 그룹 Size를 사용한다. Text Token의 Size는 1이다. 압축된 물리적 KV Cache 배열에서도 원래의 논리적 위치를 유지한다. 공개 Feature CLI는 Decoder Generation 이전 단계까지만 지원한다. [재현 범위](REPRODUCE.md)
