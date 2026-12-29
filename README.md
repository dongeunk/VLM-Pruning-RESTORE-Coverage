# RESTORE 기반 Visual Token Merging — Coverage Anchor Selection 연구

[English](README_EN.md) · [방법](docs/METHOD.md) · [분석 결과](docs/RESULTS.md) · [재현 안내](docs/REPRODUCE.md)

Coverage 기반 Anchor Token 선택이 Token Merging 과정의 정보 손실을 줄이고 실제 VLM 추론 성능을 개선하는지 검증한 개인 연구다. **TinyLLaVA 1.4B**에 RESTORE를 이식하고, 공통 병합 경로에서 Anchor 선택 기준의 효과를 비교했다.

## 핵심 결과

| 토큰 예산 (K) | RESTORE-Code 성능 | RESTORE-Paper 성능 | **Coverage 성능** | **RESTORE 대비 (Code / Paper)** |
|---:|---:|---:|---:|---:|
| 64 | 88.54% | 87.57% | **93.68%** | **+5.14%p / +6.11%p** |
| 128 | 91.01% | 92.94% | **95.68%** | **+4.67%p / +2.73%p** |

- **추론 성능.** 주 비교 4개 중 3개가 Holm 보정 후 유의했다. K128의 RESTORE-Paper 대비 보정 p는 0.05299였다.
- **특징 보존.** 네 비교에서 평균 재구성 오차가 **24.2~28.0%** 줄었다. **각 비교의 679장 전체**에서 오차가 감소했다.
- **상충 관계.** 실제 그룹 크기를 사용한 Weighted Hausdorff Distance는 **2.08~8.61%** 증가했다. RESTORE-Paper 대비 희소 특징의 평균 재구성 오차도 K64에서 **10.21%**, K128에서 **27.73%** 증가했다. 이미지별 오차 변화와 응답 점수 변화의 상관은 약했다.

93.68%와 95.68%는 각 벤치마크 점수의 Full 대비 비율을 평균한 값이다. 비교 차이는 이 평균의 차이를 %p로 표시했다.

![예산별 Full 대비 평균 상대 성능](figures/refined/ko/03_relative.png)

## 연구 동기

RESTORE의 **Representativeness × Discriminativeness**는 각 후보 Token에 점수를 매긴다. Representativeness(대표성)는 전체 후보와의 Cosine Similarity를 더하고, Discriminativeness(구별성)는 비교 대상 중 유사한 이웃이 가까울수록 낮아진다. MMTok의 **Coverage**는 선택한 Anchor 집합이 후보 전체를 얼마나 대표하는지 평가한다. 이전 Visual Token Pruning 연구의 Vision–Vision Coverage를 Token Merging에 적용해 정보 손실 감소와 실제 과제 성능 개선을 각각 검증했다. [이전 개인 연구](https://github.com/dongeunk/VLM-Pruning-Sensitivity-Coverage) · [MMTok](https://arxiv.org/abs/2508.18264v2)

## 방법

![K64 시각 토큰 병합 과정](figures/refined/ko/01_pipeline.png)

K64에서는 576개 중 32개를 DivPrune으로 직접 보존한다. 나머지 544개가 후보 집합이며 **선택되는 Anchor 32개도 여기에 포함된다.** 나머지 **512개**는 Raw Cosine Similarity를 기준으로 Anchor에 배정(Assignment)된다. Weighted Average로 병합하면 직접 보존 Token 32개와 병합 Token 32개가 남는다. Anchor는 자기 그룹에 속한다. M2~M4에서 초기 Pruning, Token 예산 배분, Anchor 개수, Assignment, Weighted Average, Position Retention, Attention Calibration의 규칙을 공유한다.

| 조건 | 방법 | 선택 규칙 |
|---|---|---|
| M0 | Full | 전체 576개 유지 |
| M1 | DivPrune | DivPrune으로 K개 보존 |
| M2 | RESTORE-Code | Rⱼ < Rᵢ인 후보와 비교한 R × D |
| M3 | RESTORE-Paper | 논문 식 (6)의 Rⱼ > Rᵢ 방향으로 비교한 R × D |
| M4 | RESTORE-Coverage | 행별 softmax의 평균 Coverage 한계 이득이 가장 큰 Anchor 추가 |

![RESTORE 비교 마스크와 Coverage 선택](figures/refined/ko/02_selectors.png)

M2는 고정 공개 코드의 방향을 따랐다. M3는 논문 방향을 적용한 별도 구현이며, 빈 비교 집합은 D=1로 정했다. 저자의 의도와 실제 논문 실행에 사용된 코드는 확인하지 못했다. [수식·동률·예외 처리](docs/METHOD.md) · [공식 RESTORE Commit](https://github.com/cvlab-yonsei/RESTORE/tree/38b952518ca5aa8f2e6e3770796cff8c7d32258e)

## 실험 설정과 성능

**679장 · 1,074문항 · 9,666조건.** COCO 기반 POPE-style 부분집합(79장 / 474문항), GQA(300 / 300), TextVQA(300 / 300)를 사용했다. TinyLLaVA 1.4B, FP16 추론, FP32 Anchor 점수, batch 1, seed 42, GTX 1660 SUPER 6GB 조건이다. [체크포인트와 전체 설정](configs/experiment.json)

**굵은 수치**는 각 Token 예산에서 축소 방법(M1~M4) 중 해당 지표의 최고값이다. 두 표에 표시한 Full은 동일한 576개 Token 기준 결과를 반복 표시한 것이며, 추론을 중복 실행한 것이 아니다.

### K = 64 (Token 감소율 88.89%)

| 방법 | K | POPE-style F1 (%) | GQA 정확도 (%) | TextVQA 정확도 (%) | Full 대비 평균 상대 성능 (%) |
|---|---:|---:|---:|---:|---:|
| M0 Full | 576 | 75.20 | 66.67 | 43.73 | 100.00 |
| M1 DivPrune | 64 | **70.96** | 58.00 | 31.50 | 84.46 |
| M2 RESTORE-Code | 64 | 69.93 | 64.33 | 33.30 | 88.54 |
| M3 RESTORE-Paper | 64 | 69.62 | 62.00 | 33.73 | 87.57 |
| **M4 RESTORE-Coverage** | 64 | 70.12 | **66.00** | **38.83** | **93.68** |

### K = 128 (Token 감소율 77.78%)

| 방법 | K | POPE-style F1 (%) | GQA 정확도 (%) | TextVQA 정확도 (%) | Full 대비 평균 상대 성능 (%) |
|---|---:|---:|---:|---:|---:|
| M0 Full | 576 | 75.20 | 66.67 | 43.73 | 100.00 |
| M1 DivPrune | 128 | 70.89 | 62.33 | 33.63 | 88.22 |
| M2 RESTORE-Code | 128 | 70.76 | 64.00 | 36.27 | 91.01 |
| M3 RESTORE-Paper | 128 | 70.66 | **66.33** | 37.33 | 92.94 |
| **M4 RESTORE-Coverage** | 128 | **71.30** | 66.00 | **40.77** | **95.68** |

![벤치마크별 절대 점수](figures/refined/ko/04_benchmarks.png)

[점수와 신뢰구간](results/scores.csv) · [통계와 POPE 세부 분석](docs/RESULTS.md)

## 통계 및 특징 보존

이미지 단위 Paired Bootstrap 10,000회와 양측 Paired Permutation Test를 사용했다. Holm 보정은 주 비교 4개와 보조 비교 12개에 각각 적용했다. 보조 비교 중 유의한 것은 **K64 TextVQA의 M4−M2**(+5.53%p)였다. POPE-style에서는 Coverage의 Recall이 높았지만 Specificity가 Full보다 낮았다. Yes에 치우친 응답을 고려하면 F1 하나로 환각 억제를 해석하기 어렵다. [신뢰구간과 p값, POPE 세부 지표](docs/RESULTS.md)

![평균 cosine 재구성 오차](figures/refined/ko/05_mean_error.png)

평균 재구성 오차는 네 비교 모두 679장 전체에서 감소했지만 희소 특징의 오차는 동일하게 개선되지 않았다. 특히 RESTORE-Paper 대비 오차가 증가한 이미지는 K64에서 514/679장(75.7%), K128에서 525/679장(77.3%)이었다. 실제 그룹 크기를 사용한 Weighted Hausdorff Distance는 증가했고, 같은 병합 특징의 그룹 크기를 1이나 576/K로 고정하면 방향이 반전됐다. 네 비교에서 **679장 통합 분석**의 평균 재구성 오차 변화와 응답 점수 변화 간 Spearman 절댓값은 최대 **0.042**였다. [꼬리 오차, 희소 특징, 상관 및 분모 진단](docs/RESULTS.md)

## 추론 효율과 한계

독립 요청 End-to-End (E2E) 지연시간의 중앙값은 Full **5,127 ms**였다. 동일 예산의 RESTORE와 Coverage를 비교하면 다음과 같다.

| 방법 | K64 E2E (ms) | K128 E2E (ms) |
|---|---:|---:|
| RESTORE-Code | 2,059 | 2,541 |
| RESTORE-Paper | 2,041 | 2,539 |
| RESTORE-Coverage | 2,059 | 2,548 |

Coverage의 Anchor 선택 자체는 기존 선택 방식보다 오래 걸렸지만, 제한된 측정 표본에서 E2E 지연시간 차이는 작았으며 평균 상대 성능은 더 높았다. Full 대비 2.49배(K64), 2.01배(K128)의 속도 향상은 전체 Token 축소 경로의 효과다. 소규모 지연시간 측정이므로 속도의 통계적 동등성을 입증한 결과는 아니다.

결과는 단일 체크포인트와 고정 평가 표본에 한정된다. COCO 기반 POPE-style은 공식 전체 데이터셋과 범위가 다르다. RESTORE 저자의 원래 모델 실행, 희소 특징의 인과적 중요도, SDPA 내부 보정 비용, 다른 모델·Video·VLA로의 일반화는 확인하지 못했다. [효율과 한계](docs/RESULTS.md)

## 연구 결론

동일한 RESTORE 병합 경로에서 Anchor 선택을 Coverage로 변경하면 평균 재구성 오차와 평균 상대 성능이 개선되는 근거를 확보할 수 있었다. 그러나 모든 벤치마크 및 모든 정보 보존 지표가 개선된 것은 아니다. 희소 특징 손실과 실제 그룹 크기를 사용하는 Weighted Hausdorff Distance의 증가는 주요 Trade-off다. [가설별 판정 및 연구 결론](docs/RESULTS.md#연구-결론-및-가설-검증)

## 재현

~~~bash
python -B -m scripts.quick_start
python -B -m unittest discover -s tests -v
python -B -m scripts.verify_results
~~~

Quick Start는 합성 특징만 사용하는 CPU 예제다. 공개 집계 CSV에서 성능·차이·Holm 보정을 검산할 수 있다. 전체 Paired Bootstrap·Permutation Test를 재현하려면 권한을 확보한 이미지별 대응 자료를 별도로 준비해야 한다. 별도 환경의 전체 GPU 재현은 미검증이다. [재현 범위와 일반 집계](docs/REPRODUCE.md)

## 참고 및 출처

[RESTORE 논문](https://arxiv.org/abs/2606.01711v2) · [고정 RESTORE 코드](https://github.com/cvlab-yonsei/RESTORE/tree/38b952518ca5aa8f2e6e3770796cff8c7d32258e) · [MMTok 논문](https://arxiv.org/abs/2508.18264v2) · [고정 MMTok 코드](https://github.com/Ironieser/MMTok/tree/8e2686836ed5bbe05d064f1d1c20e50c73c70b94) · [라이선스 및 고지](THIRD_PARTY_NOTICES.md)
