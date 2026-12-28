# 시각 토큰 병합의 정보 보존을 위한 Coverage 기반 Anchor Token 선택 연구

이전 ZOO-Prune × Coverage 연구의 Vision–Vision 선택 기준을 TinyLLaVA의 RESTORE 방식 토큰 병합에 적용했다. 직접 보존, 후보 집합, cosine 배정, 그룹 평균, lower median 위치와 Attention Calibration의 규칙을 공유한다.

- **M0** Full 576개와 **M1** DivPrune-only K개를 비교한다.
- **M2 RESTORE-Code**는 고정 공개 Commit의 Rⱼ<Rᵢ 방향을 적용한다.
- **M3 RESTORE-Paper**는 논문 Eq. (6)의 Rⱼ>Rᵢ를 적용하고 빈 행에서 Dᵢ=1로 둔 별도 구현이다.
- **M4 RESTORE-Coverage**는 후보 cosine 행별 softmax(τ=0.2)의 평균 커버리지 한계 이득이 가장 큰 열을 순차 선택한다. [전체 알고리즘](docs/METHOD.md)

![실험 구조](figures/01_pipeline.png)

## 실험 결과

고정 표본은 COCO 기반 POPE 방식 79장·474문항, GQA 300장·300문항, TextVQA 300장·300문항이다. Full을 포함해 9,666조건을 새로 실행했다. 점수는 %다.

| 방법·예산 | POPE F1 | GQA Acc. | TextVQA Acc. | Full 대비 평균 |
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

Coverage의 평균 상대 성능 차이는 K64에서 M2 대비 +5.14%p 및 M3 대비 +6.11%p, K128에서 +4.67%p 및 +2.73%p였다. Holm 보정 후 네 주 비교 중 세 개가 유의했다. K128의 M3 대비 보정 p=0.05299였다. [통계표](results/paired_tests.csv)

실제 배정 Mean Reconstruction Error는 네 비교에서 679장 모두 작아졌고 평균 24.2~28.0% 감소했다. P95와 병합 그룹 Gini도 평균에서 감소했다. 크기 가중 Hausdorff는 증가했고 일부 희소 특징 오차도 커졌다. 이미지별 오차 변화와 점수 변화의 상관은 약했다.

## 실행 및 한계

실험 환경은 TinyLLaVA 1.4B, GTX 1660 SUPER 6GB, Python 3.11.15, PyTorch 2.13.0+cu126, Transformers 5.15.1, seed 42, FP16, batch 1이었다.

~~~bash
python -B -m unittest discover -s tests -v
python -B -m scripts.verify_results
~~~

공개 집계값으로 성능표, 80개 차이와 Holm 보정은 다시 계산할 수 있다. 이미지 단위 CI와 원 p값은 비공개 블록으로 로컬에서 검산했다. 별도 환경의 전체 GPU 재현은 미검증이다. [결과 상세](docs/RESULTS.md)

전체 GPU 생성에는 별도 접근권한이 있는 체크포인트와 정확한 질문·이미지 표본, 평가기, 로컬 실행기가 필요하다. 결과는 한 체크포인트와 고정 표본에 한정된다. COCO 기반 POPE 부분집합은 공식 전체와 다르다. 희소 특징의 과제 중요도, 다른 모델·Video·VLA로의 일반화와 SDPA 내부의 보정 순증 비용은 확인하지 못했다. [재현 범위](docs/REPRODUCE.md) · [제3자 고지](THIRD_PARTY_NOTICES.md)

[RESTORE 논문](https://arxiv.org/abs/2606.01711v2) · [고정 공식 코드](https://github.com/cvlab-yonsei/RESTORE/tree/38b952518ca5aa8f2e6e3770796cff8c7d32258e) · [MMTok 논문](https://arxiv.org/abs/2508.18264v2) · [이전 개인 연구](https://github.com/dongeunk/VLM-Pruning-Sensitivity-Coverage)
