# 재현 안내

[연구 개요](../README.md) · [연구 방법](METHOD.md) · [실험 결과](RESULTS.md)

Python 3.11과 사용 환경에 맞는 PyTorch 빌드 및 [requirements.txt](../requirements.txt)의 의존성을 사용한다. 아래 명령은 저장소 최상위 경로에서 실행한다. 새로운 환경에서의 의존성 설치 및 다른 운영체제에서의 실행은 아직 검증하지 않았다.

## 1. Anchor Token 선택 및 Feature Merging

~~~bash
python -B -m scripts.quick_start
python -B -m scripts.quick_start --budget 128
python -B -m unittest discover -s tests -v
~~~

Quick Start는 재현 가능한 합성 CPU Feature와 직접 보존 ID를 테스트 입력으로 사용한다. M2, M3, M4에서 그룹 Size의 총합이 576이고 최종 Token 수가 K인지 확인한다. 실제 벤치마크 점수를 생성하는 예제는 아니다.

직접 추출한 Feature를 사용하려면 원본 Token 순서대로 구성한 576×D 크기의 FP16 또는 FP32 Projector Feature 배열과 서로 다른 ID K/2개를 포함한 int64 배열을 준비한다. DivPrune 구현은 별도로 확보해야 한다.

~~~bash
python -B -m scripts.merge_features --features post.npy --retained retained.npy --method M4 --budget 64 --output merged.npz
~~~

출력 파일에는 병합 Feature, 그룹별 원본 Token 구성, Size, 원본 ID, 위치, 직접 보존 ID 및 Anchor가 포함된다. PyTorch 빌드가 CUDA를 지원한다면 `--device cuda` 옵션을 추가할 수 있다.

## 2. 성능 및 통계 결과 검증

~~~bash
python -B -m scripts.verify_results
~~~

공개 검증 명령은 공개 집계 값과 기존 원 p값을 이용하여 성능표 9개 행, 80개의 차이 및 사전 지정된 16개 검정의 Holm 보정을 다시 계산한다. 기존 Bootstrap 표본이나 Permutation Test의 원 p값을 새로 생성하지는 않는다. 이를 위해서는 공개하지 않은 이미지별 대응 자료가 필요하며, 해당 자료의 재배포 권한은 확인되지 않았다. 기존 로컬 환경에서 해당 자료를 사용한 독립 재계산 결과는 보고된 모든 신뢰구간 및 p값과 일치했다.

### 기존 연구 결과 재현 검증

~~~bash
python -B -m scripts.aggregate --blocks authorized-study-blocks.csv --output reproduced
~~~

기본값은 study 모드다. 기존 벤치마크의 표본 수와 순서를 요구하고, results/ 또는 `--reference`에 지정한 기준 결과와 비교한다. 전체 성능 및 대응 비교값을 검증하며 해당 비교에 개별 95% 신뢰구간, 원 p값, Holm 보정 p값이 존재하면 함께 확인한다.

### 새로운 평가 표본의 일반 집계

~~~bash
python -B -m scripts.aggregate --mode general --blocks my-paired-blocks.csv --output my-aggregate
~~~

general 모드는 각 벤치마크의 고유 이미지 수를 자동으로 파악하고 기존 공개 결과와의 일치 검사를 생략한다. 기존 9개 실험 조건, 평가 지표, Full 대비 상대 성능 계산, 대응 비교, 10,000회 반복, seed 42와 Holm 보정 그룹은 그대로 유지한다. 출력은 scores-recomputed.csv 및 tests-recomputed.csv다. 이 모드에서 사용하는 비교 그룹은 기존 연구에서 정의한 것이다. 새 평가 표본에 대해 사전 등록하지 않았다면 탐색적 분석으로 해석해야 한다.

두 모드는 dataset, ordinal, arm, n, score, tp, fp, fn, tn 열을 요구한다. dataset 값은 POPE, GQA, TextVQA 중 하나다. 각 벤치마크 이미지에는 M0, M1-64~M4-64, M1-128~M4-128의 각 조건에 정확히 한 행이 존재해야 한다. ordinal은 음이 아닌 정수이며, 모든 조건에서 같은 이미지를 가리켜야 한다. general 모드는 ordinal의 중간 값이 비어 있는 경우도 허용하고 숫자 순으로 정렬한다. 스크립트는 누락 및 중복된 대응 블록, 이미지별 문항 수나 POPE 정답 라벨 수의 불일치를 검출할 수 있다. 조건 간 이미지 ID의 실제 대응은 입력 자료를 준비하는 사용자가 보장해야 한다. POPE는 정수 혼동행렬 집계 값을 사용하고, GQA와 TextVQA는 범위가 제한된 점수의 합과 양의 문항 수를 사용한다. Full 대비 상대 성능의 분모를 정의할 수 없는 경우 오류가 발생한다.

## 3. End-to-End GPU 추론

별도 환경에서의 End-to-End GPU 재현은 아직 검증하지 않았다. 기존 TinyLLaVA 본실험을 재현하려면 동일한 평가 표본(커스텀 COCO 기반 POPE-style 부분집합 포함), [configs/experiment.json](../configs/experiment.json)에 고정된 모델 및 Processor/Tokenizer, 별도로 사용 권한을 확보한 평가기, 외부 DivPrune 구현 및 로컬 Generation Runner가 필요하다. 이미지, 개별 예제 ID가 포함된 Manifest, 원본 응답, GPU 추론 원장 및 체크포인트는 공개하지 않는다. 사례 분석에 사용한 이미지도 로컬에 보관한다.
