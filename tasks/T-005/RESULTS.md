# T-005 · VoxelMIP 방향·Flow 대조 검토 기록

2026-12-18 09:32 KST · [지시서와 출처](TASK.md) · [실험 인덱스](../../management/EXPERIMENTS.md)

기본 실험 완료 보고와 후속 프로세스 상태를 분리했다. 160번 C4, 47번 C5. VoxelMIP/runs/{c4_261217_v1,c5_261217_v1}/flow/full/best_combined.pt, verified.json 및 study/REPORT.md, status.json, round-*/decision.json이 문서상 근거 위치다. 12/18 읽기 전용 조회로 기본·후속 기록을 대조했다. 학습 3,419 / val 428, test 제외. 96³, 기본 val seed 2026, 추가 3026·4026. 기존 자동 실험 문서의 종료 시한은 2026-12-21 07:00 KST. 가중치 채택은 서버 자동 절차의 판정이며 총괄 검증과 구분한다.

**공통 기록**　장비와 실행 범위는 [업무 지시서](TASK.md)에 기록했다. [GPU 정보](../../management/MACHINES.md) 참조. 데이터 관련 실험은 별도 표기가 없으면 split_v1(학습 3,419 / 검증 428 / 시험 428)을 참조하며 실제 사용 범위는 아래 기록을 따른다. 과거 실행 Git SHA·작업 트리·시작/종료 KST와 미기재 설정·시드·경로는 UNKNOWN이다. 등록 기준 SHA로 대체하지 않는다.

## T-005-E001

**A 직접 회귀** · Preliminary

160번 a_e200, 마지막 200회차. GARF 회전 일치 val full 222건 상악 중앙값 28.73 mm. 평가점 차이로 근사 비교.

## T-005-E002

**B 키포인트 SVD** · Preliminary

160번 b32_e200, 마지막 200회차. 같은 222건 30.27 mm. A/B 모두 큰 방향 오류.

## T-005-E003

**A/B PCA 보정** · Preliminary

160번 val 428 × 3 자세, 평균 하악 표면 오차 A 27.34 → 12.88, B 27.50 → 12.52 mm. 상악 RMSE와 구분한다.

## T-005-E004

**C4 Flow** · Preliminary

160번, 200회 중 195, 20단계. val 하악 고정/양악 독립 상악 평균 7.00/35.97 mm. 배치 4의 쌍당 138 ms.

## T-005-E005

**C5 사전학습 + Flow** · Preliminary

47번, 접촉·방향 100회 후 Flow 200회 중 180, 20단계. 같은 조건 5.51/26.11 mm, 고정 C4 대비 −1.49 mm. 배치 4의 쌍당 101 ms. GPU와 사전학습량이 다르다.

## T-005-E006

**C4/C5 혼합 증강** · Preliminary

40회 대조, 50% 독립 증강. 고정 3자세 평균 변화 C4 +0.84, C5 +0.47 mm. 독립 seed 2026에서 C4 35.18 → 22.99, C5 25.42 → 13.61 mm. 고정용 채택 보류.

## T-005-E007

**기준 좌표계 대조** · Preliminary

하악 기준을 x축 90° 회전하면 고정 대비 평균 RMSE C4 7.00 → 37.06, C5 5.51 → 28.79 mm. 여러 연산이 함께 바뀐다.

## T-005-E008

**C5 normalize_v1** · Preliminary

기본 C5 val 428 × 3. 독립 입력 무작위 시작 26.401 → 양악 정규화와 항등 시작 5.559 mm. 회전 90° 초과 2.9%. 고정 원입력은 무작위 5.628 → 항등 4.375 mm. 후속 가중치의 다른 입력 조건은 E012 참조.

### 12월 18일 원격 확인

flow/meta.json의 C4/C5 기록 SHA는 각각 f7947355c5f9d7602139b44736c9ba61d4a4c825, cf505039b6b0ca901570c35a123e461115402229이다. 학습 seed 2026, batch 4, lr 1e-4. 각 study/round-*/config.json의 후속 실험은 batch 4, 40회, torch 2.14.1+cu126, CUDA 12.6이다. E014 외 후속 기록 SHA는 cf505039b6b0ca901570c35a123e461115402229다. Git 기록만으로 실행 코드 전체를 확정할 수 없다. E006 양쪽 seed 7900, decision.json에서 미채택 확인. 아래 시간은 12/18 KST, Δ는 3개 자세 평균의 대조군 대비 변화다.

## T-005-E009

**C5 이동 손실** · Preliminary

47번 round-02-translation, 01:56~04:37, seed 7901, 이동 MSE 가중치 1 → 3. Δ −0.118 mm [−0.135, −0.100], 기존 모델 대비 −0.289 mm. 자동 채택.

## T-005-E010

**C5 표면점 손실** · Preliminary

47번 round-03-endpoint, 05:13~07:53, seed 7902, E009에서 상악 표면점 손실 추가. Δ −0.194 mm [−0.226, −0.163], 기존 모델 대비 −0.209 mm. 자동 채택. REPORT.md 기본 검증 평균 5.139 mm, 독립 24.670 mm. study/round-03-endpoint/candidate/full/final.pt, SHA-256 9c50f3b00bb121dbd36ceccd6fd4a490c9cf3375b274c6953ab2cfdfc6a97f62.

## T-005-E011

**C4 큰 회전 증강** · Preliminary

160번 round-02-large, 04:28~09:00, seed 7901. Δ +0.090 mm [−0.030, 0.211]. 개선 미확정으로 기본 모델 유지.

## T-005-E012

**C5 공통 자세 대조** · Preliminary

47번 matched_v1/9c50f3b00bb1/summary.json, 07:57 갱신. E010 가중치로 full val 428건, 항등 시작. 원입력 → 정규화 평균 25.412 → 5.500 mm, 중앙값 25.186 → 3.194 mm, 회전 90° 초과 149 → 14건. split 해시는 로컬 v1과 일치했다. 같은 결과의 중복 실행을 피한다.

## T-005-E013

**C5 회전 손실** · Unverified

47번 round-04-rotation, 07:59:41 시작, seed 7903. E010 가중치에서 회전 끝점의 측지 거리 손실을 추가한다. 대조군 40회 완료. 후보 진행은 STATUS.md 참조.

## T-005-E014

**C4 회전 손실** · Unverified

160번 round-03-rotation, 09:03:36 시작, seed 7902. 기본 C4에서 같은 가설 대조. 기록 SHA d1aa08ec457e0cfee939ba9104d99bdc4cac91f5. 종료·판정 미확인.

## 다음 검토

두 rotation 라운드의 decision.json과 실패율을 확인한다. 후속 채택에는 세 자세 seed 모두 개선, 대조군·기존 모델 각각에 대한 사례별 paired bootstrap 95% 상한 < 0 및 followup의 실패율·p95 제한 충족이 필요하다.
