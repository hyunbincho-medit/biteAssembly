# T-020 · 데이터 품질 검증 결과

## T-020-E001

2026-12-21 12:14 KST Host CPU · main 693c6376b8a2bc082b865e3354a9e6d0b159c81d. 기존 GT Audit의 split_v1 train/val/test 104/13/13을 재현하는지 확인한다. 로컬 전체 gt_audit.csv 부재로 bitedata.extract_points의 seed 0, 양악 full 8192점, mm, 최근접 유클리드 거리 최솟값 > 0.5 조건으로 재생성한다. T-018의 로컬 val 점 캐시는 읽기 전용으로 재사용하고 나머지는 별도 경로에 저장한다. test는 고정 기준의 품질 태깅만 수행하고 예측·튜닝에 사용하지 않는다. 모델·가중치·학습 없음. 불일치 시 적용 보류. 근거는 Git 제외 refine/runs/T-020/에 보관한다.

### 12:31 KST · 집계 검증

train 3419, test 428건 추출 오류 0, val 428건 기존 캐시. 6개 CPU 작업자로 GARF/torchscript/extract_val_points.py를 train·test 각각 --subset 및 --out_dir refine/runs/T-020/points로 실행했다. [재현 절차](USAGE.md)의 measure 함수로 생성 완료된 표본부터 순차 집계했다. 최소 거리 > 0.5 mm는 train 104, val 13, test 13건, > 0.8 mm는 총 102건이다. 기존 감사의 집계와 일치한다. 기존 개별 CSV가 없어 과거 제외 ID의 완전 일치와 실제 원본 면 접촉은 미검증이다.

## T-020-E006

Host CPU · E001과 동일한 입력·기준 SHA. E001 재집계 후 원본 split_v1의 train에만 엄격한 > 0.5 mm 필터를 적용한다. 원본 순서·열, val/test 행 전체 일치와 중복·누락·경계값을 확인한다.

### 12:32 KST · 출력 검증

[사용법](USAGE.md). 전체 4171행, train 3315, val/test 각각 428. 원본에서 train 해당 행만 뺀 결과와 재로드 CSV 전체가 동일하다. 실제 BiteGarfDataset의 세 분할 ID 순서까지 대조했다. Host의 refine/runs/T-020/manifest.json에 산출물별 해시 보관. 기존 실험은 변경하지 않았다.

- 원본 SHA-256 `8b5ae2a1c9ed59df9091f02111f8222f29a16ff41c629a4d6fe8269eb19ad861`
- split_v1_clean.csv SHA-256 `d56be5ae93a5ee14852a1e36488144956c038d8754b574c3e721b3e307a92b09`
- GARF·MOCA --help 확인. Eda는 Host의 torch_geometric 부재로 실행 확인 보류. 학습 실행 및 원격 배포 없음.

## T-020-E007

Host CPU · 동일 기준 SHA. GT 품질군은 평가 후에만 연결한다. 합성 자료로 그룹 합계와 보정 전후 짝 비교를 검산한다. 신규 모델 평가 없음.

### 12:32 KST · Preliminary

합성 검사 3건 통과. 기존 T-018의 GARF/runs/torchscript/t015_e006/e006_val/ts_cuda_full.csv를 고정하여 재집계했다. 단일 모델의 표본군 차이이며 학습 제외 효과나 test 결과로 해석하지 않는다.

| val full | 건수 | RMSE 중앙값 mm | p95 mm | 5 mm 초과 |
|---|---:|---:|---:|---:|
| 전체 | 428 | 1.346 | 4.781 | 20 |
| ≤ 0.5 mm | 415 | 1.304 | 4.665 | 18 |
| > 0.5 mm | 13 | 2.867 | 7.077 | 2 |

T-017 실제 보정 전후 비교는 고정 결과와 동일 ID 연결 후 진행한다.
