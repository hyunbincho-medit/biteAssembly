# T-020 분할 사용법

저장소 루트에서 실행한다. 원본 split_v1과 개별 자료를 보존한다. pandas·numpy가 필요하고 점을 재집계할 때는 scipy도 사용한다.

## 재현

기존 감사 CSV가 있는 작업 장비에서는 다음 명령을 사용한다. 입력에 set, split, gap_min이 있어야 한다.

```bash
python -m bitedata.quality build --audit refine/runs/gt_audit.csv
```

Host에서는 T-018의 val 표본과 T-020 전용 train/test 캐시를 읽는다. 캐시는 bitedata.extract_points의 seed 0, 8192점, full/cut 생성 순서를 따른다.

```bash
python -m bitedata.quality build --points refine/runs/T-020/points --val-points GARF/runs/torchscript/points_v1_local
```

모든 장비에서 최초 생성 후 manifest.json의 split_v1_clean.csv 해시를 [결과](RESULTS.md)와 대조한다. 건수가 같아도 해시가 다르면 사례 목록과 줄바꿈을 확인할 때까지 비교를 보류한다. 원본 ID와 분할, 제외 수가 맞지 않거나 기존 산출물과 다르면 덮어쓰지 않는다. 개인별 자료를 Git에 넣지 않는다.

## 신규 학습

기존 실행과 재현 조건은 유지한다. 새 실험 이름과 전용 출력 경로를 쓴다. 검산된 정제 분할은 저장소 루트의 refine/runs/T-020/split_v1_clean.csv다. 장비별 준비 상태를 확인하고 학습 승인 범위를 지킨다.

- GARF, MOCA, Eda의 train_bite.py는 신규 실행에 `--clean_v1`을 붙인다. 재개 시 같은 플래그를 유지한다. GARF의 기존 `--drop_gap_mm`과 중복 적용하지 않는다.
- BiTr train_bite.py는 `--split_csv "$PWD/refine/runs/T-020/split_v1_clean.csv"`를 사용한다.
- RPF는 make_bite_h5.py에 같은 --split_csv 및 별도 --out을 주고 새 HDF5를 train_bite.py의 --h5로 선택한다. 기존 캐시를 덮어쓰지 않는다. full/cut 조각 수와 고유 train ID 수를 구분한다.
- VoxelMIP flow는 3419건 고정 검사가 있다. 기존 캐시와 실험은 유지한다. 별도 학습 경로가 검증되기 전까지 정제 분할 적용 모델로 보고하지 않는다.

## 예측 후 분석

하나의 split·버전·seed·교란 조건마다 한 세트 한 행의 고정 예측을 준비한다. set과 mm 오차가 필요하다. T-017은 동일 행에 보정 전후 오차를 두고 표본 수와 누락 사유를 함께 보고한다. 접촉 소실은 0/1 열이 있을 때 --contact-loss lost로 추가한다. 표본 수가 0인 군은 지표를 반환하지 않는다.

```bash
python -m bitedata.quality report results.csv --split val --metric after_mm --before before_mm
```

전체 val/test는 각각 428건이다. 부분집합 보고 시 전체 평가와 구분하고 test는 기존 승인 범위 내에서만 사용한다.
