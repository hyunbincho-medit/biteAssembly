# T-023 · GARF 진단과 정밀 보정 모델 실험 기록

E001 실행 중, test 사용 0회. [E002~E009](TASK.md#실험-계획)은 계획이다. 시작 전 아래 양식을 복사하고, 실패와 중단도 기록한다.

```text
Experiment ID / 가설 / 대조군
Git SHA / 작업 트리 변경과 재현 방법 / upstream 버전
Dataset 버전·해시 / train·val·test와 실제 사용 범위
Config 경로 / 하이퍼파라미터 / 학습·자세·추론 seed
PC / GPU / 환경 / 시작·종료 KST / checkpoint 경로·해시
평가 조건 / 결과 / 기준 대비 변화 / 시간 / 근거 경로
실패 원인·한계 / 검증 등급·검토자 / 후속 제안
```

## T-023-E001

```text
Experiment ID   T-023-E001 · E006을 train 3,419건에 평가 (새 학습 없음)
가설            H1. train 오차가 val과 비슷하면 해상도·구조, train만 훨씬 좋으면 데이터 양이 주된 한계다
대조군          같은 가중치의 val 428건 기존 평가 GARF/runs/t015/eval/t015_e006_raw_val
사전 고정 기준  2026-12-23 08:30 KST, 실행 전. 학습에 쓴 3,315건과 val 415건(정답 간격 0.5 mm 초과 제외)의
                full 후처리 전 중앙값 비율 train/val: 0.85 이상 해상도·구조, 0.6 이하 데이터, 그 사이 혼재
코드            46번 HEAD 51dc3a6 + T-015 작업 트리 변경. GARF/t015_eval.py md5 99d99ef9(Host와 같음)
Dataset         split_v1 train 3,419건 전체. test 사용 0회
Config          t015_eval.py --exp_name t015_e006 --ckpt best_raw --subset train --out_name t023_e001_e006raw
                답 1개, seed 0, osi 20단계, full·cut, 후처리 none·w07_a15_lp
PC / GPU        46번 RTX 4090
checkpoint      GARF/runs/saved_model/t015_e006/best_raw.ckpt, sha256 3c067f6e…0066b
결과            실행 중
검증 등급       Unverified
```
