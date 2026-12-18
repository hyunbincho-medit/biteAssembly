# T-015 · GARF 학습 전략 개선 진행 상태

- 상태 `IN_PROGRESS` · 총괄 14:30 KST 관측 · 46번 E001 · GARF 과적합 검사

[지시서](TASK.md) · [결과](RESULTS.md)

## 2026-12-18 14:20 KST · 담당 배정 · 계획 보고 · IN_PROGRESS(E001 준비)

- 담당: Claude Code 세션(사용자 배정). 사용자 지시: 46번에서 E001~E007을 순서대로 진행하고, 단계별 승인은 생략한다. 월요일(12-21) 07시 이후에도 실험이 이어지게 한다. 착수 전 계획을 사용자에게 보고했다.
- 결정 기록(DECISIONS.md)과 등록부(TASKS.md) 반영은 총괄 몫이다. T-015는 아직 TASKS.md에 없다.
- 자원 확인(14:03 KST, 46번 읽기 전용 조회)
  - GPU 0%·15 MiB, 연산 PID 없음. T-013 E003의 PID 1580558은 없다. `Eda/runs/e003_ft_bb.out`은 14:00:05 `Epoch 17 Step 0`에서 끊겼다. 종료 사유는 이 세션에서 확인하지 않았다(UNKNOWN). T-013 담당·총괄 확인 필요.
  - 46번 HEAD `51dc3a6`, `GARF/`·`refine/`·`bitedata/` 작업 트리 변경 없음(미추적 `Eda/`만). Host main `3a9263c`와 이 세 폴더의 차이 없음.
  - `/data1` 여유 302 GB, RAM 62 GB, CPU 32개.
- 기존 ft 학습 기록: epoch 136 s(단독), val 82 s, 최대 13.7 GB.
- 계획(사용자 보고 내용)
  - E001: ft 재평가, 새 옵션 구현(기본 꺼짐), 기본값 동일성, 16세트 과적합, epoch 시간.
  - E002 대조군 → E003 데이터 정리 → E004 E003+기하 손실 → E005 E003+증강(각 150 epoch, ft best에서 시작, lr 2e-5).
  - E006 채택 변경 결합 + 300 epoch + EMA → E007 test 1회.
  - E008(추가, val 전용): 학습 seed 변동 추정. E002 설정과 효과가 가장 큰 단일 변경 설정을 seed 1·2로 재학습한다. 월요일 07시 이후까지 GPU를 이어 쓴다. test는 다시 쓰지 않는다.
- 다음 단계: 코드 구현과 E001 점검.
- 필요 승인: 없음(사용자 일괄 승인).

## 2026-12-18 14:30 KST · E001 진행 중 · IN_PROGRESS

- 현재 실험: T-015-E001. 46번 GPU는 T-015 단독 사용(다른 연산 PID 없음).
- 코드(Host 작성 → 46번 복사, 미커밋): `GARF/garf_common.py`(데이터 정리·증강), `GARF/bite_models.py`(기하 손실), `GARF/train_bite.py`(옵션·EMA·검증 seed), 새 파일 `GARF/t015_eval.py`·`t015_compare.py`·`t015_check.py`·`t015_pipeline.py`, `GARF/README.md`. 새 옵션은 모두 기본 꺼짐. `upstream/`·`bitedata/`·`refine/`는 수정하지 않았다. 원본 사본은 46번 `GARF/runs/t015/code_orig/`(git HEAD)에 두었다.
- 확인 완료
  - ft best 재현: val full osi 20단계, 답 10개 중 첫 답. 중앙값 1.606 mm(기존 1.6125), 평균 2.0438(기존 2.0443). 세트별 차이는 중앙값 0.011 mm, 최대 0.26 mm. 기존 결과 파일은 덮어쓰지 않았다(`runs/eval/bite_garf_pub_ft_t015e001_k10_val_full.csv`).
  - 기본값 동일성: 원본·새 코드(옵션 끔)의 첫 배치 4개 입력 해시가 같다. 손실 차이는 원본 코드를 두 번 돌린 차이와 같은 크기다(GPU 비결정성).
  - 기하 손실 크기(ft best, train 64세트): vec 0.016, 가중 점 손실 1.12 mm, 가중 파고듦 0.0041 mm², 정답 자세 파고듦 0.0004. 계수는 w_point 0.005, w_pen 1.0, margin 0으로 정했다.
  - 증강 그림 8장(`GARF/runs/t015/aug_viz/`): 교합평면 좌표가 점과 맞다. 부분 스캔은 두 턱에 같은 구간을 적용하는 both 방식으로 정했다.
- 진행 중: 16세트 과적합 파일럿 4개, EMA 이어 학습 검사, 이후 옵션별 epoch 시간, 평가 래퍼 전 과정 검사.
- 다음 단계: 파일럿 결과를 확인한 뒤 자동 파이프라인(E002~E008)을 시작한다.
