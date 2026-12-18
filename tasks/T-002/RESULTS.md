# T-002 · BiTr 기준 모델 검토 기록

2026-12-18 09:32 KST · [지시서와 출처](TASK.md) · [실험 인덱스](../../management/EXPERIMENTS.md)

NeurIPS 2024 BiTr. 기본 지표는 GARF README 비교표를 인용했다. 로컬 BiTr 원본 평가 로그는 미확인. 문서상 저장 규칙은 BiTr/runs/saved_model/{exp}_best.pt.

**공통 기록**　장비와 실행 범위는 [업무 지시서](TASK.md)에 기록했다. [GPU 정보](../../management/MACHINES.md) 참조. 데이터 관련 실험은 별도 표기가 없으면 split_v1(학습 3,419 / 검증 428 / 시험 428)을 참조하며 실제 사용 범위는 아래 기록을 따른다. 과거 실행 Git SHA·작업 트리·시작/종료 KST와 미기재 설정·시드·경로는 UNKNOWN이다. 등록 기준 SHA로 대체하지 않는다.

## T-002-E001

**bite_n1024** · Preliminary

test pose_seed 0, full/cut 중앙값 6.65/6.29 mm, full 평균 8.06 mm. 기준 모델로 사용한 비교표 내 수치다.

## T-002-E002

**compare3 BiTr** · Unverified

로컬 RPF/runs/compare3/report/report.md에서 test full 6.84 mm, 1,024점, 300 epoch 중 best 270. E001보다 0.19 mm 높다. 같은 run 여부와 점 추출 순서는 미확정이다.

### 12월 18일 원격 확인

47번 BiTr/runs/eval/bite_n1024_test_summary.json에서 pose_seed 0, 428건씩 full 6.6482 / cut 6.2911 mm를 확인했다. compare3과의 차이 원인은 미확인이다.

## 다음 검토

비교표의 6.65와 6.84 mm 설정 대조. 동일 조건의 상악 RMSE 중앙값·평균과 회전 실패율을 재집계하고 차이가 설명되어야 한다.
