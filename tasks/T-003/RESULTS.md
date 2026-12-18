# T-003 · RPF 접촉 사전학습과 정렬 검토 기록

2026-12-18 09:32 KST · [지시서와 출처](TASK.md) · [실험 인덱스](../../management/EXPERIMENTS.md)

NeurIPS 2025 Rectified Point Flow. 기본 run과 compare3는 학습 조건이 다르다. 체크포인트 규칙은 RPF/runs/saved_model/{exp}/best.ckpt. TorchScript 이식은 T-010에서만 관리한다.

**공통 기록**　장비와 실행 범위는 [업무 지시서](TASK.md)에 기록했다. [GPU 정보](../../management/MACHINES.md) 참조. 데이터 관련 실험은 별도 표기가 없으면 split_v1(학습 3,419 / 검증 428 / 시험 428)을 참조하며 실제 사용 범위는 아래 기록을 따른다. 과거 실행 Git SHA·작업 트리·시작/종료 KST와 미기재 설정·시드·경로는 UNKNOWN이다. 등록 기준 SHA로 대체하지 않는다.

## T-003-E001

**bite_rpf** · Preliminary

공개 가중치에서 2단계 학습. test pose_seed 0, full/cut 중앙값 4.23/3.53 mm, full 평균 10.36 mm. BiTr E001 대비 full 중앙값 −2.42 mm이나 평균 +2.30 mm.

## T-003-E002

**compare3 RPF** · Unverified

RPF/runs/compare3/report/report.md의 접촉 200 → flow 200 epoch, 2,500점, 첫 답, 잡음 seed 0. test full 중앙값 3.53 mm, 회전 90° 초과 19.2%. 기본 cut과 숫자가 같다. 문서의 bite_rpf_c1_e200과 동일 run인지는 UNKNOWN.

### 12월 18일 원격 확인

46번 RPF/runs/eval의 bite_rpf와 bite_rpf_c1_e200 test_summary.json을 확인했다. 두 실행 모두 K=5, pose_seed 0, 각 428건이다. full/cut 중앙값은 각각 4.2342/3.5263 및 3.5267/3.1287 mm다. compare3 표와 후자 full 값이 반올림 일치한다. 학습량을 맞춘 대조는 미완료다.

## T-003-E003

**bite_rpf_e200 중단** · Unverified

46번 RPF/runs/stage_jobs.log 기준 접촉 사전학습 없는 대조군. 12/17 02:58 시작, epoch 84 CUDA index 오류 후 last.ckpt에서 재개, 14:20 사용자 요청으로 중지. 재개 로그의 마지막 훈련 표시는 epoch 85다. best.json은 epoch 79, val 중앙값 4.8593 mm다. 최종 비교에서 제외하고 재개하지 않는다.

## 다음 검토

접촉 사전학습 run과 기본 run 식별. 같은 입력과 학습량의 대조군으로 RMSE와 90° 초과율을 확인한다. 학습량이 다르면 독립 효과 판정을 유보한다.
