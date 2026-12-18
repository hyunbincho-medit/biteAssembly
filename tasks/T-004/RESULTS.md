# T-004 · GARF 사전학습·미세조정·추론 검토 기록

2026-12-18 09:32 KST · [지시서와 출처](TASK.md) · [실험 인덱스](../../management/EXPERIMENTS.md)

ICCV 2025 GARF. 47번 A/B, 46번 ft. GARF/runs/saved_model/{run}/best.ckpt 기준 경로. A best의 현 로컬 SHA-256은 `d2cf791ec60223f98d59a3d1cb2e2c1e13bf720689bcb0f0a6b9e889e9225682`. 과거 실행 당시 해시 일치는 UNKNOWN. E004·E006·E007은 각 full/cut 428개 세트와 중앙값·평균·2 mm 미만 비율의 CSV-JSON 일치만 확인했다. 20단계, pose 및 잡음 seed 0, 2,500점. 새 추론 없음. OSI는 one-step 초기화다.

**공통 기록**　장비와 실행 범위는 [업무 지시서](TASK.md)에 기록했다. [GPU 정보](../../management/MACHINES.md) 참조. 데이터 관련 실험은 별도 표기가 없으면 split_v1(학습 3,419 / 검증 428 / 시험 428)을 참조하며 실제 사용 범위는 아래 기록을 따른다. 과거 실행 Git SHA·작업 트리·시작/종료 KST와 미기재 설정·시드·경로는 UNKNOWN이다. 등록 기준 SHA로 대체하지 않는다.

## T-004-E001

**contact_pub** · Preliminary

47번, 공개 초기화, 2 mm 라벨, 100 epoch, batch 32, lr 1e-4, seed 0. val F1 0.753 (epoch 89).

## T-004-E002

**contact_scratch** · Preliminary

47번, 무작위 초기화. val F1 0.722 (epoch 99), E001 대비 −0.031.

## T-004-E003

**공개 GARF 원본** · Preliminary

val 428, full/cut RMSE 중앙값 36.2/34.5 mm. 치아 적응 전 비교용.

## T-004-E004

**bite_garf_pub A** · Preliminary

E001 인코더 고정, 150 epoch, batch 8, lr 1e-4, seed 0. best 144, 혼합 val 중앙값 1.9443 mm. 단일 답 test full/cut 중앙값 2.01493/1.84201 mm, 평균 2.44542/2.30495. BiTr E001 대비 full 중앙값 약 −4.64 mm.

## T-004-E005

**bite_garf_scratch B** · Preliminary

E002 인코더 고정, 150 epoch, batch 8, lr 2e-4, seed 0. best 69, val 27.9524 mm. test full/cut 29.95/29.20 mm. A와 초기화 및 학습률이 함께 달라 실패 원인 미분리.

## T-004-E006

**A + OSI** · Preliminary

단일 답 test full/cut 중앙값 1.72948/1.57202 mm. E004 대비 full −0.28545 mm. A val full 20단계 첫 답 2.02 → 1.80 mm 보고. 근거는 GARF/runs/eval/bite_garf_pub_osi_test_* 및 README.

## T-004-E007

**A K5 첫 답** · Preliminary

test full/cut 2.07572/1.90300 mm. RPF/runs/compare3/report/report.md의 GARF 2.08과 반올림 일치. E004의 K=1과 분리한다. 정답 사용 best-of-5 제외.

## T-004-E008

**bite_garf_pub_ft** · Preliminary

46번 A best에서 150 epoch 추가, batch 8, lr 5e-5, encoder 비율 0.1. best 144 val 1.72 mm, test full/cut 1.80/1.56 mm 보고. 추가 학습량 효과 미분리.

## T-004-E009

**ft + OSI** · Preliminary

README test full/cut 중앙값 1.57/1.45 mm, 평균 1.99/1.85 mm. full 2 mm 미만 64.0%. E008 대비 중앙값 −0.23/−0.11 mm. ft의 OSI on/off 동일 조건 val 대조는 미확인이다.

## T-004-E010

**A 추론 단계 비교** · Preliminary

val full 첫 답 OSI 10/20/50단계 중앙값 1.93/1.80/1.70 mm. 50단계는 20단계의 약 2.3배 생성 시간. 검증값과 test 결과를 혼합하지 않는다.

### 12월 18일 원격 확인

46번 GARF/runs/garf_ft_jobs.log에서 12/17 14:45:28~12/18 00:08:18 학습 및 00:26:19 평가 종료를 확인했다. 학습 seed 0, best.json epoch 144 val 중앙값 1.7213 mm. eval/bite_garf_pub_ft{,_osi,_k5}_test_summary.json에서 best.ckpt, 2,500점, pose·잡음 seed 0, 20단계, 각 428건을 확인했다. E008 1.7999/1.5599 mm, E009 1.5672/1.4482 mm, K5 초기화 끔 첫 답 1.8180/1.6824 mm. 집계 근거를 확보해 Preliminary로 조정했다. 원본 재계산과 사전 선택 이력은 미확인이다.

## T-004-E011

**ft OSI 추론 단계 대조** · Preliminary

46번 GARF/runs/eval/infer_study/bite_garf_pub_ft_val/summary.csv. full val 428건 first, NaN 0. 20/50단계 중앙값 1.61251/1.47540 mm. 08:08:26 종료. OSI를 끈 대조군이 이 표에 없다. 08:43:02 별도 test 표의 20단계 첫 답 1.55900 mm는 E009와 다른 실행이다. 기존 test 평가가 이 val 표보다 앞서므로 설정 선택 과정을 재확인한다.

## T-004-E012

**bite_garf_pub_enc 중단** · Unverified

47번 GARF/runs/garf_enc_jobs.log 기준 12/17 14:19:26 시작, 14:20:48 사용자 요청으로 중지됐다. 완료 성능에 포함하지 않고 재개하지 않는다.

## 다음 검토

ft의 test 사용 이력과 OSI를 끈 val 대조 유무를 확인한다. 고정 validation에서 같은 가중치·잡음·입력의 쌍별 변화와 실패율을 확인한다. ft 자체의 one-step 검증과 선택 이력이 필요하다.
