# T-015 · GARF 학습 전략 개선 결과

[지시서](TASK.md) · [상태](STATUS.md)

## 공통 재현 정보

| 항목 | 값 |
|---|---|
| Git | Host main `3a9263c`, 46번 HEAD `51dc3a6`(GARF·refine·bitedata 차이 없음). T-015 코드는 Host에서 작성해 46번에 복사(미커밋). 파일 해시는 E001에 기록 |
| upstream | GARF `GARF/upstream`(수정 없음) |
| 환경 | 46번 `/data1/hbcho/envs/garf` |
| GPU | 46번 RTX 4090 24 GB |
| 데이터 | `data/points/v1`, split_v1 train 3,419 / val 428 / test 428. test는 E007에서만 사용 |
| 시작 가중치 | `GARF/runs/saved_model/bite_garf_pub_ft/best.ckpt`(epoch 144, ValMonitor 1.7213 mm) |

## T-015-E001

(진행 중)
