# MOCA로 bite assembly 학습 (T-014, 대체 인코더 변형)

원본: [GradientSpaces/MOCA](https://github.com/GradientSpaces/MOCA) (Apache-2.0, commit 5824a9c). RPF를 기반으로 여러 조각의 토큰을 함께 옮기는 rectified flow와 구조 head(접촉·인접·같은 물체)를 둡니다.
원본은 `upstream/`에 clone해서 고치지 않고 씁니다(git 제외). [업무 지시서](../tasks/T-014/TASK.md)·[결과](../tasks/T-014/RESULTS.md).

**원본 재현이 아닙니다.** 원본의 고정 인코더 Hunyuan3D-2 ShapeVAE는 Tencent 라이선스의 Territory에서 한국이 제외되어 쓰지 않습니다. 대신 RPF 공개 가중치(Apache-2.0)의 PTv3 인코더(64차원)를 고정 인코더로 씁니다.

## 폴더
| 경로 | 내용 |
|---|---|
| `upstream/` | MOCA 원본 clone (5824a9c, git 제외). PTv3 코드는 `../RPF/upstream`(9f076be)을 씀 |
| `moca_bite.py` | 경로, 교합 쌍 데이터셋, 대체 인코더, 모델 만들기(가중치 적재), 예측. 원본과 다른 점은 모두 여기 |
| `make_areas.py` | 턱·버전별 메쉬 면적 → `data/moca/areas_v1.csv` (토큰 수와 부품 크기 임베딩용) |
| `check_bite.py` | E001 점검: 가중치 적재, PTv3 점 순서, 샘플 불변식, 변환 왕복, 정답 비노출, 시간·메모리 |
| `train_bite.py` | 학습 래퍼 (원본 Lightning 모듈·collate, bitedata 검증, best = val RMSE 중앙값 최소) |
| `eval_bite.py` | 고정 자세 val/test 평가 (공통 지표, mm). RPF/eval_bite.py와 같은 형식 |
| `env/` | `moca` 환경 설치 스크립트와 버전 기록 |
| `runs/` | 가중치(`weights/`), 로그(`LOG/`), 체크포인트(`saved_model/`), 평가(`eval/`), RPF 기준선(`baselines/`) (git 제외) |

## 처음 준비 (47번 서버)
```bash
cd /data1/hbcho/biteAssembly
git clone https://github.com/GradientSpaces/MOCA MOCA/upstream && git -C MOCA/upstream checkout 5824a9c
git clone https://github.com/GradientSpaces/Rectified-Point-Flow RPF/upstream && git -C RPF/upstream checkout 9f076be
bash MOCA/env/setup_moca_env.sh /data1/hbcho/envs/moca                     # 약 15분
~/miniconda3/envs/bite/bin/python -m MOCA.make_areas --workers 12           # 약 9분
cd MOCA/runs/weights   # 공개 가중치 (Apache-2.0)
curl -sSLO https://huggingface.co/gradient-spaces/MOCA/resolve/main/MOCA_base.ckpt
curl -sSLO https://huggingface.co/gradient-spaces/Rectified-Point-Flow/resolve/main/RPF_base_full_anchorfree_ep2000.ckpt
```
SHA256: MOCA_base `8100683…7169`, RPF_base_full_anchorfree_ep2000 `b62da6b…8f70`(46번 RPF 가중치와 같음).
점·법선은 bitedata(`data/points/v1`)를 그대로 씁니다.

## 원본과 다르게 하는 점
1. **인코더**: 토큰 i의 특징 = 그 토큰이 뽑힌 표면 점의 PTv3 특징(고정). 턱마다 표면 점 2,500개를 PTv3에 넣고, RPF와 같은 정규화(자기 중심 기준 최대 반지름)를 씁니다.
2. **초기화**: MOCA_base.ckpt의 Flow·구조 head 전체를 적재하고, `emb_proj`에서 Hunyuan 잠재 특징이 들어가던 마지막 64열만 0으로 둡니다. 시작 시점 함수는 공개 가중치와 같고, PTv3 특징은 0에서부터 학습합니다.
3. **물체 구성**: 한 세트 = 한 물체, 하악·상악 = 두 조각. 장면 합성(여러 물체 섞기)을 하지 않습니다. 그래서 같은 물체 손실은 대상이 없어 항상 0입니다.
4. **스케일**: 원본은 정답 좌표의 축 정렬 박스입니다. 여기서는 s = 2 × 턱별 최대 반지름(입력만 사용, 회전 불변)입니다.
5. **목표 자세**: 원본은 '가장 안정한 받침면' 자세입니다. 여기서는 하악→상악 중심 방향을 +y로 세우고 바닥(y=0)에 놓습니다. yaw는 원본처럼 무작위로 주고 손실에서 용서합니다.
6. **토큰 수**: 원본 규칙 그대로입니다. 악궁 면적(중앙값 3,474 mm²)이 작아 99.99%가 하한 192입니다.
7. **검증·로거**: 원본 검증 대신 `bitedata.monitor.ValMonitor`를 씁니다. wandb는 끕니다.

## 사용
```bash
P=/data1/hbcho/envs/moca/bin/python
$P MOCA/check_bite.py                                                   # E001 점검
$P MOCA/eval_bite.py --exp_name e001_pretrained --ckpt moca --subset val   # 미세조정 전
$P MOCA/train_bite.py --exp_name e003_ft --init moca --epochs 150 --batch_size 64 --lr 1e-4
$P MOCA/eval_bite.py --exp_name e003_ft --subset val
# RPF 기준선 (46번 체크포인트 복사본)
$P RPF/eval_bite.py --exp_name bite_rpf --runs_dir MOCA/runs/baselines/rpf --subset val
```
3090 기준 배치 64(24,576토큰)는 0.50 s/step, 15.4 GB입니다. 추론은 50단계 기준 0.09 s/쌍입니다.
