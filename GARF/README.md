# GARF로 bite assembly 학습

원본: [ai4ce/GARF](https://github.com/ai4ce/GARF) (ICCV 2025, "Learning Generalizable 3D Reassembly for Real-World Fractures").
**라이선스가 GPL-3.0이라** 원본 코드는 이 레포에 복사하지 않고 `upstream/`에 clone해서 고치지 않고 씁니다(git 제외).
이 폴더에는 원본을 import해서 쓰는 우리 래퍼만 있습니다.

GARF는 두 단계로 학습합니다.
1. **파단면 인식 사전학습**: PTv3 인코더가 조각마다 '다른 조각과 맞닿는 점'을 찾도록 학습합니다(dice loss).
2. **SE(3) flow matching**: 인코더를 고정하고, 부품마다 자세(이동 3 + 회전)를 잡음에서 생성합니다.
   denoiser는 점 단위 토큰을 쓰는 6층 transformer입니다. 기준 부품(anchor)은 정답 자세로 고정합니다. 기본은 20 step Euler입니다.

bite에서는 하악이 기준 부품이고 상악이 움직이는 부품입니다. 1단계의 '파단면'은 **교합 접촉면**으로 바꿉니다. 정답 교합에서 상대 턱까지 2mm 이내인 점이 라벨 1입니다.

## 폴더
| 경로 | 내용 |
|---|---|
| `upstream/` | 원본 clone (commit 8c123c5, GPL-3.0, 고치지 않음, git 제외) |
| `garf_common.py` | 경로, bitedata 쌍 → GARF 입력, 데이터셋, 모델 만들기, 생성 루프와 예측 |
| `bite_models.py` | `BiteDenoiserFlowMatching`: 2단계에서 인코더를 eval로 고정 (아래 '원본과 다르게 하는 점' 2). 선택: 인코더 가중치도 학습 |
| `make_contact_labels.py` | 1단계용 점별 상대 턱 거리 → `data/garf/contact_v1/` |
| `train_contact.py` | 1단계: 교합 접촉면 인식 사전학습 |
| `train_bite.py` | 2단계: flow matching 학습 (BiTr·RPF와 같은 검증·지표) |
| `eval_bite.py` | 고정 자세 검증/테스트 평가 (공통 지표, mm). 답 K개 평가 지원 |
| `infer_study.py` | 추론 방식 비교 (학습 없음): 첫 단계 초기화 × 생성 단계 수 × 답 고르기 |
| `check_bite.py` | 학습 전 검증: 정답을 넣으면 오차 0, 공개 가중치 적재, flash/SDPA 일치, 손실 계산 |
| `env/` | `garf` 환경 설치 스크립트와 정확한 버전 기록 |
| `runs/` | 공개 가중치(`weights/`), 로그(`LOG/`), 체크포인트(`saved_model/`), 평가(`eval/`) (git 제외) |

공통 데이터(점 추출, 분할, 자세, 지표)는 레포 루트의 `bitedata/`를 BiTr·RPF와 같이 씁니다.

## 처음 준비 (47번 서버 기준)
```bash
cd /data1/hbcho/biteAssembly
git clone https://github.com/ai4ce/GARF GARF/upstream && git -C GARF/upstream checkout 8c123c5
~/miniconda3/envs/bite/bin/python -m bitedata.extract_points --workers 16      # 점·법선 (이미 있으면 생략)
bash GARF/env/setup_garf_env.sh /data1/hbcho/envs/garf                         # garf 환경 (약 5분)
~/miniconda3/envs/bite/bin/python GARF/make_contact_labels.py --workers 12 --stats   # 접촉 거리 (2분, 285MB)
```
공개 가중치는 원본 README의 Model Zoo(Google Drive)에서 받습니다. 둘 다 같은 구성입니다(ptv3 인코더 12.7M + denoiser 43.5M).
```bash
mkdir -p GARF/runs/weights && cd GARF/runs/weights
/data1/hbcho/envs/garf/bin/gdown 1ZN0-Y2HaVe6zI7q4xUVVvhbSqKGbORfg     # GARF.ckpt (everyday+artifact+other, epoch 149)
/data1/hbcho/envs/garf/bin/gdown 1owxt6JGhVcr_nNzqgYTjHbLM1nzLI_F0     # GARF_mini.ckpt (everyday, epoch 1499)
```

### `garf` 환경
- 주요 버전: Python 3.12, torch 2.8.0+cu128, flash-attn 2.8.3, pytorch3d 0.7.8, spconv-cu126 2.3.8, torch-scatter 2.1.2, lightning 2.6.0, diffusers 0.36.0, peft 0.18.0
- 정확한 버전: `env/pip_freeze.txt`, `env/conda_list.txt`
- 원본 `uv.lock`의 버전을 pip로 설치합니다. 원본 pyproject가 레포에 없는 `third_party/craftsman`을 가리켜서 `uv sync`는 쓰지 않습니다.
- wandb와 mitsuba는 설치하지 않습니다. 47번 드라이버(575, CUDA 12.9)에서 cu128 wheel이 그대로 돕니다.

### 접촉 라벨 (`data/garf/contact_v1/{set}.npz`)
- `{jaw}_{ver}_d`: 저장된 점 8,192개마다 정답 교합 상태에서 상대 턱 점(full 8,192개)까지 가장 가까운 거리(mm, float16)
- 기준 거리별 라벨 1 비율(세트 중앙값, 상악·하악 비슷함):

  | 버전 | <1mm | <2mm | <3mm |
  |---|---|---|---|
  | full | 5.7% | 12.5% | 18.5% |
  | cut | 7.5% | 16.1% | 24.2% |

- 2mm(공통 지표의 `near_mm`와 같음)를 씁니다. 원본의 파단면 비율과 비슷한 수준입니다.

## 좌표 약속
- 부품 0 = 하악(기준 부품), 부품 1 = 상악. 입력은 부품마다 자기 중심을 빼고 최대 좌표로 나눕니다. 그 scale도 모델 입력이며 원본과 같습니다.
- 입력 점은 bitedata 입력을 그대로 씁니다: 턱마다 무작위 SO(3) 회전, ±10mm 이동, ÷50mm.
- **조립 좌표계 = 중심을 뺀 하악 입력 좌표**입니다. 그래서 하악 자세는 항등입니다.
  - 상악 정답은 `R_u = R_gt`, `t_u = R_gt c_u + t_gt − c_l`입니다.
  - 예측은 `R = R_u`, `t = t_u + c_l − R_u c_u`로 bitedata 변환(상악 입력 → 하악 입력)으로 되돌립니다.
  - 하악 입력이 매번 무작위로 회전하므로 조립 좌표계 방향도 매번 다릅니다. 정답이 입력에 드러나지 않습니다.
- 예측할 때는 상악 정답 자리를 항등으로 채웁니다(`pair_to_sample(with_gt=False)`). 기준 부품인 하악의 자세만 씁니다.

## 원본과 다르게 하는 점 (원본 코드는 그대로)
1. **데이터:** 원본 Breaking Bad 데이터셋(HDF5 메쉬에서 점 뽑기) 대신 bitedata 점과 `sample_pair`를 씁니다.
   - 턱마다 2,500점으로, 원본의 5,000점과 합이 같습니다.
   - 부품 패딩은 20 대신 2입니다. 부품 수는 가중치와 무관합니다.
2. **2단계에서 인코더를 eval로 고정:**
   - 원본은 `__init__`에서 인코더를 eval로 두고 파라미터를 고정합니다.
   - 그런데 Lightning `fit`이 `model.train()`을 부르면 인코더가 다시 학습 모드가 됩니다. BatchNorm 통계가 바뀌고 drop_path 0.3이 켜집니다.
   - 원본 의도대로 `train()`을 부를 때마다 인코더를 eval로 되돌립니다(`bite_models.py`).
3. **denoiser 주의 계산:** 원본 설정은 `use_flash_attn: False`(SDPA, 점×점 마스크)입니다. 우리는 flash-attn varlen 경로(`True`)를 씁니다.
   두 경로는 같은 가중치이고 출력 차이가 fp16 수준(8.5e-4)임을 `check_bite.py`에서 확인했습니다. flash 경로가 메모리를 덜 씁니다.
4. **생성 루프:** 원본 `test_step`과 같은 순서이고, 매 step 기준 부품을 정답 자세로 되돌립니다. 다른 점은 두 가지입니다.
   - 상태를 float32로 유지합니다(원본 test는 half).
   - 시작 잡음을 torch 난수로 만들어 seed로 고정합니다.
5. **최적화:** 원본은 MultiStepLR, 1,500 epoch, 여러 GPU입니다. 우리는 cosine(5%까지), RTX 3090 한 장, batch 8입니다(아래 메모리).
6. **검증과 로거:**
   - 원본 검증(part accuracy, Chamfer) 대신 BiTr·RPF와 같은 `bitedata.monitor.ValMonitor`를 씁니다.
   - wandb 대신 TensorBoard와 CSV를 씁니다(치과 데이터).

## 학습 전 확인
```bash
P=/data1/hbcho/envs/garf/bin/python
$P GARF/check_bite.py
$P GARF/eval_bite.py --exp_name pretrained --ckpt public --subset val     # 공개 가중치 그대로 (출발점)
```
- 정답을 넣으면 조립 오차 4e-6mm, 평가 RMSE 1e-6mm입니다.
- 접촉 라벨 1인 점의 상대 턱까지 거리는 중앙값 1.2mm, 라벨 0인 점은 8.8mm입니다.
- 공개 가중치는 strict로 적재됩니다.
- 공개 가중치 그대로(val 428세트):
  - full: 회전 중앙값 154.6°, RMSE 중앙값 36.2mm
  - cut: 회전 중앙값 155.7°, RMSE 중앙값 34.5mm
  - RMSE<5mm는 0.2% / 0%입니다. 치아를 본 적이 없어 학습이 필요합니다.

## 학습
```bash
cd /data1/hbcho/biteAssembly
P=/data1/hbcho/envs/garf/bin/python
# 1단계 (약 1시간, 6.9GB)
setsid nohup $P -W ignore GARF/train_contact.py --exp_name contact_pub --epochs 100 --init_ckpt public \
    > GARF/runs/contact_pub.out 2>&1 < /dev/null &
# 2단계
setsid nohup $P -W ignore GARF/train_bite.py --exp_name bite_garf_pub --feature_ckpt runs/saved_model/contact_pub/best.ckpt \
    --init_ckpt public --epochs 150 --batch_size 8 > GARF/runs/bite_garf_pub.out 2>&1 < /dev/null &
# 끊겼을 때: 같은 명령에 --resume
```
| 항목 | 1단계 `train_contact.py` | 2단계 `train_bite.py` |
|---|---|---|
| 모델 | FracSeg (PTv3 12.7M + 분할 head) | 인코더 고정 + denoiser 43.5M 학습 |
| 시작 가중치 | `--init_ckpt public`(공개 GARF 인코더) / `none` | `--feature_ckpt` 1단계 best, `--init_ckpt public` / `none` |
| 데이터 | train 3,419세트, 매번 새 자세, 컷 50%, 턱당 2,500점 | 같음 |
| 최적화 | AdamW lr 1e-4 → cosine 5% | AdamW lr 1e-4, betas 0.95/0.999 → cosine 5% |
| batch / 메모리 | 32 / 6.9GB, epoch 약 35초 | 8 / 11.8GB (16은 3090에서 메모리 부족) |
| 검증 | 5 epoch마다 val 428세트(고정 자세): dice 손실, F1, 정밀도, 재현율 | epoch 0, 5 epoch마다, 마지막: `ValMonitor` (약 3분) |
| 저장 | best.ckpt(검증 F1 최대), last.ckpt | best.ckpt(검증 RMSE 중앙값 최소), last.ckpt, epoch_XXXX.ckpt(50마다) |

### 2단계 이어서 학습하기, 인코더도 학습하기 (`bite_garf_pub_ft`, 46번 RTX 4090)
`bite_garf_pub`은 인코더를 고정한 채 150 epoch 학습했고, 검증 곡선이 끝까지 좋아지고 있었습니다(best epoch 144, 검증 RMSE 중앙값 1.94mm).
그 best에서 이어서 인코더까지 학습합니다.
```bash
setsid nohup $P -W ignore GARF/train_bite.py --exp_name bite_garf_pub_ft --init_ckpt runs/saved_model/bite_garf_pub/best.ckpt \
    --epochs 150 --batch_size 8 --lr 5e-5 --encoder_lr_ratio 0.1 > GARF/runs/bite_garf_pub_ft.out 2>&1 < /dev/null &
```
- `--init_ckpt`에 우리 2단계 체크포인트를 주고 `--feature_ckpt`를 빼면 인코더도 그 체크포인트 값으로 시작합니다.
- `--encoder_lr_ratio r`: 인코더 가중치도 학습합니다(학습률 lr × r). 인코더는 계속 eval 모드라서 BatchNorm 통계와 drop_path는
  고정일 때와 같고 가중치만 바뀝니다. 학습률 그룹이 둘이라 cosine은 비율로 줄입니다(두 그룹 모두 시작값의 5%까지).
  이어 학습(`--resume`)하면 저장된 값을 씁니다. 옵션을 빼면 이전과 똑같이 인코더를 고정합니다.
- 4090: epoch 약 136초, GPU 최대 13.7GB. 46번에는 47번의 `garf` 환경을 같은 경로로 복사해 씁니다(torch 2.8 + cu128, 드라이버 575).

### 학습 전략 선택 (T-015, 모두 기본 꺼짐)
옵션을 주지 않으면 이전과 같은 학습입니다(첫 배치 입력 해시 동일, 손실은 GPU 비결정성 범위 안에서 같음. [T-015 E001](../tasks/T-015/RESULTS.md)).
- `--drop_gap_mm 0.5`: train에서 GT 상하악 최소 거리(`refine/runs/gt_audit.csv`의 `gap_min`)가 0.5 mm보다 큰 세트(정답 교합이 뜬 세트, 104개)를 뺍니다. val·test는 그대로입니다.
- `--w_point a --w_pen b`: upstream forward가 이미 계산하는 최종 자세 추정(x0)으로 보조 손실을 더합니다(`bite_models.geo_terms`).
  점 손실 = 추정·정답 자세로 옮긴 상악 입력점 사이 평균 거리(mm). 파고듦 손실 = 하악 최근접점 접평면 부호 거리 s(mm)에서 `relu(-s)²`의 평균(하악까지 3 mm 안의 점).
  둘 다 시점 가중치 1 − σ(σ = 1이 순수 잡음)를 곱합니다. velocity 손실은 그대로입니다. `--geo_monitor`는 계수 0으로 크기만 기록합니다.
- `--aug_mirror p`: 두 턱 점·법선을 같은 평면으로 반사합니다(GT 좌표). `--aug_partial p --aug_keep 0.4,0.8`: 교합평면(`base_cut_params.csv`의 p0, n, e1) 위 치열 각도에서
  연속 구간만 남깁니다(`--aug_partial_mode both`는 두 턱에 같은 구간). 남는 점이 턱당 점 수보다 적으면 중복 추출합니다.
- `--ema 0.999`: 가중치 EMA. 검증과 `best.ckpt` 선택은 EMA 가중치로 하고, 원 가중치는 `LOG/{exp}/raw/`와 `best_raw.ckpt`에 따로 남깁니다.
- `--val_seed`: 검증 잡음 seed(기본은 `--seed`). `--val_subset train`은 과적합 검사용입니다.
- 평가·비교·자동 실행: `t015_eval.py`(osi 20단계 답 1개 → 후처리 none·`w07_a15_lp`, full·cut), `t015_compare.py`(동일 사례 짝 bootstrap), `t015_pipeline.py`(E002~E008 순차 실행). 결과는 `runs/t015/`에 둡니다.

## 모니터링 (BiTr·RPF와 같음)
- 텍스트: `runs/*.out`, `runs/LOG/{exp}/log.txt`의 `[train]`, `[val]` 줄
- TensorBoard (`runs/LOG/{exp}`):
  - 1단계: `train/*`, `val/coarse_seg_*`, `sys/*`
  - 2단계: `train_epoch/loss`, `sys/*`, `val_mm/*`, `val_success/*`, `val_occlusion/*`, `val_full/*`, `val_cut/*`
- 3D 뷰어 '학습 결과' 모드: run 목록에 `GARF/{exp}`가 나옵니다 (`pred/val_epoch_XXXX.csv`).
```bash
# 47번
setsid nohup /data1/hbcho/envs/garf/bin/tensorboard --logdir GARF/runs/LOG --port 6007 --host 127.0.0.1 > GARF/runs/tensorboard.out 2>&1 &
# PC (BiTr 텐서보드 6006, 뷰어 8765와 함께)
ssh -N -L 6007:127.0.0.1:6007 -L 8765:127.0.0.1:8765 hbcho@10.100.16.47
# 브라우저: http://localhost:6007 (지표), http://localhost:8765 → '학습 결과'
```

## 평가
```bash
P=/data1/hbcho/envs/garf/bin/python
$P GARF/eval_bite.py --exp_name bite_garf_pub --subset test                   # best.ckpt, full·cut
$P GARF/eval_bite.py --exp_name bite_garf_pub --subset test --n_samples 5     # 답 5개: rmse_best(정답을 알 때 상한), spread(답끼리 퍼짐)
$P GARF/eval_bite.py --exp_name bite_garf_pub --subset test --one_step_init --tag _osi   # 원본 eval.sh의 one-step 초기화
```
결과: `runs/eval/{exp}_{subset}_{full|cut}.csv`, `{exp}_{subset}_summary.json`. 뷰어 '학습 결과' 모드에서도 볼 수 있습니다.

### 추론 방식 비교 (`infer_study.py`, 학습 없음)
```bash
$P GARF/infer_study.py --exp_name bite_garf_pub --subset val                          # 6가지 설정 × 답 10개
$P GARF/infer_study.py --exp_name bite_garf_pub --subset test --configs osi1_s20       # 검증에서 고른 설정만 test에서 한 번
```
- 설정: 첫 단계 초기화 끔/켬(`osi0`/`osi1`) × 생성 단계 수 10/20/50. 설정마다 답 10개를 한 번 만들어 저장하고, 고르는 방식은 저장된 답으로 계산합니다.
- 답 고르기(정답 없이): `first`(첫 번째 답), `medoid{K}`(처음 K개 중 다른 답들과 평균 거리가 가장 작은 답), `mean{K}`(K개 자세 평균).
  참고용 상한 `oracle{K}`는 정답에 가장 가까운 답이라 실제로는 쓸 수 없습니다.
- 결과: `runs/eval/infer_study/{exp}_{subset}/` (`summary.csv`, 설정·방식별 세트 지표, 답 K개 자세 `*_samples.npz`).
- 설정은 검증 세트로만 고르고 test는 마지막에 한 번만 씁니다.
- 이 답에 접촉 기반 후처리를 더할 수 있습니다([refine/README.md](../refine/README.md)). 현재 가장 좋은 조합은 `bite_garf_pub_ft` + one-step 초기화 + 20스텝 + 답 1개 + 후처리 `w07_a15_lp`로, test full RMSE 중앙값 0.94 mm, <2 mm 75.7%입니다.

## 결과

### 1단계 (val 428세트, 접촉면 2mm)
| run | 시작 가중치 | best epoch | F1 | 정밀도 | 재현율 |
|---|---|---|---|---|---|
| `contact_pub` | 공개 GARF 인코더 | 89 | 0.753 | 0.68 | 0.84 |
| `contact_scratch` | 없음 | 99 | 0.722 | 0.64 | 0.82 |

### 2단계 run
| run | 1단계 | 2단계 시작 | 학습 | best (검증 RMSE 중앙값) |
|---|---|---|---|---|
| A `bite_garf_pub` | `contact_pub` | 공개 GARF | 인코더 고정, lr 1e-4, 150 epoch (47번) | epoch 144, 1.94mm |
| B `bite_garf_scratch` | `contact_scratch` | 없음 | 인코더 고정, lr 2e-4, 150 epoch (47번) | 27.95mm (실패) |
| ft `bite_garf_pub_ft` | A의 인코더 | A best | 인코더도 학습(×0.1), lr 5e-5, 150 epoch (46번) | epoch 144, 1.72mm |

### test 428세트 (BiTr·RPF와 같은 입력 자세, pose_seed 0)
RMSE는 상악 점의 위치 오차(mm)입니다. 관통은 예측 교합에서 상대 턱을 뚫고 들어간 점 비율의 세트 중앙값이며, 정답은 0%입니다.

**full**
| 모델 | 회전 중앙값 | 이동 중앙값 | RMSE 중앙값 | RMSE 평균 | <1mm | <2mm | <5mm | >10mm | 관통 |
|---|---|---|---|---|---|---|---|---|---|
| BiTr (`bite_n1024`) | 12.6° | 4.87mm | 6.65mm | 8.06mm | 0% | 0.2% | 25.7% | 18.5% | 2.15% |
| RPF (`bite_rpf`) | 8.4° | 3.46mm | 4.23mm | 10.36mm | 1.4% | 14.3% | 59.3% | 19.4% | 0.42% |
| GARF B | 94.5° | 12.21mm | 29.95mm | 30.03mm | 0% | 0% | 0.5% | 92.8% | 1.61% |
| GARF A | 3.7° | 1.64mm | 2.01mm | 2.45mm | 12.4% | 49.1% | 93.2% | 0.2% | 0.22% |
| GARF A + one-step 초기화 | 3.1° | 1.48mm | 1.73mm | 2.17mm | 17.8% | 57.5% | 94.9% | 0.2% | 0.23% |
| GARF ft | 3.4° | 1.42mm | 1.80mm | 2.21mm | 18.5% | 57.2% | 94.9% | 0.2% | 0.09% |
| **GARF ft + one-step 초기화** | **2.9°** | **1.28mm** | **1.57mm** | **1.99mm** | **24.3%** | **64.0%** | **95.6%** | **0%** | **0.09%** |

**cut**
| 모델 | 회전 중앙값 | 이동 중앙값 | RMSE 중앙값 | RMSE 평균 | <1mm | <2mm | <5mm | >10mm | 관통 |
|---|---|---|---|---|---|---|---|---|---|
| BiTr | 12.8° | 4.77mm | 6.29mm | 7.17mm | 0% | 1.2% | 30.6% | 16.4% | 2.14% |
| RPF | 7.2° | 2.95mm | 3.53mm | 8.85mm | 0.2% | 15.4% | 69.9% | 16.4% | 0.39% |
| GARF B | 95.2° | 12.26mm | 29.20mm | 29.32mm | 0% | 0% | 0.5% | 92.3% | 1.40% |
| GARF A | 3.4° | 1.54mm | 1.84mm | 2.30mm | 16.6% | 55.4% | 94.2% | 0.2% | 0.23% |
| GARF A + one-step 초기화 | 2.9° | 1.36mm | 1.57mm | 2.03mm | 20.1% | 63.6% | 95.8% | 0.2% | 0.17% |
| GARF ft | 3.0° | 1.30mm | 1.56mm | 2.07mm | 20.8% | 61.7% | 95.8% | 0% | 0.09% |
| **GARF ft + one-step 초기화** | **2.6°** | **1.20mm** | **1.45mm** | **1.85mm** | **27.8%** | **67.3%** | **96.3%** | **0%** | **0.07%** |

**같은 세트끼리 비교 (RMSE, full / cut)**
- GARF A가 BiTr보다 오차가 작은 세트: 96.5% / 97.2%
- GARF A가 RPF보다 오차가 작은 세트: 86.4% / 83.2%
- GARF ft가 A보다 오차가 작은 세트: 67.1% / 65.9%

**정리**
- GARF는 BiTr·RPF보다 정확합니다. 특히 크게 틀리는 경우(>10mm)가 거의 없습니다. RPF는 약 17~19%가 크게 틀려서 RMSE 평균이 중앙값의 2배를 넘습니다.
- 공개 GARF 가중치에서 출발하는 것이 필수입니다. 처음부터 학습한 B는 150 epoch 동안 회전을 배우지 못했습니다(회전 오차 약 90°).
  - 학습 손실은 학습률이 약 1.2e-4 아래로 내려간 뒤에야 줄었습니다. 그래서 lr 2e-4가 너무 높았을 가능성도 있습니다.
  - 그래도 43.5M denoiser를 3,419세트로 처음부터 학습하기에는 데이터가 부족해 보입니다.
- ft(인코더도 학습)가 A보다 조금 낫고, 관통이 절반 이하로 줄었습니다(0.22% → 0.09%).
- one-step 초기화는 A의 val에서도 나았습니다(`infer_study.py`, full, 20 step, 첫 번째 답: RMSE 중앙값 2.02 → 1.80mm, <2mm 48.6 → 56.5%). 그래서 test에서 고른 것이 아닙니다.
  - ft의 val에서는 따로 확인하지 않았습니다.
- 답 5개 중 고르기(정답 없이 medoid/mean)는 첫 번째 답보다 조금 낫습니다. A val, one-step 초기화 없이: 2.02 → 1.85~1.93mm. one-step 초기화를 켜면 답끼리 거의 같아서(퍼짐 0.2mm) 차이가 없습니다.
- 생성 단계 수(one-step 초기화, A val, 첫 번째 답): 10/20/50 step에서 RMSE 중앙값 1.93/1.80/1.70mm입니다. 50 step은 생성 시간이 20 step의 약 2.3배입니다.
- 한 쌍 처리 시간은 3090에서 약 0.5~0.6초입니다(20 step, 평가 스크립트 기준).
