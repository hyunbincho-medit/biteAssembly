# RPF로 bite assembly 학습

원본: [GradientSpaces/Rectified-Point-Flow](https://github.com/GradientSpaces/Rectified-Point-Flow) (NeurIPS 2025 Spotlight, Apache-2.0).
점마다 조립 후 위치로 가는 속도장을 학습하는 생성 모델(rectified flow)이고, 부품별 자세는 예측 점군에 Procrustes를 맞춰 구합니다.
원본은 `upstream/`에 clone해서 고치지 않고 씁니다(git 제외).

## 폴더
| 경로 | 내용 |
|---|---|
| `upstream/` | 원본 clone (commit 9f076be, git 제외) |
| `make_bite_h5.py` | `data/points/v1` → RPF HDF5 (`data/rpf/bite.hdf5`) |
| `rpf_common.py` | 경로, 학습 데이터셋(`BiteH5Dataset`), 모델 만들기, bitedata 쌍 → RPF 입력, 예측 |
| `train_contact.py` | 1단계: 교합 접촉면 인식 사전학습 (인코더 + 겹침 head) |
| `train_bite.py` | 2단계: flow 학습 래퍼 (공개 가중치에서 이어 학습, Lightning). `--encoder_ckpt`로 1단계 인코더 사용 |
| `eval_bite.py` | 고정 자세 검증/테스트 평가 (공통 지표, mm). 답 K개 평가 지원 |
| `check_bite.py` | 학습 전 검증: 데이터셋 재구성, 정답을 넣으면 오차 0인지 |
| `check_contact.py` | 1단계 검증: 접촉 라벨과 점 순서, 공개 1단계 가중치 적재, 1단계 → 2단계 인코더 옮김 |
| `env/` | `rpf` 환경 설치 스크립트와 정확한 버전 기록 |
| `runs/` | 공개 가중치(`weights/`), 로그(`LOG/`), 체크포인트(`saved_model/`), 평가(`eval/`) (git 제외) |

공통 데이터(점 추출, 분할, 자세, 지표)는 레포 루트의 `bitedata/`를 BiTr와 같이 씁니다.

## 처음 준비 (46번 서버 기준)
```bash
cd /data1/hbcho/biteAssembly
git clone https://github.com/GradientSpaces/Rectified-Point-Flow RPF/upstream
~/miniconda3/envs/bite/bin/python -m bitedata.extract_points --workers 16   # 점·법선 추출 (약 5분, 3.2GB)
bash RPF/env/setup_rpf_env.sh /data1/hbcho/envs/rpf                         # rpf 환경 (약 15분)
/data1/hbcho/envs/rpf/bin/python RPF/make_bite_h5.py                        # HDF5 (3.4GB, 10초)
```
- 점 추출은 세트마다 seed가 정해져 있어 서버가 달라도 결과가 같습니다. 46번에서 다시 뽑은 4,275세트가 47번과 배열 단위로 같음을 확인했습니다.
- 공개 가중치 (anchor-free, 357MB):
  ```bash
  cd RPF/runs/weights
  HF_HOME=/data1/hbcho/tmp/hf_home /data1/hbcho/envs/rpf/bin/python -c \
    "from huggingface_hub import hf_hub_download as d; d('gradient-spaces/Rectified-Point-Flow', 'RPF_base_full_anchorfree_ep2000.ckpt', local_dir='.')"
  ```
  46번은 `~/.cache/huggingface`가 root 소유라 기본 위치에 캐시를 쓰지 못해서 `HF_HOME`을 /data1로 바꿉니다.

### `rpf` 환경
- 주요 버전: Python 3.10, torch 2.5.1+cu124, xformers 0.0.29, flash-attn 2.7.4, pytorch3d 0.7.8, spconv-cu120 2.3.6, lightning 2.5.2
- 정확한 버전: `env/pip_freeze.txt`, `env/conda_list.txt`
- upstream 버전 목록에 충돌이 하나 있습니다(diffusers 0.33.0 ↔ huggingface-hub 0.26.2). huggingface-hub 고정을 빼고 설치합니다.

### HDF5 구조
- 조각 키 `bite/<세트>/<full|cut>`. 부품 `0`=하악(ref), `1`=상악(src). 세트당 턱마다 8,192점과 법선.
- 좌표는 정답(교합) 좌표 mm ÷ 50. RPF는 점군 크기를 모델 입력으로 쓰므로 공개 가중치가 본 물체 크기(1 안팎)에 맞춥니다.
- 분할은 `bitedata/splits/split_v1.csv` 그대로. train 6,838조각 / val 856 / test 856 (세트 × full·cut).

## 원본과 다르게 하는 점 (`rpf_common.py`, 원본 코드는 그대로)
1. **정규화 크기:** 원본은 '조립된 정답 점군'의 최대 좌표로 정합니다. 실제로는 정답을 모르므로 두 턱 각각(자기 중심 기준)의 최대 반지름 중 큰 값을 씁니다. 학습과 평가가 같은 정의입니다.
2. **점 고르기:** 원본은 faces 없는 점군에서 중복을 허용해 뽑습니다. 중복 없이 뽑습니다.
3. **모델 구성:** 인코더의 겹침 예측 head(사전학습 전용, 공개 전체 가중치에 없음)는 만들지 않습니다. 가중치가 빠짐없이 일치합니다.
4. **검증:** 원본 검증(Chamfer, part accuracy) 대신 BiTr와 같은 `bitedata.monitor.ValMonitor`를 씁니다.
5. **로거:** wandb(외부 서버로 기록과 코드를 올림)는 치과 데이터라 쓰지 않습니다. `WANDB_MODE=disabled`, TensorBoard/CSV 로거.

## 학습 전 확인
```bash
P=/data1/hbcho/envs/rpf/bin/python
$P RPF/check_bite.py                                                        # 데이터셋 재구성, 정답 넣으면 오차 0
$P RPF/eval_bite.py --exp_name pretrained --ckpt pretrained --subset val    # 공개 가중치 그대로 (출발점)
```
공개 가중치 그대로(val 428세트): 회전 중앙값 full 142.8° / cut 159.6°, RMSE 중앙값 40.6 / 34.6mm, RMSE<5mm 0%. 치아를 본 적 없어 이어 학습이 필요합니다.

## 학습
```bash
cd /data1/hbcho/biteAssembly
setsid nohup /data1/hbcho/envs/rpf/bin/python -W ignore RPF/train_bite.py --exp_name bite_rpf --epochs 100 \
    --batch_size 8 --seed 0 > RPF/runs/bite_rpf.out 2>&1 < /dev/null &
# 끊겼을 때: 같은 명령에 --resume
```
| 항목 | 값 |
|---|---|
| 시작 가중치 | 공개 anchor-free 전체 (인코더 46M + flow 43M, 인코더도 학습) |
| 데이터 | epoch마다 train 3,419세트 × full·cut = 6,838조각, 턱당 2,500점 |
| 증강 | 전역 무작위 회전, 상악 추가 무작위 회전, 정규화 크기 ×U(0.75, 1.25) |
| 최적화 | AdamW lr 5e-5 → cosine 5%, betas 0.95/0.999, clip 0.5, 16-bit 혼합 정밀도 |
| batch | 8 (4090에서 12.4GB, 0.28s/step, epoch 약 4분). batch 12는 17.6GB, 속도는 비슷 |
| 검증 | epoch 0, 5 epoch마다, 마지막 (val 428세트, 약 3분). 잡음 seed 고정 |
| 저장 | `runs/saved_model/{exp}/`: last.ckpt(매 epoch), best.ckpt(검증 RMSE 중앙값 최소), epoch_XXXX.ckpt(25마다), 각 1.1GB |

조기 종료는 없습니다. 정한 epoch를 끝까지 돌고 best.ckpt를 따로 남깁니다.

## 1단계: 교합 접촉면 사전학습 (선택)
원본 RPF는 2단계로 학습합니다.
1. **인코더 사전학습** (`RPF_base_pretrain`): PTv3 인코더 + 작은 head가 점마다 "조립하면 다른 부품과 맞닿는 점인가"를 맞힙니다 (BCE, 검증 F1).
2. **flow 학습** (`RPF_base_main`): 1단계 인코더에서 시작해 DiT 속도장을 학습합니다.

위 `bite_rpf`는 일반 물체로 1·2단계를 마친 공개 전체 가중치에서 2단계만 이어 학습한 것입니다.
치아로 1단계부터 하려면:
```bash
P=/data1/hbcho/envs/rpf/bin/python
~/miniconda3/envs/bite/bin/python GARF/make_contact_labels.py --workers 16 --stats   # 접촉 거리 (30초, GARF와 공용)
HF_HOME=/data1/hbcho/tmp/hf_home $P -c "from huggingface_hub import hf_hub_download as d; \
  d('gradient-spaces/Rectified-Point-Flow', 'RPF_base_pretrain_ep600.ckpt', local_dir='RPF/runs/weights')"   # 공개 1단계 (185MB)
$P RPF/check_contact.py
setsid nohup $P -W ignore RPF/train_contact.py --exp_name contact_rpf --epochs 200 --batch_size 32 > RPF/runs/contact_rpf.out 2>&1 < /dev/null &
setsid nohup $P -W ignore RPF/train_bite.py --exp_name bite_rpf_c1_e200 --epochs 200 --val_every 10 --save_every 50 \
    --encoder_ckpt RPF/runs/saved_model/contact_rpf/best.ckpt > RPF/runs/bite_rpf_c1_e200.out 2>&1 < /dev/null &
```
| 항목 | 1단계 `train_contact.py` |
|---|---|
| 모델 | upstream `PointCloudEncoder` 그대로 (PTv3 46.2M + LayerNorm + 64→16→1 head) |
| 라벨 | 정답 교합에서 상대 턱 full 8,192점까지 2 mm 미만 → 1 (GARF 1단계와 같은 정의, `data/garf/contact_v1`). 비율 full 12.5%, cut 16.1% |
| 시작 가중치 | 공개 `RPF_base_pretrain_ep600.ckpt` (인코더 + head). 그대로 쓰면 치아 접촉면 F1 0.12~0.15 |
| 데이터·증강 | 2단계와 같음. 검증은 val 세트 × full·cut, 세트마다 난수 고정 (전역 회전 포함, 매번 같은 자세) |
| 최적화 | AdamW lr 1e-4 (weight decay 1e-5) → cosine 5%, clip 1.0, 16-bit 혼합 정밀도 |
| batch / 메모리 | 32 / 6 GB, step 약 0.17초 |
| 저장 | `saved_model/{exp}/`: best.ckpt(검증 F1 최대), last.ckpt |

- 원본과 다른 점은 라벨 하나입니다. 원본은 조립 점군에서 다른 부품까지 거리 ≤ 기준(정규화 단위)으로 그때그때 계산하고,
  여기서는 저장된 거리(mm, 상대 턱 full 점 기준)를 씁니다. 그래서 크기 증강과 무관하게 2 mm입니다.
  두 방식의 라벨은 98~99% 같습니다(`check_contact.py`).
- 2단계에서 `--encoder_ckpt`를 주면 인코더 486개 텐서만 1단계 것으로 바꾸고, DiT는 공개 가중치에서 시작합니다. 인코더도 같이 학습합니다.
- 참고: upstream README는 "2단계에서 인코더를 고정한다"고 쓰지만, 공개 전체 가중치의 인코더는 공개 1단계 인코더와 486개 텐서가 모두 다릅니다.
  공개 모델도 2단계에서 인코더를 같이 학습했습니다(코드 기본값 `frozen_encoder=False`).

## 모니터링 (BiTr와 같음)
- 텍스트: `runs/bite_rpf.out`, `runs/LOG/{exp}/log.txt`의 `[train]`, `[val]` 줄
- TensorBoard (`runs/LOG/{exp}`): train_epoch/loss, sys/*(epoch 시간, GPU 메모리, lr, NaN), val_mm/*, val_success/*, val_occlusion/*, val_full/*, val_cut/*
- 3D 뷰어 '학습 결과' 모드: run 목록에 `RPF/bite_rpf`가 나옵니다 (`pred/val_epoch_XXXX.csv`)
- 46번 서버에서 띄우고 PC에서 SSH 터널로 봅니다 (47번 BiTr와 다른 로컬 포트):
  ```bash
  # 46번
  setsid nohup /data1/hbcho/envs/rpf/bin/tensorboard --logdir RPF/runs/LOG --port 6006 --host 127.0.0.1 > RPF/runs/tensorboard.out 2>&1 &
  setsid nohup ~/miniconda3/envs/bite/bin/python -m bitedata.viewer --port 8765 > /data1/hbcho/viewer_8765.log 2>&1 &
  # PC
  ssh -f -N -L 16007:127.0.0.1:6006 -L 8766:127.0.0.1:8765 hbcho@<46번 주소>
  # 브라우저: TensorBoard http://localhost:16007, 뷰어 http://localhost:8766
  ```

## 평가
```bash
P=/data1/hbcho/envs/rpf/bin/python
$P RPF/eval_bite.py --exp_name bite_rpf --subset test                 # best.ckpt, full·cut
$P RPF/eval_bite.py --exp_name bite_rpf --subset test --n_samples 5   # 답 5개: rmse_best(정답을 알 때 상한), spread(답끼리 퍼짐)
```
결과: `runs/eval/{exp}_{subset}_{full|cut}.csv`, `{exp}_{subset}_summary.json`. 뷰어 '학습 결과' 모드에서도 볼 수 있습니다.
