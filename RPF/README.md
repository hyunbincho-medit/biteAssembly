# RPF로 bite assembly 학습

원본: [GradientSpaces/Rectified-Point-Flow](https://github.com/GradientSpaces/Rectified-Point-Flow) (NeurIPS 2025 Spotlight, Apache-2.0).
점마다 조립 후 위치로 가는 속도장을 학습하는 생성 모델(rectified flow)이고, 부품별 자세는 예측 점군에 Procrustes를 맞춰 구합니다.
원본은 `upstream/`에 clone해서 고치지 않고 씁니다(git 제외).

## 폴더
| 경로 | 내용 |
|---|---|
| `upstream/` | 원본 clone (commit 9f076be, git 제외) |
| `make_bite_h5.py` | `data/points/v1` → RPF HDF5 (`data/rpf/bite.hdf5`) |
| `env/` | `rpf` 환경 설치 스크립트와 정확한 버전 기록 |
| `runs/` | 공개 가중치(`weights/`), 로그, 체크포인트 (git 제외) |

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

## 주의
- upstream 기본 로거는 wandb(외부 서버로 기록과 코드를 올림)입니다. 치과 데이터라 쓰지 않습니다. 실행할 때 `WANDB_MODE=disabled`를 두고, 학습 래퍼에서는 TensorBoard/CSV 로거로 바꿉니다.
