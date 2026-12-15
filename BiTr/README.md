# BiTr로 bite assembly 학습

원본: [wzm2256/BiTr](https://github.com/wzm2256/BiTr) (NeurIPS 2024, SE(3)-bi-equivariant Transformer). 저장소에 LICENSE가 없어서 코드를 이 레포에 복사하지 않고 `upstream/`에 따로 clone해서 씁니다(git 제외).

## 폴더
| 경로 | 내용 |
|---|---|
| `upstream/` | 원본 clone (commit 999e43f, 고치지 않음, git 제외) |
| `bite_dataset.py` | 우리 데이터 → BiTr 입력 (`BitePairDataset`, `BiteGraph`) |
| `bitr_common.py` | 경로 설정, 모델 만들기, 한 쌍 예측 |
| `train_bite.py` | 학습 래퍼. upstream `train.py`의 데이터셋 자리에 `BiteGraph`를 끼워 넣음 |
| `eval_bite.py` | 고정 자세 검증/테스트 평가 (공통 지표, mm) |
| `runs/` | 로그(`LOG/`), 체크포인트(`saved_model/`), 평가 결과(`eval/`) (git 제외) |

공통 데이터(점 추출, 분할, 자세, 지표)는 레포 루트의 `bitedata/`에 있습니다. 다른 모델도 같은 것을 씁니다.

## 처음 준비 (47번 서버 기준)
```bash
cd /data1/hbcho/biteAssembly
git clone https://github.com/wzm2256/BiTr BiTr/upstream            # 원본 코드
~/miniconda3/envs/bite/bin/python -m bitedata.extract_points --workers 16   # 점·법선 추출 (약 10분, 3.2GB, data/points/v1/)
# 분할 CSV(bitedata/splits/split_v1.csv)는 git에 들어 있음. 다시 만들 때만: python -m bitedata.make_split
```

### `bitr` 환경
기존 `bite` 환경(torch 2.14)은 dgl과 맞지 않아 모델 전용 환경을 따로 둡니다. 47번 서버에는 `/data1/hbcho/envs/bitr`에 있습니다.
```bash
bash BiTr/env/setup_bitr_env.sh /data1/hbcho/envs/bitr      # 다른 서버에서도 같은 순서로 설치
```
- 정확한 버전: `env/pip_freeze.txt`, `env/conda_list.txt`
- 주요 버전: Python 3.10, torch 2.4.1+cu124, dgl 2.4.0+cu124, torch_scatter/torch_cluster(pt24cu124), escnn 1.0.11, py3nj 0.2.1, numpy 1.26, open3d 0.20
- 설치하며 막힌 곳과 해결법은 스크립트 주석에 적었습니다.
  - dgl 파일 직접 설치
  - py3nj는 시스템 glibc로 빌드. py3nj가 없으면 escnn 수치 계산 경로가 최신 scikit-learn에서 오류가 납니다
  - 캐시를 /data1로 돌림

### 원본 코드와 최신 dgl의 차이 보완
원본 `Model/KeyExtraction.py`가 GPU 그래프에 CPU 텐서로 `set_batch_num_nodes/edges`를 부르는데, dgl 2.x는 장치가 다르면 오류를 냅니다.
원본은 고치지 않고, `bitr_common.py`가 import될 때 값을 그래프 장치로 옮겨 주는 래퍼를 씌웁니다.

## 학습
```bash
cd /data1/hbcho/biteAssembly
P=/data1/hbcho/envs/bitr/bin/python
$P BiTr/train_bite.py --exp_name bite_n1024 --num_points 1024 --batch_size 8 --num_workers 8 \
    --num_epochs 200 --save_model 1 --save_freq 20
tensorboard --logdir BiTr/runs/LOG
```
- BiTr 인자(`upstream/args.py`)는 그대로 씁니다. `--return_normals`는 기본 1로 들어갑니다.
- 우리 인자 (`bite_dataset.CONFIG`)

| 인자 | 기본 | 뜻 |
|---|---|---|
| `--cut_prob` | 0.5 | base 컷 버전을 쓸 확률 (증강) |
| `--rot_mode` | so3 | 턱마다 무작위 회전: so3(전 방향) / small(±max_deg) / none |
| `--trans_mm` | 10 | 턱마다 무작위 이동 범위 ±mm (중심을 뺀 뒤) |
| `--scale_mm` | 50 | 모든 세트를 이 값으로 나눔 |
| `--pose_seed` | 0 | 검증/테스트 고정 자세 seed |
| `--limit` | 0 | 분할마다 앞에서 몇 세트만 (시험용) |

- 학습 중 평가(5 epoch마다)는 **검증 분할**로 하고, 회전 오차가 가장 작은 모델을 `runs/saved_model/{exp}_best.pt`에 저장합니다(upstream 동작).
- upstream 로그의 `Rot error`는 도, `trans error`는 **scale_mm로 나눈 단위**입니다(×50 하면 mm).

## 평가
```bash
$P BiTr/eval_bite.py --exp_name bite_n1024 --subset test        # full·cut 두 버전
```
- 결과: `runs/eval/{exp}_{subset}_{full|cut}.csv`(세트별), `runs/eval/{exp}_{subset}_summary.json`
- 지표(`bitedata/metrics.py`): 회전 오차(°), 이동 오차(mm, 상악 중심 위치), 상악 점 RMSE(mm), 근사 교합 지표(접촉 비율, 파고듦 비율, 부호 거리 1분위). 저장된 8,192개 점 전체로 계산하므로 학습 점 수가 달라도 비교할 수 있습니다.
- ICP 미세 정합(upstream `--icp finetune`)은 쓰지 않습니다. 상악·하악은 같은 면이 겹치는 것이 아니라 맞닿는 면이라, ICP는 상악을 하악 표면에 겹치도록 끌어당깁니다.
