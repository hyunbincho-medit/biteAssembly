# Eda로 bite assembly 학습 (T-013)

원본: [wzm2256/Eda](https://github.com/wzm2256/Eda) ("Equivariant Flow Matching for Point Cloud Assembly", arXiv 2505.21539).
**원본 저장소에는 라이선스 표기가 없습니다.** 2026-12-18 사용자 승인에 따라 코드와 공개 가중치는 **사내 연구용으로만** 씁니다. 재배포하거나 제품(desktop 등)에 포함하지 않습니다.
원본 코드는 이 레포에 복사하지 않습니다. `upstream/`에 clone하고 고치지 않은 채 import해서 씁니다(git 제외).

Eda는 조각마다 SE(3) 자세를 등변 벡터장으로 생성합니다(flow matching). 조각을 따로 회전·이동해도 결과가 같이 따라 움직입니다.
bite에서는 조각 0이 하악, 조각 1이 상악입니다. 출력은 상악 입력에서 하악 입력으로 가는 변환(bitedata 규약)으로 바꿔서 평가합니다.

## 폴더
| 경로 | 내용 |
|---|---|
| `upstream/` | 원본 clone (commit 1bcbebe, 라이선스 없음, 고치지 않음, git 제외) |
| `eda_common.py` | 경로, bitedata 쌍 → Eda 조각 변환(좌표 약속은 파일 머리말), 데이터셋, 모델 만들기·가중치 점검 적재, 생성 루프 |
| `check_bite.py` | E001 점검: 가중치 해시·호환, 좌표 복원, noise σ, GT 누수, 등변성, zero-shot, 메모리 |
| `train_bite.py` | 학습(미세조정·Scratch). upstream train_epoch과 같은 손실·최적화·EMA, 검증은 val만. `--init_ckpt`(체크포인트에서 새 실험), `--lr_sched cosine`(기본 고정) |
| `eval_bite.py` | val/test 평가(test는 `--allow_test`일 때만), BiTr·RPF·GARF와 같은 결과 형식 |
| `infer_study.py` | 추론 비교: 시간 격자(lin·poly·exp) × 적분 차수 × 단계 수 × 답 K개 고르기(first·medoid·mean, 참고 oracle). 답 K개 저장 |
| `refine_eda.py` | infer_study 답에 접촉 기반 후처리(`bitedata/refine.py`, `refine/apply_garf.py` 함수 재사용) × 고르기(minE 포함) |
| `refine_select.py` | 후처리 설정 1개에 대해 후처리 전·후 자세를 저장하고, 후처리 뒤 자세끼리 거리로 답 고르기(medoidP·rmedoidP·modeP) 비교(T-013 E013, 기각) |
| `env/` | `eda` 환경 설치 스크립트와 정확한 버전 기록 |
| `runs/` | 공개 가중치(`weights/LOG/`), 로그(`LOG/`), 체크포인트(`saved_model/`), 점검(`check/`) (git 제외) |

## 처음 준비 (46번 서버 기준)
```bash
cd /data1/hbcho/biteAssembly
git clone https://github.com/wzm2256/Eda Eda/upstream && git -C Eda/upstream checkout 1bcbebe
bash Eda/env/setup_eda_env.sh /data1/hbcho/envs/eda          # torch 2.2.0+cu118, PyG 2.5.3 (약 5분)
mkdir -p Eda/runs/weights && cd Eda/runs/weights
/data1/hbcho/envs/eda/bin/gdown 19VVOxv-IAoG-AJP_PDSuS6sVRCdcf7Uv -O LOG.zip && unzip LOG.zip   # 원본 README의 Google Drive
```
- LOG.zip SHA-256 `0d866cc7850fe42858891f1b8d28451f72d3a971700d1dd38c9fc4b6204f51bb` (198,028,704 B). 안에 `LOG/{BB,Match2L,Match2Z,kitti3,kitti4}/last.pt`가 있습니다.
- 데이터셋 zip(BB_preload, match0.05, kitti)은 받지 않습니다.

## 공개 가중치에 대해 확인한 사실 (E001)
- 5종 모두 같은 구조이고 현재 코드 기준 4.25M 파라미터입니다. 입력은 법선 1채널, L=2입니다.
- 저장 파일에는 `epoch 0`, `noise_sigma 0.0`이 들어 있고 optimizer 상태는 비어 있습니다. 학습 σ는 a.txt에서 가져옵니다(Match2L 0.11, Match2Z 0.49, BB 0.14, kitti 0.47).
- EMA 가중치는 kitti3에만 있습니다.
- v0.1 코드에 없는 `index_emb.*`, `up_blocks.*` 키 259개(3.39M)가 남아 있습니다.
  - 이 모듈들의 LayerNorm 값은 초기값(1, 0) 그대로입니다. 학습 forward에 쓰이지 않은 것으로 판단합니다(원본 DDP가 `find_unused_parameters=True`).
  - 원본 test는 `strict=False`로 읽습니다. 여기서는 빠진 키 0개, 형상 불일치 0개를 확인한 뒤 남는 키가 위 두 모듈뿐일 때만 적재합니다(`load_checked`).

## 원본과 다르게 하는 점
1. **데이터**: Match2의 평면 자르기와 jitter 대신 bitedata 공통 증강을 씁니다(턱별 SO(3), ±10mm, base 컷 50%). 조각 중심 빼기와 두 조각 이동 평균 빼기는 원본과 같습니다.
2. **noise σ**: 원본 `get_data_std`와 같은 식으로 우리 train에서 잰 0.085를 씁니다(full 0.096, cut 0.073). 미세조정과 Scratch에 같게 씁니다.
3. **검증과 선택**
   - 원본은 학습 중 'test' 분할로 평가하고 best를 회전 오차 **최대값**으로 고릅니다(`score_ema > best_score`, 버그로 보임).
   - 여기서는 val만 씁니다. 선택 기준은 full val 상악 RMSE 중앙값의 최소값이고, 차이가 1e-3 mm 이하이면 회전 중앙값이 작은 쪽, 그래도 같으면 앞 epoch를 고릅니다.
4. **생성 정밀도**: 원본 test는 적분 전체를 fp16 autocast로 돌립니다. 여기서는 모델 forward만 fp16이고 자세 상태는 float32입니다.
5. **생성 잡음**: 초기 g0은 (seed, 세트 이름, 답 번호)로 정합니다. 배치 구성이 달라도 같은 잡음이 나옵니다. 분포는 원본 `random_SE3`와 같습니다(회전은 각도 균일, 이동은 σ 정규분포에서 평균을 뺌). 원본 a.txt의 test처럼 기본 이동 잡음은 0입니다.
6. **가중치 적재**: DDP `module.` 접두사를 떼고 위 점검을 거쳐 적재합니다.
