# bite assembly 학습 데이터 정리 (meditMesh 5,000세트)

최종 갱신: 2026-12-15. `data/eda_out/clean_all/`의 CSV가 학습 데이터의 기준입니다.
이 문서의 상대 경로는 모두 레포 루트(`/mnt/d/repo_AI/biteAssembly`) 기준입니다.
CSV는 모두 `utf-8-sig`(BOM)로 저장되어 있습니다. pandas로 읽을 때 `encoding='utf-8-sig'`를 쓰세요.

```
biteAssembly/
├─ README.md                         이 문서
├─ requirements.txt                  numpy, lz4
├─ meditmesh/                        meditMesh 읽기 (2장)
├─ bitedata/                         모델 공통 데이터: 점 추출, 분할, 입력 자세, 평가 지표, 3D 뷰어 (10장)
├─ refine/                           접촉 기반 후처리: 확인·적용 스크립트 (refine/README.md)
├─ align/                            정리에 쓴 코드 (8장)
│  └─ cache_all/seg/                 치아 분할 결과 (6장, git 제외)
├─ data/
│  ├─ Scan for Labs Scan data/       원본 스캔 (git 제외)
│  ├─ points/v1/                     미리 뽑은 점·법선 (10장, git 제외)
│  └─ eda_out/clean_all/             학습 기준 CSV (3장)
└─ docs/                             학습에 필요 없는 자료: 백업, 검토 이미지, 뷰어, 원본 zip (git 제외)
```

## 1. 한눈에 보기

| 항목 | 값 |
|---|---|
| 원본 세트 | 5,000 |
| **학습 세트** | **4,275** (`training_sets.csv`) |
| 제외 세트 | 725 (`excluded_final.csv`) |
| 세트 구성 | 상악(upperJaw), 하악(lowerJaw), 교합(Occlusion) meditMesh 3개 |
| 정답(GT) | 원본 파일의 xform을 적용한 좌표에서 상악·하악이 이미 교합 상태로 놓여 있음 |
| 원본 위치 | `/mnt/d/repo_AI/biteAssembly/data/Scan for Labs Scan data/MED-95-202611-20005828/{set}/` |

## 2. 메쉬 읽기

레포의 `meditmesh/` 패키지로 읽습니다. 필요한 패키지는 `numpy`, `lz4`뿐입니다(`pip install -r requirements.txt`).
레포 루트를 `sys.path`에 넣거나 레포 루트에서 실행하세요.

```python
from meditmesh import load_mesh, load_set

v, f = load_mesh(path)                     # v (N,3) float64 mm, f (M,3) int64. xform 적용 = GT 교합 상태
v, f, M = load_mesh(path, apply_xform=False, return_xform=True)   # 파일 원래 좌표와 4x4 xform

s = load_set('set_0001_case132878714')     # {'upper': (v, f), 'lower': (v, f), 'occlusion': (v, f)}
s = load_set(name, jaws=('upper', 'lower'), data_root='/data1/.../MED-95-202611-20005828')
```

- `load_set`의 기본 경로는 레포 안의 `data/Scan for Labs Scan data/MED-95-202611-20005828/`와 `data/eda_out/clean_all/training_sets.csv`입니다.
  제외 세트 이름을 넣으면 `KeyError`가 납니다.
- 디코더(`meditmesh/_decoder/`)는 `medit-platform/python-mesh-decoder`(커밋 40f43a0)를 복사한 것입니다.
  원본과 결과가 같음을 확인했습니다(8세트 × 3파일, 정점·면·xform 완전 일치).
  이 데이터에는 텍스처·정점 색이 없어서 `jpeg4py`는 필요 없습니다.
- `align/` 아래 기존 스크립트는 원본 `mesh_decoder` 패키지(PC의 meditmesh 환경)를 그대로 씁니다.
- 파일 경로는 `training_sets.csv`의 `upper_file`, `lower_file`, `occlusion_file` 열을 **그대로** 쓰세요.
  상하악이 바뀐 1세트(set_1338)도 이 열에 이미 올바른 파일이 들어 있습니다.
- 단위는 mm입니다.

## 3. 파일 목록 (`data/eda_out/clean_all/`)

### 3.1 `training_sets.csv` (4,275행): 학습에 쓸 세트
| 열 | 설명 |
|---|---|
| set | 세트 폴더 이름 (예: `set_0001_case132878714`) |
| upper_file / lower_file / occlusion_file | 세트 폴더 안 파일명. 상하악 교체가 이미 반영돼 있음 |
| swap_upper_lower | 원본에서 상하악 레이블이 뒤바뀌어 교체한 세트 (True 1세트) |
| orientation_flipped | 원본 스캔 좌표가 위아래로 뒤집혀 있는 세트 (True 107세트). 레이블과 GT 관계는 정상 |
| 판정유형 | 사용 가능 4,167 / 방향 뒤집힘 107 / 상하악 뒤바뀜 1 |

### 3.2 `excluded_final.csv` (725행): 제외한 세트와 사유
| 판정유형 | 세트 수 | 내용 |
|---|---|---|
| 상하악 간격 큼 | 288 | 상하악이 떨어져 있어 교합 관계 없음 |
| 확인 필요 | 245 | 1차 검사에서 판정 보류 → 일괄 제외 |
| bite·악궁 중복 | 50 | 교합 스캔과 악궁 스캔이 같은 형상 등 |
| 좌표 방향 이상 | 42 | 임의 회전된 좌표 |
| 데이터 불량 / 형상 불량 | 23 / 23 | 메쉬 손상, 비정상 형상 |
| 정합 실패 | 15 | 교합 스캔과 악궁이 정합되지 않음 |
| 교합 어긋남 | 22 | 상하악 메쉬가 서로 깊게 파고듦 (원본 교합정렬 안 됨) |
| 교합 어긋남 (치아 파고듦) | 2 | 치아가 상대 턱을 2mm 넘게 파고듦 |
| 정렬 방향 불일치 | 9 | 정렬 모델이 원본 방향과 반대로 위아래를 뒤집음 |
| 정렬 위아래 뒤집힘 | 2 | 보정 후에도 상악이 하악 아래 |
| base 컷 치아 손상 | 4 | base 컷에서 치아가 잘림 (교합 어긋남 의심) |

### 3.3 `align_transforms_all.csv` (4,275행): 스캔 방향 정렬 행렬
- ai-modules의 정렬 모델(`modules.alignement.predict.inference_align_model`)을 턱마다 돌린 결과입니다.
- `lower_m00..m33`, `upper_m00..m33`: 4×4 행렬(행 우선). 원본 좌표(xform 적용 후)를 정렬 좌표로 보냅니다.
  `v_aligned = v @ M[:3,:3].T + M[:3,3]`
- 정렬 좌표: 교합평면이 대략 수평(+Y가 하악→상악 방향).
- `status`의 '확인 필요'(2,325세트)는 상악·하악 행렬 회전 차이가 10°를 넘거나 이동 차이가 5mm를 넘는다는 뜻입니다.
  **품질 지표로는 신뢰도가 낮습니다** (정상 세트도 많이 포함).
- `score_lower`, `score_upper`: 모델 확신도. 중앙값 약 0.55이고, 0.2 미만이면 오류 가능성이 큽니다.
- 방향 불일치 세트는 모두 제외했으므로 남은 세트에는 180° 보정이 필요 없습니다(`flip_mismatch` 모두 False).

### 3.4 `base_cut_params.csv` (4,275행): base(받침대·교합기) 제거 규칙
메쉬를 따로 저장하지 않고 숫자만 저장했습니다. **원본 좌표(xform 적용 후, 정렬 전) 기준**입니다.
`align/base_cut_apply.py`(numpy만 사용)로 적용합니다.

```python
import sys; sys.path.insert(0, '/mnt/d/repo_AI/biteAssembly/align')
from base_cut_apply import cut_mask, apply_cut
row = params_df.set_index('set').loc[set_name]
v_cut, f_cut = apply_cut(v, f, row, 'lower')   # 잘린 메쉬 (세 꼭짓점이 모두 남은 면만, 정점 번호 재배열)
keep = cut_mask(v, row, 'upper')                # 정점별 남김 여부 (bool)
```

규칙: 교합평면 원점 `p0`, 법선 `n`(하악→상악), 평면 축 `e1`, `e2 = n × e1`.
- 상악은 `h=(v-p0)·n < upper_d`, 하악은 `-h < lower_d`인 정점만 남깁니다.
- method가 `B1`(상악 4,152 / 하악 4,167)이면 치아 범위 상자 `x_min<x<x_max`, `z_min<z<z_max` 안쪽만 추가로 남깁니다.
  d = 치아 깊이(99분위) + 3mm, 상자 = 치아 범위(1~99분위) ± 10mm.
- method가 `A13`(상악 123 / 하악 108, 치아 분할 실패)이면 d = 13mm 평면만 씁니다.
- 남는 정점 비율 중앙값: 상악 0.86, 하악 0.85.

**주의: 교합평면을 정답 교합 상태(상하악 접촉점)에서 구했습니다.**
학습 데이터 정제와 증강에는 써도 되지만, 배포 때는 정답을 모르므로 이 방식 그대로는 재현할 수 없습니다.

### 3.5 `base_cut_qc.csv` (4,275행): 컷·교합 점검 지표
| 열 | 설명 |
|---|---|
| upper/lower_keep | 남는 정점 비율 |
| upper/lower_seg_ok | 치아 분할 성공 여부 (False면 A13) |
| normal_fallback | 교합평면 법선을 수평면으로 대체 (297세트) |
| bite_pen_n, bite_pen_p01 | 메쉬 전체 기준 상하악이 1mm 넘게 파고든 정점 수, 부호 거리 1분위(mm) |
| bite_misaligned | bite_pen_n ≥ 1000 그리고 p01 < −2mm (71세트) |
| bite_review | bite_pen_n ≥ 1000 (139세트). **교합 품질 확인이 끝나지 않은 세트** |

메쉬 전체 지표는 교합기 부품끼리 겹쳐도 커집니다. 치아 기준 지표는 아래 5장을 보세요.

### 3.6 기타
- `orientation_flipped.csv` (107행): 방향 뒤집힘 세트 상세
- `label_swap_train.csv` (1행): 상하악 교체 세트 (set_1338)
- `set_summary.csv` (5,000행): 전체 세트의 1차 검사 지표와 재분류 기록(`재분류 2026-12-09`, `재분류 2026-12-11` 열)
- `tooth_pen_all.csv` (437행): 치아 파고듦 재측정 결과 (5장)
- 학습에 필요 없는 자료(단계별 백업, 육안 검토 이미지, 3D 뷰어, 파일럿·점검 결과, 원본 zip)는 레포 루트의 `docs/`로 옮겼습니다. 원래 폴더 구조를 유지합니다(예: `docs/eda_out/clean_all/backup_20261211/`). git에서는 제외됩니다.

## 4. 좌표 정규화 상태
**단위는 mm로 통일되어 있지만, 중심과 방향은 정규화되어 있지 않습니다.** 원본 좌표(xform 적용 후)를 그대로 입력으로 쓰지 말고, 턱마다 독립적으로 전처리하세요(7장).

| 항목 | 상태 | 수치 (학습 세트 기준) |
|---|---|---|
| 크기 | 통일 | 실제 mm 단위라 세트 간 크기가 일관됨 |
| 위아래 축 | 대체로 정렬 | 정상 4,168세트: 교합평면 법선이 +Y에서 벗어난 각도 중앙값 7°, 95% 20°, 99% 27° 이내. **방향 뒤집힘 107세트는 약 170°**(거꾸로) |
| 앞뒤 방향(수평 회전) | 제각각 | +Z 기준 15° 이내 53%, 15~45° 15%, **45~90° 26%**, 90° 초과 6% |
| 중심 위치 | 정규화 안 됨 | 교합평면 원점이 좌표 원점에서 중앙값 17mm, 95% 44mm, 최대 212mm. 축마다 대략 ±30mm 범위 |

측정 방법과 한계:
- 위아래 축과 중심: `base_cut_params.csv`의 교합평면 법선 `n`과 원점 `p0`(4,275세트 전부). 법선을 구하지 못해 ±Y로 대체한 297세트가 있어서, 위아래 축 수치는 실제보다 조금 좋게 나왔을 수 있습니다.
- 앞뒤 방향: `align_transforms_all.csv`의 하악 정렬 행렬에서 수평 회전 각도를 구했습니다(정상 방향이고 score ≥ 0.2인 4,108세트).
  표본 200세트에서 앞니·어금니 위치(FDI)로 따로 추정한 결과와 교차 확인했습니다. 표본에서 60° 넘게 벗어난 세트는 정렬 행렬로도 모두 37~88° 돌아가 있어서, FDI 오류가 아니라 실제로 방향이 다른 것입니다.
- 방향 뒤집힘 107세트는 원본 좌표만 거꾸로일 뿐 상하악 관계는 정상입니다. 7장의 전처리를 쓰면 그대로 학습에 써도 됩니다.

원본 좌표를 그대로 입력하면 안 되는 이유:
1. **정답 노출**: 원본 좌표 자체가 정답 교합 상태입니다.
2. **방향 편향**: 정답 노출을 막으려고 한 턱만 움직이면, 다른 턱에 남은 제각각인 원본 방향 때문에 모델이 일관된 기준을 배우기 어렵습니다.
3. **중심 차이**: 중심이 수십 mm씩 달라 이동 예측의 범위가 쓸데없이 커집니다.

턱마다 독립적으로 전처리하면 원본 좌표가 정규화되어 있지 않아도 문제가 없습니다. 정답(상악↔하악 상대 변환)은 좌표계를 어떻게 잡든 변하지 않기 때문입니다.

## 5. 아직 결정하지 않은 교합 품질 후보 (학습 세트에 포함된 상태)
치아 정점이 상대 턱 메쉬 표면을 파고든 정도로 다시 잰 결과입니다.
결과 파일: `data/eda_out/clean_all/tooth_pen_all.csv` (`tooth_pen_n`, `tooth_pen_p01`), 뷰어 `docs/eda_out/base_cut_all_v2/tooth_pen/tooth_pen_viewer.html`.

| 구분 | 세트 수 | 기준 |
|---|---|---|
| 치아 기준 걸림 | 29 | tooth_pen_n ≥ 1000 그리고 tooth_pen_p01 ≤ −2mm |
| 기준선 근처 | 16 | 500~999개 & ≤ −2mm, 또는 1000개 이상 & −1.5~−2mm |
| 치아 측정 불가 + 메쉬 기준 초과 | 6 | 치아 분할 부족 |

제외 세트 중 치아 파고듦이 거의 없는 되돌릴 후보도 6세트 있습니다(set_1686, set_2172, set_4370, set_2240, set_3414, set_1586).
아직 결정하지 않았습니다. 엄격하게 하려면 학습 때 위 29세트를 빼세요.

## 6. 부가 자료
- 치아 분할 결과: `align/cache_all/seg/{set}.npz`
  - `upper_fdi`, `lower_fdi`: 정점별 FDI 번호(uint8, 0 = 치아 아님), 원본 메쉬 정점 순서와 같음
  - `files`: 원본 파일명 JSON
  - FDI 번호 후처리를 끈 상태(`used_post_process_fdi=False`)라 **번호 자체는 신뢰도가 낮고, 치아/비치아 구분만 쓰는 것을 권합니다.**
  - 받침대·교합기 핀에 치아 라벨이 잘못 붙는 경우가 있습니다.
  - 제외 세트도 포함되어 있습니다.
- 정점 순서는 디코더가 내놓는 순서에 묶여 있습니다. 원본 파일이나 디코더가 바뀌면 base 컷 숫자와 분할 결과를 다시 만들어야 합니다.

## 7. 학습 시 권장 사항 (논의 결과)
1. **정답과 입력을 분리하세요.** 정답은 원본(GT) 좌표에서의 상악↔하악 상대 변환입니다.
   상악과 하악에 **같은** 정렬 행렬을 적용하면 입력에 정답 위치가 그대로 드러나므로, 입력은 턱마다 **독립적으로** 자세를 정하세요.
2. **정렬은 회전 증강의 출발 자세로만** 쓰세요. 정렬 모델은 간혹 틀립니다(위아래 뒤집힘 약 0.4%, 낮은 score).
   턱마다 따로 무작위 회전·이동 증강을 주세요. 배포에서 정렬 모델을 쓰면 작은 범위, 안 쓰면 전 방향 회전을 권합니다.
   모델 종류에 따라서도 다르게 잡으세요.
   - 회전 등변 모델(BiTr 등): 턱마다 무작위 SO(3) 전체 회전. 구조상 회전에 영향을 받지 않으므로 손해가 없습니다.
   - 일반 모델(PointNet 계열 등): 전 방향 회전은 학습이 어렵습니다. 정렬 모델로 표준 자세에 맞춘 뒤 작은 범위(예: ±15°)로만 흔드세요. 정렬 모델이 가끔 틀리는 문제도 이 흔들기로 어느 정도 버팁니다.
3. **base 컷은 증강으로** 쓰세요. 예를 들어 샘플마다 50% 확률로 `apply_cut`을 적용하면, 배포 입력에 base가 있든 없든 대응할 수 있습니다.
   배포에서 컷을 하기로 하면, 정답 없이 턱 하나만으로 자르는 방법(그 턱의 치아 분할로 교합면 추정)을 따로 만들어야 합니다.
4. 교합(Occlusion) 스캔 파일은 이 정리 과정에서 쓰지 않았습니다. 학습 입력으로 쓸지는 별도 판단이 필요합니다.
5. **중심과 크기를 맞추세요** (4장 참고). 턱마다 자기 점들의 중심을 원점으로 옮기고, 모든 세트를 같은 상수(예: 50mm)로 나누세요.
   세트마다 따로 크기를 정규화하면 실제 크기 정보가 사라지므로 하지 마세요.
6. **정답 행렬은 입력 변환을 모두 반영해 다시 계산하세요.** 기준 턱(ref)과 움직일 턱(src)에 적용한 변환을 각각 `T_ref`, `T_src`라 하면 정답은 `T_gt = T_ref · T_src⁻¹`입니다. 평가할 때는 크기 상수를 곱해 mm로 되돌리세요.
7. **모델끼리 비교할 때는 테스트 입력 자세를 seed로 고정하세요.** 그래야 모든 모델이 같은 입력으로 평가됩니다.

## 8. 관련 코드 (`align/`)
| 파일 | 역할 |
|---|---|
| decode_sample.py | meditMesh 디코딩 → npz 캐시 (meditmesh 환경) |
| align_sample.py | 정렬 모델 실행 → 정렬 행렬 CSV (align 환경) |
| teeth_seg.py | 치아 분할 → 정점별 FDI (venv `/home/hbcho/venvs/teethseg`) |
| base_cut_params.py | base 컷 숫자·점검 지표 계산 (sap 환경) |
| base_cut_apply.py | CSV로 컷 적용 (numpy만) |
| run_base_cut_all.py | 전체 세트 청크 드라이버 (`--params-only`로 컷 숫자만 재계산) |
| bite_tooth_pen.py | 치아끼리 파고듦 측정 |
| build_qc_html.py | 점검용 HTML 뷰어 (재실행하려면 디코딩 캐시를 다시 만들어야 함. 2026-12-15에 캐시 삭제) |

## 9. 학습 서버 환경
세 서버 모두 conda 환경 `bite`를 같은 구성으로 만들고 GPU 연산을 확인했습니다(2026-12-15).
Python 3.10, torch 2.14.1+cu126, numpy, lz4, pandas, scipy, tqdm.

| 서버 | GPU | 환경 위치 | 레포·데이터 |
|---|---|---|---|
| 10.100.16.160 | TITAN RTX 24GB | `~/miniconda3/envs/bite` | `/data1/hbcho/biteAssembly` |
| 10.100.16.46 | RTX 4090 24GB | `~/miniconda3/envs/bite` | `/data1/hbcho/biteAssembly` |
| 10.100.16.47 | RTX 3090 24GB | `/data1/hbcho/envs/bite` (`~/miniconda3/envs/bite`는 링크. 홈 디스크 여유 부족) | `/data1/hbcho/biteAssembly` |

```bash
conda activate bite
cd /data1/hbcho/biteAssembly && git pull
python -c "from meditmesh import load_set; print(load_set('set_0001_case132878714')['upper'][0].shape)"
```

새 서버에 같은 환경을 만들 때:
```bash
conda create -y -n bite python=3.10
conda activate bite
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt pandas scipy tqdm
```
- 원본 데이터는 `data/Scan for Labs Scan data/` 아래에 풀어 두면 `load_set`의 기본 경로가 그대로 맞습니다.
  zip의 최상위 폴더가 `MED-95-202611-20005828/`이므로 `data/Scan for Labs Scan data/` 안에서 `unzip` 하세요.

## 10. 모델 공통 데이터 (`bitedata/`)
모델끼리 공정하게 비교하려고 데이터·분할·입력 자세·평가를 한곳에 모았습니다. 모델 폴더(예: `BiTr/`)는 이것을 불러 쓰기만 합니다.

| 모듈 | 역할 |
|---|---|
| `extract_points.py` | 세트마다 턱별로 메쉬 표면 점·법선 8,192개를 원본·base 컷 두 버전으로 뽑아 `data/points/v1/{set}.npz`에 저장 |
| `make_split.py` | 세트 단위 학습/검증/테스트 80/10/10 (seed 2026). 미결정 29세트는 테스트에서 뺌 → `splits/split_v1.csv` (git 추적) |
| `poses.py` | 입력 만들기: 턱마다 중심 빼기 → 독립 무작위 회전·이동 → 50mm로 나누기. 정답 `T_gt = N_ref · N_src⁻¹` (4장, 7장) |
| `metrics.py` | 회전 오차(°), 이동 오차(mm), 상악 점 RMSE(mm), 근사 교합 지표(접촉·파고듦) |
| `monitor.py` | 학습 중 검증(`ValMonitor`)과 테스트 평가(`evaluate_sets`). 모델은 예측 함수 하나만 넘기면 tensorboard 지표와 세트별 예측 CSV가 남음 |
| `viewer.py`, `viewer/` | 전처리한 점을 보는 3D 뷰어 |
| `refine.py` | 접촉 기반 후처리: 모델이 낸 상악 자세를 파고듦·접촉 기준으로 조금 고침 (학습 없음, [refine/README.md](refine/README.md)) |

약속: 기준 턱(ref) = 하악, 움직일 턱(src) = 상악. 검증·테스트 입력 자세는 `pose_rng(세트 이름, seed)`로 고정되어 모든 모델이 같은 입력을 받습니다.

```bash
cd /data1/hbcho/biteAssembly
~/miniconda3/envs/bite/bin/python -m bitedata.extract_points --workers 16   # 처음 한 번 (약 10분, 3.2GB). 47번 서버는 완료(2026-12-15)
```

### 3D 뷰어
```bash
# 1) 서버 (bite 환경, 127.0.0.1에만 열림)
~/miniconda3/envs/bite/bin/python -m bitedata.viewer --port 8765
# 2) PC에서 터널 (VS Code Remote-SSH라면 PORTS 탭에서 8765 전달)
ssh -N -L 8765:localhost:8765 hbcho@10.100.16.47
# 3) 브라우저에서 http://localhost:8765
```
- **GT 좌표:** 원본/base 컷 점, 컷으로 잘려 나가는 점(회색), 법선, 원본 메쉬 겹쳐 보기
- **모델 입력:** 검증·테스트와 같은 고정 자세의 입력(seed, 점 수, 회전 방식 선택). '정답 적용'을 켜면 상악이 정답 자세로 돌아가 하악과 맞물려야 합니다.
- **학습 결과:** `{모델}/runs/LOG/{exp}`의 검증 epoch별 예측과 `runs/eval/` 평가 CSV를 읽어 하악(빨강)·정답 상악(파랑)·예측 상악(초록)을 겹쳐 봅니다. 세트는 RMSE 큰 순, epoch 슬라이더로 학습 진행을 봅니다. 레포 밖 runs 폴더는 `--runs <경로>`로 추가합니다.
- 필터: 분할, 미결정 후보, 방향 뒤집힘, 컷 방식. 컷 후 남은 비율 낮은 순 정렬. ← → 키로 세트 이동.
- 주소 뒤 `#set=set_0218&mode=input&ver=cut&gt=1&mesh=1`처럼 붙이면 그 화면으로 바로 열립니다.
