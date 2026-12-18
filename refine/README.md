# refine: 접촉 기반 후처리

모델이 낸 상악 자세를 교합 접촉을 기준으로 조금 고치는 후처리입니다. 학습은 쓰지 않고, 세트마다 계산만 합니다. 모델과 상관없이 쓸 수 있습니다.
알고리즘은 [`bitedata/refine.py`](../bitedata/refine.py)에 있고, 이 폴더에는 확인·적용 스크립트가 있습니다.
결과는 `refine/runs/`에 저장되며 git에서 제외됩니다.

| 파일 | 역할 |
|---|---|
| `gt_check.py` | GT에서 출발했을 때 거의 움직이지 않는지, GT를 일부러 어긋나게 했을 때 되돌아오는지 확인 (train 300세트) |
| `apply_garf.py` | GARF 답(`GARF/infer_study.py`의 답 K개)에 후처리를 적용하고, 후처리 설정과 답 고르기 방식을 비교 |
| `gt_audit.py` | 데이터 점검: 4,275세트 GT 교합의 이상 신호 (상하악이 떠 있음, 한쪽만 닿음, 파고듦) |
| `review_pack.py` | 데이터 점검: GT와 모델 답을 블라인드 A/B로 나란히 그린 검토 그림과 판정지 |

## 알고리즘 (`bitedata/refine.py`)

하악은 그대로 두고, 상악만 돌리고 옮기면서 아래 목표 함수를 줄입니다.
반복마다 가장 가까운 하악 점을 다시 찾고, point-to-plane Gauss-Newton으로 한 걸음 움직입니다. 회전은 상악 중심을 기준으로 합니다. 최대 30번 반복합니다.

| 항 | 하는 일 | 설정 |
|---|---|---|
| 파고듦 | 하악 속으로 들어간 상악 점을 밖으로 밀어냄 (`w_pen · r²`) | `w_pen` 10 |
| 접촉 당김 | 하악에 이미 가까운 점만 끌어당김 (Welsch `σ²(1 − exp(−r²/σ²))`). 멀리 떨어진 점은 거의 무시 | `sigma`, `band` 안의 점만 |
| σ 줄이기 | `sigma0`에서 `sigma`까지 반복마다 줄임. 멀리서 출발해도 끌려오게 함 | `sigma0` |
| 출발점 유지 | 모델 답에서 너무 멀어지지 않게 함 (`λ_t·|Δt|² + λ_r·|Δθ|²`) | `lam_t`, `lam_r` |

- 좌표: GT 좌표(mm). 모델 출력 T(입력 좌표)는 `A = N_ref⁻¹ · T · N_src`로 바꿔 맞추고(`to_world`), `to_pred`로 되돌립니다.
  하악 기준의 상대 자세만 쓰므로 정답 자세는 쓰지 않습니다.
- 점: 저장된 full 점(턱당 8,192점, 간격 약 1 mm)을 씁니다. 0.1 mm 단위 접촉은 정확하지 않습니다.
- 모든 점을 표면까지 당기는 방식(`pull='l2'`)은 GT에서도 턱을 더 꽉 물리게 해서 GT에서 0.77 mm 벗어납니다. 그래서 Welsch를 씁니다.

## 실행 (46번, 저장소 최상위에서, garf 환경)

```bash
P=/data1/hbcho/envs/garf/bin/python
$P refine/gt_check.py --n_sets 300                     # → refine/runs/gt_check/
# GARF 답 먼저 만들기 (GARF/README.md '추론 방식 비교')
$P GARF/infer_study.py --exp_name bite_garf_pub_ft --subset val --configs osi1_s20,osi1_s50 --n_samples 10
$P refine/apply_garf.py --exp_name bite_garf_pub_ft --subset val --configs osi1_s20,osi1_s50            # 답 10개 × 기본 설정 5개
$P refine/apply_garf.py --exp_name bite_garf_pub_ft --subset val --n_answers 1 \
   --settings none,w05_a15_lp,w07_a15_lp --out refine/runs/apply/bite_garf_pub_ft_val_grid3                # 첫 답만, 설정 추가 비교
# 설정을 고른 뒤 test는 한 번만
$P GARF/infer_study.py --exp_name bite_garf_pub_ft --subset test --configs osi1_s20 --n_samples 1 --ks 1
$P refine/apply_garf.py --exp_name bite_garf_pub_ft --subset test --configs osi1_s20 --settings none,w07_a15_lp --ks 1
```

`apply_garf.py` 결과: `refine/runs/apply/{exp}_{subset}/`
- `rows.csv`: 세트 × config × 후처리 설정 × 답 번호별 지표. `eval_bite.py`와 같은 지표에 맞물림 에너지(`e_data`)를 더했습니다.
- `summary.csv`: config × 설정 × 답 고르기별 요약.
- 답 고르기: `first`(첫 답), `medoid{K}`(후처리 전 답끼리 가장 가까운 답), `minE{K}`(후처리 후 맞물림 에너지가 가장 낮은 답).
  참고용 `oracle{K}`는 정답을 알아야 고를 수 있으므로 실제 성능으로 보지 않습니다.

## 결과

### GT로 확인 (`gt_check.py`, train 300세트, RMSE 중앙값 mm)

| 설정 | GT에서 출발 | 작게 어긋남 0.32 → | 중간 0.99 → | 크게 1.77 → |
|---|---|---|---|---|
| `l2` (모든 점 당김) | 0.77 | 0.78 | 0.85 | 0.92 |
| `w03` (σ 0.3) | 0.18 | 0.27 | 0.70 | 1.37 |
| `w05` (σ 0.5) | 0.29 | 0.34 | 0.55 | 1.07 |
| `w03_a15` (σ 1.5 → 0.3) | 0.22 | 0.29 | 0.59 | 1.18 |
| `w03_noprior` (출발점 유지 없음) | 0.56 | 0.61 | 0.78 | 1.42 |

- 어긋남: 무작위 축으로 작게 ≤1°·≤0.5 mm, 중간 ≤3°·≤1.5 mm, 크게 ≤5°·≤3 mm.
- 1~3 mm 오차는 줄지만 0.3 mm 아래는 더 줄지 않습니다. 출발점 유지가 없으면 불안정합니다(GT에서 출발해도 90% 지점 2.6 mm).

### GARF 답에 적용: 설정 고르기 (val 428세트, `bite_garf_pub_ft`, osi, 첫 답)

| 설정 | 20스텝 RMSE 중앙값 | <2 mm | 50스텝 RMSE 중앙값 | <2 mm |
|---|---|---|---|---|
| 후처리 없음 | 1.61 | 62.9% | 1.48 | 68.0% |
| `w05` | 1.30 | 69.4% | 1.18 | 72.0% |
| `w05_a15` | 1.13 | 70.8% | 1.11 | 73.1% |
| `w07_a15` | 1.03 | 73.1% | 1.03 | 73.6% |
| `w05_a15_lp` | 1.00 | 72.7% | 1.00 | 73.4% |
| **`w07_a15_lp`** | **0.94** | **74.3%** | 0.95 | 75.2% |
| `w07_a15_lq` | 0.92 | 75.5% | 0.88 | 76.2% |

- 설정 이름: `w07` = σ 0.7 mm, `a15` = σ 1.5 mm에서 시작(band 3 mm), `lp` = 출발점 유지 ½, `lq` = ¼, `hp` = ×2.
- 출발점 유지를 약하게 할수록 중앙값은 좋아지지만, 0.5 mm 넘게 나빠지는 세트가 늘어납니다
  (20스텝: `w05_a15` 2.6%, `w07_a15_lp` 5.4%, `w07_a15_lq` 7.0%). 그래서 중간인 `w07_a15_lp`를 골랐고, val에 과하게 맞추지 않으려고 조정을 멈췄습니다.
- 후처리를 하면 20스텝과 50스텝 차이가 사라집니다(0.94 vs 0.95 mm). 그래서 빠른 20스텝을 씁니다.
- 답 여러 개에서 고르기(`medoid`, `minE`)는 첫 답보다 0.02 mm 안팎만 낫습니다. 답 1개로 충분합니다.
- `w07_a15_lp`는 GT 확인(`gt_check.py`)에는 넣지 않았습니다.

### test 428세트 (한 번만 평가, full, BiTr·RPF·GARF와 같은 입력 자세)

조합: `bite_garf_pub_ft` + one-step 초기화 + 20스텝 + 답 1개 + 후처리 `w07_a15_lp`

| | 회전 중앙값 | 이동 중앙값 | RMSE 중앙값 | RMSE 평균 | <1 mm | <2 mm | <5 mm | 파고듦 1% 지점 |
|---|---|---|---|---|---|---|---|---|
| 후처리 없음 | 2.9° | 1.28 mm | 1.56 mm | 1.98 mm | 24.3% | 63.3% | 95.8% | −0.45 mm |
| **후처리** | **1.9°** | **0.79 mm** | **0.94 mm** | **1.54 mm** | **52.6%** | **75.7%** | 95.6% | −0.25 mm |

- 파고듦 1% 지점: 상악 입력 점 → 하악 접평면 부호 거리의 1% 지점(세트 중앙값). GT는 −0.003 mm입니다.
- 0.5 mm 넘게 좋아진 세트 45.6%, 나빠진 세트 7.0%. 5 mm 넘게 틀린 세트는 18 → 19로, 크게 틀린 답은 고치지 못합니다.
- GT 상하악이 떠 있는 세트(GT 최소 거리 > 0.5 mm, test 13세트)에서는 후처리가 턱을 맞닿게 붙이므로 GT와 멀어질 수 있습니다.
  이 13세트를 빼도 RMSE 중앙값은 1.54 → 0.92 mm입니다.
- '후처리 없음'은 같은 답에서 잰 값입니다. `GARF/README.md` 표의 ft + one-step 초기화(1.57 mm)와는 잡음 seed가 달라 조금 다릅니다.
- 시간: 답 1개 생성 세트당 약 0.2초(RTX 4090), 후처리 세트당 CPU 한 코어로 약 1초(46번, 평가 포함).

## 데이터 점검 (`gt_audit.py`, `review_pack.py`)

```bash
$P refine/gt_audit.py                       # → refine/runs/gt_audit.csv (4,275세트)
$P refine/review_pack.py --batch test       # → refine/runs/review/test/ (그림, 판정지, 정답표)
```

- `gt_audit.py`: full 점으로 GT 교합에서 상악 점 → 하악 접평면 부호 거리를 재고, 메쉬 점검 결과(`data/eda_out/clean_all/base_cut_qc.csv`)를 붙입니다.
  - `gap_min`: 상하악 가장 가까운 점 거리. 크면 GT에서 턱이 떠 있습니다.
  - `contact_frac`, `pen05_frac`, `s_p01`: 맞닿은 점 비율, 0.5 mm 넘게 파고든 점 비율, 부호 거리 1% 지점.
  - `contact_shift`: 맞닿은 점의 중심이 가까운 점 전체의 중심에서 떨어진 정도. 크면 한쪽만 닿습니다.
- `review_pack.py`: 세트마다 GT와 모델 답을 자세 A·B로 무작위 배치하고, 접촉 지도와 단면 3개(어금니 앞뒤, 좌·우 옆)로 그립니다.
  - 그림에는 세트 이름 대신 검토 번호(R001…)만 씁니다. 판정 기준(`criteria.md`)은 그림을 보기 전에 정합니다.
  - 정답표(`key.csv`)는 판정이 끝날 때까지 열지 않습니다. 정답표·그림·판정지는 `refine/runs/`에만 두고 git에 넣지 않습니다.
  - `--batch test`는 46번에만 있는 3모델 비교 결과(`RPF/runs/compare3/in/bite_garf_pub_k5_test_full.csv`, git 제외)를 읽습니다.
    GARF 실패(RMSE > 5 mm) 전부와 같은 수의 성공 세트(무작위, seed 0)를 섞습니다.
- 정적 그림이라 미세한 어긋남(0.5 mm 안팎)과 부분 스캔은 판단이 어렵습니다. 1차 선별용이며, GT 오류 확정에는 원래 교합 기록이나 전문가 3D 확인이 필요합니다.

### 점검 결과 (탐색 자료)

- GT 상하악 최소 거리 > 0.5 mm인 세트는 130세트입니다(train 104, val 13, test 13). 0.8 mm 초과는 102세트입니다.
  기존 메쉬 점검의 `bite_review`(파고듦 기준)에는 이 가운데 한 세트도 들어 있지 않습니다. 새 정리 기준 후보이며, 아직 split에는 반영하지 않았습니다.
- test 블라인드 검토(GARF 실패 31세트 + 성공 31세트)에서 GT 오류로 본 세트는 모두 상하악이 떠 있는 유형이었습니다.
