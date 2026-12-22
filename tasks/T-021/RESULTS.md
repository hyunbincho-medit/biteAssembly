# T-021 · Desktop v1.2.0 실험 기록

등록 시 실행 0건, test 사용 0회. [E001~E010](TASK.md#실험-계획)은 계획이다. 시작 전 아래 양식을 복사하고 실패와 중단도 기록한다.

```text
Experiment ID / 가설 / 대조군
Git SHA / 작업 트리 변경과 재현 방법 / upstream 버전
Dataset 버전·해시 / train·val·test와 실제 사용 범위
Config 경로 / 하이퍼파라미터 / 학습·자세·추론 seed
PC / GPU / 환경 / 시작·종료 KST / checkpoint 경로·해시
평가 조건 / 결과 / 기준 대비 변화 / 시간 / 근거 경로
실패 원인·한계 / 검증 등급·검토자 / 후속 제안
```

## T-021-E001

### 기존 v1.1.1 기준선 (2026-12-21 14:44 KST 시작)

```text
Experiment ID: T-021-E001 / 가설: v1.1.1 소스와 배포본이 현재 Host에서 기록과 같은 동작·해시를 보인다 / 대조군: desktop/VALIDATION.md 기록
Git SHA: b5c98a4 / 작업 트리 변경: desktop/ 없음 / upstream: GARF 8c123c5 (v1.1.1 safetensors)
Dataset: 합성 메시, .garf-validation/reference.npz(val full·cut 각 1쌍), 로컬 연구 스캔 1쌍 / test 미사용
Config: 기존 tests/, dist/1.1.1 --self-test, --self-test --cpu / 추론 seed 0
PC: Host Windows 11 x64 / RTX 3060 Ti 8 GB / .garf-validation/venv Python 3.11.14, torch 2.8.0+cu128, PySide6 6.12.1, VTK 9.7.2
checkpoint: weights/bite_garf.safetensors 6d1e6903cba3ac6b449d319105117cdc6b7d1e085fbca4b00f94365349a33315
```

- **결과(14:55 KST 종료 · Verified, v1.1.1 기준선 범위)**: 기존 pytest 40개 통과(126 s, `-p no:faulthandler -p no:cacheprovider`, 기존 원본 대조 CUDA·CPU full/cut 4건 포함). 배포본 `dist/1.1.1/BiteAlignment` 자체 검사: 자동 CUDA 1회차 107.9 s(재부팅 후 콜드 스타트로 해석, 가설), 2회차 8.41 s, 강제 CPU 42.9 s, 모두 `ok=true`, 제목 1.1.1, XFORM 전환·AI 위치 복원 통과.
- **해시**: exe `1aeab357d1e160f981d62db2994a9cc4a562a198adb22cf20042ab8f83828756`, 가중치 `6d1e6903…`(소스 weights와 동일), 폴더 2,443개 파일 5,304,783,504 B(`du -sb` 기준, 디렉터리 438개 × 4,096 B 포함. 파일 바이트 합계는 5,302,989,456 B — 16:21 재확인). T-018 `garf_ts.pt` `39d289cf…` 일치.
- **관찰**: v1.1.1 CUDA 자체 검사 2회의 최소 표면 거리 0.2124/0.2225 mm로 실행마다 다르다(기존 엔진 fp16 autocast·비결정 연산). CPU 0.2034 mm.
- **TorchScript 시작 자세 확인(Windows Python, 같은 venv)**: T-018 `sample/initial.f32[0]`이 CUDA `manual_seed(0)` `initial_poses(1)`과 비트 단위로 같고, 내부 잡음과 명시 시작 자세의 출력 차이 0. CUDA 로드 1.8 s, 첫 호출 9.1 s, 이후 2.34/1.62/1.61 s. CPU 로드 0.33 s, 호출 37.4/36.3/35.7 s. 반복 출력 비트 동일(CUDA·CPU).
- **근거**: `desktop/build/t021/e001/`(pytest.txt, selftest.txt, selftest*/), `desktop/build/t021/check_initial.py`(Git 제외).
- **한계**: 같은 PC 실행. GUI는 자동 테스트로만 확인했고 수동 조작은 E009에서 한다.

## T-021-E002

### TorchScript 엔진 교체 (2026-12-21 14:56 KST 시작)

```text
Experiment ID: T-021-E002 / 가설: torch.jit.load 기반 엔진이 Auto·CUDA·CPU에서 T-018 모델을 실행하고 모델 누락·손상·장치 오류에서 UI가 복구된다 / 대조군: v1.1.1 safetensors 엔진(E001)
Git SHA: b5c98a4 + 작업 트리(desktop/inference/garf_ts.py 등 신규) / upstream: T-018 garf_ts.pt
Dataset: 합성 메시, T-018 sample(val set_0020 full, 환자 유래, Git 제외) / test 미사용
Config: K=1, OSI 1회 + 20단계, 시작 자세 = CUDA seed 0 initial_poses(1) 고정값(CPU 공유), TensorExpr 융합 끔, TF32 기본(끔)
PC: Host Windows / RTX 3060 Ti / .garf-validation/venv
checkpoint: desktop/weights/garf_ts.pt 39d289cfb332b109b2f039c6124cb6ac1cfc45724bc706044d7a1990231ced07 (225,219,859 B)
```

- **구현**: `desktop/inference/garf_ts.py`(신규). `torch.jit.load(map_location)` + `eval` + `inference_mode`, TensorExpr 융합 끔. 모델 파일 크기·SHA-256 검사(손상·다른 버전은 `ModelError`, 다른 장치로 재시도하지 않음). Auto는 CUDA 우선, CUDA 로드·실행 `RuntimeError`(OOM 포함)나 비유한·비강체 출력이면 CPU로 다시 로드해 재계산하고 사유를 기록. CUDA 강제는 사용 불가 시 `DeviceError`, 실패 시 대체하지 않음. 엔진은 `RLock`으로 백그라운드 예열과 정렬 작업을 직렬화. 시작 자세는 CUDA seed 0 값을 상수로 고정해 CPU와 공유(E001 확인). 기존 `inference/engine.py`(safetensors)는 수정 없이 보존, UI는 사용하지 않음.
- **UI 연결**: 장치 선택 자동·CUDA·CPU, 실제 장치·로드·예열 시간 표시, 앱 시작 시 백그라운드 모델 준비(`--no-preload`로 끔). 작업은 기존 QThread에서 실행. 취소는 단계 경계(샘플링·모델·보정 사이)에서 반영하며 모델 호출 1회 도중에는 끝난 뒤 결과를 버린다(문서화 필요).
- **시험(15:08~15:12 KST)**: 신규 `tests/test_garf_ts.py` 6개 — 모델 누락·손상·로더 오류, 장치 선택·CUDA 불가, Auto CUDA→CPU 대체·CUDA 강제 시 예외 유지, NaN·반사 행렬·비단위 법선·Inf 입력 거부, 실제 모델 T-018 동등성(CUDA·CPU, 아래 E003), 반복 비트 동일. 기존 UI 시험(8개)을 새 입력 계약으로 갱신하고 모델 입력 2,500점이 XFORM 1회 적용 표면 위(거리 < 1e-4 mm)에 있는지 검사. 전체 53개 중 UI 4개가 가짜 엔진의 상태 표시 속성 누락으로 실패 → 상태 표시를 방어적으로 고친 뒤 UI 8개 재실행 통과. 실제 스캔 GUI 정렬 중 타이머 이벤트 처리(응답성) 통과(`test_auto`).
- **시간(Windows, 합성 메시)**: 준비 직후 CUDA 반복 정렬 1.61 s, 보정 0.22 s, 전체 1.89 s. 예열 없는 첫 호출은 콜드 부팅 직후 19.0 s(예열), 캐시가 데워진 뒤 2.8 s. torch 가져오기 1.8~2.3 s, 해시 0.2 s, 로드 0.3 s(콜드 2.8 s).
- **검증 등급**: Verified(엔진 단위·UI 자동 시험 범위). 수동 조작과 배포본은 E007·E009·E010에서 확인.

## T-021-E003

### T-018 수치 대조 (2026-12-21 15:13 KST 시작)

```text
Experiment ID: T-021-E003 / 가설: 같은 입력·시작 자세면 Desktop 엔진 행렬이 T-018 E006 ts_cuda와 회전·이동 중앙값 ≤ 0.2°·0.1 mm로 같다 / 대조군: T-018 e006_val/ts_cuda_{full,cut}.csv(WSL CUDA)
Git SHA: b5c98a4 + 작업 트리 / 재현: tasks/T-021/scripts/val_infer.py → val_eval.py
Dataset: split_v1 val 앞 16세트 × full/cut(CUDA), 앞 4세트 × full/cut(CPU), points_v1_local, pose_rng(set, 0) / test 미사용
Config: K=1, OSI+20, 고정 시작 자세, 입력 mm = float32(점) × float32(50) (T-018 eval_val과 동일)
PC: Host Windows / RTX 3060 Ti / Desktop venv(torch 2.8.0+cu128) · 평가 WSL torch_280 + bitedata.metrics
checkpoint: desktop/weights/garf_ts.pt 39d289cf…
```

- **결과(15:20 KST 종료 · Verified, val 16세트×full/cut CUDA + 4세트×full/cut CPU)**: 기록 블록은 실행 시작(15:13) 직후 작성했다(사전 기록 지연).

| 비교(Desktop ts vs T-018 ts_cuda) | 회전 중앙값 / 최대 | 이동 중앙값 / 최대 | 점 RMSE 차이 중앙값 / 최대 | RMSE 중앙값 변화 |
|---|---|---|---|---|
| CUDA full 16 | 0.0014° / 0.0021° | 0.0006 / 0.0011 mm | 0.0008 / 0.0013 mm | 0.000 mm |
| CUDA cut 16 | 0.0016° / 0.0034° | 0.0007 / 0.0013 mm | 0.0008 / 0.0016 mm | −0.0004 mm |
| CPU full 4 | 0.0017° / 0.0021° | 0.0008 / 0.0020 mm | 0.0011 / 0.0020 mm | −0.0002 mm |
| CPU cut 4 | 0.0021° / 0.0031° | 0.0005 / 0.0012 mm | 0.0011 / 0.0012 mm | +0.0006 mm |

- Desktop CPU vs Desktop CUDA(같은 8건): 회전 최대 0.0038°, 이동 최대 0.0019 mm. 뒤집힘·NaN 0, det 1. 단위: 엔진 출력 mm 행렬의 이동을 50으로 나눈 값이 T-018 입력 단위 행렬과 위 오차 범위에서 일치(단위·좌표 방향 확인). 장면 합성(출력 × 현재 상악 자세, XFORM·배율 1회)은 E002 시험(`test_ai_frame_and_export`, UI 입력 표면 거리 검사)으로 확인.
- 해석: 차이는 T-018에 기록된 플랫폼 차이(WSL vs Windows CUDA 0.00096°, CPU vs CUDA 0.0029°)와 같은 수준이다. 성공 기준(≤ 0.2°·0.1 mm) 대비 두 자릿수 이상 작다.
- 시간(참고): CUDA 반복 1.60~1.62 s(첫 세트 2.2 s, 예열 후), CPU 35.2~36.5 s.
- 근거: `desktop/build/t021/e003/{cuda16,cpu4}.npz`, `*_rows.csv`, `*_diffs.csv`, `*_summary.json`, `run_log.txt`(Git 제외). 결함: CPU npz의 `device` 필드가 모델 로드 전에 기록되어 None — 스크립트를 수정했고 결과 행렬에는 영향 없음.
- 한계: 부분집합 결과. 전체 428세트는 E008.

## T-021-E008

### 전체 val 검증 (2026-12-21 15:19 KST 시작)

```text
Experiment ID: T-021-E008 / 가설: Desktop AI가 T-018 대비 full/cut 중앙값 증가 ≤ 0.05 mm, Desktop 보정이 같은 AI 출력의 기준 구현(bitedata.refine w07_a15_lp) 대비 ≤ 0.05 mm이며 신규 뒤집힘·NaN·Inf 0건 / 대조군: T-018 ts_cuda, 기준 보정(같은 AI 출력), v1.1.1 엔진(같은 입력)
Git SHA: b5c98a4 + 작업 트리 / 재현: val_infer.py --device cuda --legacy --refine → val_eval.py --reference-refine
Dataset: split_v1 val 428세트 × full/cut, points_v1_local(T-018과 동일), pose_rng(set, 0), 보정은 같은 variant의 저장 8,192점 / test 미사용, 품질군(T-020)은 출력 고정 후 보조 집계
Config: K=1, OSI+20, 고정 시작 자세, w07_a15_lp(sigma 0.7, sigma0 1.5, band 3, lam_t 0.001, lam_r 1, iters 30)
PC: Host Windows / RTX 3060 Ti / Desktop venv · 평가 WSL torch_280
checkpoint: garf_ts.pt 39d289cf… · v1.1.1 bite_garf.safetensors 6d1e6903…
```

- **결과(16:06 KST 종료 · Verified, val 428세트 × full/cut, CUDA)**: 추론 15:19~16:04(full 1,365 s, cut 1,300 s), 평가 16:04~16:06(WSL). 보정 상태 ok 428/428(full·cut). NaN·Inf 0, det 최소 1.000000, 직교 오차 최대 3.6e-15.

| 변형 · 방법 | 중앙값 mm | 평균 mm | p95 mm | < 1 mm | > 5 mm | 뒤집힘 |
|---|---:|---:|---:|---:|---:|---:|
| full · T-018 ts_cuda | 1.3462 | 1.8131 | 4.781 | 32.5% | 20 | 0 |
| full · Desktop AI | 1.3466 | 1.8131 | 4.782 | 32.5% | 20 | 0 |
| full · Desktop 보정 | 0.8732 | 1.4801 | 4.851 | 54.7% | 20 | 0 |
| full · 기준 보정(bitedata) | 0.8732 | 1.4801 | 4.851 | 54.7% | 20 | 0 |
| full · v1.1.1 엔진 | 1.8655 | 2.5403 | 5.704 | 12.6% | 34 | 1 |
| cut · T-018 ts_cuda | 1.2334 | 1.6448 | 4.278 | 40.4% | 10 | 0 |
| cut · Desktop AI | 1.2337 | 1.6448 | 4.278 | 40.4% | 10 | 0 |
| cut · Desktop 보정 | 0.7855 | 1.3582 | 4.416 | 57.9% | 16 | 0 |
| cut · 기준 보정(bitedata) | 0.7855 | 1.3582 | 4.416 | 57.9% | 16 | 0 |
| cut · v1.1.1 엔진 | 1.6962 | 2.2600 | 5.524 | 18.5% | 32 | 1 |

- 기준 1(AI vs T-018, 충족): 중앙값 증가 full +0.0004 mm, cut +0.0003 mm(기준 ≤ 0.05). 행렬 차이 회전 중앙값 0.0013°·0.0012°(최대 0.0080°), 이동 중앙값 0.0005 mm(최대 0.0026 mm), 세트별 RMSE 차이 p95 0.0008 mm. 신규 뒤집힘·신규 > 5 mm 0건.
- 기준 2(Desktop 보정 vs 같은 AI 출력의 기준 구현, 충족): 자세 차이 최대 2.4e-14°·2.4e-14 mm, 중앙값 차이 1e-16 mm 수준. 이식으로 생긴 차이는 부동소수점 반올림 수준이다.
- 보정 전후(같은 AI 출력, 보고 항목): 중앙값 full 1.347 → 0.873 mm, cut 1.234 → 0.786 mm. 회전 오차 중앙값 2.79° → 1.83°, 2.40° → 1.66°. 반면 꼬리는 나빠졌다. p95 full +0.07 mm(4.782 → 4.851), cut +0.14 mm(4.278 → 4.416). > 5 mm는 full 20 → 20(신규 5, 해소 5), cut 10 → 16(신규 7, 해소 1). 0.5 mm 넘게 악화된 세트는 full 26, cut 33(개선 147, 126). 1 mm 이상 악화 6·13건, 2 mm 이상 1·3건, 최대 악화 3.45·3.30 mm. 접촉 비율 중앙값 0.021 → 0.039, 0.3 mm 초과 관통 비율 중앙값 0.0004 → 0.0000(근사 지표).
- v1.1.1 대비(같은 입력, 참고): Desktop AI 중앙값 −0.52 mm(full), −0.46 mm(cut). > 5 mm 34 → 20, 32 → 10. v1.1.1의 뒤집힘 1건(각 변형)은 v1.2.0에서 0건.
- T-020 품질군 보조 집계(출력 고정 후, `bitedata.quality report`, 보정 전 = Desktop AI): clean 415세트 중앙값 1.304 → 0.852 mm(full), 1.189 → 0.750 mm(cut). gap 13세트는 2.867 → 2.829 mm, 2.794 → 2.718 mm였고 세트별 변화 중앙값은 +0.14·+0.11 mm다. 9/13세트(69%)가 악화됐다. 1 mm 이상 악화는 모두 clean군에서 나왔다(6·13건).
- 시간(CUDA, 세트별 측정, 첫 세트 포함 p50/p95/최대): Desktop AI full 1.608/1.707/3.32 s, cut 1.606/1.679/2.35 s. 보정 0.50/0.79/1.34 s, 0.47/0.73/0.97 s. v1.1.1 엔진 0.906/0.956 s(p50/p95). 15:25~15:33에 E007 캡처가 겹쳤다. 최대값에 영향이 있었을 수 있다(가설).
- 해석: 추론 이식과 보정 이식은 수치상 동등하다(사실). 보정은 중앙값을 크게 낮추지만 p95와 > 5 mm(cut)를 늘린다. AI 결과가 이미 먼 사례와 gap군에서 접촉 쪽으로 끌어당기는 것으로 보인다(가설, 사례별 분석 미실시). T-007의 full 428건 > 5 mm 26 → 28건과 같은 방향이다. 따라서 앱은 보정 결과를 기본 표시하되 입력·AI·보정을 재추론 없이 비교·선택하게 했다. v1.2.0 AI(TorchScript)는 v1.1.1 eager 이식보다 세트당 약 0.7 s 느리지만 목표 3 s 안이다.
- 근거: `desktop/build/t021/e008/{val_cuda.npz, val_cuda_rows.csv, val_cuda_diffs.csv, val_cuda_summary.json, val_cuda_{full,cut}_quality_input.csv, quality_{full,cut}.json, run_log.txt, eval_log.txt}`(Git 제외, 개별 예측 포함).

## T-021-E004

### 상악 단독 무작위 변환 기본값 (2026-12-21 15:00~15:22 KST · Verified, 자동 시험 범위)

```text
Experiment ID: T-021-E004 / 가설: 기본값을 상악 단독으로 바꿔도 하악 자세는 불변이고 기존 선택 모드·범위·seed·복원은 유지된다 / 대조군: v1.1.1 동작(E001 시험 35개)
Git SHA: b5c98a4 + 작업 트리 / 재현: pytest tests/test_random_transform.py tests/test_random_ui.py
Dataset: 합성 메시 / 실제 데이터 미사용
Config: core/random_transform.Settings.lower 기본 False, ui/random_panel 체크 기본값을 Settings()에서 읽음
PC: Host Windows / .garf-validation/venv
```

- 기록: 코드 변경(15:00)이 기록보다 먼저 진행됐다. 사후 기록.
- **결과**: `test_default_moves_maxilla_only`(내부 기본값: 상악만, 하악 행렬 정확히 단위, 같은 seed에서 상악 변환이 양악 설정과 비트 동일, 하악 단독 시 하악 변환이 양악 설정과 동일), `test_default_upper_only_and_modes`(패널 기본 체크 상악만·동일 변환 비활성, Hard 범위 유지, 재생성 비누적, 양악·하악 단독·동일 변환 교합 보존(1e-12), GT 복원, Undo, 원본 복원) 통과. 양악 전제 기존 시험 5곳은 `lower=True`를 명시하도록 갱신(의미 유지).
- **한계**: 수동 GUI 조작 확인은 E009.

## T-021-E005

### 후처리 통합 (2026-12-21 14:58~15:22 KST · 단위 시험 Verified, 전체 val은 E008)

```text
Experiment ID: T-021-E005 / 가설: Desktop 보정(desktop/refinement)이 같은 입력·같은 AI 출력에서 기준 구현 bitedata.refine w07_a15_lp와 같고, 실패 시 AI 결과로 복귀한다 / 대조군: bitedata/refine.py, refine/apply_garf.py SETTINGS['w07_a15_lp']
Git SHA: b5c98a4 + 작업 트리 / 재현: pytest tests/test_refinement.py, E008 val_eval.py --reference-refine
Dataset: 합성 곡면(단위 시험), val 428×full/cut(E008)
Config: sigma 0.7, sigma0 1.5, band 3.0, lam_t 0.001, lam_r 1.0, 나머지 DEFAULTS(iters 30, w_pen 10, welsch)
PC: Host Windows / .garf-validation/venv
```

- 기록: 구현이 기록보다 먼저 진행됐다. 사후 기록.
- **구현**: `refinement/contact.py`에 기준 식을 그대로 옮기고 `refinement/__init__.py`에 등록부(`METHODS`, 교체 가능)와 안전 실행기(`run`)를 둔다. 실행기는 입력 비유한, 시작 자세 비강체, 결과 비유한·비직교·행렬식 오류, 예외를 모두 `failed`로 바꾸고 자세를 버린다. 시작 위치 3 mm 안 하악 점이 6개 미만이면 `unchanged`(AI 자세 그대로). 정답 자세·품질군은 함수 인자에 없다. 보정은 하악 장면 좌표, 상악 적재 좌표의 턱당 8,192점 표본, 시작 자세 = AI 상악 자세로 계산한다.
- **단위 시험(15:10 KST)**: 합성 곡면 3가지 시작 오차(0°/0 mm, 2°/0.5 mm, 6°/1.5 mm)에서 Desktop과 기준 구현의 결과 행렬·정보(반복 수·에너지·근접 수)가 **비트 단위로 같음**, `occlusion_stats` 동일, DEFAULTS 동일. 상악 좌표계를 임의 강체(70°, ~30 mm)로 바꿔도 결과가 1e-9 안에서 같음(좌표계 불변). 상태 `ok`/`unchanged`/`failed`(배율 행렬, NaN 입력, 미등록 방법, Inf 결과) 확인. 파이프라인: 보정 실패 시 선택 `ai`, 현재 자세 = AI, 사유 표시, `refined` 선택 불가. 임의 GT를 지정해도 보정 결과 비트 동일(GT 격리). 보정 OFF 실행과 나중의 보정 전용 실행 결과가 한 번에 실행한 결과와 비트 동일. UI: 보정 실패 → AI 유지·사유 표시 → "AI 결과 보정"으로 재추론 없이 복구(모델 호출 수 불변).
- **전체 val 대조**: E008에 기록.

## T-021-E006

### 결과 비교·저장 (2026-12-21 15:00~15:23 KST · Verified, 자동 시험 범위)

```text
Experiment ID: T-021-E006 / 가설: 입력·AI·보정 전환은 모델을 다시 실행하지 않고, 저장 메시는 현재 선택 결과(+수동 수정)와 일치하며 JSON에 재현 정보가 남는다 / 대조군: v1.1.1 저장 형식
Git SHA: b5c98a4 + 작업 트리 / 재현: pytest tests/test_refinement.py tests/test_random_ui.py tests/test_io.py
Dataset: 합성 메시
PC: Host Windows / .garf-validation/venv
```

- 기록: 사후 기록.
- **구현**: `PoseState`에 `refinement`, `run`, `choice`와 `result()`, `select()`, `base()`, `with_refinement()` 추가. 비교 패널(`ui/compare.py`): 입력/AI/보정 버튼, 처리 시간, 접촉 비율·관통 >0.3 mm 비율·관통 깊이 p01(턱당 8,192점 근사, ≈ 표시), GT가 있을 때만 RMSE·회전·중심 오차. 전환은 Undo 이력에 남는다. 파일 교체 시 결과 초기화(기존 동작). 기존 "AI 위치" 버튼은 비교 패널의 AI 버튼으로 옮김.
- **저장 형식**: 기존 필드를 유지하고 `app.version`, `model`(이름·파일·SHA-256·K·단계·OSI·seed·점 수), `run`(실제 장치·CPU 대체 사유·첫 호출·샘플링/AI/모델 로드/보정/전체 시간·입력/AI/보정 근사 지표), `refinement`(방법·전체 설정값·상태·사유·반복·에너지·AI 대비 변화), `refined`, `selected`, `manual_base` 추가. 비유한 지표는 null로 저장(`allow_nan=False` 유지).
- **결과**: 전환 4회 동안 모델 호출 수 불변, 선택 `ai` + 0.25 mm 수동 이동 저장 시 `manual × manual_base = alignment`(1e-12), 저장 PLY 정점 = 선택 자세 × 초기 변환(1e-4 mm), `final`·`mandible_final`·`ai_correction × ai_input_upper = ai` 기존 시험 유지. UI 시험에서 AI 정렬 1회 후 원본·AI·보정 전환과 저장 뒤에도 모델 호출 1회.

## T-021-E007

### MEDIT Blue & White 테마 (계획 기록 15:24 KST, 캡처는 계획과 달리 E008 실행 중 수행)

```text
Experiment ID: T-021-E007 / 가설: 파란 헤더·흰 패널 테마에서 주요 상태(hover·비활성·포커스·선택)와 3D 뷰어 범례가 Qt 배율 100~200%에서 읽힌다 / 대조군: v1.1.1 어두운 테마
Git SHA: b5c98a4 + 작업 트리 / 재현: T021_FAKE=1 tasks/T-021/scripts/screens.py desktop/build/t021/e007 1 1.25 1.5 1.75 2(가짜 엔진, 렌더링만)
Dataset: 합성 메시만 / 실제 스캔 미사용
Config: ui/style.py(주색 #004FF0 후보, 배경 #F4F7FB, 패널 #FFFFFF, 본문 #17243A), Fusion 스타일 + 팔레트, 3D 배경·턱 색·거리 색상·범례는 v1.1.1 유지
PC: Host Windows 11 / 같은 모니터에서 QT_SCALE_FACTOR로 배율 모사(실제 Windows 배율 변경은 미실시)
```

- 사전 대비 계산(WCAG 2.x): 흰 글자/주색 6.22:1, hover 4.91:1, pressed 8.72:1, 본문/흰 패널 15.56:1, 본문/배경 14.48:1, 보조 글자/흰 패널 5.50:1, 경고 5.43:1. 성공 글자 #0E8A5F는 4.36:1로 작은 글씨 기준(4.5:1) 미달 → #0B7A53(5.35:1)로 변경. 비활성 글자 2.15:1은 비활성 컨트롤 예외로 둔다.
- 색상 확정 보류: 첨부 MEDIT 원본 이미지를 이 세션에서 찾지 못해 #004FF0을 원본과 대조하지 못했다(사용자 확인 필요).
- **결과(15:33 KST 종료 · Verified, 자동 캡처 범위)**: 배율 100·125·150·175·200%에서 빈 화면, 정렬 후, 결과 비교 패널, 포커스 상태를 캡처했다(20장). 결함 2건을 찾아 수정한 뒤 다시 캡처했다.
  1. 숫자 입력칸·콤보 상자 화살표가 테두리 스타일 적용 후 점·막대로 깨짐(Fusion이 하위 컨트롤 화살표를 그리지 않음. CSS 테두리 삼각형 방식도 Qt에서 막대로 그려져 기각). → SVG 화살표 4개(`ui/icons`, 보조·비활성 색)와 하위 컨트롤 규칙 추가. `build.py`가 `_internal/ui/icons`로 동봉하고 `verify_distribution.py`가 존재를 검사한다. 시험 `test_theme_images_exist` 추가. 100%·200% 모두 선명함 확인.
  2. 최소 창 크기 960×660(v1.1.1과 동일)이 1080p 화면 175% 이상에서 화면보다 큼. → 960×560으로 낮춤. 175%(논리 1020×560)에서 창 전체가 화면에 들어오고 오른쪽 패널은 스크롤된다. 200%는 1080p에서 여전히 넘친다(200%는 4K 화면 배율이므로 제한 사항으로 기록).
- 확인: 헤더 흰 글자와 버튼, 결과 비교 선택 상태(주색 채움), 비활성 버튼(다시 실행, AI 결과 보정) 구분, 장치 상자 포커스 테두리, 비교 표 정렬과 GT 행(기준 지정 시에만 표시), 3D 배경·턱 색·거리 범례 유지.
- 미확인: hover 색은 자동 캡처에서 재현되지 않았다(실제 커서 이동 없음, 대비 계산으로만 확인). 실제 Windows 배율 변경, 다른 모니터, MEDIT 원본 색 대조는 하지 않았다. 175%에서 범례 제목 `mm`과 `1.00` 라벨 간격이 좁다(v1.1.1 범례 그대로이며 변경하지 않음).
- 실행 겹침: 캡처(가짜 엔진, GPU 추론 없음, VTK 렌더링만)를 E008 실행 중 15:25~15:33에 수행했다. E008의 이 구간 시간 측정에 영향이 있을 수 있다.
- 근거: `desktop/build/t021/e007/scale*_{empty,aligned,compare,hover_focus}.png`, `arrows/`(화살표 확인용, Git 제외).

## T-021-E009

### 회귀 및 안정성 (계획 기록 15:35 KST, 실행은 E008 종료 후)

```text
Experiment ID: T-021-E009 / 가설: v1.2.0 전체 시험이 통과하고, 로컬 실제 스캔 한 쌍에서 상악 단독 Hard 무작위 자세 100회 연속 정렬(AI+보정)이 예외·비정상 행렬 0건, 같은 시드 재실행 비트 동일, 메모리 누적 증가 없음(작업 집합 증가 < 200 MiB, CUDA 할당량 불변), RTX 3060 Ti 반복 AI p95 ≤ 3 s·보정 포함 p95 ≤ 5 s / 대조군: E001 v1.1.1 기준선
Git SHA: b5c98a4 + 작업 트리 / 재현: pytest tests(Windows venv) · tasks/T-021/scripts/stability.py --device cuda --runs 100 · --device cpu --runs 3
Dataset: 합성 STL·PLY·meditMesh(시험) + 로컬 실제 스캔 한 쌍(tests.test_io.case_paths, 결과는 지표만 저장) / val·test 미사용
Config: Hard 프리셋, 시드 = 실행 번호, 하악 고정, w07_a15_lp, 장치 cuda(100회)·cpu(3회), 시간은 준비(로드·예열)·첫 실행·반복 p50/p95를 구분
PC: Host Windows / RTX 3060 Ti 8 GB / Desktop venv(torch 2.8.0+cu128, PySide6 6.12.1, VTK 9.7.2)
checkpoint: desktop/weights/garf_ts.pt 39d289cf…
```

- **결과(16:15 KST 종료 · Verified, 자동 시험·로컬 스캔 한 쌍 범위)**
- 전체 pytest 56개 통과(16:04~16:08, 208 s, 건너뜀 0). 회귀 범위: STL·PLY XFORM 무시(`test_xform_ignores_standard_mesh`), meditMesh XFORM 전환(`test_meditmesh_xform_switch`), 실제 meditMesh 로딩(`test_real_medit`), 수동 조정·기즈모·Undo/Redo(`test_edits`, `test_pose_workflow`), 원본 복원 후 AI 위치 유지(`test_original_keeps_ai_position`), 반복 평가·취소(`test_batch_and_cancel`, `test_real_random_batch`), 모델 오류·보정 실패 복구(`test_model_error_and_refinement_failure_recovery`), 선택 결과 저장(`test_pipeline_choice_isolation_and_export`), 기존 v1.1.1 원본 대조(`test_reference`, CUDA·CPU full/cut). E008 평가(WSL CPU, 16:04~16:06)와 동시에 실행했다(시험에는 시간 기준 없음).
- 안정성 CUDA(16:07~16:12, 상악 159,656면·하악 144,590면, Hard 상악 단독 seed 0~99 + seed 0 재실행): 101회 모두 보정 `ok`, 비정상 행렬 0, 대체 실행 없음, seed 0 재실행 결과(AI·최종 자세) 비트 동일.

| 시간(CUDA) | 값 |
|---|---:|
| 준비(모델 확인·로드·예열, 같은 날 두 번째 이후) | 4.97 s(로드 0.38, 예열 2.72) |
| 예열 후 첫 실제 정렬(AI / 전체) | 2.17 s / 2.79 s |
| 반복 AI p50 / p95 / 최대 | 1.585 / 1.623 / 1.647 s |
| 반복 보정 p50 / p95 | 0.693 / 0.737 s |
| 반복 전체(샘플링 0.05 s 포함) p50 / p95 / 최대 | 2.402 / 2.480 / 2.501 s |

- 메모리(CUDA): 1회차 후 → 100회차 후 작업 집합 1,673 → 1,679 MiB(+5.7), 개인 바이트 3,830 → 3,833 MiB(+2.9), CUDA 할당량 223.7 MiB 그대로, 최고 할당 393 MiB. 누적 증가는 기준(작업 집합 < 200 MiB, CUDA 불변) 안이다.
- 안정성 CPU(16:12~16:15, seed 0~2 + 재실행): 4회 모두 `ok`, seed 0 재실행 비트 동일. AI p50 36.06 s, 보정 0.52 s, 전체 36.68 s. 작업 집합 1,529 → 1,601 MiB(3회, 첫 호출 프로파일링 포함, 추세 판단에는 횟수 부족).
- 성공 기준: GPU 반복 AI p95 1.62 s(목표 3 s), 보정 포함 p95 2.48 s(목표 5 s) 충족. 콜드 스타트(재부팅 직후) 예열은 E001·초기 점검에서 약 19 s였고 앱은 시작 시 백그라운드에서 준비한다.
- 한계: 실제 스캔 한 쌍과 합성 메시만 사용했다. 실제 마우스 조작 GUI 회귀는 자동 시험(pytest-qt)과 E007 캡처로 대신했다. 다른 PC, 물리적 GPU 없는 PC는 확인하지 않았다. 스캔 쌍의 정답 자세는 사용하지 않았다(정확도는 E008).
- 근거: `desktop/build/t021/e009/{pytest_log.txt, cuda100.json, cuda100_log.txt, cpu3.json, cpu3_log.txt}`(Git 제외, 지표만 저장).

## T-021-E010

### Windows Portable v1.2.0 (계획 기록 15:35 KST, 실행은 E009 종료 후)

```text
Experiment ID: T-021-E010 / 가설: packaging/build.py가 desktop/dist/1.2.0/BiteAlignment을 새로 만들고, 배포 폴더에 모델 garf_ts.pt(39d289cf…)·화살표 이미지·필수 모듈이 있으며 연구 자료·이전 가중치(safetensors)·이전 추론 모듈이 없고, 한글·공백 임시 경로 복사본이 자동(CUDA)·GPU 숨김·강제 CPU 자체 검사를 통과한다. dist/1.1.1은 E001 해시와 같게 보존된다 / 대조군: E001 v1.1.1 배포본
Git SHA: b5c98a4 + 작업 트리 / 재현: packaging/build.py → packaging/verify_distribution.py --json
Dataset: 합성 메시(자체 검사) / 실제 스캔·val·test 미사용
Config: PyInstaller 6.22.3 onedir, --windowed --noupx, LEGACY 모듈 제외, 시스템 경로만 남긴 PATH
PC: Host Windows / RTX 3060 Ti / Desktop venv
checkpoint: garf_ts.pt 39d289cf… (배포 폴더 weights/)
```

- 외부 배포·설치 마법사 제작은 범위 밖이다. 라이선스 검토와 별도 승인이 필요하다.
- **결과(16:32 KST 종료 · Verified, 같은 PC의 한글·공백 임시 경로 범위)**
- 1차 빌드(16:15~16:20, 5분 15초)는 배포 검사에서 실패했다. 결함 두 개를 고친 뒤 16:28~16:29에 다시 빌드했다.
  1. 검사 규칙 결함: 금지 폴더 `data`를 모든 깊이에서 찾아 torch 내부 `torch/utils/data`, `torch/distributed/elastic/utils/data`를 연구 자료로 오인했다. → 배포 최상위와 `_internal` 바로 아래 폴더만 검사하도록 고쳤다(`bitedata`, `GARF`, `data`, `refine`, `safetensors`는 계속 검출).
  2. 앱 결함: 한글·공백 경로에서 `torch.jit.load(str)`이 C fopen errno 42(Illegal byte sequence)로 모델을 열지 못했다(자동 모드 자체 검사 실패, 16.4 s). v1.1.1(safetensors)에는 없던 문제다. → `inference/garf_ts.py`가 Python 파일 객체로 넘기도록 고쳤다. 같은 경로에서 기존 호출 실패와 새 호출 성공을 재현했다(`path_check.py`). 회귀 시험 `test_loads_from_non_ascii_path`를 추가했다. 1차 빌드는 배포하지 않고 삭제했다(로그 보존).
- 최종 배포본 `desktop/dist/1.2.0/BiteAlignment`: 파일 2,445개, 파일 바이트 5,302,473,257 B(`du -sb` 5,304,263,209 B, 검사 후 16:49에 README 실행 시간 문구만 갱신해 교체 — 검사 시점 5,302,473,131 B), exe SHA-256 `c8b8b9b4b883bd7183df4b3fd2d67f5f8800b0cf1f0379e4cb0c47874631385d`(40,641,733 B), `weights/garf_ts.pt` `39d289cf…` 일치, PYZ 모듈 4,771개. `_internal/ui/icons` 화살표 4개, `licenses/NOTICE.txt`·GARF·PTv3·패키지 라이선스 포함. safetensors·npz·meditMesh·f32·csv·h5 파일과 이전 추론 모듈(`inference.engine` 등)·`bitedata`는 없다.

| 자체 검사(한글·공백 임시 경로, PATH=System32·Windows) | 장치 | 준비 | AI | 보정 | 프로세스 전체 | 결과 |
|---|---|---:|---:|---:|---:|---|
| 자동 | CUDA RTX 3060 Ti | 6.41 s(로드 0.56, 예열 2.63) | 2.07 s | 0.07 s | 21.92 s | ok |
| GPU 숨김(CUDA_VISIBLE_DEVICES=-1) | CPU | 2.42 s | 36.66 s | 0.10 s | 42.39 s | ok |
| 강제 CPU(--cpu) | CPU | 2.29 s | 36.50 s | 0.10 s | 41.83 s | ok |

- 세 검사 모두 제목 `Bite Alignment 1.2.0 | 연구용`, 모델 해시, XFORM 전환, AI 위치 복원, 결과 전환 시 모델 재호출 0회, 보정 `ok`, 저장 JSON `selected = refined`를 확인했다. GPU 숨김에서는 자동 선택이 처음부터 CPU를 골랐다(대체 실행 기록 없음). 합성 메시 최소 거리는 CUDA·CPU 모두 0.00049 mm였다.
- v1.1.1 보존: 16:21과 재빌드 후 16:32에 파일 2,443개, `du -sb` 5,304,783,504 B, exe `1aeab357…`, 가중치 `6d1e6903…`가 E001과 같았다.
- 같은 조건 비교(16:47~16:48, 배포 폴더에서 직접 실행, E001과 같은 방식): v1.2.0 자동 CUDA 9.89 s·9.77 s(준비 4.9 s, AI 2.07 s, 보정 0.07 s), 강제 CPU 41.31 s. v1.1.1은 E001에서 자동 CUDA 8.41 s(2회차), 강제 CPU 42.92 s였다. 위 표의 자동 21.92 s는 새로 복사한 경로에서 처음 실행한 시간이다. 차이는 첫 실행 부담(파일 캐시·보안 검사 등, 원인 미확인)으로 보인다(가설).
- 측정 스크립트 결함(앱 결함 아님): 첫 직접 실행 시도(16:36)에서 TEMP를 상대 경로로 넘기고 작업 폴더도 바꿔 자체 검사 보고서를 쓰지 못했다. 예외가 PyInstaller 오류 창에 걸려 10분간 멈췄다. 해당 프로세스(본 세션이 시작한 것)를 종료하고 절대 경로로 고쳐 재실행했다(`inplace.py`).
- 한계: 같은 Windows PC에서만 확인했다. Python 미설치 PC, 물리적으로 GPU가 없는 PC, 다른 GPU·드라이버, 설치 마법사는 시험하지 않았다. 외부 배포 전 GPL-3.0 등 라이선스 검토와 별도 승인이 필요하다.
- 근거: `desktop/build/t021/e010/{build1_log.txt, build_log.txt, verify1_log.txt, verify_log.txt, verify.json, path_check.py, inplace.py, inplace/, pytest_final_log.txt}`(Git 제외). 최종 코드 전체 pytest 57개 통과(16:32~16:36, 242 s).

## 사용자 추가 요청 (2026-12-22)

사용자가 E001~E010 검토 후 변경을 요청하고 09:3x KST에 계획을 승인했다. 결정: 불러온 위치를 GT로 자동 인식(체크박스 기본 ON), meditMesh는 XFORM 항상 적용(원본 좌표 기능 제거), 'GT로 지정'·'GT 복원' 버튼 제거, 상악 미세조정 제거, 부호 있는 표면 거리(음수 = 침투), 결과 비교에 GT 추가, 기존 `dist/1.2.0`을 새 빌드로 교체.

## T-021-E011

### 불러온 위치 GT 자동 인식·결과 비교 GT (2026-12-22 09:35 KST 시작)

```text
Experiment ID: T-021-E011 / 가설: 두 턱을 불러오면 체크박스(기본 ON)에 따라 불러온 위치가 GT가 되고, 끄고 켜도 턱은 움직이지 않으며 실행 취소로 되돌릴 수 있다. meditMesh는 항상 XFORM을 한 번만 적용한다. 원본 복원은 GT를 유지한다. 결과 비교의 GT 버튼은 현재 하악 기준 GT 상악으로 옮기며 모델을 다시 실행하지 않는다 / 대조군: E010 v1.2.0(수동 GT 지정, XFORM 전환)
Git SHA: ea967f6 + 작업 트리 / 재현: pytest tests/test_random_ui.py 등
Dataset: 합성 메시와 시험용 메시 / val·test 미사용
PC: Host Windows / Desktop venv / 실제 스캔 미사용
```

- **결과(09:37경 UI 시험 통과, 09:49 전체 시험 · Verified, 자동 시험 범위)**
- 구현: `core/session.py`에 `with_gt()`(불러온 위치 Pair()를 GT로 켜고 끔, 턱은 그대로)와 결과 `gt`(= `target()`, 현재 하악 기준 GT 상악)를 추가했다. `core/pipeline.align(gt=...)`이 GT 자세의 접촉 근사 지표도 계산한다. `ui/window.py`의 XFORM 체크박스와 좌표계 전환을 지우고 그 자리에 '불러온 위치를 GT로 인식'(기본 ON)을 두었다. meditMesh는 불러올 때 항상 `stored = True`다. 결과 비교에 GT 버튼·열을 추가하고 GT가 없으면 숨긴다. '현재 교합을 GT로 지정'·'GT 복원' 버튼을 지웠고 '원본 복원'은 GT를 유지한다. 결과 비교 표의 '관통'을 '침투'로 바꿨다.
- 시험: meditMesh XFORM 1회 적용과 GT 자동 인식, STL·PLY는 xform 무시, GT 켜기·끄기·실행 취소·다음 불러오기 적용, GT 결과 전환 시 모델 재호출 0회, GT 선택 저장(`selected = gt`, 현재 오차 0), 원본 복원 후 GT 유지. 기존 무작위 변환·반복 평가·실제 스캔 정렬 시험은 수동 GT 지정 없이 통과했다.
- 한계: GT가 의미 있으려면 파일이 맞물린 상태로 저장돼 있어야 한다. 앱은 이를 확인하지 않는다(README에 명시).
- 작업 중 실수: 파일 이름 변경 과정에서 `git rm --cached ui/adjustments.py`를 실행해 Git 색인을 바꿨다. 즉시 `git reset -q HEAD -- ui/adjustments.py`로 되돌렸고 스테이징된 변경이 없음을 확인했다(커밋 없음).

## T-021-E012

### 상악 미세조정 제거 (계획 기록 09:35 KST)

```text
Experiment ID: T-021-E012 / 가설: 03 상악 미세조정(기즈모, 상악 원본, 수치 입력)과 관련 코드를 지워도 무작위 변환·AI 정렬·결과 선택·실행 취소·거리 표시·저장이 그대로 동작한다. transform.json 형식은 유지한다(manual = 단위 행렬) / 대조군: E010
재현: 전체 pytest, selfcheck
```

- **결과(09:49 전체 시험 · Verified, 자동 시험 범위)**
- 지운 것: `ui/adjustments.py`(→ 이력만 남긴 `ui/history.py`), `visualization/gizmo.py`, `core/transforms.py`, `tests/test_manual.py`, 3D 화면의 기즈모 마우스 처리. '04 교합 분석'은 '03'이 됐다. 수치 입력 대기 상태(`pending`)에 묶였던 버튼 활성 조건도 정리했다.
- 유지: 실행 취소·다시 실행, 결과 비교 전환, 저장 JSON 형식(`manual_base`, `manual` 유지, manual은 단위 행렬 ±2.2×10⁻¹⁶).
- 전체 pytest 57개 통과(09:46~09:49, 188 s). 미세조정 시험 1개를 지우고 GT·침투·이름 시험을 추가해 개수는 E010과 같다.

## T-021-E013

### 부호 있는 표면 거리 (계획 기록 09:35 KST)

```text
Experiment ID: T-021-E013 / 가설: VTK vtkImplicitPolyDataDistance의 부호(상대 표면 법선 기준)를 살리면 음수가 침투 깊이를 나타낸다. 맞닿는 부위(|d| < 2 mm)에서 보정 코드의 접평면 부호(refinement.contact.signed)와 대부분 일치하고, 접촉부 밖의 가짜 깊은 침투는 드물다 / 대조군: 접평면 부호, 합성 도형의 해석해
Dataset: 합성 평면·구, 로컬 스캔 한 쌍(E009와 같음), val GT 교합 약 30쌍(full) / test 미사용
평가: 부호 일치율, d < -0.5 mm 점의 위치(접평면 거리와 비교), 표시 기본 범위 -0.5 ~ 1.0 mm
```

- **결과(2026-12-22 10:34 KST · 중단, 사용자가 교합 분석 기능 제거를 결정)**
- 구현은 했다(부호 있는 거리, 침투 자주색 표시, 기본 범위 -0.5~1.0 mm, 상태 표시줄 최대 침투·비율, 시험 3개). 이후 E016에서 교합 분석 화면을 지워 앱에서 빠진다.
- 1차 실행(09:38~10:08)은 30분 timeout으로 10세트에서 끊겼고 상세가 저장되지 않았다. 2차 실행(10:10~10:33, 3개 병렬)은 기능 제거 결정으로 중단했다. 로컬 1쌍 + val 27쌍의 집계: 2 mm 이내에서 VTK 부호와 접평면 부호 일치율 최소 1.0000(양방향). GT 교합에서 2 mm 이내 음수 비율 중앙값 0.09%, 최소값 중앙값 -0.03 mm. 0.3 mm 가까이 붙이면 음수가 늘고 떨어뜨리면 줄어든 세트 20/27.
- 한계(사실): 접촉부에서 먼 곳의 가짜 깊은 침투가 있었다. set_0146 하악→상악 3,553점이 -1 mm 미만(최저 -24.3 mm)인데 2 mm 이내 최소값은 -0.03 mm였다. set_0020, set_0331에서도 같은 현상이 있었다. 열린 스캔의 경계 근처에서 법선 부호가 뒤집힌 것으로 보인다(해석). 표시 기능을 유지했다면 2 mm 이내로 침투 표시를 제한해야 했다.
- 근거: `desktop/build/t021/e013/{run1_timeout_log.txt, run2_shard*.log, rows_*.jsonl, signed_check.json, signed_summary.json}`.

## T-021-E014

### 시험·화면·Windows Portable v1.2.0 재빌드 (계획 기록 09:35 KST)

```text
Experiment ID: T-021-E014 / 가설: 변경 후 전체 pytest·ruff 통과, 화면 캡처에서 새 UI 확인, 재빌드한 dist/1.2.0이 배포 검사와 한글·공백 경로 자체 검사 3종(자동·GPU 숨김·강제 CPU)을 통과한다. 기존 dist/1.2.0은 새 빌드 통과 후 교체한다. dist/1.1.1은 E001 해시와 같다 / 대조군: E010
재현: packaging/build.py → packaging/verify_distribution.py --json
```

- 추가 요청(같은 날): 결과 비교에 GT 열·버튼 추가(E011에 포함), 프로그램 이름을 "MEDIT Bite Assembly"로 변경(E014 빌드에 포함, 실행 파일·폴더 `MEDITBiteAssembly`).

## T-021-E015

### 앱 시험용 test 대표 데이터 추출 (2026-12-22 10:05 KST 시작, 사용자 승인 10:04)

```text
Experiment ID: T-021-E015 / 목적: 앱 수동 시험용 대표 데이터 10세트(전악 5, 편악 5) / 가설 없음(데이터 준비)
Dataset: bitedata/splits/split_v1.csv test 428세트(split_v1_clean test와 동일). 학습 미사용. 사용 범위: 저장된 표면 점(refine/runs/T-020/points, full 8192점)의 형상 수치 계산과 원본 meditMesh 복사만. 모델 실행·예측·오차 계산 없음
분류: 턱별 교합면 투영 길이·폭·좌우 분포로 전악/편악 판정(기준값은 분포 확인 후 기록), 육안 메모 'partial'과 대조. 상·하악 같은 종류만 후보
제외: 상하악 뒤바뀜, 방향 뒤집힘, 메모상 정합 문제
선정: 종류별 면적 분포 10·30·50·70·90% 위치에 가장 가까운 세트, 동점은 seed 0
출력: data/desktop_test_v1/{종류_번호_set}/(상·하악 meditMesh), manifest.csv(UTF-8 BOM), README.md. 원본과 SHA-256 대조. Git 제외
```

- **결과(10:07 KST 종료 · Verified, 해시·앱 로더 범위)**
- 형상 분포는 둘로 갈렸다. 두 턱 중 작은 L2가 25 mm 미만인 세트가 150개, 35 mm 이상이 다수였다. 기준: 전악 = 두 턱 L2 ≥ 35 mm·L1 ≥ 45 mm, 편악 = 두 턱 L2 ≤ 22 mm·L1 ≤ 60 mm. 육안 메모에 'partial'이 있는 18세트 중 다수가 L2 13~24 mm였다(일부는 전악 폭이거나 상·하악 종류가 달라 후보에서 빠짐).
- 제외 28세트(상하악 뒤바뀜 10 — 방향 뒤집힘 표시 세트는 모두 여기에 포함, 메모상 조각·분리·다이 모형 등 18). 후보 전악 212, 편악 75.
- 선정(면적 10·30·50·70·90% 위치): full_01 set_3054(8,000 mm²) · full_02 set_3855 · full_03 set_3198 · full_04 set_1269 · full_05 set_0121(17,562 mm²) / partial_01 set_1738(2,505 mm²) · partial_02 set_0966(메모 'partial scans') · partial_03 set_3030 · partial_04 set_3376 · partial_05 set_3397(5,250 mm²).
- 복사: `data/desktop_test_v1`(Git 제외) 10세트 × 상·하악 meditMesh, 47,541,541 B, 20개 파일 모두 원본과 SHA-256 일치. `manifest.csv`(UTF-8 BOM), `README.md` 작성. 앱 로더(`mesh_io.load`)로 20개 모두 경고 없이 열렸고 XFORM이 적용됐다(면 수 전악 33만~64만, 편악 8만~33만).
- test 사용: 형상 수치 계산과 복사만 했다. 모델 실행·예측·오차 계산 0회. 렌더 이미지를 AI에 입력하지 않았다.
- 한계: 분류는 형상 수치 기준이며 사람이 확인하지 않았다. 편악 세트의 좌우(어느 쪽인지)는 구분하지 않았다.
- 근거: `desktop/build/t021/e015/{arch_test.csv, selection.json}`, 스크립트 `tasks/T-021/scripts/{arch_types.py, select_testset.py, copy_testset.py}`.

- **수정(2026-12-22 10:16 KST · 사용자 지적)**: full_02 `set_3855_case131461736`은 상하악이 떨어져 있었다(T-020 gap_min 0.986 mm, ul_contact 0 mm², test 중 > 0.5 mm 13건에 속함). 선정 기준에 간격 조건(gap_min ≤ 0.5 mm)이 빠져 있었다. 조건을 추가하자 전악 후보는 199개가 됐다. 요청대로 full_02만 바꾸고 나머지 9세트는 유지했다(모두 gap_min ≤ 0.131 mm, 접촉 56 mm² 이상). 새 full_02는 간격 조건을 적용한 후보 중 면적 30% 위치에 가장 가까운 `set_4470_case128265507`(9,913 mm², gap_min 0.161 mm, 접촉 309 mm²)이다. 해시 일치, 앱 로더에서 경고 없이 열림. 빠진 세트의 복사본 폴더만 지웠다(원본 유지). manifest에 gap_min_mm 열을 추가했다. 전체를 다시 뽑으면 full_03·full_04도 바뀌지만(set_3611, set_3872), 정상인 세트를 바꾸지 않으려고 유지했다. 근거 `desktop/build/t021/e015/{selection_v1_before_gap.json, selection.json}`.

- **수정 2(2026-12-22 10:24 KST · 사용자 지적)**: partial_01 set_1738과 partial_05 set_3397은 중간에 치아가 없어 대표 자료로 부적합하다는 지적에 따라 교체했다. 치아 높이 측정(`tooth_gaps.py`: 긴 축 2 mm 구간별 높이 95분위수, 양쪽보다 낮은 정도)에서 partial_01 하악 함몰 8.4 mm·폭 20 mm, partial_05 상악 13.4 mm였다. 지적과 일치한다. 편악 후보 75개 중 두 턱 모두 함몰 ≤ 2 mm는 19개뿐이었다(함몰 중앙값 5.3 mm). 이 측정은 사람이 검증하지 않은 근사치다(지대치·치간 깊이에도 반응할 수 있음). 19개 중 같은 면적 위치에 가장 가까운 set_4284(10%, 2,383 mm², 함몰 1.3 mm, 간격 0.020 mm)와 set_2683(90%, 4,711 mm², 함몰 1.6 mm, 간격 0.101 mm)으로 바꿨다. 해시 일치, 앱 로더 경고 없음. 같은 측정에서 partial_02 하악(7.9 mm·8 mm)과 partial_03 하악(4.3 mm·2 mm)도 함몰이 보여 사용자 확인 대상으로 보고했다. 전악의 함몰 값은 U자형 때문에 의미가 없다. 근거 `desktop/build/t021/e015/gaps_test.csv`.

## T-021-E016

### 교합 분석 제거·무작위 변환 입력 저장 (2026-12-22 10:34 KST 시작, 사용자 승인)

```text
Experiment ID: T-021-E016 / 가설: 03 교합 분석(표면 거리, 색상 막대)을 지워도 정렬·결과 비교·저장이 그대로 동작한다. 새 '03 결과 저장'의 '무작위 변환 입력도 저장'(기본 ON)은 무작위 변환된 상·하악을 maxilla_input·mandible_input으로 저장하고 정점이 trial.start 자세와 일치한다. OFF 또는 무작위 변환이 없으면 입력 파일을 만들지 않는다 / 대조군: E014 이전 저장 결과
결정(사용자 권장안 승인): 결과 비교 표의 접촉·침투 근사 지표 유지, 파일 이름 maxilla_input·mandible_input, 무작위 변환 없으면 생략
재현: 전체 pytest, selfcheck, packaging/build.py → verify_distribution.py
Dataset: 합성·시험용 메시 / val·test 미사용
```

- **결과(2026-12-22 10:47 KST · Verified, 자동 시험·같은 PC 배포 검사 범위)**
- 구현: `ui/analysis.py`를 지우고 `ui/export.py`(03 결과 저장)로 바꿨다. 형식 선택·저장 버튼·'무작위 변환 입력도 저장'(기본 ON)이 들어 있다. 3D 화면의 거리 색상·색상 막대 코드를 지웠다. `mesh_io/exporter.export_files(inputs=True)`는 trial.start 자세의 상·하악을 `maxilla_input`·`mandible_input`으로 쓰고 `transform.json`의 `random_input`에 파일명·전체 변환을 기록한다. 끄거나 무작위 변환이 없으면 `saved=false`와 이유를 기록한다. `visualization/geometry.distance`는 시험용으로 남겼다(부호 있는 값).
- 시험: 전체 pytest 56개 통과(10:36~10:39). 교합 분석 시험 2개를 지우고 입력 저장 시험 1개를 추가했다. 입력 파일 정점이 trial.start 자세와 1e-5 mm 이내로 일치하고(상·하악 모두 이동, 현재 자세와 다름), OFF·무작위 없음에서 파일이 생기지 않음을 확인했다.
- 빌드(E014 대체): E014 빌드(검사 전, 교합 분석 포함)는 지우고 10:39~10:44에 다시 빌드했다. `dist/1.2.0/MEDITBiteAssembly` 파일 2,445개, 5,302,460,938 B, exe SHA-256 `e08bafec8408bedcea27e614120ece46a67fb400a6ccce9d1db0d52bd29a919b`, 모델 `39d289cf…` 일치, PYZ 모듈 4,769개, 화살표 아이콘 4개.
- 배포 검사(10:44~10:46, 한글·공백 임시 경로, 시스템 PATH만): 자동 CUDA 22.19 s(준비 6.53, AI 2.14, 보정 0.08), GPU 숨김 CPU 40.94 s(AI 35.29), 강제 CPU 40.67 s(AI 35.22). 셋 모두 ok, 제목 `MEDIT Bite Assembly 1.2.0`, GT 자동 인식, meditMesh XFORM, GT 전환, 결과 전환 시 재추론 0회, 보정 ok·selected=refined, 무작위 입력 저장 확인.
- v1.1.1 보존: 파일 2,443개, exe `1aeab357…`(E001과 같음). 기존 `dist/1.2.0/BiteAlignment`(E010 빌드)은 검사 통과 후 삭제했다(승인된 교체).
- 근거: `desktop/build/t021/e016/{pytest_log.txt, build_log.txt, verify_log.txt, verify.json}`.

## T-021-E017

### v1.2.0 설치 마법사 (2026-12-22 10:47 KST 시작, 사용자 요청 "빌드 마치고 설치파일을 만들어주세요")

```text
Experiment ID: T-021-E017 / 가설: Inno Setup 7로 dist/1.2.0/MEDITBiteAssembly에서 설치 파일 MEDITBiteAssembly_Setup_v1.2.0.exe를 만들고 SHA-256 파일을 함께 만든다
설정: 새 스크립트 packaging/MEDITBiteAssembly.iss(v1.1.0 BiteAlignment.iss 기반, 제품명·실행 파일·모델 garf_ts.pt·AppId MEDITBiteAssembly.Research·설치 폴더 %LOCALAPPDATA%\Programs\MEDITBiteAssembly). 새 AppId라 v1.1.0 'Bite Alignment' 설치본과 나란히 설치된다. build_installer.py는 버전으로 제품을 고른다(1.2.0 이상 = MEDIT Bite Assembly). 기존 v1.0.0·v1.1.0 설치 파일과 스크립트는 그대로 둔다
범위: 로컬 설치 파일 생성. 외부 배포는 라이선스 검토 후 별도 승인
```

```text
결과(2026-12-22 10:47~10:49 KST, 로그 desktop/build/t021/e016/installer_log.txt): build_installer.py 종료 코드 0. 필수 파일·연구 입력 혼입 검사 통과, Inno Setup 7 컴파일 129.6초
산출물: desktop/installer/MEDITBiteAssembly_Setup_v1.2.0.exe 2,463,649,948 B(단일 EXE, 분할 없음), SHA-256 2dcc56c0ecdcc345b7a500b5515cb10e621c1766ff426f37845c5b984bf3e869. .sha256 파일 값과 WSL sha256sum 일치
보존: v1.0.0·v1.1.0 설치 파일 그대로, dist/1.1.1 파일 2,443개·exe 1aeab357… 그대로. dist/1.2.0에는 MEDITBiteAssembly만 남음(이전 BiteAlignment exe c8b8b9b4… 삭제). installer/·dist/는 .gitignore 대상
미확인: 설치·제거 시험은 하지 않았다. packaging/verify_installer.ps1은 v1.1.0 이름·가중치를 가정하므로 v1.2.0용 수정이 필요하다. 사용자 계정에 설치하면 등록·바로 가기가 생기므로 시험 계정에서 하는 것이 맞다
문서: desktop/README.md 설치 안내를 v1.2.0으로, desktop/VALIDATION.md에 12/22 변경·재빌드 기록 추가
```
