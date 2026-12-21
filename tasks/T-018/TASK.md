# T-018 · GARF TorchScript 변환 및 C++ LibTorch 2.8.0 이식

보조 · P1 · Host 전용 · GARF Deployment Agent · [등록부](../../management/TASKS.md) · [D-026](../../management/DECISIONS.md)

## 배경과 가설

[T-010](../T-010/TASK.md)의 [RPF 이식 방식](../../RPF/torchscript/README.md)을 참고해 [T-015-E006](../T-015/RESULTS.md#t-015-e006)의 GARF 단독 추론을 단일 `garf_ts.pt`로 배포한다. 입력과 초기 자세를 공유하고 OSI 및 좌표 복원을 보존하면 기본 Torch 연산만으로도 원본과 동등한 정렬을 재현할 수 있다는 가설을 검증한다.

- 대상은 epoch 259 비 EMA `GARF/runs/saved_model/t015_e006/best_raw.ckpt`다. 등록 시 로컬 표준 경로에서 미확인이다. 체크포인트 출처와 해시를 확인하기 전까지 최종 모델로 표시하지 않는다.
- [E007](../T-015/RESULTS.md#t-015-e007) 기존 test 428건에서 단독 full/cut 중앙값은 1.330/1.227 mm였다. 외부 후처리 적용값 0.914/0.772 mm는 이번 비교에서 제외한다. T-017 후처리와 신규 학습은 범위 밖이다.
- [Desktop 구현](../../desktop/inference/engine.py)은 참고용이다. 이전 bite_garf_pub 가중치는 개발용으로만 표시한다. [원본 추론](../../GARF/garf_common.py)과 [평가 코드](../../GARF/t015_eval.py)를 기준으로 삼는다.

## 입출력 계약

호출자가 하악·상악 표면을 각각 기본 2,500점으로 샘플링한다. 네 입력만으로 기본 추론이 가능해야 한다.

```text
forward(lower_points, lower_normals, upper_points, upper_normals,
        num_samples=1, num_steps=20, initial=None, one_step_init=True)
```

- 입력은 하악 [N,3], 상악 [M,3] float32 좌표(mm)와 대응 단위 법선이다.
- 선택 입력 initial은 [K,2,7] 정규화 이동과 단위 쿼터니언(wxyz)이다. RPF의 점별 잡음과 구분한다.
- 출력은 상악을 하악 좌표계로 옮기는 float64 [K,4,4] 강체 변환이다. 열벡터 기준 R p + t, 이동 단위 mm다.

## 실험 계획

| 순서 | 작업 | 검증 근거 |
|---|---|---|
| E001 | 로컬 환경·SDK와 가중치 확인 | SHA-256, 추론 텐서 누락·초과 검사, 원본 입력·초기 자세·출력 저장. 원본 실행이 어려우면 대조 자료의 출처와 한계 기록 |
| E002 | 기본 Torch 연산 구현 | 전처리, PTv3, 희소 합성곱·Attention·scatter 대체, Denoiser, 쿼터니언, 기준 악 고정, 좌표 복원. OSI 1회 후 본 추론 20단계 |
| E003 | torch.jit.script 변환 | 단일 파일 저장·재로드, export_opnames로 외부 연산 의존성 점검 |
| E004 | 단계별 수치 대조 | 동일 입력과 초기 자세로 원본·이식 Python·재로드 모델의 특징, OSI, 각 단계 자세와 행렬 비교. 여러 seed 검증 별도 기록 |
| E005 | 실제 C++ 실행 | Windows x64 MSVC Release 및 CMake로 LibTorch 2.8.0 빌드·버전 확인. Python 없이 torch::jit::load, CPU·CUDA별 동일 입력 반복 비교 |
| E006 | 정확도 검증 | 동일 val 사례에서 원본과 변환본 비교. K=1, seed=0, OSI 사용, 20단계. full/cut 분리 |
| E007 | 최적화·배포 | 장치별 지연시간·최대 메모리, 재현 명령, C++ 예제와 빌드 문서, 모델 해시 및 검증 보고서 제공 |

## 성공 기준

- 원본 대비 회전 차이 중앙값 ≤ 0.2°, 이동 차이 중앙값 ≤ 0.1 mm. 같은 장치와 초기 자세에서 Python TorchScript와 C++ 차이는 각각 ≤ 0.001°, ≤ 0.001 mm를 목표로 한다.
- val full/cut 각각 오차 중앙값 증가 ≤ 0.05 mm, 신규 뒤집힘 및 NaN/Inf 0건. 회전 직교성·행렬식, p95, 5 mm 초과 건수와 악화 사례를 보고한다. 원본 반복 편차와 이식 오차를 분리한다.
- E006 가중치로 모든 단계를 검증한다. 이전 가중치, Python 재로드 또는 WSL 단독 성공만으로 Windows 이식 완료를 선언하지 않는다.

## 환경·수정 범위·보고

- Host `/mnt/d/repo_AI/biteAssembly`, WSL2, RTX 3060 Ti, PyTorch 2.8.0+cu128. Windows LibTorch SDK는 착수 시 확인한다. 기준 main `e478c3109616b5fe29bc17e9231996448405a2c2`. 실행 시 실제 SHA와 미커밋 변경을 기록한다.
- 수정은 `GARF/torchscript/` 아래 구현·export·검증·benchmark·cpp·문서와 이 업무 기록으로 한정한다. 기존 RPF, Desktop, GARF 학습·공통 평가 코드는 보존한다. 모델과 검증 자료는 로컬 artifacts에 보관하고 가중치·환자 데이터·개별 예측은 Git에서 제외한다.
- 로컬 구현, 변환, 빌드, val 평가와 최적화는 자율 진행한다. SSH 및 원격 작업 금지. test 사용과 커밋은 별도 사용자 승인 사항이다.
- [공통 규칙](../../management/HARNESS_RULES.md)에 따라 [STATUS](STATUS.md)와 [RESULTS](RESULTS.md)를 갱신한다. 가중치가 없으면 독립 작업을 진행하고 최종 변환에 필요한 로컬 경로를 보고한다.
