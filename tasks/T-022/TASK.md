# T-022 · GARF 학습용 Docker 컨테이너 (45번)

보조 P2 · 45번 RTX A6000×2 · GARF Container Agent · [D-035](../../management/DECISIONS.md) · [상태](STATUS.md) · [결과](RESULTS.md)

## 목적과 근거

GARF는 지금 46·47번 conda `garf` 환경에서만 학습할 수 있다. 45번 A6000 2장은 [T-016](../T-016/FINAL_REPORT.md) 종료 후 유휴다. [T-011](../T-011/TASK.md)의 [VoxelMIP 컨테이너](../../docker/voxelmip/README.md) 보안 설계를 재사용해 GARF 학습 환경을 만든다.

**가설**　같은 보안 제약에서도 GARF 의존성이 A6000에서 동작하고, 46번의 [T-015-E006](../T-015/RESULTS.md#t-015-e006) 평가 결과를 재현한다. 보안 제약은 비 root 실행, 읽기 전용 루트 파일시스템, `--cap-drop ALL`, 읽기 전용 데이터다. 의존성은 flash-attn, spconv, pytorch3d, torch-scatter다.

**참고 자료**
- [GARF 환경 설치 스크립트](../../GARF/env/setup_garf_env.sh)와 `GARF/env/pip_freeze.txt`. Python 3.12, torch 2.8.0+cu128, flash-attn 2.8.3, pytorch3d 0.7.8, spconv-cu126 2.3.8, torch-scatter 2.1.2, lightning 2.6.0이다. wandb와 mitsuba는 제외한다.
- [GARF README](../../GARF/README.md)의 준비 순서. upstream ai4ce/GARF는 GPL-3.0이므로 commit 8c123c5를 작업 공간 `GARF/upstream/`에 받는다. 고치지 않고, 이미지와 Git에 넣지 않는다.
- [docker/voxelmip/](../../docker/voxelmip/)의 Dockerfile, entrypoint.sh, sshd_config, profile.sh, run.sh, verify.sh.

**45번 관측 (2026-12-22 14:27 KST, 총괄 읽기 전용)**
- GPU: A6000 2장 유휴, 드라이버 595.91(CUDA 13.2).
- 디스크: 컨테이너 루트 878 GB 중 91% 사용, 78 GB 남음.
- 작업 공간 데이터: 스캔 원본과 `eda_out`만 있다. 점 데이터, 접촉 라벨, 가중치는 없다.
- 작업 공간 HEAD: `d1aa08e`.

## 확정한 설계 (등록 시 권장안 채택)

1. **별도 컨테이너**
   - 이미지는 `garf-agent:1`, 컨테이너는 `garf-agent`다.
   - 네트워크는 `garf-net`(ICC 차단), 홈 볼륨은 `garf-agent-home`, SSH는 `10.100.1.45:8791`이다.
   - GPU는 VoxelMIP와 같은 호스트 2·3번을 쓴다. 두 컨테이너가 동시에 학습하지 않는다.
   - CPU 32, 메모리 256 GiB, shm 16 GiB 상한은 VoxelMIP와 같다. 기존 `voxelmip-agent`는 그대로 둔다.
2. **데이터는 45번 원본에서 재생성한다**
   - `bitedata.extract_points`와 `GARF/make_contact_labels.py`로 점 데이터와 접촉 라벨을 만든다.
   - 산출물은 작업 공간 안 Git 제외 경로에 둔다. 원본 데이터 마운트는 읽기 전용을 유지한다.
   - 46번 자료와 세트별 해시 또는 수치로 대조한다. 대조 범위는 val 일부 세트다.
   - T-015 E006 체크포인트(`best_raw.ckpt`)는 46번에서 복사가 필요하다. 별도 승인 후 진행한다.
3. **범위는 환경 구축과 재현 검증까지다.** 본 학습은 별도 업무로 승인받는다.

## 실험 계획

| 순서 | 작업 | 장비·수행자 | 확인할 근거 |
|---|---|---|---|
| E001 | `docker/garf/` 작성(아래 상세) | Host · 담당 | 파일 검토, 가능하면 Host 빌드 시험 |
| E002 | 45번 빌드·실행·`verify.sh` | 45번 호스트 · **사용자 직접** | 빌드 로그, 이미지 크기, 점검 결과 |
| E003 | 학습 자료 준비: 점 데이터·접촉 라벨 재생성과 46번 대조, 공개 가중치 받기(gdown, GARF.ckpt·GARF_mini.ckpt), 승인 후 E006 체크포인트 | 45번 컨테이너 | 세트 수, 해시·수치 대조, SHA-256 |
| E004 | 동작 검증: 설치 스크립트 7단계 GPU 연산 검사(A6000 각각), `GARF/check_bite.py`, 2-GPU 학습 기동 | 45번 컨테이너 | 실행 로그 |
| E005 | 재현과 속도: E006 체크포인트 val 428건 full/cut 평가(보정 전·후), 짧은 학습(약 100단계) | 45번 컨테이너 | 46번 기록과 세트별 차이, 단계당 시간, GPU 메모리 |
| E006 | `docker/garf/README.md`와 버전 기록 정리 | Host | 문서, 고정 버전 목록 |

**E001 상세**
- Dockerfile:
  - 베이스는 `nvidia/cuda:12.8.x-base-ubuntu24.04`(시스템 Python 3.12)다.
  - torch 계열은 시스템 Python에 설치해 agent가 바꿀 수 없게 한다.
  - flash-attn·pytorch3d wheel 주소는 설치 스크립트와 같게 둔다.
- requirements는 `GARF/env/pip_freeze.txt`에서 고정 버전으로 만든다.
- 실행·점검 스크립트는 VoxelMIP 것을 이름과 포트만 바꿔 재사용한다.
- `verify.sh`에 GARF 의존성 import와 GPU 연산 검사를 추가한다.

## 성공 기준

- 고정 버전으로 이미지 빌드가 재현된다. `verify.sh` 보안 항목이 VoxelMIP 컨테이너와 같은 수준으로 모두 통과한다. 비 root, 읽기 전용 루트, cap-drop, no-new-privileges, setuid 없음, 데이터 읽기 전용, 지정 GPU만 노출, ICC 차단을 확인한다.
- flash-attn, spconv, pytorch3d, torch-scatter가 A6000 2장에서 각각 동작한다. `check_bite.py`가 통과한다. 정답 입력 시 오차 0, 공개 가중치 적재, flash·SDPA 일치를 확인한다.
- 재생성한 점 데이터·접촉 라벨이 46번 자료와 대조 범위에서 일치한다. 불일치 시 원인을 기록하고 E005는 46번 자료 기준으로만 판정한다.
- E006 체크포인트 val full/cut 중앙값이 46번 기록과 0.01 mm 이내다. 5 mm 초과 건수도 같아야 한다. 보정 전·후를 함께 본다. 장치 차이에 따른 세트별 차이 분포를 보고한다.
- 짧은 학습에서 NaN·Inf 0건이다. 단계당 시간과 최대 GPU 메모리를 46번 RTX 4090 기록과 비교해 보고한다.
- test 세트는 사용하지 않는다. 본 학습은 하지 않는다.

## 작업 범위와 보고

- **기준:** Host `/mnt/d/repo_AI/biteAssembly` main `6b10f07`. 착수 시 실제 SHA와 변경 파일을 대조한다.
- **수정 범위:** `docker/garf/`와 본 업무 기록만 수정한다. `docker/voxelmip/`, GARF 연구 코드, bitedata는 참조만 한다. 수정이 필요하면 보고 후 승인받는다.
- **45번 배치:**
  - 실행 스크립트와 키는 호스트 `~/garf-docker/`에 둔다. Agent가 쓸 수 없는 위치다.
  - 작업 공간은 기존 `/data1/hyunbincho/CODES/biteAssembly`를 `/workspace/biteAssembly`로 공유한다.
  - 데이터는 `/data1/hyunbincho/DATA/biteAssembly/data`를 읽기 전용으로 연결한다.
  - 작업 공간 코드 갱신 방법(현재 `d1aa08e`)은 착수 시 사용자와 정한다.
- **금지 사항:**
  - Docker 데몬 설정 변경·재시작 금지. 모든 docker 명령에 `garf-agent` 이름을 지정한다.
  - 다른 팀원 컨테이너와 `voxelmip-agent`를 조작하지 않는다.
  - 작업 공간 `.git/config`에 토큰을 두지 않는다. 컨테이너에서 push하지 않는다.
  - wandb를 쓰지 않는다. 데이터·가중치·예측·로그는 Git에서 제외한다.
- **디스크:** 이미지 크기 목표는 15 GB 이하다. 빌드 전 남은 용량을 사용자와 확인한다. 빌드 캐시 정리는 이 이미지에 한한다.
- **승인 범위 (D-035):**
  - 포함: 업무 등록, Host에서 `docker/garf/` 작성.
  - 승인 필요: 45번 빌드·실행(사용자 수행), 45번 컨테이너의 인터넷 사용(pip, gdown), 46번에서 E006 체크포인트 복사, 총괄 읽기 전용 조회 범위에 8791 포트 컨테이너 추가, 본 학습, Git 커밋.
- **보고:** [공통 규칙](../../management/HARNESS_RULES.md)에 따른다. 실제 시작 전 RESULTS.md에 실험을 기록한다. 상태·근거·오류·다음 작업·필요 승인은 STATUS.md에 갱신한다.

## Worker Agent Prompt

T-022 업무를 수행해주세요. AGENTS.md, management/HARNESS_RULES.md, tasks/T-022/TASK.md, STATUS.md, RESULTS.md를 먼저 읽어주세요. 승인된 범위는 E001입니다. Host에서 docker/garf/를 작성하고, docker/voxelmip/와 GARF/env/setup_garf_env.sh를 참조합니다. 45번 호스트 작업은 사용자가 직접 수행하니, 빌드·실행 절차와 확인 항목을 README에 정리해 보고해주세요. 기존 코드와 실행 중인 작업을 보존하고, 확인할 수 없는 항목은 UNKNOWN으로 남겨주세요.
