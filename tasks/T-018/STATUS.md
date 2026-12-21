# T-018 · GARF TorchScript 이식 진행 상태

- 상태 `REVIEW` · E001~E007 완료 보고 · 총괄 검토 대기

## 등록 당시 · 2026-12-21 10:03 KST · TODO
- 보조 P1 · Host RTX 3060 Ti · 담당 역할 GARF Deployment Agent · 작업자 미가동
- 현재 실험 없음. [D-026](../../management/DECISIONS.md)에 따라 로컬 전용으로 등록했다.
- 실행 오류 없음. E006 best_raw.ckpt는 표준 경로에서 미확인이다. Windows SDK 설치 여부도 확인이 필요하다.
- 다음 단계는 [E001](TASK.md#실험-계획)이다. 기존 로컬 가중치로 개발을 시작할 수 있다. 최종 변환에는 E006 원본이 필요하다. SSH 금지, test와 커밋은 별도 승인한다.
- 상태 `IN_PROGRESS` · 2026-12-21 10:16 KST · GARF Deployment Agent 착수
- 현재 실험 E001. Host 로컬 전용, SSH 미사용. 작업 시작 시 HEAD `693c6376b8a2bc082b865e3354a9e6d0b159c81d`(등록 기준 `e478c31` 이후 커밋), 관리·T-017 등 타 업무 파일의 미커밋 변경이 있으며 이 업무는 건드리지 않는다.
- 근거: E006 `best_raw.ckpt`는 로컬에 없다(`GARF/runs/saved_model`에 bite_garf_pub·scratch·contact·smoke만 존재). 개발은 `bite_garf_pub` 가중치로 진행한다. 원본 대조 자료 `.garf-validation/reference.npz`(val 2건, bite_garf_pub last, RTX 3090 원본 실행) 확인.
- Windows 빌드 도구: VS2022 Professional MSVC 14.39, CMake 3.28.3, CUDA 12.8, Windows Python 3.11 venv의 torch 2.8.0+cu128(헤더·CMake 설정 포함)을 LibTorch 2.8.0 SDK로 사용 예정.
- 원본 실행용 로컬 환경 `~/envs/garf_ref`(torch_280 위 venv, spconv-cu126 2.3.8, flash-attn 2.8.3, pytorch3d 0.7.8, torch-scatter 2.1.2 등 GARF env 버전) 설치 완료. 패키지 다운로드만 했고 외부 전송은 없다.
- 오류 없음. 다음 단계: 원본 로컬 실행 확인, 해시·텐서 점검, E002 구현. 필요 승인: 최종 변환용 E006 `best_raw.ckpt`를 Host `GARF/runs/saved_model/t015_e006/`로 복사(사용자 수행).
- 상태 `IN_PROGRESS` · 2026-12-21 10:40 KST · E001 완료, E002·E003 1차 완료, E004 진행
- 사용자 지시(10:33 KST, 대화): "E006 가중치는 다른 원격 서버에서 직접 가져오세요". 착수 시 SSH 금지 지시와 D-026의 원격 제외를 이 파일 1회 읽기 복사로 한정해 갱신한 것으로 해석했다. 46번(`hbcho@10.100.16.46`)에서 `t015_e006/best_raw.ckpt`·`best_raw.json`만 읽어 `GARF/runs/saved_model/t015_e006/`로 복사했다. 원격 프로세스·파일 변경 없음. SHA-256 `3c067f6ed6b129b1cc9ff52d5bb26409316a3d90e329cc92584276d907e0066b`(원격·로컬 일치), epoch 259, 원 가중치, 학습 중 val RMSE 중앙값 1.3617 mm(T-015 E006 기록과 일치). 총괄은 D-026 갱신 여부를 확인 바람.
- 로컬 val 점 자료: 원시 스캔에서 `bitedata.extract_points`(수정 없음)로 val 428세트를 `GARF/runs/torchscript/points_v1_local/`에 생성(표준 경로 미사용). 원본 서버 입력과 2건 비트 일치.
- E003: dev 가중치(bite_garf_pub last) `garf_ts.pt` 214.8 MB, 연산 118개 모두 aten/prim. CPU에서 eager·script·재로드 차이 0. CUDA 반복 편차 0.001~0.003°는 희소 합성곱 index_add(atomic) 때문이어서 칸별 합 + 수집의 결정적 구현으로 바꿨다(재검증 예정).
- E004 1차(dev 가중치, OSI, val 8세트×full/cut): 이식-원본 회전 중앙값 0.068°(최대 0.198°), 이동 0.033 mm(최대 0.118 mm). 원본끼리 반복 0.065°(최대 0.216°), 0.027 mm(최대 0.091 mm). 다음: 결정성 재확인, E006 가중치로 변환·대조, Windows C++.
- 상태 `IN_PROGRESS` · 2026-12-21 12:10 KST · E003·E004·E005 완료, E006 진행(재부팅 후 재개)
- E003/E005: E006 가중치 `garf_ts.pt` 변환·재로드 차이 0, 연산 122개(aten/prim). Windows MSVC Release C++ 빌드 성공, 같은 장치 C++ vs Python TorchScript max|ΔT| 0(CUDA·CPU). 상세는 RESULTS.
- E004: E006 가중치 val 16세트×2, seed 0·1·2. 이식-원본 회전 중앙값 0.050~0.053°, 이동 0.021~0.029 mm(원본끼리 0.062°/0.024 mm). seed 2 `set_0099` full 4.12°는 원본 3회끼리도 2.3~6.4° 갈라지는 분기 사례로 확인했다.
- E006: `ts_cuda` full 완료(중앙값 1.346 mm, >5 mm 20건, 뒤집힘 0, NaN 0). 12:00경 PC가 갑자기 재부팅되어 실행 중이던 `ts_cuda` cut·원본 평가·`.pt` CPU 대조가 중단됐다. 완료된 출력은 보존됐다. 완료분을 건너뛰는 재개 스크립트(`GARF/runs/torchscript/t015_e006/run_all.sh`)로 12:05 재시작했다. 데이터·결과 손실 없음(중단된 실행만 재수행).
- 다음 단계: E006 cut·원본 batch 1·batch 16 비교, E007 속도·메모리·최종 해시·C++ 재확인·README. 필요 승인: 커밋, D-026 갱신(46번 1회 복사).
- 상태 `IN_PROGRESS` · 2026-12-21 13:40 KST · E006 완료, E007 준비
- E005 최종 .pt(`39d289cf…`) 재확인: C++ vs Windows Python TorchScript CUDA·CPU max|ΔT| 0.0, 반복 차이 0.
- E006(val 428×full/cut, K=1, seed 0, OSI+20): 이식 full 1.346 / cut 1.233 mm, 원본 b1 1.347 / 1.238 mm. 중앙값 변화 −0.001 / −0.004 mm, 새 뒤집힘 0, 새 >5 mm 0, NaN 0, 0.5 mm 이상 악화 0건. 원본 b16은 1.356 / 1.210 mm로 T-015 기록(1.347 / 1.216)을 근접 재현했다. 목표 충족.
- 진행 중: `.pt` CPU vs 원본 32건 대조(E004 보완, CPU 단독 실행). 다음: E007 속도·메모리(GPU 단독), README, REVIEW 전환.
- 상태 `REVIEW` · 2026-12-21 14:10 KST · E001~E007 완료
- 결과: `garf_ts.pt`(SHA-256 `39d289cf…`, aten/prim 122개). 원본 대조 회전 중앙값 0.05°, 이동 0.021~0.029 mm(원본끼리 0.062°/0.024 mm). C++ vs Python TS 같은 장치 차이 0. val full 1.346 / cut 1.233 mm(원본 b1 1.347 / 1.238), 새 뒤집힘·새 >5 mm·NaN 0. 속도 RTX 3060 Ti K=1 C++ 1.65 s(TF32 켬 1.20 s, Python), CPU 33 s. 성공 기준 모두 충족.
- 코드·기록 1차 커밋 `a966c9a`(사용자 승인, main, push 안 함). README와 E007 기록은 `5ff9c5a`에 반영했다.
- 필요 결정·승인: D-026 갱신(46번 E006 가중치 1회 복사), 총괄 검토. test 미사용.
- 상태 `REVIEW` · 2026-12-21 14:30 KST · 보완: 합성 입력 생성기 추가
- 사용자 요청으로 환자 자료가 아닌 합성 입력 생성기 `GARF/torchscript/make_synth_sample.py`를 만들었다. WSL·Windows에서 비트 단위로 같은 입력이 나왔다(`sha256_all 58fce133…`). 기준 출력과 장치·플랫폼 차이를 RESULTS에 기록했고 README에 사용법을 추가했다. 실제 스캔 `sample/`은 Git으로 공유하지 않는다. 미커밋이며 커밋은 사용자 승인 대상이다.
