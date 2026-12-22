# T-022 · GARF Docker 실험 기록

E001 완료(160번 사전 시험), test 사용 0회. [E002~E006](TASK.md#실험-계획)은 계획이다. 시작 전 아래 양식을 복사하고, 실패와 중단도 기록한다.

```text
Experiment ID / 가설 / 대조군
Git SHA / 작업 트리 변경과 재현 방법 / upstream 버전
Dataset 버전·해시 / train·val·test와 실제 사용 범위
Config 경로 / 하이퍼파라미터 / 학습·자세·추론 seed
PC / GPU / 환경 / 시작·종료 KST / checkpoint 경로·해시
평가 조건 / 결과 / 기준 대비 변화 / 시간 / 근거 경로
실패 원인·한계 / 검증 등급·검토자 / 후속 제안
```

## T-022-E001

```text
Experiment ID   T-022-E001 · docker/garf/ 작성과 160번 사전 빌드 시험
가설            VoxelMIP 컨테이너 보안 설계 그대로 GARF 고정 버전 의존성을 시스템 Python 3.12에 설치한 이미지가 빌드되고 verify.sh 보안 항목을 통과한다
대조군          docker/voxelmip/ (보안 항목), 46·47번 conda garf 환경 (패키지 버전)
Git SHA         Host b893e2b (main). docker/garf/ 미커밋. 작업 트리의 기존 변경(T-017·T-019·GARF/torchscript)은 범위 밖
재현 방법       docker/garf/를 160번 /data1/hbcho/garf-docker-build/ctx에 복사 → docker build --build-arg AGENT_UID=1001 --build-arg AGENT_GID=1001 -t garf-agent:1 .
                → 시험값으로 run.sh(NAME=garf-agent-test, HOST_IP=127.0.0.1, GPUS=0, CPUS=8, MEMORY=32g, SHM=8g, NET=garf-test-net, 가짜 data·작업 공간·키) → verify.sh
upstream 버전   GARF 8c123c5 (이미지와 Git에 넣지 않음, 이번 시험에서는 받지 않음)
Dataset         사용 안 함 (빈 가짜 data 폴더 dummy_scan, eda_out) · test 사용 0회
Config          docker/garf/Dockerfile, requirements.txt (pip_freeze 116줄 중 113줄, packaging·setuptools·wheel 제외)
PC / GPU / 환경 160번 TITAN RTX (cc 7.5), 드라이버 570.169, Docker 29.10.2 (containerd snapshotter), 베이스 nvidia/cuda:12.8.1-base-ubuntu24.04@sha256:133c78a0…86e2
시작·종료 KST   작성 14:39~14:43 · 빌드 14:43~14:56:43 (EXIT=0, 약 13분, build.log 기준) · 시험·정리 14:57~14:59
이미지          garf-agent:1 (ID 3054354cfc20, 시험 후 삭제). 레이어 합계 10.12 GB = pip 9.32 + apt 0.49 + 베이스 apt 0.20 + 베이스 0.09 GB
                docker images 표시 15.0 GB (containerd 저장소가 압축본 포함). 빌드 캐시 15.03 GB
빌드 중 확인    pip check "No broken requirements found" · import OK | torch 2.8.0+cu128 | cuda 12.8 | flash_attn 2.8.3 | pytorch3d 0.7.8
verify.sh       VERIFY_EXIT=0. 호스트 보안 15항목, 컨테이너 내부 18항목 OK
                (비 root, CapEff 0, NoNewPrivs, sudo·su·setuid 없음, 루트 읽기 전용, 원본 data 2개 연결 모두 읽기 전용, mount 불가, 할당 GPU만, icc=false,
                 시스템 torch·flash_attn 수정 불가, data/points·data/garf 쓰기 가능)
                GPU 0: matmul, pytorch3d knn, torch_scatter, torch_cluster knn, spconv SubMConv3d OK · flash_attn SKIP(cc 7.5 < 8.0, 판정 불가)
                인터넷 항목 SKIP (기본값)
추가 확인       agent pip는 "Defaulting to user installation"(~/.local) · 시험 키 SSH 로그인 OK, 컨테이너 안 torch.cuda True
                · -L 포워딩 연결 시 "administratively prohibited" 거부 · 시험 후 키 제거
정리            garf-agent-test 컨테이너, garf-agent:1, garf-test-net, garf-agent-test-home, 이번 빌드 캐시 19개(14:43~14:49 생성) 삭제
                160번 Docker는 시험 전 상태(nvidia/cuda:12.6.3 이미지 1개). 시험 폴더 /data1/hbcho/garf-docker-build(240 KB, build.log) 보존
결과            빌드 재현과 보안 점검은 160번 범위에서 통과. flash-attn GPU, A6000 2장, 실제 데이터 연결, 45번 이미지 크기는 미확인
기준 대비 변화  보안 항목은 VoxelMIP와 같다. 차이: 원본 data를 최상위 항목별로 읽기 전용 연결(GARF 코드가 data/points, data/garf에 씀), GPU별 의존성 연산 검사 추가, 인터넷 점검 선택화
실패·한계       Host 빌드 불가(docker 그룹 아님, 디스크 17 GB). shellcheck 미실행. 160번은 Turing이라 flash-attn 판정 불가.
                요구 드라이버 570 이상(NVIDIA_REQUIRE_CUDA cuda>=12.8). 45번 595.91은 충족. 45번 크기는 Docker 24 기존 저장소에서 약 10 GB로 추정(미측정)
검증 등급       Preliminary (160번 사전 시험 범위에서 Verified, 45번 E002 전) · 검토자: 담당, 총괄 검토 대기
후속 제안       E002: 45번에서 README 절차로 빌드·run·verify (사용자 수행). flash_attn 항목이 A6000 2장에서 OK여야 한다
```
