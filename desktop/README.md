# Bite Alignment

사내 연구용 Windows 데스크톱 프로그램입니다. 하악을 기준으로 상악의 초기 자세를 예측합니다. 자동 정렬 결과와 표면 거리만으로 실제 교합이나 관통 여부를 확정할 수 없습니다. 원본 스캔과 결과를 함께 확인하세요.

**v1.1.1은 포터블 배포본입니다.** `dist\1.1.1\BiteAlignment\BiteAlignment.exe`를 실행하면 창 제목에 1.1.1이 표시되고, 스캔 데이터 영역에 **meditMesh XFORM 적용**이 기본으로 체크됩니다. 기존 v1.1.0 설치본에는 이 변경과 상악 원본 복귀 시 AI 위치를 유지하는 수정이 포함되지 않습니다.

## 한국어 설치 마법사 (v1.1.0)

설치본을 전달할 때는 `installer` 아래의 `BiteAlignment_Setup_v1.1.0.exe`를 복사합니다. SHA-256 확인용 `.sha256` 파일은 선택 사항입니다. 아래의 `dist` 폴더는 포터블 방식에 사용합니다.

1. Windows 10/11 x64에서 기존 Bite Alignment를 종료하고 설치 EXE를 실행하세요. 기본 설치 위치는 `%LOCALAPPDATA%\Programs\BiteAlignment`이며 현재 사용자 계정에 등록합니다.
2. 필요하면 설치 위치를 변경하고 시작 메뉴와 바탕 화면 바로 가기를 선택합니다. 포터블 버전과 다른 폴더를 사용하세요. 설치 드라이브에 10 GB 이상을 비워 두는 것을 권장합니다.
3. **설치**를 누릅니다. 모델과 GPU·CPU 실행 파일을 모두 포함해 설치에 몇 분이 걸릴 수 있습니다. 설치 완료 화면에서 실행 여부를 선택합니다. 별도의 Python 설치나 서버 연결은 필요하지 않습니다.
4. 이후 같은 계정으로 새 설치본을 실행해 기존 경로에 업데이트할 수 있습니다. 제거하려면 Windows 설정의 앱 목록에서 **Bite Alignment**를 선택하세요. 작업 결과는 설치 폴더 외부에 저장하세요.

이 설치 EXE는 조직의 코드 서명이 없는 사내 연구용 빌드입니다. 배포 시 원본과 전달본의 해시를 비교하고 회사 소프트웨어 실행 정책을 따르세요. PowerShell에서 다음과 같이 확인할 수 있습니다.

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath .\BiteAlignment_Setup_v1.1.0.exe
```

## 포터블 배포본 실행

1. `dist\1.1.1\BiteAlignment` 폴더 **전체**를 로컬 디스크에 복사합니다. `BiteAlignment.exe`, `_internal`, `weights`의 상대 위치를 유지하세요.
2. `BiteAlignment.exe`를 실행합니다. Python, 원본 학습 저장소, 네트워크 연결은 실행에 필요하지 않습니다.
3. 상악과 하악 버튼에서 각각 한 파일을 선택하거나 끌어 놓습니다. 파일 두 개를 한 번에 놓으면 첫 파일의 턱을 지정합니다. 지원 확장자는 STL, PLY, meditMesh입니다.
4. **AI 자동 정렬**을 누릅니다. 기본은 CUDA 우선입니다. GPU를 사용할 수 없거나 GPU 연산에 실패하면 CPU로 시도합니다. 장치 선택에서 CPU를 강제할 수 있습니다. 취소는 처리 단계 사이에 반영됩니다.
5. 접촉 상태를 확인하고 필요에 따라 상악 위치를 수정합니다. **결과 저장**에서 형식과 상위 폴더를 선택합니다. 기존 폴더와 이름이 겹치면 번호를 붙입니다.

### 시스템 사양

- 대상은 Windows 10/11 x64, OpenGL 3.2 이상을 제공하는 그래픽 드라이버입니다. 원격 데스크톱에서 OpenGL 사용이 제한되면 로컬 세션에서 실행하세요.
- 초기 최소 목표는 AVX2 지원 4코어 CPU, RAM 16 GB, 디스크 여유 10 GB, 해상도 1366×768입니다. 대용량 스캔에는 RAM 32 GB와 1920×1080 이상을 권장합니다. 최소 사양 하한은 실측으로 확정하지 않았습니다.
- CUDA 사용에는 호환 NVIDIA GPU와 드라이버가 필요합니다. 로컬 RTX 3060 Ti 8 GB에서 검증했습니다. 빌드용 디스크 공간은 가상환경과 복사본을 포함해 35 GB 이상을 권장합니다.

### 입력과 화면 조작

- STL과 PLY는 mm를 기본으로 해석합니다. 최대 축 폭이 10 mm보다 작거나 200 mm보다 크면 배율 입력 창이 나타납니다. 예를 들어 m 단위인 파일은 1000을 입력합니다. 숫자만으로 단위를 확정할 수 없으므로 불러온 폭을 확인하세요.
- **01 스캔 데이터 → meditMesh XFORM 적용**은 기본으로 켜져 있습니다. 상악과 하악의 meditMesh에 각각 파일에 저장된 위치를 적용합니다. 체크를 해제하면 파일의 원본 좌표를 사용합니다. 파일마다 좌표를 묻지 않으며 STL과 PLY에는 영향을 주지 않습니다.
- 불러온 뒤에도 같은 체크박스로 좌표계를 바꿀 수 있습니다. 진행 중인 작업이 끝나고 미세조정 수치를 적용하거나 지운 뒤 전환하세요. 두 좌표계의 AI 결과, GT와 편집 이력은 따로 유지되며, 한 턱이라도 새 파일로 교체하면 모두 초기화됩니다. **03 상악 미세조정 → 원본**은 현재 선택한 좌표계를 기준으로 합니다.
- meditMesh는 저장소의 `meditmesh.load_mesh`로 첫 번째 삼각형 엔티티를 읽습니다. 저장된 위치를 GT로 자동 지정하지 않습니다. 색상은 턱별로 지정하며 텍스처는 내보내지 않습니다.
- 중복 정점과 퇴화·중복 면을 정리하고 면 법선을 계산합니다. 열린 경계는 허용합니다. 비매니폴드와 일관되지 않은 면 방향은 경고를 확인하세요. 결손부를 자동으로 메우지 않습니다.
- 왼쪽 드래그로 회전, 가운데 드래그로 이동, 휠로 확대·축소, 더블클릭으로 회전 중심 변경이 가능합니다. F는 전체 보기, 1과 2는 각각 상악과 하악 표시 전환, 3은 양쪽 표시입니다. 표준 시점은 하악 파일 좌표를 기준으로 하며 위쪽은 +Y입니다.
- **3D 기즈모**를 켜고 화살표로 이동하거나 원으로 회전합니다. X는 빨강, Y는 초록, Z는 파랑입니다. Shift를 누르면 이동량이 1/10로 줄어듭니다. 축이 시선과 겹치면 카메라를 돌리세요.
- 미세조정 숫자는 현재 위치에 추가할 변화량입니다. 화면의 고정 좌표축을 따라 X, Y, Z 순서로 현재 상악 정점의 평균 위치 주위에서 회전하고 이동합니다. **수치 적용** 전에는 미리 보기 상태입니다. **입력 지우기**로 취소할 수 있습니다.
- Ctrl+Z / Ctrl+Y로 AI 정렬과 수동 수정 이력을 되돌리거나 다시 적용합니다. 한 턱이라도 교체하면 변환과 이력이 초기화됩니다.
- **표면 거리**는 선택한 턱의 각 정점에서 반대편의 가장 가까운 삼각형까지의 절대 거리입니다. 기본 범위는 0~1 mm입니다. 빨강은 가깝고 파랑은 멀며 최대 범위를 넘으면 기본 색입니다. 표면 내부와 외부를 구분하지 않습니다. 적용이 끝나면 자동으로 다시 계산합니다.

### 무작위 변환 및 GT 평가

두 스캔을 불러오고 **무작위 변환 및 GT 평가**를 펼칩니다. 단순히 위치를 바꿔 보려면 GT 지정 없이 진행하세요.

1. 정답 교합을 알고 있는 경우에만 올바르게 맞물린 상태에서 **현재 교합을 GT로 지정**을 누릅니다. 저장된 xform을 기준으로 사용할 때도 화면에서 두 턱의 관계를 확인하세요. 이 버튼은 현재 위치를 새 기준으로 저장하고 이전 변환·AI 기록을 현재 결과에서 분리합니다.
2. 기본값은 상악과 하악 각각에 독립적인 전체 회전과 각 축 ±10 mm 이동입니다. 한 턱만 체크하면 다른 턱은 기준 위치를 유지합니다. **동일 변환**은 두 턱 중심의 중점을 기준으로 같은 변환을 적용해 교합 관계를 보존합니다.
3. 프리셋 또는 원하는 회전과 XYZ 이동 범위를 설정합니다. 정확한 재현을 위해 **시드 고정**을 켜고 0~2147483647 중 한 값을 입력할 수 있습니다. 고정하지 않으면 매번 다른 난수를 뽑아 사용한 시드를 표시합니다.
4. **무작위 적용 / 재생성**은 GT가 있으면 GT, 없으면 불러온 원본에서 시작합니다. 반복 클릭해도 회전과 이동이 누적되지 않습니다. **AI 자동 정렬**은 현재 두 턱을 입력으로 받아 현재 하악 위치에 맞춰 상악을 움직입니다. 적용 전 수치 입력은 먼저 적용하거나 지우세요.
5. **03 상악 미세조정 → 원본**은 상악만 불러온 위치로 되돌립니다. 하악 위치와 GT, AI 정렬 결과는 유지됩니다. **AI 위치**를 누르면 재추론 없이 마지막 AI 정렬 위치로 돌아갑니다. 원본 위치에서 결과를 저장하면 메시는 현재 위치로 저장되고 `transform.json`의 `ai`에는 AI 정렬 위치가 남습니다.
6. 무작위 변환 패널의 **GT 복원**은 지정한 기준 자세를 복구합니다. **원본 복원**은 두 턱을 불러온 위치로 되돌리고 GT와 AI 결과를 해제합니다. 자세 변경은 Ctrl+Z / Ctrl+Y로 되돌리거나 다시 적용합니다. 두 입력 중 하나라도 교체하면 GT와 이력을 초기화합니다.

| 프리셋 | 회전 | 각 축 이동 | 회전 중심 처리 |
|---|---|---|---|
| Easy | 최대 5° | ±2 mm | 중심 유지 |
| Normal | 최대 15° | ±5 mm | 중심 유지 |
| Hard | 최대 45° | ±10 mm | 중심 유지 |
| Extreme | 전체 | ±30 mm | 중심 유지 |
| GARF Training | 전체 | ±10 mm | 선택한 턱별로 원점에 배치 |
| Custom | 전체, 제한 또는 없음 | 축별 지정 | 원점 중심화 선택 가능 |

독립 회전의 중심은 각 메시 정점의 평균입니다. 전체 회전은 SO(3)에서 균일하게 뽑습니다. 제한 회전은 균일한 임의 단위 축과 0부터 지정한 최대 각도 사이의 균일한 회전각을 사용합니다. 이동은 축마다 독립적으로 뽑습니다. **원점 중심화**를 켜면 중심을 원점으로 옮긴 뒤 이동량을 더하므로 원래 위치에서의 총 이동량은 설정 범위를 넘을 수 있습니다.

GARF Training은 학습 시 자세 분포를 참고한 화면용 프리셋입니다. 전체 메시 정점 중심을 사용하므로 학습의 샘플 중심과 차이가 있을 수 있습니다. 실제 추론은 기존 GARF의 시드 0, 추가 회전, 턱별 중심화와 정규화를 유지합니다. 입력의 평행 이동은 중심화 과정에서 상쇄될 수 있습니다. 화면 시드는 모델의 내부 시드와 독립적입니다.

#### 기준 교합과 오차 비교

- **기준 상악 겹쳐 보기**는 현재 하악 위치를 기준으로 옮긴 GT 상악을 반투명 초록색으로 표시합니다. 현재 하악 자세를 L, 기준 자세를 Ugt와 Lgt로 두면 비교 대상은 L × inverse(Lgt) × Ugt입니다. 기준 상악은 거리 계산과 저장 메시에서 제외합니다.
- 회전 오차는 두 상악 자세의 상대 회전각, 중심 오차는 두 정점 평균 사이의 거리입니다. RMSE는 전체 상악의 대응 정점 사이 거리 제곱의 평균에 제곱근을 취한 값입니다. AI 결과와 수동 수정 후 현재 값을 따로 표시합니다. AI 시간에는 표면 샘플링과 첫 호출 시 가중치 로드가 포함됩니다.
- **반복 AI 평가 및 CSV 저장**은 기준 교합에서 1~100회 실행합니다. 첫 시드에서 1씩 증가하고 최댓값 다음은 0입니다. 같은 입력, GT, 설정, 시드로 개별 자세를 재현할 수 있습니다. 화면 자세와 편집 이력은 유지됩니다. 취소 시 완료 전까지의 행을 저장하지 않습니다.
- CSV에는 각 시드, 장치, 오차, 시간, 성공 여부, 변환 설정, 입력·목표·AI 상악 행렬과 입력 하악 행렬이 들어갑니다. 화면은 RMSE의 평균·중앙값과 설정한 임계값 미만인 비율을 표시합니다. 기본 2 mm는 실험용 기준이며 임상 판정에 사용할 수 없습니다.

### 저장 결과

Ctrl+S로 생성되는 `BiteResult` 아래에 `maxilla_aligned.stl`, `mandible.stl` 또는 대응하는 PLY 두 개와 `transform.json`이 있습니다. 파일명은 JSON에 포함됩니다. 사내 연구 데이터로 관리하세요.

행렬은 4×4 행 배열이고 동차 열벡터를 왼쪽에서 곱합니다. NumPy의 행별 정점에는 `vertices @ T[:3,:3].T + T[:3,3]`을 적용합니다.

| JSON 필드 | 의미 |
|---|---|
| upper.initial, lower.initial | 원본에 적용한 단위 배율과 선택한 xform |
| random | 시드와 설정, 기준 대비 변환(delta), 적용 직후 자세(start). 상악과 하악을 각각 기록 |
| ai_input_upper, ai_correction | AI 직전 상악 자세와 해당 자세에 적용한 보정 행렬 |
| ai, ai_seconds | AI 직후 상악 자세(ai_correction × ai_input_upper)와 정렬 시간. AI를 사용하지 않으면 null |
| evaluation | 지정한 GT, 현재 하악에 맞춘 목표 상악과 현재 및 AI 오차. GT 미지정 시 null |
| manual | AI 직후 자세에 더한 수정. AI 전에는 무작위 적용 직후, GT, 원본 순으로 사용 가능한 기준을 선택 |
| alignment | 현재 상악 자세. AI 사용 시 manual × ai |
| final | 원본 파일의 상악 정점에서 저장된 상악으로 가는 전체 변환. alignment × upper.initial |
| mandible_final | 원본 파일의 하악에서 저장된 하악으로 가는 변환. mandible_alignment × lower.initial |

## 소스 실행 및 빌드

저장소 루트의 `meditmesh/`와 지정된 `GARF/runs/saved_model/bite_garf_pub/last.ckpt`가 필요합니다. 아래 PowerShell 명령은 `desktop`에서 실행합니다. 빌드 전 기존 배포본은 별도 보관하세요. PyInstaller가 같은 이름의 출력 폴더 교체를 요청할 수 있습니다.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe tools\extract_weights.py
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe packaging\build.py
```

활성화된 Python 3.11 x64 환경에서는 `packaging\build.bat`도 사용할 수 있습니다. 가중치 파일이 없을 때 빌드 스크립트가 추출을 실행합니다. 원본 체크포인트의 SHA-256을 검증한 뒤 563개 텐서만 `weights/bite_garf.safetensors`에 보관합니다. 체크포인트를 교체할 때는 추출 스크립트와 메타데이터의 해시, 가중치 호환성, 동일성 시험을 함께 갱신하세요.

추론 경로는 `inference/`에 있습니다. 배포판은 Lightning, 학습 데이터, 원본 체크포인트, GPU 서버를 사용하지 않습니다. 각 턱을 면적 비례 8,192점으로 샘플링하고 2,500점을 비복원 선택합니다. 앱은 사용자가 넣은 표면을 그대로 사용하며 자동 베이스 절단을 수행하지 않습니다. 양쪽에 독립적인 입력 변환을 적용하고 50 mm 단위와 각 턱의 최대 절댓값으로 정규화합니다. 하악을 매 단계 항등으로 고정하고 Euler 20단계로 상악 이동과 회전을 구합니다. 최초 자세는 CUDA 시드 0, 배치 1의 잡음을 CPU와 공유합니다. mm 행렬은 inverse(N_lower) × T_pred × N_upper입니다.

### 설치 EXE 다시 빌드

먼저 PyInstaller 폴더를 완성하세요. 설치 프로그램 제작에는 [Inno Setup 7 x64](https://jrsoftware.org/inno-setup/downloads)와 기본 제공 한국어 번역이 필요합니다. 검증한 컴파일러는 7.1.1입니다. 컴파일러를 자동으로 찾지 못하면 `ISCC` 환경 변수에 `ISCC.exe` 경로를 설정하세요. 이 작업공간에서는 `build\InnoSetup7\ISCC.exe`도 자동 검색합니다.

```powershell
.\.venv\Scripts\python.exe packaging\build_installer.py --version 1.1.0
```

활성화된 Python 환경에서는 `packaging\build_installer.bat --version 1.1.0`도 가능합니다. 빌드 스크립트는 필수 파일과 연구용 입력 데이터 혼입 여부를 검사합니다. 같은 버전의 릴리스가 이미 있으면 덮어쓰지 않습니다. `installer`에 설치 EXE와 SHA-256 목록이 생성됩니다. 향후 용량이 단일 EXE 한도를 넘으면 기존 출력물을 별도 보관하고 `--split`을 추가하세요. 이때는 EXE와 생성된 모든 BIN 파일을 같은 폴더에 놓아야 합니다.

설치 시험은 기존 설치와 바로 가기가 없는 테스트 계정에서 수행합니다. 아래 스크립트는 임시 경로에 무인 설치하고, 바로 가기, Windows 제거 등록, 재설치, 파일 크기, 실행 파일·가중치 해시와 실제 추론을 확인한 뒤 시험 설치를 제거합니다. 로그는 `build\installer-check`에 남습니다.

```powershell
.\packaging\verify_installer.ps1 -Version 1.1.0 -Reinstall
```

## 검증

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests
.\.venv\Scripts\python.exe -m tools.compare_inference ..\.garf-validation\reference.npz --device cuda
.\.venv\Scripts\python.exe -m tools.compare_inference ..\.garf-validation\reference.npz --device cpu
```

원본 GARF 모델 환경에서 저장소 루트를 현재 디렉터리로 두고 다음을 실행하면 기준 파일을 생성할 수 있습니다. 스크립트를 별도 위치에 두었다면 해당 파일 경로만 수정하세요.

```bash
python desktop/tools/generate_reference.py | base64 --decode > reference.npz
```

기준 파일은 스캔 샘플이 포함된 연구 자료입니다. 배포 패키지에 넣지 마세요. Windows 개발 환경의 `GARF_REFERENCE` 환경 변수에 로컬 파일 경로를 지정할 수 있습니다. 기본값은 `../.garf-validation/reference.npz`입니다. 기준 파일이나 연구 스캔이 없으면 해당 통합 테스트는 건너뜁니다. GUI 테스트에는 실제 Windows 데스크톱 세션이 필요합니다.

원본의 full과 cut 각 한 쌍에서 입력·초기 상태가 같은지 확인하고 회전 차이 0.1°, 이동 차이 0.05 mm, 변환한 점의 RMSE 0.1 mm 이하를 검사합니다. Windows용 희소 합성곱은 중복 격자에서 첫 정점을 선택합니다. CUDA의 부동소수점 계산과 원본 spconv의 중복 격자 처리로 미세한 차이가 생길 수 있습니다. 이 검증은 이식 오차를 평가합니다. 학습 로그에서 마지막 모델의 검증 정답 대비 RMSE 중앙값은 1.99 mm입니다.

개발 PC에서는 `python -m tools.verify_weights`로 원본과 추출한 전체 텐서를 대조할 수 있습니다. `python packaging/verify_distribution.py`는 완성된 배포 폴더를 한글과 공백이 있는 임시 경로에 복사합니다. 시스템 경로만 남겨 자동, GPU 숨김, 강제 CPU 순서로 검사하고 임시 복사본을 정리합니다. 원본 비교 수치와 시험 범위는 소스의 `VALIDATION.md`를 참고하세요.

### 클린 PC에서 실행 확인

1. Python과 개발 도구가 없는 Windows 10/11 x64 PC에 배포 폴더만 복사합니다. 공백과 한글을 포함한 경로에서도 시험합니다.
2. 네트워크를 끊고 일반 사용자 계정으로 PowerShell을 엽니다. 다음 예시의 실행 경로를 실제 경로로 바꿉니다.
3. 두 실행 각각 종료 코드가 0이고 이번에 생성한 보고서에 `ok=true`가 있는지 확인합니다. GPU가 없는 PC에서 자동 모드가 `cpu`인지, 지원 GPU가 있는 PC에서는 `cuda`인지 확인합니다.

```powershell
$exe = 'C:\교합 테스트\BiteAlignment\BiteAlignment.exe'
foreach ($mode in @('--self-test', '--self-test --cpu')) {
    $started = Get-Date
    $proc = Start-Process -FilePath $exe -ArgumentList $mode -WorkingDirectory $env:TEMP -WindowStyle Hidden -PassThru -Wait
    $report = Get-Item -LiteralPath "$env:TEMP\BiteAlignment-selftest.json"
    if ($proc.ExitCode -ne 0 -or $report.LastWriteTime -lt $started) { throw '실행 실패' }
    Get-Content -LiteralPath $report.FullName -Raw | ConvertFrom-Json
}
```

4. 일반 실행으로 STL, PLY 및 사내 테스트용 meditMesh 한 쌍을 열고 고정 시드 재생성, AI 정렬, 취소, 수동 이동과 회전, Undo/Redo, 거리 표시, 결과 저장 및 재열기를 확인합니다. 자체 검사는 합성 기하를 사용하고 저장한 임시 메시를 정리합니다.
5. DLL 또는 OpenGL 오류가 나면 전체 폴더 복사 여부, 그래픽 드라이버, Microsoft Visual C++ x64 런타임을 확인합니다. 모델 누락 시 `weights` 폴더를 복구하세요.

## 출처

GARF upstream 8c123c5, Pointcept PTv3, 저장소의 bitedata와 meditmesh 디코더를 사용합니다. `licenses/`에 원본 고지와 라이선스가 있습니다. 사용 범위는 사내 연구입니다. 외부 제공 전 모델·코드·디코더의 사용 및 배포 조건을 검토하세요.
