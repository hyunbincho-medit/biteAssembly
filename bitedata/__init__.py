"""모델 비교용 공통 데이터 모듈.

- sampling: 메쉬 표면에서 점·법선 뽑기
- extract_points: 학습 세트 전체의 점·법선을 미리 뽑아 저장 (data/points/v1/)
- make_split: 세트 단위 학습/검증/테스트 분할 CSV (bitedata/splits/)
- poses: 턱마다 독립적인 입력 자세 만들기와 정답 변환 계산
- metrics: 공통 평가 지표 (회전°, 이동 mm, 점 RMSE mm, 교합 접촉·파고듦)

좌표 약속
- 정답(GT) 좌표: 원본 meditMesh에 xform을 적용한 좌표(mm). 상악·하악이 교합 상태로 놓여 있음.
- 기준 턱(ref) = 하악, 움직일 턱(src) = 상악.
- 입력 좌표: 턱마다 자기 중심을 빼고, 무작위 회전·이동을 준 뒤, SCALE_MM으로 나눈 값.
- 정답 변환 T_gt(4x4): 입력 src 좌표를 입력 ref 좌표로 옮기는 변환. ref_in = src_in @ R.T + t.
"""
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN_DIR = os.path.join(REPO_ROOT, 'data', 'eda_out', 'clean_all')
POINTS_DIR = os.path.join(REPO_ROOT, 'data', 'points', 'v1')
SPLIT_CSV = os.path.join(REPO_ROOT, 'bitedata', 'splits', 'split_v1.csv')
SCALE_MM = 50.0     # 모든 세트에 같은 상수로 나눔 (세트별 정규화는 하지 않음)
N_STORED = 8192     # 턱·버전마다 저장한 점 수
