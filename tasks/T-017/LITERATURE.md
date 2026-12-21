# T-017 · 문헌 및 기술 조사

등록 시점의 조사 출발점이다. E002에서 원문·코드·라이선스·적용 한계와 재현 여부를 확인한다.

| 연구 | 검토할 방법 | 적용 시 주의점 |
|---|---|---|
| [An Automatic and Robust Algorithm of Reestablishment of Digital Dental Occlusion](https://pmc.ncbi.nlm.nih.gov/articles/PMC5668907/) | 치열궁 초기 정렬과 충돌 제약 QP | AI 초기 자세에서 국소 보정 효과를 분리 |
| [An Automatic Approach to Establish Clinically Desired Final Dental Occlusion](https://pmc.ncbi.nlm.nih.gov/articles/PMC7484002/) | 정중선·견치·구치 관계를 보존하는 정밀 정렬 | 수술 목표 교합과 기록 교합 복원을 구분 |
| [ContactOpt](https://openaccess.thecvf.com/content/CVPR2021/papers/Grady_ContactOpt_Optimizing_Contact_To_Improve_Grasps_CVPR_2021_paper.pdf) | 목표 접촉 지도와 미분 가능 최적화 | 손 연조직 관통 가정을 치아에 그대로 적용하지 않음 |
| [디지털 교합 분석의 타당성 검토](https://pubmed.ncbi.nlm.nih.gov/40987392/) | 접촉 위치와 면적·강도 검증 | 메쉬만으로 교합력을 확정하지 않음 |

추가 조사 범위는 접촉·충돌 기반 정합, 열린 메쉬의 SDF, 제약 ICP, 미분 가능 최적화, 치아 랜드마크·교두와 와, 물리 기반 다목적 최적화다. 새 문헌은 적용할 가설과 대응 실험 번호를 함께 기록한다.

## E002 · 2026-12-21 · 적용 결정

| 확인한 근거 | T-017에서 확인할 반례와 적용 범위 |
|---|---|
| [디지털 교합 복원 연구, 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC5668907/)의 치열 곡선 초기 정렬, 허용 관통 깊이와 선형 제약을 둔 반복 거리 최소화 | E008에서 초기 예측을 고정하고 제약의 추가 효과만 분리한다. 열린 경계의 잘못된 법선이 상악을 밀어내는지 확인한다. |
| [One-piece 수술 계획 연구](https://pmc.ncbi.nlm.nih.gov/articles/PMC7484002/)의 하악 국소 좌표와 정중선·견치·구치별 가중 관계 | E016에서 각 관계의 기록값 대비 변화량을 측정한다. 결손·비대칭은 판정 가능성부터 확인한다. 수술 목표나 고정 정상치를 손실에 일괄 적용하지 않는다. |
| [ContactOpt 논문](https://openaccess.thecvf.com/content/CVPR2021/html/Grady_ContactOpt_Optimizing_Contact_To_Improve_Grasps_CVPR_2021_paper.html)과 [공개 저장소](https://github.com/facebookresearch/ContactOpt) (코드 MIT) | E009에서 접촉 지도 일치와 충돌 항을 분리한다. 손의 연조직 가정과 학습 데이터·가중치는 사용하지 않는다. |
| [2025 체계적 검토](https://pubmed.ncbi.nlm.nih.gov/40987392/) 초록은 접촉 위치에 비해 면적·강도 검증의 한계를 보고한다. | E003·024에서 기하 근접과 임상 접촉력을 구분하고 전문가 판정을 별도로 받는다. 석고 스캔 허용 기준으로 외삽하지 않는다. |
| [Trimesh](https://github.com/mikedh/trimesh) MIT의 triangles.closest_point | E003의 최근접 삼각형 계산에만 사용한다. 면 중심까지의 거리에서 외접 가능 반경을 빼 후보를 제한하고 작은 인공 사례에서 전수 비교한다. |

치과 논문 2편은 공개 본문에서 방법을 확인했다. 저자 배포 구현과 재사용 조건은 미확인이다. 기존 논문을 직접 재현한 성능 결과는 없다. ContactOpt 코드는 이식하지 않았다.

### 기존 어댑터 점검

- GARF의 refine/apply_garf.py와 Eda/refine_eda.py는 계산 경로를 공유한다. Eda의 추가 gap 0.1/0.2/0.3 mm는 후속 대조군에 포함한다. MOCA/refine_moca.py는 full/cut과 점 수를 구분한다. 공통 설정을 바꾸지 않는다.
- VoxelMIP/reports/review_3d.py에는 한 행에 예측과 GT가 함께 있다. 추론 입력을 만들 때 앞 12개 값만 별도 추출하고 좌표 매핑을 검증하기 전에는 비교하지 않는다.
