# T-017 · 문헌 및 기술 조사

등록 시점의 조사 출발점이다. E002에서 원문·코드·라이선스·적용 한계와 재현 여부를 확인한다.

| 연구 | 검토할 방법 | 적용 시 주의점 |
|---|---|---|
| [An Automatic and Robust Algorithm of Reestablishment of Digital Dental Occlusion](https://pmc.ncbi.nlm.nih.gov/articles/PMC5668907/) | 치열궁 초기 정렬과 충돌 제약 QP | AI 초기 자세에서 국소 보정 효과를 분리 |
| [An Automatic Approach to Establish Clinically Desired Final Dental Occlusion](https://pmc.ncbi.nlm.nih.gov/articles/PMC7484002/) | 정중선·견치·구치 관계를 보존하는 정밀 정렬 | 수술 목표 교합과 기록 교합 복원을 구분 |
| [ContactOpt](https://openaccess.thecvf.com/content/CVPR2021/papers/Grady_ContactOpt_Optimizing_Contact_To_Improve_Grasps_CVPR_2021_paper.pdf) | 목표 접촉 지도와 미분 가능 최적화 | 손 연조직 관통 가정을 치아에 그대로 적용하지 않음 |
| [디지털 교합 분석의 타당성 검토](https://pubmed.ncbi.nlm.nih.gov/40987392/) | 접촉 위치와 면적·강도 검증 | 메쉬만으로 교합력을 확정하지 않음 |

추가 조사 범위는 접촉·충돌 기반 정합, 열린 메쉬의 SDF, 제약 ICP, 미분 가능 최적화, 치아 랜드마크·교두와 와, 물리 기반 다목적 최적화다. 새 문헌은 적용할 가설과 대응 실험 번호를 함께 기록한다.
