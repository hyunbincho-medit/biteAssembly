# T-007 · GARF 접촉 기반 후처리 검토 기록

2026-12-18 09:32 KST · [지시서와 출처](TASK.md) · [실험 인덱스](../../management/EXPERIMENTS.md)

초기 로컬 기록은 미추적 상태다. 설정 예시는 ft, osi1_s20/osi1_s50, full 8,192점. 문서상 산출물은 refine/runs/apply/{exp}_val/summary.csv다. 46번에서 후속 집계를 확인했다. 미추적 코드는 다른 clone에서 없을 수 있다.

**공통 기록**　장비와 실행 범위는 [업무 지시서](TASK.md)에 기록했다. [GPU 정보](../../management/MACHINES.md) 참조. 데이터 관련 실험은 별도 표기가 없으면 split_v1(학습 3,419 / 검증 428 / 시험 428)을 참조하며 실제 사용 범위는 아래 기록을 따른다. 과거 실행 Git SHA·작업 트리·시작/종료 KST와 미기재 설정·시드·경로는 UNKNOWN이다. 등록 기준 SHA로 대체하지 않는다.

## 실험 이력

46번 refine/runs/apply/bite_garf_pub_ft_{val,val_grid2,val_grid3,test}/summary.csv와 GARF/runs/infer_jobs.log 기준. 로그의 val 추론·후처리 및 test 종료 코드는 0이다. 집계표만 확인했다. 원본이나 사례별 자료는 수집하지 않았다.

## T-007-E001

**ft 후처리 val** · Preliminary

12/18 08:40:33 grid3. OSI 20단계 first, full 428건. none → w07_a15_lp 중앙값 1.61251 → 0.93512 mm, 평균 2.04426 → 1.60589 mm. 5 mm 초과 26 → 28건. 여러 설정을 살펴본 validation 결과다.

## T-007-E002

**ft 후처리 test** · Preliminary

12/18 08:43:24 종료. 별도 실행 T-004-E011의 OSI 20단계 first, full 428건에서 none → w07_a15_lp 중앙값 1.55900 → 0.94430 mm, 평균 1.98383 → 1.53594 mm. 5 mm 초과 4.206% → 4.439% (18 → 19건). 초과 건수는 비율과 분모로 환산했다. 이전 test 사용과 설정 선택 순서, GT 누수 가능성 검토 전 채택 보류.

## 다음 검토

선택 이력과 GT 의존 여부 확인. 동일한 입력과 K에서 none 대비 사례별 개선과 악화 꼬리를 확인한다. 좌표 변환에 GT 의존성이 없는지 점검하고 oracle은 제외한다.
