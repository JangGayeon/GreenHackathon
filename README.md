# Green Hackton Project

이 프로젝트는 딸기 생육 단계 분류 모델 및 시계열 분석 시스템을 포함하고 있습니다.

## ⚠️ 데이터 파일 제외 안내

GitHub 레포지토리 업로드 용량 최적화 및 원본 데이터 보호를 위해 **이미지 형태의 데이터 파일들이 버전 관리에서 제외(.gitignore)되었습니다.** 제외된 이미지 데이터의 상세 목록과 경로는 다음과 같습니다:

1. **학습용 원본 이미지 데이터셋**
   - 경로: `strawberry_growth/strawberry_dataset/**/*.jpg`
   - 종류: 딸기 생육 학습 및 검증을 위한 실제 딸기 이미지 파일들 (train, val 폴더 내부의 `.jpg` 파일 전체)

2. **시계열 분석 및 모델 성능 시각화 그래프**
   - 경로: `timeseries_analysis/data/*.png`, `timeseries_analysis/models/*.png`
   - 종류: Feature Importance, 모델 학습 비교(LSTM, RandomSearch 등), 상관계수 행렬 등 데이터 분석 결과를 보여주는 플롯 이미지

3. **테스트 결과 시각화 이미지**
   - 경로: 최상위 및 각 결과 경로의 `*.png`
   - 종류: 모델 최종 테스트 후 생성되는 혼동 행렬(Confusion Matrix) 및 클래스별 정확도 그래프 (`confusion_matrix_test.png`, `external_test_accuracy_by_class.png` 등)

해당 파일을 로컬에서 실행하고자 하는 경우, 원본 데이터셋(`strawberry_dataset`)을 경로에 직접 위치시키거나 분석 스크립트를 재실행하여 시각화 이미지를 다시 생성해야 합니다.
