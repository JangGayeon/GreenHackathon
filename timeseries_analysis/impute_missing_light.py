# 결측 광량 데이터 보완 (Imputation)
# 전략: 학습된 Random Forest 모델로 광량 = 0인 데이터 예측

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
from sklearn.preprocessing import LabelEncoder

print("="*60)
print("🔧 결측 광량 데이터 보완 (Imputation)")
print("="*60)

########################################
# 1) 데이터 로드
########################################

data_path = Path("data/strawberry_environment_data.csv")
df = pd.read_csv(data_path)

print(f"\n📊 전체 데이터: {len(df):,}개")
print(f"  광량 > 0: {len(df[df['irradiance'] > 0]):,}개")
print(f"  광량 = 0: {len(df[df['irradiance'] == 0]):,}개")

# 광량 = 0인 데이터 분석
df_missing = df[df['irradiance'] == 0].copy()
print(f"\n📋 광량 = 0 데이터 생육단계별 분포:")
print(df_missing['growth_stage'].value_counts())

########################################
# 2) 학습된 모델 로드
########################################

model_dir = Path("models")

model = joblib.load(model_dir / "light_predictor_rf_best.pkl")
scaler = joblib.load(model_dir / "scaler_best.pkl")
le = joblib.load(model_dir / "label_encoder.pkl")

print("\n✅ 학습된 모델 로드 완료")

########################################
# 3) 특성 추출 (전체 데이터)
########################################

df['date_captured'] = pd.to_datetime(df['date_captured'])
df['hour'] = df['date_captured'].dt.hour
df['month'] = df['date_captured'].dt.month
df['day_of_year'] = df['date_captured'].dt.dayofyear

# 생육단계 인코딩
df['growth_stage_encoded'] = le.transform(df['growth_stage'])

# 특성 리스트 (best model 기준)
FEATURES = [
    'growth_stage_encoded',
    'temperature',
    'humidity',
    'co2',
    'leaf_temp',
    'hour',
    'month',
    'day_of_year'
]

########################################
# 4) 광량 = 0인 데이터 예측
########################################

# 결측치 제거
df_missing_clean = df_missing[FEATURES + ['irradiance']].dropna()

if len(df_missing_clean) > 0:
    X_missing = df_missing_clean[FEATURES]
    
    # 스케일링
    X_missing_scaled = scaler.transform(X_missing)
    
    # 예측
    y_pred = model.predict(X_missing_scaled)
    
    print(f"\n🔮 광량 예측 결과:")
    print(f"  예측한 샘플 수: {len(y_pred):,}개")
    print(f"  예측 광량 평균: {y_pred.mean():.2f}")
    print(f"  예측 광량 최소: {y_pred.min():.2f}")
    print(f"  예측 광량 최대: {y_pred.max():.2f}")
    
    # 생육단계별 예측 평균
    df_missing_clean['predicted_irradiance'] = y_pred
    stage_pred = df_missing_clean.groupby('growth_stage_encoded')['predicted_irradiance'].agg(['mean', 'count'])
    
    print(f"\n📊 생육단계별 예측 광량:")
    for stage_code, row in stage_pred.iterrows():
        stage_name = le.inverse_transform([int(stage_code)])[0]
        print(f"  {stage_name}: {row['mean']:.2f} (샘플 {int(row['count'])}개)")
else:
    print("\n⚠️ 예측 가능한 데이터 없음 (결측치 많음)")
    y_pred = np.array([])

########################################
# 5) 전체 데이터에 적용
########################################

print("\n" + "="*60)
print("💾 보완된 데이터 저장")
print("="*60)

# 원본 데이터 복사
df_imputed = df.copy()

# 광량 = 0인 행 찾기
mask_zero = (df_imputed['irradiance'] == 0)

# 예측 가능한 행만 대체
if len(y_pred) > 0:
    # NaN 없는 행의 인덱스
    valid_indices = df_missing_clean.index
    
    # 해당 인덱스의 광량을 예측값으로 대체
    df_imputed.loc[valid_indices, 'irradiance'] = y_pred
    
    print(f"\n✅ 보완 완료:")
    print(f"  대체된 샘플: {len(y_pred):,}개")
    print(f"  여전히 0인 샘플: {len(df_imputed[df_imputed['irradiance'] == 0]):,}개")

# 보완된 데이터 저장
output_path = Path("data/strawberry_environment_data_imputed.csv")
df_imputed.to_csv(output_path, index=False, encoding='utf-8-sig')

print(f"\n💾 저장 완료: {output_path}")

########################################
# 6) 보완 전후 비교
########################################

print("\n" + "="*60)
print("📊 보완 전후 비교")
print("="*60)

comparison = pd.DataFrame({
    '구분': ['원본', '보완 후'],
    '광량 > 0': [
        len(df[df['irradiance'] > 0]),
        len(df_imputed[df_imputed['irradiance'] > 0])
    ],
    '광량 = 0': [
        len(df[df['irradiance'] == 0]),
        len(df_imputed[df_imputed['irradiance'] == 0])
    ],
    '평균 광량': [
        df[df['irradiance'] > 0]['irradiance'].mean(),
        df_imputed[df_imputed['irradiance'] > 0]['irradiance'].mean()
    ]
})

print("\n", comparison.to_string(index=False))

# 생육단계별 비교
print("\n📋 생육단계별 광량 (보완 후):")
stage_stats = df_imputed[df_imputed['irradiance'] > 0].groupby('growth_stage')['irradiance'].agg(['mean', 'count'])
print(stage_stats)

########################################
# 7) 재학습 추천
########################################

print("\n" + "="*60)
print("🚀 다음 단계 추천")
print("="*60)

print("""
✅ 보완된 데이터로 모델 재학습 가능:

1. train_light_predictor_compare.py 수정
   - data_path를 'strawberry_environment_data_imputed.csv'로 변경
   
2. 재학습 실행
   - 데이터 양 증가 → 모델 성능 향상 가능
   - 과실비대기/수확기 패턴 학습 가능

3. 성능 비교
   - 기존 모델 (2,690개): R² 0.9977, MAE 1.78
   - 새 모델 (예상 20,000+개): 성능 유지 또는 향상

⚠️ 주의사항:
- 예측값으로 채운 데이터라 완전한 실측값은 아님
- 과적합 방지 위해 Validation 필수
- 원본 모델과 성능 비교 후 선택
""")

print("\n🎉 결측치 보완 완료!")
