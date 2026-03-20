import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

print("="*60)
print("💡 생육단계별 최적 광량 예측 모델 학습")
print("="*60)

########################################
# 1) 데이터 로드
########################################

data_path = Path("data/strawberry_environment_data.csv")
df = pd.read_csv(data_path)

print(f"\n📊 전체 데이터: {len(df):,}개")

# 광량이 0이 아닌 데이터만 사용 (실제 측정값)
df_with_light = df[df['irradiance'] > 0].copy()
print(f"✅ 광량 데이터 있는 샘플: {len(df_with_light):,}개")

########################################
# 2) 특성 엔지니어링
########################################

# 생육단계 인코딩
le = LabelEncoder()
df_with_light['growth_stage_encoded'] = le.fit_transform(df_with_light['growth_stage'])

# 날짜/시간 특성 추출
df_with_light['date_captured'] = pd.to_datetime(df_with_light['date_captured'])
df_with_light['hour'] = df_with_light['date_captured'].dt.hour
df_with_light['month'] = df_with_light['date_captured'].dt.month
df_with_light['day_of_year'] = df_with_light['date_captured'].dt.dayofyear

# 학습에 사용할 특성
feature_cols = [
    'growth_stage_encoded',  # 생육단계
    'temperature',           # 온도
    'humidity',             # 습도
    'co2',                  # CO2
    'leaf_temp',           # 잎온도
    'hour',                # 시간
    'month',               # 월
    'day_of_year'          # 연중 일수
]

target_col = 'irradiance'  # 예측 대상: 광량

# 결측치 제거
df_clean = df_with_light[feature_cols + [target_col]].dropna()
print(f"✅ 학습 가능 데이터: {len(df_clean):,}개")

########################################
# 3) 학습/테스트 분리
########################################

X = df_clean[feature_cols]
y = df_clean[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\n📌 Train: {len(X_train):,}개 | Test: {len(X_test):,}개")

########################################
# 4) 데이터 스케일링
########################################

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

########################################
# 5) 모델 학습 (Random Forest)
########################################

print("\n🌲 Random Forest 모델 학습 중...")

model = RandomForestRegressor(
    n_estimators=100,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

model.fit(X_train_scaled, y_train)

print("✅ 학습 완료!")

########################################
# 6) 평가
########################################

print("\n" + "="*60)
print("📊 모델 성능 평가")
print("="*60)

# Train 성능
y_train_pred = model.predict(X_train_scaled)
train_mae = mean_absolute_error(y_train, y_train_pred)
train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
train_r2 = r2_score(y_train, y_train_pred)

print(f"\n▶ Train Set:")
print(f"  MAE:  {train_mae:.2f}")
print(f"  RMSE: {train_rmse:.2f}")
print(f"  R²:   {train_r2:.4f}")

# Test 성능
y_test_pred = model.predict(X_test_scaled)
test_mae = mean_absolute_error(y_test, y_test_pred)
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
test_r2 = r2_score(y_test, y_test_pred)

print(f"\n▶ Test Set:")
print(f"  MAE:  {test_mae:.2f}")
print(f"  RMSE: {test_rmse:.2f}")
print(f"  R²:   {test_r2:.4f}")

########################################
# 7) Feature Importance
########################################

print("\n" + "="*60)
print("🔍 Feature Importance (중요도)")
print("="*60)

feature_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print("\n", feature_importance)

# 시각화
plt.figure(figsize=(10, 6))
plt.barh(feature_importance['feature'], feature_importance['importance'])
plt.xlabel('Importance')
plt.title('Feature Importance for 광량 예측')
plt.tight_layout()
plt.savefig('data/feature_importance.png', dpi=150, bbox_inches='tight')
print("\n💾 Feature importance 그래프 저장: data/feature_importance.png")

########################################
# 8) 예측 vs 실제 시각화
########################################

plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_test_pred, alpha=0.5, s=10)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('실제 광량 (Actual Irradiance)')
plt.ylabel('예측 광량 (Predicted Irradiance)')
plt.title(f'광량 예측 성능 (R² = {test_r2:.4f})')
plt.tight_layout()
plt.savefig('data/prediction_scatter.png', dpi=150, bbox_inches='tight')
print("💾 예측 산점도 저장: data/prediction_scatter.png")

########################################
# 9) 생육단계별 예측 성능
########################################

print("\n" + "="*60)
print("📊 생육단계별 예측 성능")
print("="*60)

df_test_results = X_test.copy()
df_test_results['actual'] = y_test.values
df_test_results['predicted'] = y_test_pred

# 생육단계 복원
df_test_results['growth_stage'] = le.inverse_transform(
    df_test_results['growth_stage_encoded'].astype(int)
)

stage_performance = df_test_results.groupby('growth_stage').apply(
    lambda x: pd.Series({
        'count': len(x),
        'MAE': mean_absolute_error(x['actual'], x['predicted']),
        'RMSE': np.sqrt(mean_squared_error(x['actual'], x['predicted'])),
        'R²': r2_score(x['actual'], x['predicted']) if len(x) > 1 else 0
    })
)

print("\n", stage_performance)

########################################
# 10) 모델 저장
########################################

model_dir = Path("models")
model_dir.mkdir(exist_ok=True)

joblib.dump(model, model_dir / "light_predictor_rf.pkl")
joblib.dump(scaler, model_dir / "scaler.pkl")
joblib.dump(le, model_dir / "label_encoder.pkl")

print("\n" + "="*60)
print("✅ 모델 저장 완료!")
print("="*60)
print("\n저장된 파일:")
print("  - models/light_predictor_rf.pkl")
print("  - models/scaler.pkl")
print("  - models/label_encoder.pkl")
print("  - data/feature_importance.png")
print("  - data/prediction_scatter.png")

print("\n🎉 학습 완료!")
