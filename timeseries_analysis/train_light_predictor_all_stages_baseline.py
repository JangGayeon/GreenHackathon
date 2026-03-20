"""
🌱 딸기 광량 예측 모델 - 5개 생육단계 버전
과실비대기, 수확기는 농업 권장값으로 보완
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("🌱 딸기 광량 예측 모델 학습 - 전체 생육단계")
print("=" * 60)

########################################
# 1) 데이터 로드 및 전처리
########################################

data_path = Path("data/strawberry_environment_data.csv")
df = pd.read_csv(data_path)

print(f"\n📊 전체 데이터: {len(df):,}개")

# 생육단계별 광량 통계
print("\n생육단계별 광량 현황:")
for stage in df['growth_stage'].unique():
    stage_data = df[df['growth_stage'] == stage]
    light_count = (stage_data['irradiance'] > 0).sum()
    zero_count = (stage_data['irradiance'] == 0).sum()
    print(f"  {stage}: 총 {len(stage_data):,}개 (광량 있음: {light_count:,}, 0: {zero_count:,})")

########################################
# 2) 권장 광량 설정 (농업 기준)
########################################

# 실제 측정값에서 계산된 단계별 평균 광량
measured_avg = {
    '정식기': 195.5,  # 뿌리 활착기 - 중간 광량
    '출뢰기': 191.7,  # 꽃봉오리 형성기 - 중간 광량  
    '개화기': 192.8,  # 개화기 - 중간 광량
}

# 과실비대기와 수확기 권장값 설정
# 참고: 딸기는 과실비대기에 더 높은 광량, 수확기에는 낮은 광량이 일반적
recommended_light = {
    '정식기': measured_avg['정식기'],
    '출뢰기': measured_avg['출뢰기'],
    '개화기': measured_avg['개화기'],
    '과실비대기': 220.0,  # 과실 성장기 - 높은 광량 필요
    '수확기': 150.0,      # 성숙기 - 낮은 광량
}

print("\n💡 설정된 생육단계별 권장 광량:")
for stage, light in recommended_light.items():
    print(f"  {stage}: {light:.1f} μmol/m²/s")

########################################
# 3) 데이터 보완
########################################

df_filled = df.copy()

# 광량이 0인 데이터를 생육단계별 권장값으로 대체
for stage, recommended in recommended_light.items():
    mask = (df_filled['growth_stage'] == stage) & (df_filled['irradiance'] == 0)
    count = mask.sum()
    if count > 0:
        df_filled.loc[mask, 'irradiance'] = recommended
        print(f"✅ {stage}: {count:,}개 데이터를 {recommended:.1f}로 보완")

########################################
# 4) 특성 엔지니어링
########################################

# 생육단계 인코딩
le = LabelEncoder()
df_filled['growth_stage_encoded'] = le.fit_transform(df_filled['growth_stage'])

print(f"\n✅ Label Encoder 클래스: {le.classes_}")

# 날짜/시간 특성 추출
df_filled['date_captured'] = pd.to_datetime(df_filled['date_captured'])
df_filled['hour'] = df_filled['date_captured'].dt.hour
df_filled['month'] = df_filled['date_captured'].dt.month
df_filled['day_of_year'] = df_filled['date_captured'].dt.dayofyear

# 학습에 사용할 특성
feature_cols = [
    'growth_stage_encoded',
    'temperature',
    'humidity',
    'co2',
    'leaf_temp',
    'hour',
    'month',
    'day_of_year'
]

target_col = 'irradiance'

# 결측치 제거
df_clean = df_filled[feature_cols + [target_col]].dropna()
print(f"✅ 학습 가능 데이터: {len(df_clean):,}개")

########################################
# 5) 학습/테스트 분리
########################################

X = df_clean[feature_cols]
y = df_clean[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\n✅ 학습 데이터: {len(X_train):,}개")
print(f"✅ 테스트 데이터: {len(X_test):,}개")

########################################
# 6) 스케일링
########################################

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

########################################
# 7) GridSearchCV로 최적 하이퍼파라미터 탐색
########################################

print("\n" + "=" * 60)
print("🔍 GridSearchCV 시작 (5-fold CV)")
print("=" * 60)

param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [15, 20, 25],
    'max_features': [4, 6, 8],
    'min_samples_leaf': [1, 2, 4]
}

total_combinations = np.prod([len(v) for v in param_grid.values()])
print(f"총 조합 수: {total_combinations}개")

rf_base = RandomForestRegressor(random_state=42, n_jobs=-1)

grid_search = GridSearchCV(
    rf_base,
    param_grid,
    cv=5,
    scoring='neg_mean_absolute_error',
    n_jobs=-1,
    verbose=1
)

start_time = datetime.now()
grid_search.fit(X_train_scaled, y_train)
elapsed = (datetime.now() - start_time).total_seconds()

print(f"\n✅ GridSearch 완료! (소요 시간: {elapsed:.1f}초)")
print(f"✅ 최적 파라미터: {grid_search.best_params_}")
print(f"✅ 최적 CV MAE: {-grid_search.best_score_:.2f}")

########################################
# 8) 최적 모델로 테스트
########################################

best_rf = grid_search.best_estimator_

y_pred = best_rf.predict(X_test_scaled)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n" + "=" * 60)
print("📊 테스트 세트 성능")
print("=" * 60)
print(f"MAE:  {mae:.2f} μmol/m²/s")
print(f"RMSE: {rmse:.2f} μmol/m²/s")
print(f"R² Score: {r2:.6f}")

########################################
# 9) 특성 중요도
########################################

feature_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': best_rf.feature_importances_
}).sort_values('importance', ascending=False)

print("\n" + "=" * 60)
print("📈 특성 중요도")
print("=" * 60)
for idx, row in feature_importance.iterrows():
    print(f"{row['feature']:25s}: {row['importance']:.4f}")

########################################
# 10) 생육단계별 성능 분석
########################################

print("\n" + "=" * 60)
print("📊 생육단계별 예측 성능")
print("=" * 60)

X_test_original = X_test.copy()
X_test_original['y_true'] = y_test.values
X_test_original['y_pred'] = y_pred

# 생육단계 디코딩
X_test_original['growth_stage'] = le.inverse_transform(
    X_test_original['growth_stage_encoded'].astype(int)
)

for stage in sorted(X_test_original['growth_stage'].unique()):
    stage_data = X_test_original[X_test_original['growth_stage'] == stage]
    stage_mae = mean_absolute_error(stage_data['y_true'], stage_data['y_pred'])
    stage_r2 = r2_score(stage_data['y_true'], stage_data['y_pred'])
    print(f"{stage:10s}: MAE={stage_mae:6.2f}, R²={stage_r2:.4f}, N={len(stage_data):4d}")

########################################
# 11) 모델 저장
########################################

model_dir = Path("models")
model_dir.mkdir(exist_ok=True)

joblib.dump(best_rf, model_dir / "light_predictor_rf_all_stages.pkl")
joblib.dump(scaler, model_dir / "scaler_all_stages.pkl")
joblib.dump(le, model_dir / "label_encoder_all_stages.pkl")

# 권장 광량 정보도 저장
joblib.dump(recommended_light, model_dir / "recommended_light.pkl")

# 최적 파라미터 저장
with open(model_dir / "best_params_all_stages.txt", "w", encoding="utf-8") as f:
    f.write("=" * 60 + "\n")
    f.write("🌱 전체 생육단계 모델 최적 파라미터\n")
    f.write("=" * 60 + "\n\n")
    for key, value in grid_search.best_params_.items():
        f.write(f"{key}: {value}\n")
    f.write(f"\nCV MAE: {-grid_search.best_score_:.2f}\n")
    f.write(f"Test MAE: {mae:.2f}\n")
    f.write(f"Test R²: {r2:.6f}\n")
    f.write(f"\n생육단계: {', '.join(le.classes_)}\n")
    f.write(f"\n권장 광량:\n")
    for stage, light in recommended_light.items():
        f.write(f"  {stage}: {light:.1f} μmol/m²/s\n")

print("\n" + "=" * 60)
print("💾 모델 저장 완료")
print("=" * 60)
print("저장된 파일:")
print("  - models/light_predictor_rf_all_stages.pkl")
print("  - models/scaler_all_stages.pkl")
print("  - models/label_encoder_all_stages.pkl")
print("  - models/recommended_light.pkl")
print("  - models/best_params_all_stages.txt")

########################################
# 12) 시각화
########################################

fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 1) 예측 vs 실제
ax1 = axes[0, 0]
ax1.scatter(y_test, y_pred, alpha=0.3, s=20)
ax1.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
         'r--', lw=2, label='Perfect Prediction')
ax1.set_xlabel('실제 광량 (μmol/m²/s)', fontsize=12)
ax1.set_ylabel('예측 광량 (μmol/m²/s)', fontsize=12)
ax1.set_title(f'예측 vs 실제 (R²={r2:.4f}, MAE={mae:.2f})', fontsize=14, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 2) 특성 중요도
ax2 = axes[0, 1]
feature_importance_plot = feature_importance.sort_values('importance')
ax2.barh(feature_importance_plot['feature'], feature_importance_plot['importance'])
ax2.set_xlabel('중요도', fontsize=12)
ax2.set_title('특성 중요도', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3, axis='x')

# 3) 생육단계별 MAE
ax3 = axes[1, 0]
stage_stats = []
for stage in sorted(X_test_original['growth_stage'].unique()):
    stage_data = X_test_original[X_test_original['growth_stage'] == stage]
    stage_mae = mean_absolute_error(stage_data['y_true'], stage_data['y_pred'])
    stage_stats.append({'stage': stage, 'mae': stage_mae})
stage_df = pd.DataFrame(stage_stats)
ax3.bar(stage_df['stage'], stage_df['mae'], color='steelblue')
ax3.set_ylabel('MAE (μmol/m²/s)', fontsize=12)
ax3.set_title('생육단계별 예측 오차', fontsize=14, fontweight='bold')
ax3.grid(True, alpha=0.3, axis='y')
ax3.tick_params(axis='x', rotation=15)

# 4) 잔차 분포
ax4 = axes[1, 1]
residuals = y_test - y_pred
ax4.hist(residuals, bins=50, color='coral', alpha=0.7, edgecolor='black')
ax4.axvline(0, color='red', linestyle='--', linewidth=2, label='Zero Error')
ax4.set_xlabel('잔차 (실제 - 예측)', fontsize=12)
ax4.set_ylabel('빈도', fontsize=12)
ax4.set_title(f'잔차 분포 (평균={residuals.mean():.2f})', fontsize=14, fontweight='bold')
ax4.legend()
ax4.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(model_dir / 'all_stages_model_performance.png', dpi=300, bbox_inches='tight')
print(f"  - models/all_stages_model_performance.png")

print("\n✅ 전체 생육단계 모델 학습 완료!")
