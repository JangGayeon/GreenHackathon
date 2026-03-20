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
import time

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

print("="*60)
print("💡 특성 선택 비교: 전체 vs 고상관 특성")
print("="*60)

########################################
# 1) 데이터 로드
########################################

data_path = Path("data/strawberry_environment_data.csv")
df = pd.read_csv(data_path)

print(f"\n📊 전체 데이터: {len(df):,}개")

# 광량이 0이 아닌 데이터만 사용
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

# 🔥 두 가지 특성 세트 정의
feature_sets = {
    'all_features': [
        'growth_stage_encoded',  # 생육단계
        'temperature',           # 온도
        'humidity',             # 습도 (상관 -0.13)
        'co2',                  # CO2 (상관 -0.32)
        'leaf_temp',           # 잎온도 (상관 0.70) ⭐
        'hour',                # 시간
        'month',               # 월
        'day_of_year'          # 연중 일수
    ],
    'high_corr': [
        'growth_stage_encoded',  # 생육단계
        'temperature',           # 온도 (상관 0.30) ⭐
        'leaf_temp',           # 잎온도 (상관 0.70) ⭐
        'hour',                # 시간
        'month',               # 월
        'day_of_year'          # 연중 일수
    ]
}

target_col = 'irradiance'

# 결측치 제거
all_cols = list(set(feature_sets['all_features'] + [target_col]))
df_clean = df_with_light[all_cols].dropna()
print(f"✅ 학습 가능 데이터: {len(df_clean):,}개")

########################################
# 3) 학습/테스트 분리 (동일 split 사용)
########################################

X_all = df_clean[feature_sets['all_features']]
y = df_clean[target_col]

X_train_all, X_test_all, y_train, y_test = train_test_split(
    X_all, y, test_size=0.2, random_state=42
)

print(f"\n📌 Train: {len(X_train_all):,}개 | Test: {len(X_test_all):,}개")

########################################
# 4) 두 모델 학습 및 비교
########################################

results = {}

for model_name, features in feature_sets.items():
    print("\n" + "="*60)
    print(f"🌲 모델: {model_name}")
    print(f"📋 특성 수: {len(features)}개")
    print(f"📋 특성: {features}")
    print("="*60)
    
    # 특성 선택
    X_train = X_train_all[features]
    X_test = X_test_all[features]
    
    # 스케일링
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 모델 학습
    start_time = time.time()
    
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
        verbose=0
    )
    
    model.fit(X_train_scaled, y_train)
    
    train_time = time.time() - start_time
    
    # 예측
    y_train_pred = model.predict(X_train_scaled)
    y_test_pred = model.predict(X_test_scaled)
    
    # 평가
    train_mae = mean_absolute_error(y_train, y_train_pred)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    train_r2 = r2_score(y_train, y_train_pred)
    
    test_mae = mean_absolute_error(y_test, y_test_pred)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    test_r2 = r2_score(y_test, y_test_pred)
    
    # 결과 저장
    results[model_name] = {
        'features': features,
        'n_features': len(features),
        'train_time': train_time,
        'train_mae': train_mae,
        'train_rmse': train_rmse,
        'train_r2': train_r2,
        'test_mae': test_mae,
        'test_rmse': test_rmse,
        'test_r2': test_r2,
        'model': model,
        'scaler': scaler,
        'feature_importance': pd.DataFrame({
            'feature': features,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
    }
    
    print(f"\n⏱️ 학습 시간: {train_time:.2f}초")
    print(f"\n▶ Train Set:")
    print(f"  MAE:  {train_mae:.2f}")
    print(f"  RMSE: {train_rmse:.2f}")
    print(f"  R²:   {train_r2:.4f}")
    print(f"\n▶ Test Set:")
    print(f"  MAE:  {test_mae:.2f}")
    print(f"  RMSE: {test_rmse:.2f}")
    print(f"  R²:   {test_r2:.4f}")
    
    print(f"\n🔍 Feature Importance:")
    print(results[model_name]['feature_importance'])

########################################
# 5) 성능 비교 요약
########################################

print("\n" + "="*60)
print("📊 모델 성능 비교 요약")
print("="*60)

comparison_df = pd.DataFrame({
    'Model': list(results.keys()),
    'N_Features': [r['n_features'] for r in results.values()],
    'Train_Time(s)': [r['train_time'] for r in results.values()],
    'Test_MAE': [r['test_mae'] for r in results.values()],
    'Test_RMSE': [r['test_rmse'] for r in results.values()],
    'Test_R²': [r['test_r2'] for r in results.values()]
})

print("\n", comparison_df.to_string(index=False))

# 승자 표시
best_mae_model = comparison_df.loc[comparison_df['Test_MAE'].idxmin(), 'Model']
best_r2_model = comparison_df.loc[comparison_df['Test_R²'].idxmax(), 'Model']

print(f"\n🏆 최고 성능 (MAE 기준): {best_mae_model}")
print(f"🏆 최고 성능 (R² 기준): {best_r2_model}")

# 성능 차이
mae_diff = abs(results['all_features']['test_mae'] - results['high_corr']['test_mae'])
r2_diff = abs(results['all_features']['test_r2'] - results['high_corr']['test_r2'])

print(f"\n📈 성능 차이:")
print(f"  MAE 차이: {mae_diff:.2f}")
print(f"  R² 차이:  {r2_diff:.4f}")

########################################
# 6) 시각화: 성능 비교
########################################

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# MAE 비교
axes[0].bar(comparison_df['Model'], comparison_df['Test_MAE'], color=['#3498db', '#e74c3c'])
axes[0].set_ylabel('Test MAE (낮을수록 좋음)')
axes[0].set_title('평균 절대 오차 비교')
axes[0].set_xticklabels(comparison_df['Model'], rotation=15, ha='right')

# R² 비교
axes[1].bar(comparison_df['Model'], comparison_df['Test_R²'], color=['#3498db', '#e74c3c'])
axes[1].set_ylabel('Test R² (높을수록 좋음)')
axes[1].set_title('결정계수 비교')
axes[1].set_ylim([0, 1])
axes[1].set_xticklabels(comparison_df['Model'], rotation=15, ha='right')

# 학습 시간 비교
axes[2].bar(comparison_df['Model'], comparison_df['Train_Time(s)'], color=['#3498db', '#e74c3c'])
axes[2].set_ylabel('학습 시간 (초)')
axes[2].set_title('학습 시간 비교')
axes[2].set_xticklabels(comparison_df['Model'], rotation=15, ha='right')

plt.tight_layout()
plt.savefig('data/model_comparison.png', dpi=150, bbox_inches='tight')
print("\n💾 비교 그래프 저장: data/model_comparison.png")

########################################
# 7) Feature Importance 비교
########################################

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

for idx, (model_name, result) in enumerate(results.items()):
    fi = result['feature_importance']
    axes[idx].barh(fi['feature'], fi['importance'])
    axes[idx].set_xlabel('Importance')
    axes[idx].set_title(f'{model_name}\n(Test R² = {result["test_r2"]:.4f})')
    axes[idx].invert_yaxis()

plt.tight_layout()
plt.savefig('data/feature_importance_comparison.png', dpi=150, bbox_inches='tight')
print("💾 Feature Importance 비교 저장: data/feature_importance_comparison.png")

########################################
# 8) 최고 성능 모델 저장
########################################

best_model_name = best_r2_model
best_result = results[best_model_name]

model_dir = Path("models")
model_dir.mkdir(exist_ok=True)

joblib.dump(best_result['model'], model_dir / "light_predictor_rf_best.pkl")
joblib.dump(best_result['scaler'], model_dir / "scaler_best.pkl")
joblib.dump(le, model_dir / "label_encoder.pkl")

# 특성 리스트 저장
with open(model_dir / "features_best.txt", "w", encoding="utf-8") as f:
    f.write(f"# Best Model: {best_model_name}\n")
    f.write(f"# Test R²: {best_result['test_r2']:.4f}\n")
    f.write(f"# Test MAE: {best_result['test_mae']:.2f}\n\n")
    f.write("Features:\n")
    for feat in best_result['features']:
        f.write(f"  - {feat}\n")

print("\n" + "="*60)
print("✅ 최고 성능 모델 저장 완료!")
print("="*60)
print(f"\n선택된 모델: {best_model_name}")
print(f"Test R²: {best_result['test_r2']:.4f}")
print(f"Test MAE: {best_result['test_mae']:.2f}")
print("\n저장된 파일:")
print("  - models/light_predictor_rf_best.pkl")
print("  - models/scaler_best.pkl")
print("  - models/label_encoder.pkl")
print("  - models/features_best.txt")
print("  - data/model_comparison.png")
print("  - data/feature_importance_comparison.png")

print("\n🎉 비교 분석 완료!")
