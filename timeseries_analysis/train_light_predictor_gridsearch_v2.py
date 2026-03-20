import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, make_scorer
import joblib
import time
from datetime import datetime

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

print("="*70)
print("🔍 GridSearchCV V2 - 정밀 튜닝 (Fine-tuning)")
print("="*70)
print("\n이전 최고 성능: MAE 0.88, R² 0.9993")
print("목표: 더 정밀한 파라미터 탐색으로 성능 극대화\n")

########################################
# 1) 데이터 로드
########################################

data_path = Path("data/strawberry_environment_data.csv")
df = pd.read_csv(data_path)

print(f"📊 전체 데이터: {len(df):,}개")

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

features = [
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
all_cols = features + [target_col]
df_clean = df_with_light[all_cols].dropna()
print(f"✅ 학습 가능 데이터: {len(df_clean):,}개")

########################################
# 3) 학습/테스트 분리
########################################

X = df_clean[features]
y = df_clean[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\n📌 Train: {len(X_train):,}개 | Test: {len(X_test):,}개")

# 스케일링
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

########################################
# 4) 이전 최고 모델 (비교 기준)
########################################

print("\n" + "="*70)
print("📊 이전 최고 모델 (GridSearch V1)")
print("="*70)

prev_best = RandomForestRegressor(
    n_estimators=100,
    max_depth=20,
    max_features=8,
    min_samples_leaf=1,
    random_state=42,
    n_jobs=-1
)

prev_best.fit(X_train_scaled, y_train)
y_pred_prev = prev_best.predict(X_test_scaled)

prev_mae = mean_absolute_error(y_test, y_pred_prev)
prev_rmse = np.sqrt(mean_squared_error(y_test, y_pred_prev))
prev_r2 = r2_score(y_test, y_pred_prev)

print(f"\n이전 성능:")
print(f"  MAE:  {prev_mae:.2f}")
print(f"  RMSE: {prev_rmse:.2f}")
print(f"  R²:   {prev_r2:.4f}")

########################################
# 5) GridSearchCV V2 - 정밀 탐색
########################################

print("\n" + "="*70)
print("🔍 GridSearchCV V2 - 정밀 튜닝 시작")
print("="*70)

# 🔥 과적합 방지를 위한 보수적 파라미터 범위
param_grid_v2 = {
    # n_estimators: 적절한 범위
    'n_estimators': [100, 150, 200, 250],
    
    # max_depth: 너무 깊지 않게 제한 (과적합 방지)
    'max_depth': [15, 18, 20, 22],
    
    # max_features: 일부 특성만 사용 (과적합 방지)
    'max_features': [4, 5, 6, 'sqrt'],
    
    # min_samples_leaf: 최소 2 이상 (과적합 방지)
    'min_samples_leaf': [2, 3, 4, 5],
    
    # min_samples_split: 분기 최소 샘플 수
    'min_samples_split': [5, 10, 15],
    
    # bootstrap: True로 고정 (일반화 성능)
    'bootstrap': [True]
}

total_combinations = (
    len(param_grid_v2['n_estimators']) * 
    len(param_grid_v2['max_depth']) * 
    len(param_grid_v2['max_features']) * 
    len(param_grid_v2['min_samples_leaf']) *
    len(param_grid_v2['min_samples_split']) *
    len(param_grid_v2['bootstrap'])
)

print(f"\n탐색할 하이퍼파라미터 조합: {total_combinations}개")
print(f"\n파라미터 그리드:")
for key, values in param_grid_v2.items():
    print(f"  {key}: {values}")

# GridSearchCV 설정
rf_grid_v2 = RandomForestRegressor(
    random_state=42,
    n_jobs=-1
)

mae_scorer = make_scorer(mean_absolute_error, greater_is_better=False)

grid_search_v2 = GridSearchCV(
    estimator=rf_grid_v2,
    param_grid=param_grid_v2,
    cv=5,                    # 5-fold 교차검증 (더 정확)
    scoring=mae_scorer,
    verbose=2,
    n_jobs=-1,
    return_train_score=True
)

print(f"\n⏳ GridSearchCV V2 실행 중... (예상 소요 시간: 10~30분)")
print("   ※ 5-fold CV로 더 정확한 검증\n")

start_time = time.time()
grid_search_v2.fit(X_train_scaled, y_train)
end_time = time.time()

training_time = end_time - start_time
print(f"\n✅ GridSearchCV V2 완료! (소요 시간: {training_time/60:.1f}분)")

########################################
# 6) V2 최적 결과
########################################

print("\n" + "="*70)
print("🏆 GridSearch V2 최적 하이퍼파라미터")
print("="*70)

best_params_v2 = grid_search_v2.best_params_
print("\n최적 파라미터:")
for key, value in best_params_v2.items():
    print(f"  {key}: {value}")

print(f"\n최고 CV MAE: {-grid_search_v2.best_score_:.2f}")

# 최적 모델로 테스트
best_model_v2 = grid_search_v2.best_estimator_

# Train/Test 모두 평가 (과적합 확인)
y_train_pred_v2 = best_model_v2.predict(X_train_scaled)
y_test_pred_v2 = best_model_v2.predict(X_test_scaled)

train_mae_v2 = mean_absolute_error(y_train, y_train_pred_v2)
train_rmse_v2 = np.sqrt(mean_squared_error(y_train, y_train_pred_v2))
train_r2_v2 = r2_score(y_train, y_train_pred_v2)

v2_mae = mean_absolute_error(y_test, y_test_pred_v2)
v2_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred_v2))
v2_r2 = r2_score(y_test, y_test_pred_v2)

print(f"\nV2 모델 Train 성능:")
print(f"  MAE:  {train_mae_v2:.2f}")
print(f"  RMSE: {train_rmse_v2:.2f}")
print(f"  R²:   {train_r2_v2:.6f}")

print(f"\nV2 모델 Test 성능:")
print(f"  MAE:  {v2_mae:.2f}")
print(f"  RMSE: {v2_rmse:.2f}")
print(f"  R²:   {v2_r2:.6f}")

# 과적합 검사
overfitting_gap = train_r2_v2 - v2_r2
print(f"\n⚠️ 과적합 검사:")
print(f"  Train-Test R² 차이: {overfitting_gap:.6f}")
if overfitting_gap > 0.01:
    print(f"  ❌ 과적합 의심! (차이가 {overfitting_gap:.4f} > 0.01)")
else:
    print(f"  ✅ 과적합 없음 (차이가 {overfitting_gap:.6f} < 0.01)")

########################################
# 7) V1 vs V2 비교
########################################

print("\n" + "="*70)
print("📊 GridSearch V1 vs V2 비교")
print("="*70)

comparison_df = pd.DataFrame({
    'Version': ['V1 (320 조합)', 'V2 (정밀 탐색)'],
    'MAE': [prev_mae, v2_mae],
    'RMSE': [prev_rmse, v2_rmse],
    'R²': [prev_r2, v2_r2]
})

print("\n", comparison_df.to_string(index=False))

# 개선율
mae_improvement = ((prev_mae - v2_mae) / prev_mae) * 100
rmse_improvement = ((prev_rmse - v2_rmse) / prev_rmse) * 100
r2_improvement = ((v2_r2 - prev_r2) / prev_r2) * 100

print(f"\n📈 V1 대비 V2 개선:")
print(f"  MAE:  {mae_improvement:+.2f}% {'✅ 개선' if mae_improvement > 0 else '⚠️ 유사'}")
print(f"  RMSE: {rmse_improvement:+.2f}% {'✅ 개선' if rmse_improvement > 0 else '⚠️ 유사'}")
print(f"  R²:   {r2_improvement:+.4f}% {'✅ 개선' if r2_improvement > 0 else '⚠️ 유사'}")

########################################
# 8) 시각화
########################################

# V1 vs V2 성능 비교
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

versions = ['V1', 'V2']
colors = ['#3498db', '#e74c3c']

# MAE
axes[0].bar(versions, [prev_mae, v2_mae], color=colors)
axes[0].set_ylabel('Test MAE (낮을수록 좋음)', fontweight='bold')
axes[0].set_title('MAE 비교', fontsize=14, fontweight='bold')
for i, v in enumerate([prev_mae, v2_mae]):
    axes[0].text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold')
axes[0].grid(axis='y', alpha=0.3)

# RMSE
axes[1].bar(versions, [prev_rmse, v2_rmse], color=colors)
axes[1].set_ylabel('Test RMSE (낮을수록 좋음)', fontweight='bold')
axes[1].set_title('RMSE 비교', fontsize=14, fontweight='bold')
for i, v in enumerate([prev_rmse, v2_rmse]):
    axes[1].text(i, v + 0.05, f'{v:.3f}', ha='center', fontweight='bold')
axes[1].grid(axis='y', alpha=0.3)

# R²
axes[2].bar(versions, [prev_r2, v2_r2], color=colors)
axes[2].set_ylabel('Test R² (높을수록 좋음)', fontweight='bold')
axes[2].set_title('R² 비교', fontsize=14, fontweight='bold')
axes[2].set_ylim([0.999, 1.0])
for i, v in enumerate([prev_r2, v2_r2]):
    axes[2].text(i, v + 0.00001, f'{v:.6f}', ha='center', fontweight='bold', fontsize=10)
axes[2].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('data/gridsearch_v1_vs_v2.png', dpi=150, bbox_inches='tight')
print("\n💾 비교 그래프 저장: data/gridsearch_v1_vs_v2.png")

# Feature Importance
feature_importance_v2 = pd.DataFrame({
    'feature': features,
    'importance': best_model_v2.feature_importances_
}).sort_values('importance', ascending=False)

print("\n" + "="*70)
print("🔍 Feature Importance (V2 모델)")
print("="*70)
print("\n", feature_importance_v2.to_string(index=False))

plt.figure(figsize=(10, 6))
plt.barh(feature_importance_v2['feature'], feature_importance_v2['importance'], color='#2ecc71')
plt.xlabel('Importance', fontweight='bold')
plt.ylabel('Feature', fontweight='bold')
plt.title(f'Feature Importance - GridSearch V2 (R² = {v2_r2:.6f})', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('data/feature_importance_gridsearch_v2.png', dpi=150, bbox_inches='tight')
print("\n💾 Feature Importance 저장: data/feature_importance_gridsearch_v2.png")

########################################
# 9) 상위 결과 분석
########################################

print("\n" + "="*70)
print("🏅 상위 10개 하이퍼파라미터 조합")
print("="*70)

cv_results = pd.DataFrame(grid_search_v2.cv_results_)
top_10 = cv_results.nsmallest(10, 'rank_test_score')[
    ['rank_test_score', 'mean_test_score', 'std_test_score',
     'param_n_estimators', 'param_max_depth', 'param_max_features', 
     'param_min_samples_leaf', 'param_min_samples_split', 'param_bootstrap']
].copy()

top_10['mean_test_score'] = -top_10['mean_test_score']
top_10.columns = ['Rank', 'CV_MAE', 'Std', 'n_estimators', 'max_depth', 
                   'max_features', 'min_samples_leaf', 'min_samples_split', 'bootstrap']

print("\n", top_10.to_string(index=False))

########################################
# 10) 모델 저장
########################################

model_dir = Path("models")
model_dir.mkdir(exist_ok=True)

# V2가 더 좋으면 저장
if v2_r2 > prev_r2:
    print("\n" + "="*70)
    print("✅ V2 모델이 더 우수합니다! 저장합니다.")
    print("="*70)
    
    joblib.dump(best_model_v2, model_dir / "light_predictor_rf_gridsearch_v2.pkl")
    joblib.dump(scaler, model_dir / "scaler_gridsearch_v2.pkl")
    joblib.dump(le, model_dir / "label_encoder_gridsearch_v2.pkl")
    
    with open(model_dir / "best_params_gridsearch_v2.txt", "w", encoding="utf-8") as f:
        f.write("="*70 + "\n")
        f.write("GridSearchCV V2 최적 하이퍼파라미터 (정밀 튜닝)\n")
        f.write("="*70 + "\n\n")
        f.write(f"학습 시간: {training_time/60:.1f}분\n")
        f.write(f"CV 폴드 수: 5\n")
        f.write(f"탐색한 조합: {total_combinations}개\n\n")
        
        f.write("최적 파라미터:\n")
        for key, value in best_params_v2.items():
            f.write(f"  {key}: {value}\n")
        
        f.write(f"\n성능:\n")
        f.write(f"  Test MAE:  {v2_mae:.2f}\n")
        f.write(f"  Test RMSE: {v2_rmse:.2f}\n")
        f.write(f"  Test R²:   {v2_r2:.6f}\n")
        
        f.write(f"\nV1 대비 개선:\n")
        f.write(f"  MAE:  {mae_improvement:+.2f}%\n")
        f.write(f"  RMSE: {rmse_improvement:+.2f}%\n")
        f.write(f"  R²:   {r2_improvement:+.4f}%\n")
        
        f.write(f"\nFeatures ({len(features)}개):\n")
        for _, row in feature_importance_v2.iterrows():
            f.write(f"  - {row['feature']}: {row['importance']:.4f}\n")
    
    print("\n저장된 파일:")
    print("  - models/light_predictor_rf_gridsearch_v2.pkl")
    print("  - models/scaler_gridsearch_v2.pkl")
    print("  - models/label_encoder_gridsearch_v2.pkl")
    print("  - models/best_params_gridsearch_v2.txt")
    
elif abs(v2_mae - prev_mae) < 0.01:
    print("\n" + "="*70)
    print("⚠️ V2와 V1의 성능이 거의 동일합니다.")
    print("="*70)
    print(f"\nMAE 차이: {abs(v2_mae - prev_mae):.4f} (매우 작음)")
    print("💡 V1 모델이 이미 최적에 가까운 성능입니다.")
    print("   더 많은 개선을 위해서는:")
    print("   1. 더 많은 학습 데이터 수집")
    print("   2. 새로운 특성 엔지니어링")
    print("   3. 앙상블 모델 시도 (Gradient Boosting, XGBoost 등)")
else:
    print("\n" + "="*70)
    print("⚠️ V1 모델이 더 우수합니다.")
    print("="*70)
    print("   V1 모델을 계속 사용하세요.")

print("\n🎉 GridSearchCV V2 정밀 튜닝 완료!")
print(f"\n최종 결과: {'✅ 성능 개선!' if v2_r2 > prev_r2 else '⚠️ V1 유지 권장'}")
